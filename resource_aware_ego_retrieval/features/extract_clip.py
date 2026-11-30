import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..data.paths import Paths, load_split

CHUNK = 96


class FrameChunks(torch.utils.data.IterableDataset):
    def __init__(self, jobs, size, step=15, crop="center"):
        self.jobs, self.size, self.step, self.crop = jobs, size, step, crop

    def __iter__(self):
        import cv2
        from PIL import Image

        info = torch.utils.data.get_worker_info()
        mine = range(len(self.jobs)) if info is None else range(info.id, len(self.jobs), info.num_workers)
        size = self.size
        for j in mine:
            path, count = self.jobs[j]
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if abs(fps - 30.0) > 1e-3:
                raise RuntimeError(f"{path}: expected 30 fps, found {fps}")
            buffer, first, index, done = [], 0, 0, 0
            while done < count:
                if index % self.step == 0:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if size is None:
                        buffer.append(frame[:, :, ::-1].copy())
                        done += 1
                        if len(buffer) == CHUNK:
                            yield j, first, torch.from_numpy(np.stack(buffer))
                            first, buffer = done, []
                        index += 1
                        continue
                    image = Image.fromarray(frame[:, :, ::-1].copy())
                    width, height = image.size
                    short, long = (width, height) if width <= height else (height, width)
                    new_long = int(size * long / short)
                    new_w, new_h = (size, new_long) if width <= height else (new_long, size)
                    image = image.resize((new_w, new_h), resample=Image.BICUBIC)
                    left, top = (new_w - size) // 2, (new_h - size) // 2
                    if self.crop == "left":
                        left = 0
                    elif self.crop == "right":
                        left = new_w - size
                    buffer.append(np.asarray(image.crop((left, top, left + size, top + size))))
                    done += 1
                    if len(buffer) == CHUNK:
                        yield j, first, torch.from_numpy(np.stack(buffer))
                        first, buffer = done, []
                elif not capture.grab():
                    break
                index += 1
            capture.release()
            if done < count:
                raise RuntimeError(f"{path}: needed {count} steps, video ended after {done}")
            if buffer:
                yield j, first, torch.from_numpy(np.stack(buffer))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="dev")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--crop", default="center", choices=("center", "left", "right"))
    parser.add_argument("--views", default="exo,ego")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (
        os.environ.get("EGO_RETRIEVAL_FEATURES")
        or os.environ.get("EGO_RETRIEVAL_EXO_CROPS")
        or os.environ.get("SPARSE_EVIDENCE_FEATURES")
        or os.environ.get("SPARSE_EVIDENCE_EXO_CROPS")
    ):
        raise RuntimeError("unset feature override environment variables before extraction")
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = CLIPModel.from_pretrained(args.model, revision=args.revision).eval().to(args.device)
    processor = CLIPImageProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = CLIPTokenizer.from_pretrained(args.model, revision=args.revision)
    size = processor.crop_size["height"] if isinstance(processor.crop_size, dict) else int(processor.crop_size)
    shortest = processor.size["shortest_edge"] if isinstance(processor.size, dict) else int(processor.size)
    if shortest != size or processor.resample != 3:
        raise RuntimeError(f"unexpected preprocessing: resize {processor.size}, crop {processor.crop_size}, resample {processor.resample}")
    mean = torch.tensor(processor.image_mean, device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=args.device).view(1, 3, 1, 1)
    dim = model.config.projection_dim
    shard, shards = (int(v) for v in args.shard.split("/"))
    paths = Paths(args.inputs)
    takes = {}
    for split in args.splits.split(","):
        takes.update(load_split(paths, split))
    order = sorted(takes)[shard::shards]
    order = [uid for uid in order if not (out / f"{uid}.pt").exists()]
    if args.limit:
        order = order[:args.limit]
    print(f"{args.model}@{args.revision[:8]}: {dim}-d, {size}px; {len(order)} recordings to do in shard {args.shard}", flush=True)
    jobs, owner = [], []
    views = tuple(args.views.split(","))
    for uid in order:
        take = takes[uid]
        for view in views:
            jobs.append((Path(args.videos) / take[f"{view}_path"], len(take["times"])))
            owner.append((uid, view))
    store = {key: torch.zeros(count, dim) for key, (_, count) in zip(owner, jobs)}
    filled = {key: 0 for key in owner}
    loader = torch.utils.data.DataLoader(FrameChunks(jobs, size, crop=args.crop), batch_size=None, num_workers=args.workers)
    started, frames, written = time.monotonic(), 0, 0
    report = []

    def finish(uid):
        nonlocal written
        take = takes[uid]
        texts = [q["text"] for q in take["queries"]]
        embeddings = []
        for i in range(0, len(texts), 64):
            tokens = tokenizer(texts[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt").to(args.device)
            embeddings.append(torch.nn.functional.normalize(model.get_text_features(**tokens).float(), dim=-1).cpu())
        embeddings = torch.cat(embeddings)
        item = dict(take_uid=uid, model=args.model, revision=args.revision, crop=args.crop, times=take["times"].clone(),
                    exo=store.pop((uid, "exo"), torch.zeros(0, dim)), ego=store.pop((uid, "ego"), torch.zeros(0, dim)),
                    queries={q["query_id"]: embeddings[n].clone() for n, q in enumerate(take["queries"])})
        if args.compare:
            row = dict(take_uid=uid, steps=len(item["times"]))
            for view in views:
                cosine = (item[view] * take[view].float()).sum(-1)
                row[view] = (float(cosine.mean()), float(cosine.min()))
            cosine = torch.stack([(item["queries"][q["query_id"]] * q["query"].float()).sum() for q in take["queries"]])
            row["text"] = (float(cosine.mean()), float(cosine.min()))
            report.append(row)
            print(json.dumps(row), flush=True)
        temporary = out / f"{uid}.pt.tmp"
        torch.save(item, temporary)
        temporary.rename(out / f"{uid}.pt")
        written += 1

    for j, first, chunk in loader:
        key = owner[j]
        outputs = []
        for i in range(0, len(chunk), args.batch):
            pixels = chunk[i:i + args.batch].to(args.device).permute(0, 3, 1, 2).float().div_(255.0)
            pixels = (pixels - mean) / std
            outputs.append(torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1).cpu())
        outputs = torch.cat(outputs)
        store[key][first:first + len(outputs)] = outputs
        filled[key] += len(outputs)
        frames += len(outputs)
        uid = key[0]
        if all(filled[(uid, view)] == len(takes[uid]["times"]) for view in views):
            finish(uid)
            if written % 5 == 0:
                rate = frames / (time.monotonic() - started)
                print(f"{written}/{len(order)} recordings, {frames} frames, {rate:.1f} frames/s", flush=True)
    missing = [uid for uid in order if not (out / f"{uid}.pt").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} recordings were not completed")
    if report:
        for name in views + ("text",):
            print(f"compare {name}: mean cosine {np.mean([r[name][0] for r in report]):.4f}, lowest {min(r[name][1] for r in report):.4f}")
    print(f"done: {written} recordings, {frames} frames in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

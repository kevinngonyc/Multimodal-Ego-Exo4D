import argparse
import hashlib
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.paths import Paths, load_media, load_split

MEAN = (108.3272985, 116.7460125, 104.09373615000001)
STD = (68.5005327, 66.6321579, 70.32316305)
SIZES = {
    "base": dict(vision=dict(), vision_width=768, text_width=512, text_heads=8),
    "large": dict(vision=dict(img_size=224, patch_size=14, embed_dim=1024, depth=24, num_heads=16),
                  vision_width=1024, text_width=768, text_heads=12),
}


def build_model(lavila_src, size, checkpoint, device):
    if "ftfy" not in sys.modules:
        import importlib.machinery
        stub = types.ModuleType("ftfy")
        stub.fix_text = lambda text: text
        stub.__spec__ = importlib.machinery.ModuleSpec("ftfy", loader=None)
        sys.modules["ftfy"] = stub
    sys.path.insert(0, str(lavila_src))
    from lavila.models.openai_model import QuickGELU, Transformer
    from lavila.models.timesformer import SpaceTimeTransformer
    from lavila.models.tokenizer import SimpleTokenizer

    class CLIP(nn.Module):
        def __init__(self, embed_dim, vision_width, vision_model, context_length, vocab_size,
                     transformer_width, transformer_heads, transformer_layers):
            super().__init__()
            self.context_length = context_length
            self.visual = vision_model
            mask = torch.empty(context_length, context_length).fill_(float("-inf")).triu_(1)
            self.transformer = Transformer(width=transformer_width, layers=transformer_layers, heads=transformer_heads,
                                           attn_mask=mask)
            self.token_embedding = nn.Embedding(vocab_size, transformer_width)
            self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
            self.ln_final = nn.LayerNorm(transformer_width)
            self.image_projection = nn.Parameter(torch.empty(vision_width, embed_dim))
            self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
            self.logit_scale = nn.Parameter(torch.ones([]))

        def encode_image(self, image):
            x = self.visual(image)
            if isinstance(x, list):
                x = x[0]
            return x @ self.image_projection

        def encode_text(self, text):
            x = self.token_embedding(text) + self.positional_embedding
            x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = self.ln_final(x)
            return x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

    spec = SIZES[size]
    vision = SpaceTimeTransformer(num_frames=4, time_init="zeros", attention_style="frozen-in-time", ln_pre=True,
                                  act_layer=QuickGELU, is_tanh_gating=False, drop_path_rate=0, **spec["vision"])
    vision.head, vision.pre_logits, vision.fc = nn.Identity(), nn.Identity(), nn.Identity()
    model = CLIP(256, spec["vision_width"], vision, 77, 49408, spec["text_width"], spec["text_heads"], 12)
    import argparse as _argparse
    import pathlib as _pathlib
    try:
        scalar = np._core.multiarray.scalar
    except AttributeError:
        scalar = np.core.multiarray.scalar
    allowed = [_argparse.Namespace, _pathlib.PosixPath, np.dtype, (scalar, "numpy.core.multiarray.scalar")]
    allowed += [type(np.dtype(kind)) for kind in (np.float64, np.float32, np.int64, np.int32, np.bool_)]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    result = model.load_state_dict(state, strict=True)
    print(f"loaded {checkpoint}: {result}", flush=True)
    return model.eval().to(device), SimpleTokenizer()


def unit_spans(record, n_steps):
    first = np.full(n_steps, -1, dtype=np.int64)
    last = np.full(n_steps, -1, dtype=np.int64)
    for unit in record["units"]:
        rows = np.asarray(unit["frame_indices"], dtype=np.int64)
        if len(rows) == 0:
            continue
        lo, hi = int(rows.min()), int(rows.max())
        if hi - lo + 1 != len(rows):
            raise ValueError("a unit's rows are not contiguous")
        first[rows], last[rows] = lo, hi
    if (first < 0).any():
        raise ValueError(f"{int((first < 0).sum())} rows belong to no unit")
    return first, last


def clip_times(times, duration, spans=None, half=1.0):
    t = np.asarray(times, dtype=np.float64)
    lo, hi = np.maximum(t - half, 0.0), np.minimum(t + half, float(duration))
    if spans is not None:
        first, last = spans
        lo, hi = np.maximum(lo, t[first]), np.minimum(hi, t[last])
    hi = np.maximum(hi, lo)
    return lo[:, None] + (np.arange(4)[None] + 0.5) * (hi - lo)[:, None] / 4.0


class Clips(torch.utils.data.IterableDataset):
    def __init__(self, jobs):
        self.jobs = jobs

    def __iter__(self):
        import cv2
        info = torch.utils.data.get_worker_info()
        mine = range(len(self.jobs)) if info is None else range(info.id, len(self.jobs), info.num_workers)
        for j in mine:
            path, frame_times, marker = self.jobs[j]
            if os.path.exists(marker):
                yield j, None, None
                continue
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if abs(fps - 30.0) > 1e-3:
                raise RuntimeError(f"{path}: expected 30 fps, found {fps}")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            index = np.clip(np.rint(frame_times * fps).astype(np.int64), 0, max(total - 1, 0))
            needed = np.unique(index)
            slot = {int(f): i for i, f in enumerate(needed)}
            frames, position, k = np.zeros((len(needed), 224, 224, 3), dtype=np.uint8), 0, 0
            while k < len(needed):
                if position == needed[k]:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"{path}: video ended at frame {position}, needed {needed[k]}")
                    height, width = frame.shape[:2]
                    scale = 224.0 / min(height, width)
                    new_w, new_h = max(224, int(round(width * scale))), max(224, int(round(height * scale)))
                    resized = cv2.resize(frame[:, :, ::-1], (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    top, left = (new_h - 224) // 2, (new_w - 224) // 2
                    frames[k] = resized[top:top + 224, left:left + 224]
                    k += 1
                elif not capture.grab():
                    raise RuntimeError(f"{path}: video ended at frame {position}, needed {needed[k]}")
                position += 1
            capture.release()
            slots = np.vectorize(slot.get)(index)
            yield j, torch.from_numpy(frames), torch.from_numpy(slots)


def md5_prefix(path, length=6):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--lavila-src", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--size", required=True, choices=sorted(SIZES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="dev")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--half-window", type=float, default=1.0)
    parser.add_argument("--views", default="exo,ego")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--start-frac", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (
        os.environ.get("EGO_RETRIEVAL_FEATURES")
        or os.environ.get("EGO_RETRIEVAL_EXO_CROPS")
        or os.environ.get("SPARSE_EVIDENCE_FEATURES")
        or os.environ.get("SPARSE_EVIDENCE_EXO_CROPS")
    ):
        raise RuntimeError("unset feature override environment variables before extraction")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checksum = md5_prefix(args.checkpoint)
    model, tokenizer = build_model(args.lavila_src, args.size, args.checkpoint, args.device)
    mean = torch.tensor(MEAN, device=args.device).view(1, 3, 1, 1, 1)
    std = torch.tensor(STD, device=args.device).view(1, 3, 1, 1, 1)
    shard, shards = (int(v) for v in args.shard.split("/"))
    paths = Paths(args.inputs)
    takes, media = {}, {}
    for split in args.splits.split(","):
        takes.update(load_split(paths, split))
        media.update(load_media(paths, split))
    order = [uid for uid in sorted(takes)[shard::shards] if not (out / f"{uid}.pt").exists()]
    if args.reverse:
        order = order[::-1]
    order = order[int(args.start_frac * len(order)):]
    if args.limit:
        order = order[:args.limit]
    print(f"LaViLa {args.size} (md5 {checksum}): {len(order)} recordings to do in shard {args.shard}", flush=True)
    jobs, owner = [], []
    views = tuple(v for v in args.views.split(",") if v)
    if not views or not set(views) <= {"exo", "ego"}:
        raise ValueError(f"--views must name exo and/or ego, not {args.views}")
    for uid in order:
        take = takes[uid]
        times = take["times"].numpy()
        spans = unit_spans(media[uid], len(times))
        for view in views:
            frame_times = clip_times(times, take["duration"], spans if view == "ego" else None, args.half_window)
            jobs.append((Path(args.videos) / take[f"{view}_path"], frame_times, str(out / f"{uid}.pt")))
            owner.append((uid, view))
    store, skipped = {}, set()
    loader = torch.utils.data.DataLoader(Clips(jobs), batch_size=None, num_workers=args.workers)
    started, clips, written = time.monotonic(), 0, 0
    for j, frames, slots in loader:
        uid, view = owner[j]
        if frames is None or uid in skipped:
            skipped.add(uid)
            for other in views:
                store.pop((uid, other), None)
            continue
        frames = frames.to(args.device)
        outputs = []
        for i in range(0, len(slots), args.batch):
            batch = frames[slots[i:i + args.batch].to(args.device)]
            video = batch.permute(0, 4, 1, 2, 3).float()
            video = (video - mean) / std
            outputs.append(torch.nn.functional.normalize(model.encode_image(video).float(), dim=-1).cpu())
        store[(uid, view)] = torch.cat(outputs)
        clips += len(slots)
        if all((uid, view) in store for view in views):
            take = takes[uid]
            texts = [q["text"] for q in take["queries"]]
            tokens = tokenizer(texts)
            if tokens.dim() == 1:
                tokens = tokens[None]
            tokens = tokens.to(args.device)
            text = torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1).cpu()
            item = dict(take_uid=uid, model=f"lavila-{args.size}", revision=checksum, checkpoint=Path(args.checkpoint).name,
                        crop="center", half_window=args.half_window, ego_windows="clipped to the step's native unit",
                        times=take["times"].clone(), exo=store.pop((uid, "exo"), torch.zeros(0, 256)), ego=store.pop((uid, "ego"), torch.zeros(0, 256)),
                        queries={q["query_id"]: text[n].clone() for n, q in enumerate(take["queries"])})
            temporary = out / f"{uid}.pt.{os.getpid()}.tmp"
            torch.save(item, temporary)
            temporary.rename(out / f"{uid}.pt")
            written += 1
            if written % 5 == 0 or written == len(order):
                print(f"{written}/{len(order)} recordings, {clips} clips, {clips / (time.monotonic() - started):.1f} clips/s", flush=True)
    missing = [uid for uid in order if not (out / f"{uid}.pt").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} recordings were not completed")
    print(f"done: {written} recordings, {clips} clips in {time.monotonic() - started:.0f}s ({len(skipped)} left to another process)", flush=True)


if __name__ == "__main__":
    main()

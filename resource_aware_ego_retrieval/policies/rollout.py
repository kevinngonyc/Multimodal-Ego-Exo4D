import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from ..data.dataset import validate_media_dataset
from ..evaluation.metrics import budget_auc, evaluate_episode, summarize_rows
from ..models.batch import TemporalReceiver, make_batch
from .acquisition import run_acquisition

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CAPS = (0.0, 0.0625, 0.125, 0.25, 0.5)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_sources():
    files = sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    return {p.relative_to(PACKAGE_ROOT).as_posix(): sha(p) for p in files}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def log(event, **items):
    print(json.dumps(dict(event=event, **items), allow_nan=False), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def episodes_for(data, split):
    return [(take, query) for take in data.values() if take["split"] == split for query in take["queries"]]


def balanced_episodes(episodes, count, rng):
    people = {}
    for take, query in episodes:
        people.setdefault(take["participant_uid"], {}).setdefault(take["take_uid"], []).append((take, query))
    persons = sorted(people)
    result = []
    for _ in range(count):
        takes = people[persons[int(rng.integers(len(persons)))]]
        uid = sorted(takes)[int(rng.integers(len(takes)))]
        choices = takes[uid]
        result.append(choices[int(rng.integers(len(choices)))])
    return result


def episode_seed(seed, query_id, name):
    return int(hashlib.sha256(f"{seed}:{query_id}:{name}".encode()).hexdigest()[:8], 16)


def load_media(path, *, data=None):
    value = json.loads(Path(path).read_text())
    takes = value.get("media", value.get("takes"))
    if takes is None:
        raise ValueError("Media manifest must contain validated records")
    if isinstance(takes, list):
        takes = {take["take_uid"]: take for take in takes}
    if data is not None:
        validate_media_dataset(data, takes)
    return takes, value


def broker_costs(broker, record):
    return dict(spent_bytes=int(broker.spent_bytes), cap_bytes=int(broker.budget_bytes),
                full_bytes=int(record["full_cost"]),
                received_frames=int(np.asarray(broker.available_frame_mask()).sum()),
                total_frames=len(broker.available_frame_mask()),
                request_count=len(broker.selected_actions))


def plans_for(episodes, media, policies, seed, include_full=True):
    plans = []
    for take, query in episodes:
        record = media[take["take_uid"]]
        n = len(take["times"])
        zero = dict(spent_bytes=0, cap_bytes=0, full_bytes=int(record["full_cost"]),
                    received_frames=0, total_frames=n, request_count=0)
        plans.append(dict(episode=(take, query), mask=np.zeros(n, dtype=bool), key="exo@0", **zero))
        for name, policy in policies.items():
            for cap in CAPS[1:]:
                rng = np.random.default_rng(episode_seed(seed, query["query_id"], name))
                broker = run_acquisition(take, query, record, cap, policy=policy, rng=rng)
                plans.append(dict(episode=(take, query), mask=broker.available_frame_mask(), key=f"{name}@{cap:g}",
                                  **broker_costs(broker, record)))
        if include_full:
            plans.append(dict(episode=(take, query), mask=np.ones(n, dtype=bool), key="full@1",
                              spent_bytes=int(record["full_cost"]), cap_bytes=int(record["full_cost"]),
                              full_bytes=int(record["full_cost"]), received_frames=n, total_frames=n, request_count=1))
    return plans


@torch.no_grad()
def evaluate_plans(model, plans, device, batch_size=16, nms=0.5):
    model.eval()
    rows = {}
    started = time.monotonic()
    for offset in range(0, len(plans), batch_size):
        subset = plans[offset:offset + batch_size]
        batch, targets = make_batch([item["episode"] for item in subset], [item["mask"] for item in subset], device)
        output = model(**batch)
        intervals = output["intervals"].cpu().numpy()
        scores = output["logits"].cpu().numpy()
        for i, item in enumerate(subset):
            take, query = item["episode"]
            n = len(take["times"])
            boxes, values = intervals[i, :n], scores[i, :n]
            if not np.isfinite(boxes).all() or not np.isfinite(values).all():
                raise RuntimeError("Nonfinite receiver prediction during evaluation")
            valid = boxes[:, 1] > boxes[:, 0]
            metrics = evaluate_episode(boxes[valid], values[valid], targets[i], nms_threshold=nms)
            row = dict(take_uid=take["take_uid"], participant_uid=take["participant_uid"], domain=take["domain"],
                       query_id=query["query_id"], **metrics,
                       **{key: item[key] for key in ("spent_bytes", "cap_bytes", "full_bytes", "received_frames", "total_frames", "request_count")})
            rows.setdefault(item["key"], []).append(row)
    summaries = {}
    for key, values in rows.items():
        summary = summarize_rows(values)
        summary["cost"] = dict(mean_bytes=float(np.mean([r["spent_bytes"] for r in values])),
                               mean_fraction=float(np.mean([r["spent_bytes"] / r["full_bytes"] for r in values])),
                               frame_fraction=float(np.mean([r["received_frames"] / r["total_frames"] for r in values])),
                               mean_requests=float(np.mean([r["request_count"] for r in values])))
        summaries[key] = summary
    policies = sorted({key.split("@")[0] for key in rows} - {"exo", "full"})
    aucs = {}
    for name in policies:
        curve = [summaries["exo@0"]["participant_macro"]["mAP"]] + [summaries[f"{name}@{cap:g}"]["participant_macro"]["mAP"] for cap in CAPS[1:]]
        aucs[name] = budget_auc(CAPS, curve)
    return dict(summaries=summaries, auc=aucs, selection_score=float(np.mean(list(aucs.values()))) if aucs else None,
                evaluation_seconds=time.monotonic() - started), rows


def training_mask(take, query, record, rng):
    draw = rng.random()
    if draw < 0.2:
        return np.zeros(len(take["times"]), dtype=bool)
    if draw < 0.3:
        return np.ones(len(take["times"]), dtype=bool)
    cap = float(rng.uniform(0, 0.5 if rng.random() < 0.5 else 1.0))
    policy = ("random", "uniform", "relevance", "contiguous")[int(rng.integers(4))]
    return run_acquisition(take, query, record, cap, policy=policy, rng=rng).available_frame_mask()


def save_checkpoint(path, model, epoch, score, args, extra=None):
    payload = dict(model=model.state_dict(), config=model.config, epoch=epoch, selection_score=score,
                   seed=args.seed, source_sha256=runtime_sources(),
                   manifest_sha256=sha(args.manifest), media_sha256=sha(args.media), args=vars(args))
    if extra:
        payload.update(extra)
    tmp = Path(str(path) + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_receiver(args):
    path = Path(args.receiver_checkpoint or (Path(args.output) / "receiver.pt"))
    checkpoint = torch.load(path, map_location=args.device, weights_only=False)
    if checkpoint["manifest_sha256"] != sha(args.manifest) or checkpoint["media_sha256"] != sha(args.media):
        raise ValueError("Receiver data/media protocol mismatch")
    model = TemporalReceiver(**checkpoint["config"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    return model

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from ..data.media import FastMediaBroker
from ..data.paths import Paths, episodes_of, fold_split, load_media, load_split, require_unseen, write_json
from ..evaluation.metrics import budget_auc
from ..models.adapter import GrounderAdapter
from ..policies.dime import DIMEGainPolicy
from ..policies.mvselect import MVSelectPolicy
from ..policies.oof import BELIEF_CHANNELS, install_belief_inputs
from ..policies.rollout import broker_costs, evaluate_plans, plans_for

CAPS = (0.0, 0.0625, 0.125, 0.25, 0.5)
HEURISTICS = ("uniform", "random", "relevance")
BELIEF = ("belief_seq", "belief_static", "belief_seq_perbyte", "oracle_gt")
BELIEF_INPUTS = {"channels": 0}


def load_learned(kind, path, device="cuda", split="dev", scene_removed=False):
    run = Path(path).resolve().parents[1]
    if split not in ("dev", "test"):
        marker = run / "fold.json"
        require_unseen(json.loads(marker.read_text()) if marker.is_file() else {}, split, f"{kind} policy {path}")
    marker = run / "policy_inputs.json"
    saved = json.loads(marker.read_text()) if marker.is_file() else {}
    if int(saved.get("belief_channels", 0)) != BELIEF_INPUTS["channels"]:
        raise RuntimeError(f"{kind} policy {path} takes {saved.get('belief_channels', 0)} chunk-belief channels; "
                           f"--belief-table provides {BELIEF_INPUTS['channels']}")
    trained_on = bool(saved.get("scene_removed"))
    if trained_on != scene_removed:
        raise RuntimeError(f"{kind} policy {path} scene_removed mismatch")
    extra = os.environ.get("EGO_RETRIEVAL_EXTRA_FEATURES", os.environ.get("SPARSE_EVIDENCE_EXTRA_FEATURES", ""))
    views_raw = os.environ.get("EGO_RETRIEVAL_EXTRA_VIEWS", os.environ.get("SPARSE_EVIDENCE_EXTRA_VIEWS", "exo,ego"))
    selected = (Path(extra).name if extra else "", [v for v in views_raw.split(",") if v] if extra else [])
    if (saved.get("extra_features", ""), list(saved.get("extra_views", []))) != selected:
        raise RuntimeError(f"{kind} policy {path} extra features mismatch")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if kind == "dime":
        policy = DIMEGainPolicy(**checkpoint["policy_config"]).to(device).eval()
        policy.load_state_dict(checkpoint["policy_state_dict"], strict=True)
    elif kind == "mvselect":
        policy = MVSelectPolicy(**checkpoint["policy_config"]).to(device).eval()
        policy.load_state_dict(checkpoint["policy"], strict=True)
    else:
        raise ValueError(kind)
    return policy


@torch.inference_mode()
def frame_belief(receiver, tensors, masks, queries):
    observed = torch.from_numpy(np.asarray(masks, dtype=bool)).to(tensors["exo"].device)
    return receiver.raw(tensors["exo"], tensors["ego"], observed, tensors["times"], tensors["duration"], queries)["fg"].cpu().numpy()


def belief_rollouts(receiver, take, tensors, record, cap, kind, static):
    queries = take["queries"]
    units = record["units"]
    frames = [np.asarray(u["frame_indices"], dtype=np.int64) for u in units]
    cost = np.array([u["payload_bytes"] + 48 for u in units], dtype=np.float64)
    brokers = [FastMediaBroker(record, math.floor(cap * int(record["full_cost"]))) for _ in queries]
    feasible = [broker.feasible_actions() for broker in brokers]
    active = [i for i, f in enumerate(feasible) if f]
    times = take["times"].numpy()
    while active:
        if kind == "oracle_gt":
            scores = []
            for i in active:
                inside = np.zeros(len(times), dtype=bool)
                for start, end in np.asarray(queries[i]["intervals"]).reshape(-1, 2):
                    hit = (times >= start) & (times <= end)
                    if not hit.any():
                        hit[np.abs(times - (start + end) / 2).argmin()] = True
                    inside |= hit
                overlap = np.array([inside[f].sum() for f in frames], dtype=np.float64)
                scores.append(np.where(overlap > 0, overlap / cost, -np.inf))
        else:
            if kind == "belief_static":
                frame_scores = static[active]
            else:
                masks = np.stack([brokers[i].available_frame_mask() for i in active])
                frame_scores = frame_belief(receiver, tensors, masks, tensors["text"][active])
            scores = []
            for row in range(len(active)):
                unit_score = np.array([frame_scores[row][f].max() if len(f) else -np.inf for f in frames])
                if kind == "belief_seq_perbyte":
                    unit_score = (1.0 / (1.0 + np.exp(-unit_score))) / cost
                scores.append(unit_score)
        still = []
        for row, i in enumerate(active):
            candidates = [u for u in feasible[i] if np.isfinite(scores[row][u])]
            if not candidates:
                continue
            action = max(candidates, key=lambda u: (scores[row][u], -u))
            brokers[i].acquire(int(action))
            feasible[i] = brokers[i].feasible_actions()
            if feasible[i]:
                still.append(i)
        active = still
    return brokers


def belief_plans(receiver, episodes, media, kinds, device):
    by_take = {}
    for take, _ in episodes:
        by_take.setdefault(take["take_uid"], take)
    plans = []
    for uid, take in by_take.items():
        record = media[uid]
        tensors = dict(exo=take["exo"].to(device), ego=take["ego"].to(device), times=take["times"].float().to(device),
                       duration=float(take["duration"]), text=torch.stack([q["query"] for q in take["queries"]]).to(device))
        static = None
        if "belief_static" in kinds:
            static = frame_belief(receiver, tensors, np.zeros((len(take["queries"]), len(take["times"])), bool), tensors["text"])
        for kind in kinds:
            for cap in CAPS[1:]:
                brokers = belief_rollouts(receiver, take, tensors, record, cap, kind, static)
                for query, broker in zip(take["queries"], brokers):
                    plans.append(dict(episode=(take, query), mask=broker.available_frame_mask(), key=f"{kind}@{cap:g}",
                                      **broker_costs(broker, record)))
    return plans


def person_curve(rows_by_key, name, people):
    out = np.zeros((len(people), len(CAPS), 2))
    for c, cap in enumerate(CAPS):
        key = "exo@0" if cap == 0 else f"{name}@{cap:g}"
        takes, owner = defaultdict(list), {}
        for row in rows_by_key[key]:
            takes[row["take_uid"]].append((100.0 * row["mAP"], row["spent_bytes"]))
            owner[row["take_uid"]] = row["participant_uid"]
        per_person = defaultdict(list)
        for uid, values in takes.items():
            per_person[owner[uid]].append(np.mean(values, axis=0))
        for p, person in enumerate(people):
            out[p, c] = np.mean(per_person[person], axis=0)
    return out


def matched(curves_a, curves_b, upto, draws=4000, seed=777):
    n = curves_a.shape[1]
    rng = np.random.default_rng(seed)
    index = np.vstack([np.arange(n), rng.integers(n, size=(draws, n))])
    deltas, spend = np.zeros((len(curves_a), len(index))), np.zeros(len(curves_a))
    for g, (a, b) in enumerate(zip(curves_a, curves_b)):
        ma, mb = a[index].mean(1)[:, :upto + 1], b[index].mean(1)[:, :upto + 1]
        target = np.minimum(ma[:, -1, 1], mb[:, -1, 1])
        for d in range(len(index)):
            deltas[g, d] = np.interp(target[d], ma[d, :, 1], ma[d, :, 0]) - np.interp(target[d], mb[d, :, 1], mb[d, :, 0])
        spend[g] = target[0]
    mean = deltas.mean(0)
    return dict(mean=float(mean[0]), lo=float(np.quantile(mean[1:], 0.025)), hi=float(np.quantile(mean[1:], 0.975)),
                per_group=deltas[:, 0].tolist(), mean_bytes=float(spend.mean()))


def nominal(curves_a, curves_b, cap_index, draws=4000, seed=777):
    n = curves_a.shape[1]
    rng = np.random.default_rng(seed)
    index = np.vstack([np.arange(n), rng.integers(n, size=(draws, n))])
    diff = curves_a[:, :, cap_index, 0] - curves_b[:, :, cap_index, 0]
    boot = diff[:, index].mean(2).mean(0)
    return dict(mean=float(boot[0]), lo=float(np.quantile(boot[1:], 0.025)), hi=float(np.quantile(boot[1:], 0.975)),
                per_group=diff.mean(1).tolist())


def show(result):
    groups = " ".join(f"{v:+.2f}" for v in result["per_group"])
    return f"{result['mean']:+.2f} [{result['lo']:+.2f}, {result['hi']:+.2f}]  receivers {groups}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--load", action="append", default=[])
    parser.add_argument("--split", default="dev")
    parser.add_argument("--policies", default="uniform,random,relevance,belief_seq,belief_static,oracle_gt")
    parser.add_argument("--learned", action="append", default=[])
    parser.add_argument("--reference", default="uniform")
    parser.add_argument("--belief-table", default=None)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.monotonic()
    held = (fold_split(args.split) or ("",))[0] == "held"
    if args.split not in ("dev", "test", "train") and not held:
        raise ValueError(f"--split {args.split}: use dev, test, held<k>of<K>, or train with --load")
    if args.split == "train" and args.group:
        raise ValueError("TRAIN recordings are scored fold by fold (held<k>of<K>); --split train only pools --load files")
    paths = Paths(args.inputs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, media = load_split(paths, args.split), load_media(paths, args.split)
    episodes = episodes_of(data)
    people = sorted({take["participant_uid"] for take, _ in episodes})
    names = [p for p in args.policies.split(",") if p]
    learned = dict(item.split("=", 1) for item in args.learned)
    if args.belief_table:
        if names:
            raise ValueError("--belief-table widens every policy state; pass --policies ''")
        table = json.loads(Path(args.belief_table).read_text())
        missing = {query["query_id"] for _, query in episodes} - set(table)
        if missing:
            raise ValueError(f"--belief-table lacks {len(missing)} {args.split} queries")
        install_belief_inputs(table)
        BELIEF_INPUTS["channels"] = BELIEF_CHANNELS
    all_rows, curves, endpoints = {}, defaultdict(list), defaultdict(list)
    loaded = {}
    expected_queries = {query["query_id"] for _, query in episodes}
    merged, conflicts = {}, {}
    for path in args.load:
        for name, rows in json.loads(Path(path).read_text()).items():
            for key, items in rows.items():
                bucket = merged.setdefault(name, {}).setdefault(key, {})
                for item in items:
                    if item["query_id"] not in expected_queries:
                        raise ValueError(f"{path}: rows of {name}/{key} are not {args.split} queries")
                    old = bucket.get(item["query_id"])
                    if old is None:
                        bucket[item["query_id"]] = item
                    elif abs(old["mAP"] - item["mAP"]) > 1e-9:
                        conflicts.setdefault((name, key, str(path)), []).append(abs(old["mAP"] - item["mAP"]))
    for (name, key, path), gaps in conflicts.items():
        if len(gaps) > max(1, 0.01 * len(expected_queries)):
            raise ValueError(f"{path}: {name}/{key} differs from an earlier file ({len(gaps)} queries)")
        print(f"note: {path}: {len(gaps)} shared rows of {name}/{key} differ; first file kept", flush=True)
    for name, rows in merged.items():
        for key, bucket in rows.items():
            if set(bucket) != expected_queries:
                raise ValueError(f"receiver {name}: rows of {key} cover {len(bucket)} of {len(expected_queries)} queries")
        loaded[name] = {key: list(bucket.values()) for key, bucket in rows.items()}
    group_names = list(loaded) + [spec.split("=", 1)[0] for spec in args.group]
    specs = {spec.split("=", 1)[0]: spec.split("=", 1)[1] for spec in args.group}
    for group in group_names:
        if group in loaded:
            rows = loaded[group]
            policy_names = sorted({key.split("@")[0] for key in rows} - {"exo", "full"})
        else:
            receiver = GrounderAdapter.from_checkpoints(specs[group].split(","), args.device, split=args.split).requires_grad_(False)
            policies = {name: name for name in names if name in HEURISTICS}
            for kind, pattern in learned.items():
                policies[kind] = load_learned(kind, pattern.format(group=group), args.device, args.split, paths.scene_removed_inputs)
            plans = plans_for(episodes, media, policies, args.seed, include_full=True)
            plans += belief_plans(receiver, episodes, media, [n for n in names if n in BELIEF], args.device)
            _, rows = evaluate_plans(receiver, plans, args.device, 8)
            policy_names = list(policies) + [n for n in names if n in BELIEF]
        all_rows[group] = rows
        for name in policy_names:
            curves[name].append(person_curve(rows, name, people))
        for key in ("exo@0", "full@1"):
            takes, owner = defaultdict(list), {}
            for row in rows[key]:
                takes[row["take_uid"]].append(100.0 * row["mAP"])
                owner[row["take_uid"]] = row["participant_uid"]
            per_person = defaultdict(list)
            for uid, values in takes.items():
                per_person[owner[uid]].append(np.mean(values))
            endpoints[key].append(np.array([np.mean(per_person[p]) for p in people]))
        print(f"[{args.split}] receiver {group}: no ego {endpoints['exo@0'][-1].mean():.2f}, full ego {endpoints['full@1'][-1].mean():.2f} "
              f"({time.monotonic() - started:.0f}s)", flush=True)
    for name, values in curves.items():
        if len(values) != len(group_names):
            print(f"note: policy {name} is present for {len(values)} of {len(group_names)} receivers", flush=True)
    curves = {k: np.stack(v) for k, v in curves.items() if len(v) == len(group_names)}
    report = dict(split=args.split, groups=group_names, queries=len(episodes), participants=len(people))
    zero = np.stack(endpoints["exo@0"]).mean(1)
    full = np.stack(endpoints["full@1"]).mean(1)
    print(f"\n[{args.split}] {len(episodes)} queries, {len(people)} participants, {len(group_names)} receiver(s)")
    print(f"no ego  {zero.mean():6.2f} +- {zero.std(ddof=1) if len(zero) > 1 else 0:.2f}   full ego {full.mean():6.2f} +- {full.std(ddof=1) if len(full) > 1 else 0:.2f}")
    print(f"{'policy':20s} " + " ".join(f"{'mAP@' + format(c * 100, 'g') + '%':>11s}" for c in CAPS[1:]) + f" {'Budget-AUC':>11s} {'%bytes@25':>10s}")
    table = {}
    for name, curve in curves.items():
        means = curve[:, :, :, 0].mean(1)
        auc = [budget_auc(CAPS, m.tolist()) for m in means]
        pct = []
        for group in report["groups"]:
            rows = all_rows[group][f"{name}@0.25"]
            takes, owner = defaultdict(list), {}
            for row in rows:
                takes[row["take_uid"]].append(row["spent_bytes"] / row["full_bytes"])
                owner[row["take_uid"]] = row["participant_uid"]
            per_person = defaultdict(list)
            for uid, values in takes.items():
                per_person[owner[uid]].append(np.mean(values))
            pct.append(100 * np.mean([np.mean(v) for v in per_person.values()]))
        table[name] = dict(mAP={f"{c:g}": means[:, i + 1].tolist() for i, c in enumerate(CAPS[1:])}, auc=auc, pct_at_25=pct)
        sd = lambda values: f"+-{np.std(values, ddof=1):.2f}" if len(values) > 1 else ""
        print(f"{name:20s} " + " ".join(f"{means[:, i + 1].mean():11.2f}" for i in range(len(CAPS) - 1))
              + f" {np.mean(auc):11.2f} {np.mean(pct):10.2f}   25% cap by receiver: "
              + " ".join(f"{v:.2f}" for v in means[:, CAPS.index(0.25)]) + f" {sd(means[:, CAPS.index(0.25)])}")
    report["table"] = table
    report["no_ego"], report["full_ego"] = zero.tolist(), full.tolist()
    comparisons = {}
    ref = args.reference
    print(f"\nPaired differences against {ref} (95% participant intervals; receivers averaged first)")
    for name in curves:
        if name == ref or ref not in curves:
            continue
        m25 = matched(curves[name], curves[ref], upto=CAPS.index(0.25))
        n125 = nominal(curves[name], curves[ref], CAPS.index(0.125))
        n25 = nominal(curves[name], curves[ref], CAPS.index(0.25))
        n50 = nominal(curves[name], curves[ref], CAPS.index(0.5))
        comparisons[f"{name}-{ref}"] = dict(matched_25=m25, nominal_12p5=n125, nominal_25=n25, nominal_50=n50)
        print(f"{name:20s} byte-matched at the 25% cap: {show(m25)}")
        print(f"{'':20s} same nominal cap 12.5%: {show(n125)}")
        print(f"{'':20s} same nominal cap 25%  : {show(n25)}")
        print(f"{'':20s} same nominal cap 50%  : {show(n50)}")
    for a, b in (("belief_seq", "belief_static"), ("belief_seq", "dime"), ("belief_seq", "mvselect"), ("belief_seq", "relevance"),
                 ("belief_seq", "random"), ("oracle_gt", "belief_seq"), ("dime", "random"), ("mvselect", "random")):
        if a in curves and b in curves:
            m25 = matched(curves[a], curves[b], upto=CAPS.index(0.25))
            n125 = nominal(curves[a], curves[b], CAPS.index(0.125))
            comparisons[f"{a}-{b}"] = dict(matched_25=m25, nominal_12p5=n125)
            print(f"{a} - {b}, byte-matched at the 25% cap: {show(m25)}; same 12.5% cap: {show(n125)}")
    if len(group_names) > 1 and "belief_seq" in curves and ref in curves:
        for other in [n for n in curves if n != "belief_seq"]:
            n_people = curves[ref].shape[1]
            rng = np.random.default_rng(args.seed)
            index = np.vstack([np.arange(n_people), rng.integers(n_people, size=(4000, n_people))])
            width = np.diff(np.array(CAPS))

            def auc_of(curve):
                m = curve[..., 0][:, index].mean(2)
                return (width * (m[..., :-1] + m[..., 1:]) / 2).sum(-1) / CAPS[-1]

            d = (auc_of(curves["belief_seq"]) - auc_of(curves[other])).mean(0)
            comparisons[f"belief_seq-{other}:budget_auc"] = dict(
                mean=float(d[0]), lo=float(np.quantile(d[1:], 0.025)), hi=float(np.quantile(d[1:], 0.975))
            )
            print(f"belief_seq - {other}, Budget-AUC: {d[0]:+.2f} [{np.quantile(d[1:], 0.025):+.2f}, {np.quantile(d[1:], 0.975):+.2f}]")
    report["comparisons"] = comparisons
    write_json(out / f"report_{args.split}.json", report)
    keep = ("query_id", "take_uid", "participant_uid", "domain", "mAP", "AP@0.3", "AP@0.5", "AP@0.7", "R1@0.5",
            "spent_bytes", "full_bytes", "received_frames", "total_frames", "request_count")
    slim = {g: {k: [{f: r[f] for f in keep if f in r} for r in v] for k, v in rows.items()} for g, rows in all_rows.items()}
    write_json(out / f"rows_{args.split}.json", slim)
    print(f"done in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

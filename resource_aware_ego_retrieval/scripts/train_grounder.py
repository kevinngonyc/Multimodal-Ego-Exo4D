import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..data.paths import (
    CAPS,
    Paths,
    fmt_ci,
    macro,
    paired_bootstrap,
    participant_fold,
    per_domain,
    seed_everything,
    step_labels,
    write_json,
)
from ..evaluation.fast_eval import (
    CV_TARGETS,
    Ema,
    belief_training_mask,
    build_vocab,
    compute_loss,
    cross_view_accuracy,
    cross_view_loss,
    evaluate,
    load_checkpoint,
    pack,
    sample_mask,
    selection_conditions,
    unit_beliefs,
)
from ..models.grounder import EvidenceGrounder, build_model, parameter_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--arm", default="joint", choices=("joint", "exo", "ego"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--qmax", type=int, default=16)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--mask-mix", default="0.2,0.3,0.35,0.15")
    parser.add_argument("--no-route", action="store_true")
    parser.add_argument("--no-aux", action="store_true")
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--w-time", type=float, default=0.5)
    parser.add_argument("--w-query", type=float, default=0.5)
    parser.add_argument("--quality-power", type=float, default=1.0)
    parser.add_argument("--positive-radius", type=float, default=None)
    parser.add_argument("--exo-init", default=None)
    parser.add_argument("--ego-masks", action="store_true")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--holdout", type=int, default=-1)
    parser.add_argument("--score-heldout", action="store_true")
    parser.add_argument("--policy-beliefs", default=None)
    parser.add_argument("--policy-prob", type=float, default=0.4)
    parser.add_argument("--policy-queries", type=int, default=4)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fusion", default="add", choices=("add", "gate", "replace"))
    parser.add_argument("--exo-drop", type=float, default=0.0)
    parser.add_argument("--exo-blackout", type=float, default=0.0)
    parser.add_argument("--cross-view", type=float, default=0.0)
    parser.add_argument("--cv-dim", type=int, default=128)
    parser.add_argument("--cv-target", default="ego", choices=CV_TARGETS)
    parser.add_argument("--impute", action="store_true")
    parser.add_argument("--select-on", default=None)
    parser.add_argument("--center-exo", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.exo_drop > 0 or args.exo_blackout > 0:
        if args.arm != "joint" or args.fusion == "replace":
            raise ValueError("--exo-drop and --exo-blackout apply to the joint arm with gate fusion")
        args.fusion = "gate"
    cross_view = args.cross_view > 0 or args.impute
    if cross_view and (args.arm != "joint" or args.exo_init is not None):
        raise ValueError("--cross-view and --impute apply to the single-stage joint arm")
    if args.cv_target != "ego" and (args.impute or args.cross_view <= 0):
        raise ValueError("--cv-target exo/shifted is a control of --cross-view alone (no --impute)")
    cv_readout = "exo" if args.cv_target == "exo" else "ego"
    if args.score_heldout and not (args.folds >= 2 and 0 <= args.holdout < args.folds):
        raise ValueError("--score-heldout needs --folds K and --holdout k with 0 <= k < K")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = Paths(args.inputs)
    if paths.scene_removed_inputs:
        raise ValueError("Scene-removed input env flag is for baseline policies; train receivers with --center-exo")
    args.features = str(paths.feature_override) if paths.feature_override else "CLIP ViT-B/32"
    args.exo_crops = [str(p) for p in paths.exo_crops]
    args.extra_features = str(paths.extra) if paths.extra else ""
    args.extra_views = list(paths.extra_views)
    write_json(out / "args.json", vars(args))
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    labels = step_labels(paths)
    vocab = build_vocab(labels)
    started = time.monotonic()
    train = pack(paths, "train", labels, vocab, args.device, with_uniform=False, positive_radius=args.positive_radius)
    dev = pack(paths, "dev", labels, vocab, args.device)
    held_out = []
    if args.folds:
        held_out = [t for t in train if participant_fold(t.raw["participant_uid"], args.folds) == args.holdout]
        train = [t for t in train if participant_fold(t.raw["participant_uid"], args.folds) != args.holdout]
        print(f"cross-fitting: fold {args.holdout} of {args.folds} held out ({len(held_out)} takes); training on {len(train)} takes", flush=True)
    policy_beliefs = None
    if args.policy_beliefs:
        policy_beliefs = json.loads(Path(args.policy_beliefs).read_text())
        missing = [q["query_id"] for t in train for q in t.queries if q["query_id"] not in policy_beliefs]
        if missing:
            raise ValueError(f"{len(missing)} training queries have no held-out belief")
    print(f"packed train {len(train)} takes / {sum(len(t.queries) for t in train)} queries, dev {len(dev)} / "
          f"{sum(len(t.queries) for t in dev)}; {len(vocab)} keystep types; {time.monotonic() - started:.1f}s", flush=True)

    twostage = args.exo_init is not None
    if twostage:
        if args.arm != "joint":
            raise ValueError("the two-stage model is a joint receiver")
        _, exo_checkpoint = load_checkpoint(args.exo_init, "cpu")
        if exo_checkpoint["vocab"] != vocab:
            raise ValueError("keystep vocabulary differs from the exo checkpoint")
        model = build_model(dict(kind="twostage", exo_config=exo_checkpoint["config"], evidence_config=dict(
            n_steps=len(vocab), exo_dim=exo_checkpoint["config"]["dim"], dim=args.dim, layers=args.layers, heads=args.heads,
            dropout=args.dropout, head_dim=args.head_dim, use_context=not args.no_context, use_route=not args.no_route)))
        model.exo.load_state_dict(exo_checkpoint["model"])
        model = model.to(args.device)
    else:
        model = EvidenceGrounder(len(vocab), arm=args.arm, feature_dim=train[0].exo.shape[1], dim=args.dim, layers=args.layers,
                                 heads=args.heads, dropout=args.dropout, head_dim=args.head_dim, use_route=not args.no_route,
                                 use_attention=not args.no_attention, fusion=args.fusion, crops=paths.n_crops,
                                 center_exo=args.center_exo, extra_dim=int(train[0].raw.get("extra_dim", 0)),
                                 cross_dim=args.cv_dim if cross_view else 0, impute=args.impute).to(args.device)
    print(f"parameters {parameter_count(model):,} trainable", flush=True)
    weights = dict(fg=1.0, time=args.w_time, query=args.w_query, reg=1.0, qual=0.5,
                   frame_step=0.0 if args.no_aux else 0.5, text_step=0.0 if args.no_aux else 0.2)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim < 2 or "norm" in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)], lr=args.lr)
    steps_per_epoch = math.ceil(len(train) / args.accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total_steps))
    schedule = lambda step: (step + 1) / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = Ema(model, args.ema)
    shadow = build_model(model.config).to(args.device)
    mix = np.array([float(v) for v in args.mask_mix.split(",")])
    if twostage:
        mix[0] = 0.0
    mix = mix / mix.sum()
    sparse_ego = args.arm == "ego" and args.ego_masks
    conditions = args.select_on.split(",") if args.select_on else selection_conditions(args.arm, twostage, sparse_ego)
    best, history = None, []
    cv_rng = np.random.default_rng(args.seed + 1_000_003)
    for epoch in range(1, args.epochs + 1):
        model.train()
        tick = time.monotonic()
        sums, seen = {}, 0
        optimizer.zero_grad(set_to_none=True)
        order = rng.permutation(len(train))
        for position, index in enumerate(order):
            take = train[int(index)]
            n_q = len(take.queries)
            policy_step = policy_beliefs is not None and args.arm == "joint" and rng.random() < args.policy_prob
            if policy_step:
                picks = np.sort(rng.choice(n_q, size=min(n_q, args.policy_queries), replace=False))
                select = torch.from_numpy(picks).to(args.device)
                observed = torch.stack([belief_training_mask(take, int(n), policy_beliefs, rng) for n in picks])
            else:
                select = torch.from_numpy(np.sort(rng.choice(n_q, size=min(n_q, args.qmax), replace=False))).to(args.device)
                if args.arm == "joint" or sparse_ego:
                    observed = sample_mask(take, rng, mix)
                else:
                    observed = take.fixed["zero" if args.arm == "exo" else "full"]
            extra = {}
            if args.exo_blackout > 0 and not policy_step and rng.random() < args.exo_blackout:
                observed = take.fixed["full"]
                extra["exo_keep"] = torch.zeros_like(observed)
            elif args.exo_drop > 0 and not policy_step and rng.random() < args.exo_drop and bool(observed.any()):
                extra["exo_keep"] = ~observed
            output = model(take.exo, take.ego, observed, take.times, take.duration, take.text[select], **extra)
            if output.get("no_evidence"):
                continue
            loss, parts = compute_loss(output, take, select, weights)
            if args.cross_view > 0:
                cross, first = cross_view_loss(model, take, cv_rng, output.get("context"), args.cv_target)
                loss = loss + args.cross_view * cross
                parts["cross"], parts["cross_top1"] = float(cross.detach()), first
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            (loss / args.accum).backward()
            for name, value in parts.items():
                sums[name] = sums.get(name, 0.0) + value
            seen += 1
            if (position + 1) % args.accum == 0 or position + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
        row = dict(epoch=epoch, seconds=time.monotonic() - tick, lr=scheduler.get_last_lr()[0],
                   **{f"loss_{k}": v / max(seen, 1) for k, v in sums.items()})
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            shadow.load_state_dict(ema.shadow)
            rows, _ = evaluate([shadow], dev, conditions, quality_power=args.quality_power)
            scores = {c: macro(r) for c, r in rows.items()}
            row.update({f"dev_{c}": v for c, v in scores.items()})
            row["dev_select"] = float(np.mean(list(scores.values())))
            if cross_view:
                row["dev_cross_top1"] = cross_view_accuracy(shadow, dev, target=cv_readout)
            if best is None or row["dev_select"] > best["dev_select"]:
                best = dict(epoch=epoch, dev_select=row["dev_select"])
                torch.save(dict(model=ema.shadow, config=model.config, vocab=vocab, epoch=epoch, args=vars(args)), out / "best.pt")
        history.append(row)
        with open(out / "history.jsonl", "a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    model, _ = load_checkpoint(out / "best.pt", args.device)
    report = dict(best=best, parameters=parameter_count(model), seed=args.seed, arm=args.arm)
    if cross_view:
        report["dev_cross_top1"] = cross_view_accuracy(model, dev, target=cv_readout)
    scored = [("dev", dev)]
    if args.test:
        scored.append(("test", pack(paths, "test", labels, vocab, args.device)))
    if args.score_heldout:
        name = f"held{args.holdout}of{args.folds}"
        load_checkpoint(out / "best.pt", "cpu", split=name)
        scored.append((name, pack(paths, name, labels, vocab, args.device)))
        if {t.uid for t in scored[-1][1]} & {t.uid for t in train}:
            raise RuntimeError("held-out recordings overlap the training recordings")
    for split, takes in scored:
        if args.arm == "joint":
            conds = ["zero"] + [f"uniform_{c:g}" for c in CAPS] + ["full", "random", "oracle_gt", "posterior_static", "posterior_seq"]
        elif sparse_ego:
            conds = ["zero"] + [f"uniform_{c:g}" for c in CAPS] + ["full", "oracle_gt"]
        else:
            conds = selection_conditions(args.arm)
        rows, spend = evaluate([model], takes, conds, quality_power=args.quality_power)
        summary = {c: dict(mAP=macro(r), AP3=macro(r, "AP@0.3"), AP5=macro(r, "AP@0.5"), AP7=macro(r, "AP@0.7"),
                           R1_5=macro(r, "R1@0.5"), spend=spend[c], domain=per_domain(r)) for c, r in rows.items()}
        print(f"\n[{split}] seed {args.seed} arm {args.arm} best epoch {best['epoch']}")
        print(f"{'condition':18s} {'mAP':>6s} {'AP@.3':>6s} {'AP@.5':>6s} {'AP@.7':>6s} {'R1@.5':>6s} {'%bytes':>7s}   by domain")
        for c, s in summary.items():
            print(f"{c:18s} {s['mAP']:6.2f} {s['AP3']:6.2f} {s['AP5']:6.2f} {s['AP7']:6.2f} {s['R1_5']:6.2f} {s['spend']:7.2f}   "
                  + ", ".join(f"{k} {v:.2f}" for k, v in s["domain"].items()))
        if args.arm == "joint":
            for a, b in (("full", "zero"), ("uniform_0.25", "zero"), ("oracle_gt", "uniform_0.25"),
                         ("posterior_static", "uniform_0.25"), ("posterior_seq", "uniform_0.25"), ("posterior_seq", "posterior_static")):
                print(f"  {a} - {b}: {fmt_ci(paired_bootstrap([rows[a]], [rows[b]]))}")
        report[split] = summary
        write_json(out / f"rows_{split}.json", {c: [{k: v for k, v in row.items()} for row in r] for c, r in rows.items()})
    if held_out:
        for take in held_out:
            take.fixed["zero"] = torch.zeros(len(take.times), dtype=torch.bool, device=args.device)
        write_json(out / "heldout_beliefs.json", unit_beliefs([model], held_out))
        print(f"wrote held-out exo beliefs for {sum(len(t.queries) for t in held_out)} training queries", flush=True)
    write_json(out / "report.json", report)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if str(args.device).startswith("cuda") else 0.0
    print(f"done in {time.monotonic() - started:.0f}s; peak GPU memory {peak:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()

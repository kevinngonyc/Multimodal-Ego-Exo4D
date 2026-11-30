import argparse
from pathlib import Path
import time

from ..data.paths import CAPS, Paths, fmt_ci, fold_split, macro, paired_bootstrap, per_domain, step_labels, write_json
from ..evaluation.fast_eval import build_vocab, evaluate, load_checkpoint, pack

PAIRS = (
    ("full", "zero"),
    ("uniform_0.25", "zero"),
    ("oracle_gt", "uniform_0.25"),
    ("posterior_static", "uniform_0.25"),
    ("posterior_seq", "uniform_0.25"),
    ("posterior_seq", "random"),
    ("posterior_seq", "posterior_static"),
    ("posterior_seq", "seq_dupexo"),
    ("posterior_seq", "seq_shift"),
    ("posterior_seq", "seq_wrongquery"),
    ("posterior_seq", "seq_exohist"),
    ("seq_dupexo", "zero"),
    ("seq_shift", "zero"),
    ("seq_wrongquery", "uniform_0.25"),
    ("seq_wrongquery", "random"),
    ("posterior_seq", "seq_blind"),
    ("seq_blind", "uniform_0.25"),
    ("seq_blind", "random"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--conditions", default="zero,uniform_0.0625,uniform_0.125,uniform_0.25,uniform_0.5,full,random,oracle_gt,posterior_static,posterior_seq")
    parser.add_argument("--cap", type=float, default=0.25)
    parser.add_argument("--quality-power", type=float, default=1.0)
    parser.add_argument("--selector", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.monotonic()
    if args.split not in ("dev", "test") and not (fold_split(args.split) or ("",))[0] == "held":
        raise ValueError(f"--split {args.split}: use dev, test or held<k>of<K>")
    paths = Paths(args.inputs)
    labels = step_labels(paths)
    vocab = build_vocab(labels)
    models = [load_checkpoint(path, args.device, args.split)[0] for path in args.ckpt]
    conds = args.conditions.split(",")
    selector = [load_checkpoint(path, args.device, args.split)[0] for path in args.selector] if args.selector else None
    takes = pack(paths, args.split, labels, vocab, args.device)
    rows, spend = evaluate(models, takes, conds, cap=args.cap, selector=selector, quality_power=args.quality_power)
    print(f"[{args.split}] {len(models)} model(s) averaged; query-specific policies use the {args.cap:g} cap")
    print(f"{'condition':18s} {'mAP':>6s} {'AP@.3':>6s} {'AP@.5':>6s} {'AP@.7':>6s} {'R1@.5':>6s} {'%bytes':>7s}   by domain")
    summary = {}
    for c, r in rows.items():
        summary[c] = dict(mAP=macro(r), AP3=macro(r, "AP@0.3"), AP5=macro(r, "AP@0.5"), AP7=macro(r, "AP@0.7"),
                          R1_5=macro(r, "R1@0.5"), spend=spend[c], domain=per_domain(r))
        s = summary[c]
        print(f"{c:18s} {s['mAP']:6.2f} {s['AP3']:6.2f} {s['AP5']:6.2f} {s['AP7']:6.2f} {s['R1_5']:6.2f} {s['spend']:7.2f}   "
              + ", ".join(f"{k} {v:.2f}" for k, v in s["domain"].items()))
    for a, b in PAIRS:
        if a in rows and b in rows:
            print(f"  {a} - {b}: {fmt_ci(paired_bootstrap([rows[a]], [rows[b]]))}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"score_{args.split}.json", dict(checkpoints=args.ckpt, summary=summary))
    write_json(out / f"rows_{args.split}.json", rows)
    print(f"done in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

from ..data.paths import fmt_ci, macro, paired_bootstrap, per_domain, write_json
from .eval_controls import PAIRS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows, spend, seen, folds = {}, {}, set(), []
    for directory in args.runs:
        files = sorted(Path(directory).glob("rows_*.json"))
        if len(files) != 1:
            raise ValueError(f"{directory}: expected one rows_<split>.json, found {len(files)}")
        split = files[0].stem[len("rows_"):]
        part = json.loads(files[0].read_text())
        score = json.loads((Path(directory) / f"score_{split}.json").read_text())
        if rows and set(part) != set(rows):
            raise ValueError(f"{directory}: conditions differ from the earlier folds")
        ids = {row["query_id"] for row in next(iter(part.values()))}
        if ids & seen:
            raise ValueError(f"{directory}: {len(ids & seen)} queries were already in an earlier fold")
        seen |= ids
        people = {row["participant_uid"] for row in next(iter(part.values()))}
        folds.append(dict(split=split, queries=len(ids), participants=len(people), checkpoints=score["checkpoints"]))
        for condition, items in part.items():
            if {row["query_id"] for row in items} != ids:
                raise ValueError(f"{directory}: condition {condition} covers other queries")
            rows.setdefault(condition, []).extend(items)
            spend.setdefault(condition, []).append((len(people), score["summary"][condition]["spend"]))
    total = sum(f["participants"] for f in folds)
    print(f"pooled {len(folds)} folds: {len(seen)} queries, {total} participants ({', '.join(f['split'] for f in folds)})")
    print(f"{'condition':18s} {'mAP':>6s} {'AP@.3':>6s} {'AP@.5':>6s} {'AP@.7':>6s} {'R1@.5':>6s} {'%bytes':>7s}   by domain")
    summary = {}
    for condition, items in rows.items():
        summary[condition] = dict(mAP=macro(items), AP3=macro(items, "AP@0.3"), AP5=macro(items, "AP@0.5"), AP7=macro(items, "AP@0.7"),
                                  R1_5=macro(items, "R1@0.5"), spend=sum(n * v for n, v in spend[condition]) / total,
                                  domain=per_domain(items))
        s = summary[condition]
        print(f"{condition:18s} {s['mAP']:6.2f} {s['AP3']:6.2f} {s['AP5']:6.2f} {s['AP7']:6.2f} {s['R1_5']:6.2f} {s['spend']:7.2f}   "
              + ", ".join(f"{k} {v:.2f}" for k, v in s["domain"].items()))
    comparisons = {}
    for a, b in PAIRS:
        if a in rows and b in rows:
            comparisons[f"{a}-{b}"] = paired_bootstrap([rows[a]], [rows[b]])
            print(f"  {a} - {b}: {fmt_ci(comparisons[f'{a}-{b}'])}")
    if args.out:
        write_json(args.out, dict(folds=folds, summary=summary, comparisons=comparisons))


if __name__ == "__main__":
    main()

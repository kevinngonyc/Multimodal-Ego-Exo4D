import argparse
import math
import sys

import numpy as np
import torch

from ..data.paths import CAPS, Paths, step_labels
from ..models.adapter import GrounderAdapter
from .fast_eval import build_vocab, evaluate, forward_take, greedy_units, load_checkpoint, pack, sequential_posterior, unit_max


def noise_like(ego, keep, generator):
    noise = torch.nn.functional.normalize(torch.randn(ego.shape, generator=generator, device="cpu"), dim=-1).to(ego.device)
    return torch.where(keep[:, None], ego, noise)


def worst(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in ("fg", "dist", "qual"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--takes", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    paths = Paths(args.inputs)
    labels = step_labels(paths)
    takes = pack(paths, args.split, labels, build_vocab(labels), args.device)[:args.takes]
    models = [load_checkpoint(p, args.device)[0] for p in args.ckpt]
    adapter = GrounderAdapter(models).to(args.device).eval()
    rng = np.random.default_rng(0)
    generator = torch.Generator().manual_seed(0)
    failures = []

    def check(name, value, limit):
        status = "ok" if value <= limit else "FAIL"
        if value > limit:
            failures.append(name)
        print(f"  {status:4s} {name}: largest difference {value:.3g} (limit {limit:g})")

    for take in takes:
        n_q, n_t, n_u = len(take.queries), len(take.times), len(take.unit_mask)
        print(f"recording {take.uid[:8]}: {n_q} queries, {n_t} steps, {n_u} units")
        unit_pick = torch.from_numpy(rng.random(n_u) < 0.3).to(args.device)
        shared = take.unit_mask[unit_pick].any(0) if bool(unit_pick.any()) else take.fixed["zero"]
        real = forward_take(models, take, shared)
        fake = forward_take(models, take, shared, ego=noise_like(take.ego, shared, generator))
        check("shared mask, unrequested ego replaced by noise", worst(real, fake), 0.0)
        none_real = forward_take(models, take, take.fixed["zero"])
        none_fake = forward_take(models, take, take.fixed["zero"], ego=noise_like(take.ego, take.fixed["zero"], generator))
        check("no ego requested, all ego replaced by noise", worst(none_real, none_fake), 0.0)
        picks = torch.from_numpy(rng.random((n_q, n_u)) < 0.3).to(args.device)
        per_query = torch.stack([take.unit_mask[p].any(0) if bool(p.any()) else take.fixed["zero"] for p in picks])
        batch = forward_take(models, take, per_query)
        gap = 0.0
        for n in range(min(n_q, 6)):
            alone = forward_take(models, take, per_query[n], torch.tensor([n], device=args.device),
                                 ego=noise_like(take.ego, per_query[n], generator))
            gap = max(gap, max(float((batch[k][n] - alone[k][0]).abs().max()) for k in ("fg", "dist", "qual")))
        check("per-query masks, a query against the same query alone with noise elsewhere", gap, 2e-4)
        count = min(n_q, 3)
        items = dict(query=take.text[:count], observed=per_query[:count], times=take.times[None].expand(count, -1),
                     duration=torch.full((count,), take.duration, device=args.device),
                     valid=torch.ones(count, n_t, dtype=torch.bool, device=args.device), exo=take.exo[None].expand(count, -1, -1))
        ego_real = take.ego[None].expand(count, -1, -1)
        ego_fake = torch.stack([noise_like(take.ego, per_query[n], generator) for n in range(count)])
        out_real = adapter(ego=ego_real, **items)
        out_fake = adapter(ego=ego_fake, **items)
        check("adapter, unrequested ego replaced by noise", float((out_real["logits"] - out_fake["logits"]).abs().max()), 2e-4)
        budget = take.budget(0.25)
        masks, spent = sequential_posterior(models, take, budget)
        union = masks.any(0)
        masks_again, _ = sequential_posterior(models, take, budget, ego=noise_like(take.ego, union, generator))
        check("sequential requests unchanged by noise outside the requested frames", float((masks ^ masks_again).sum()), 0.0)
        over = max(max(spent) - math.floor(0.25 * take.full_cost), 0)
        check("sequential requests within the 25% cap (bytes over)", float(over), 0.0)
    conditions = ["posterior_static", "posterior_seq", "hybrid:0.125", "random"] + [f"posterior_seq@{c:g}" for c in CAPS if c != 0.25]
    print("byte caps in the quick evaluator")
    for take in takes:
        zero = forward_take(models, take, take.fixed["zero"])
        score = unit_max(take, zero["fg"])
        for cap in CAPS:
            limit = math.floor(cap * take.full_cost)
            costs = [greedy_units(take, score[n], take.budget(cap))[1] for n in range(len(take.queries))]
            _, spent = sequential_posterior(models, take, take.budget(cap))
            worst_bytes = max(max(costs), max(spent)) - limit
            if worst_bytes > 0:
                failures.append(f"cap {cap:g} exceeded on {take.uid[:8]}")
                print(f"  FAIL recording {take.uid[:8]} cap {cap:g}: {worst_bytes} bytes over")
    print("  ok   ranked-once and sequential requests stay within every cap" if not any("exceeded" in f for f in failures) else "")
    _, spend = evaluate(models, takes, conditions)
    for name, value in spend.items():
        cap = float(name.split("@")[1]) if "@" in name else 0.25
        print(f"  mean spend of {name}: {value:.2f}% of full ego bytes (cap {100 * cap:g}%)")
        if value > 100 * cap + 1e-6:
            failures.append(f"mean spend of {name} above its cap")
    print("\nRESULT:", "all checks passed" if not failures else f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

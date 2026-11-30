import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from . import acquisition, train_dime

BELIEF_CHANNELS = 2
ROUTE_COUNTS = {}


def fingerprint(first_row) -> str:
    values = torch.round(torch.as_tensor(first_row).detach().float().cpu()[:32] * 1e4).to(torch.int64).numpy()
    return hashlib.sha1(values.tobytes()).hexdigest()


def train_fold_map(data: dict, folds: int) -> dict:
    from ..data.paths import participant_fold
    mapping, seen = {}, {}
    for uid, take in data.items():
        key = fingerprint(take["exo"][0])
        if key in seen:
            raise ValueError(f"recordings {seen[key]} and {uid} share an exo fingerprint")
        seen[key] = uid
        if take["split"] == "train":
            mapping[key] = participant_fold(take["participant_uid"], folds)
    return mapping


class OutOfFoldReceiver(nn.Module):
    def __init__(self, selection, folds: dict, take_folds: dict):
        super().__init__()
        missing = set(take_folds.values()) - set(folds)
        if missing:
            raise ValueError(f"no out-of-fold receiver for folds {sorted(missing)}")
        self.selection = selection
        self.fold_keys = sorted(folds)
        self.folds = nn.ModuleList([folds[k] for k in self.fold_keys])
        self.take_folds = dict(take_folds)
        self.config = dict(selection.config, out_of_fold=True)
        ROUTE_COUNTS.update({"selection": 0, **{f"fold{k}": 0 for k in self.fold_keys}})

    def forward(self, **batch):
        exo = batch["exo"]
        routes = {self.take_folds.get(fingerprint(exo[b, 0])) for b in range(exo.shape[0])}
        if len(routes) != 1:
            raise RuntimeError(f"one receiver batch mixes recordings of different folds: {routes}")
        fold = routes.pop()
        if fold is None:
            ROUTE_COUNTS["selection"] += 1
            return self.selection(**batch)
        ROUTE_COUNTS[f"fold{fold}"] += 1
        return self.folds[self.fold_keys.index(fold)](**batch)


def load_heldout_beliefs(run_dirs) -> dict:
    table = {}
    for run in run_dirs:
        part = json.loads((Path(run) / "heldout_beliefs.json").read_text())
        if set(part) & set(table):
            raise ValueError(f"{run}: queries repeat across folds")
        table.update(part)
    return table


@torch.inference_mode()
def unit_belief_table(receiver, data: dict, media: dict) -> dict:
    from ..data.paths import unit_masks
    device = next(receiver.parameters()).device
    table = {}
    for uid, take in data.items():
        n = len(take["times"])
        masks = torch.from_numpy(unit_masks(media[uid], n)).to(device)
        queries = torch.stack([q["query"] for q in take["queries"]]).float().to(device)
        out = receiver.raw(take["exo"].float().to(device), take["ego"].float().to(device),
                           torch.zeros(n, dtype=torch.bool, device=device), take["times"].float().to(device),
                           float(take["duration"]), queries)
        per_unit = out["fg"][:, None, :].masked_fill(~masks[None], float("-inf")).max(-1).values
        prob = torch.sigmoid(per_unit).cpu().numpy()
        for q, query in enumerate(take["queries"]):
            table[query["query_id"]] = [round(float(v), 6) for v in prob[q]]
    return table


def install_belief_inputs(table: dict, channels: int = BELIEF_CHANNELS):
    original_action_state = acquisition.action_state
    original_cache_state = acquisition.AcquisitionStateCache.state

    def augment(state, query):
        query_id = query.get("query_id") if isinstance(query, dict) else None
        if query_id not in table:
            raise KeyError(f"no chunk belief for query {query_id}")
        exo = state["exo"]
        p = torch.tensor(table[query_id], dtype=exo.dtype, device=exo.device)
        if p.shape[0] != exo.shape[0]:
            raise ValueError(f"query {query_id}: {p.shape[0]} chunk beliefs for {exo.shape[0]} chunks")
        clipped = p.clamp(1e-4, 1 - 1e-4)
        extra = torch.stack((p, torch.log(clipped / (1 - clipped)) / 5.0), -1)[:, :channels]
        out = dict(state)
        out["exo"] = torch.cat((exo, extra), -1)
        out["received_ego"] = torch.cat((state["received_ego"], torch.zeros_like(extra)), -1)
        out["query"] = torch.cat((state["query"], state["query"].new_zeros(channels)), -1)
        return out

    def action_state(take, query, broker, device="cpu"):
        return augment(original_action_state(take, query, broker, device), query)

    def cache_state(self, take=None, query=None, broker=None, device=None):
        return augment(original_cache_state(self, take, query, broker, device), self.query_object)

    acquisition.action_state = action_state
    train_dime.action_state = action_state
    acquisition.AcquisitionStateCache.state = cache_state

    def restore():
        acquisition.action_state = original_action_state
        train_dime.action_state = original_action_state
        acquisition.AcquisitionStateCache.state = original_cache_state

    return restore


def main():
    from ..data.paths import Paths, load_media, load_split, write_json
    from ..models.adapter import GrounderAdapter
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--receiver", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths = Paths(args.inputs)
    data, media = load_split(paths, args.split), load_media(paths, args.split)
    receiver = GrounderAdapter.from_checkpoints([args.receiver], "cuda", split=args.split).requires_grad_(False)
    table = unit_belief_table(receiver, data, media)
    write_json(args.out, table)
    print(f"wrote chunk beliefs of {len(table)} {args.split} queries from {args.receiver}")


if __name__ == "__main__":
    main()

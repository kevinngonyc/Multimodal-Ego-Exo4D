import torch
from torch import nn

from ..evaluation.fast_eval import load_checkpoint


class GrounderAdapter(nn.Module):
    def __init__(self, models, quality_power=1.0):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.quality_power = quality_power
        self.config = dict(feature_dim=models[0].feature_dim, receiver="evidence_grounder", members=len(models),
                           member_config=models[0].config, quality_power=quality_power)

    @classmethod
    def from_checkpoints(cls, paths, device="cuda", quality_power=1.0, split=None):
        return cls([load_checkpoint(path, device, split)[0] for path in paths], quality_power).to(device).eval()

    def raw(self, exo, ego, observed, times, duration, queries, chunk=16):
        if observed.ndim == 2 and len(queries) > chunk:
            parts = [self.raw(exo, ego, observed[i:i + chunk], times, duration, queries[i:i + chunk], chunk)
                     for i in range(0, len(queries), chunk)]
            return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        total = None
        for model in self.models:
            out = model(exo, ego, observed, times, duration, queries)
            keep = {k: out[k] for k in ("fg", "dist", "qual")}
            total = keep if total is None else {k: total[k] + keep[k] for k in keep}
        return {k: v / len(self.models) for k, v in total.items()}

    def forward(self, query, observed, times, duration, valid, exo=None, ego=None):
        batch, length = times.shape
        logits = times.new_full((batch, length), -30.0)
        intervals = times.new_zeros((batch, length, 2))
        raw_intervals = times.new_zeros((batch, length, 2))
        if ego is None:
            ego = torch.zeros_like(exo)
        observed = observed & valid
        lengths = valid.sum(1).tolist()
        b = 0
        while b < batch:
            n = int(lengths[b])
            e = b + 1
            while e < batch and int(lengths[e]) == n and torch.equal(exo[e, :n], exo[b, :n]):
                e += 1
            masks = observed[b:e, :n]
            counts = masks.sum(0).clamp_min(1).to(ego.dtype)
            merged = (ego[b:e, :n] * masks[..., None]).sum(0) / counts[:, None]
            out = self.raw(exo[b, :n], merged, masks, times[b, :n], float(duration[b]), query[b:e])
            score = (out["fg"].sigmoid() * out["qual"].sigmoid().pow(self.quality_power)).clamp(1e-6, 1 - 1e-6)
            logits[b:e, :n] = torch.log(score) - torch.log1p(-score)
            start = times[b, :n][None] - out["dist"][..., 0]
            end = times[b, :n][None] + out["dist"][..., 1]
            raw_intervals[b:e, :n] = torch.stack((start, end), -1)
            intervals[b:e, :n] = torch.stack((start.clamp_min(0), end.clamp_max(float(duration[b]))), -1)
            b = e
        return dict(logits=logits, intervals=intervals, loss_intervals=raw_intervals, generalized_iou_loss=True,
                    dense_center_loss=True, anchor_times=times, valid=valid)

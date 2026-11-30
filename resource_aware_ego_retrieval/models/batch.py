import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F


class TemporalReceiver(nn.Module):
    def __init__(self, feature_dim=512, width=256, layers=2, heads=4,
                 dropout=0.1, block_size=128, raw_boundary_loss=False, final_norm=False,
                 center_radius=None, dense_center_loss=False):
        super().__init__()
        if center_radius is not None and (not math.isfinite(center_radius) or center_radius <= 0):
            raise ValueError("center_radius must be finite and positive")
        if dense_center_loss and not raw_boundary_loss:
            raise ValueError("dense_center_loss requires raw_boundary_loss")
        self.raw_boundary_loss = bool(raw_boundary_loss)
        self.center_radius = center_radius
        self.dense_center_loss = bool(dense_center_loss)
        self.config = dict(feature_dim=feature_dim, width=width, layers=layers,
                           heads=heads, dropout=dropout, block_size=block_size,
                           raw_boundary_loss=bool(raw_boundary_loss), final_norm=bool(final_norm),
                           center_radius=center_radius, dense_center_loss=bool(dense_center_loss))
        self.width, self.block_size = width, block_size
        self.visual = nn.Linear(feature_dim, width)
        self.text = nn.Linear(feature_dim, width)
        self.fusion = nn.Sequential(nn.Linear(width * 4 + 1, width), nn.GELU(), nn.LayerNorm(width))
        self.position = nn.Linear(5, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout,
                                           batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False,
                                               norm=nn.LayerNorm(width) if final_norm else None)
        self.score = nn.Linear(width, 1)
        self.boundary = nn.Linear(width, 2)
        self.cosine_scale = nn.Parameter(torch.tensor(10.0))
        self.bias = nn.Parameter(torch.tensor(-4.0))
        self.ego_mix = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        nn.init.zeros_(self.boundary.weight)
        nn.init.zeros_(self.boundary.bias)
        with torch.no_grad():
            self.boundary.bias[1] = math.log(math.expm1(1.0))

    def forward(self, exo, query, ego, observed, times, duration, valid=None):
        if exo.ndim != 3 or query.shape != (exo.shape[0], exo.shape[2]):
            raise ValueError("Expected exo [B,T,D] and query [B,D]")
        if observed.dtype != torch.bool or observed.shape != exo.shape[:2]:
            raise ValueError("Explicit Boolean observed mask [B,T] is required")
        valid = torch.ones_like(observed) if valid is None else valid.bool()
        observed = observed & valid
        if ego is None:
            if observed.any():
                raise ValueError("An observed frame requires a received payload")
            ego = torch.zeros_like(exo)
        if ego.shape != exo.shape:
            raise ValueError("Ego payload must align with the fixed frame clock")
        ego = torch.where(observed[..., None], ego, torch.zeros_like(ego))
        exo = torch.where(valid[..., None], exo, torch.zeros_like(exo))
        x, e, q = F.normalize(exo, dim=-1), F.normalize(ego, dim=-1), F.normalize(query, dim=-1)
        xh = self.visual(x * math.sqrt(x.shape[-1]))
        eh = self.visual(e * math.sqrt(e.shape[-1]))
        eh = torch.where(observed[..., None], eh, torch.zeros_like(eh))
        qh = self.text(q * math.sqrt(q.shape[-1]))[:, None].expand_as(xh)
        z = self.fusion(torch.cat((xh, qh, xh * qh, eh, observed[..., None].float()), -1))
        frac = times / duration[:, None].clamp_min(1e-6)
        clock = torch.stack((frac, torch.sin(2 * math.pi * frac), torch.cos(2 * math.pi * frac),
                             torch.sin(times / 8), torch.cos(times / 8)), -1)
        z = z + self.position(clock)
        b, t, h = z.shape
        pad = (-t) % self.block_size
        z = F.pad(z, (0, 0, 0, pad))
        padded_valid = F.pad(valid, (0, pad), value=False)
        z = z.reshape(-1, self.block_size, h)
        attention_valid = padded_valid.reshape(-1, self.block_size).clone()
        attention_valid[~attention_valid.any(-1), 0] = True
        z = self.temporal(z, src_key_padding_mask=~attention_valid)
        z = z.reshape(b, t + pad, h)[:, :t]
        sx, se = (x * q[:, None]).sum(-1), (e * q[:, None]).sum(-1)
        mix = self.ego_mix.sigmoid() * observed.float()
        prior = (1 - mix) * sx + mix * se
        logits = self.cosine_scale.clamp(0.1, 30) * prior + self.bias + self.score(z).squeeze(-1)
        offsets = self.boundary(z)
        shift = (32 * offsets[..., 0] if self.center_radius is None else
                 self.center_radius * torch.tanh(offsets[..., 0]))
        center = times + shift
        length = 8 * F.softplus(offsets[..., 1]) + 1e-4
        start = torch.minimum((center - length / 2).clamp_min(0), duration[:, None])
        end = torch.minimum((center + length / 2).clamp_min(0), duration[:, None])
        intervals = torch.stack((start, end), -1)
        output = dict(logits=logits.masked_fill(~valid, -30), intervals=intervals,
                      features=z, valid=valid)
        if self.raw_boundary_loss:
            output["loss_intervals"] = torch.stack((center - length / 2, center + length / 2), -1)
            output["generalized_iou_loss"] = True
        if self.dense_center_loss:
            output["anchor_times"] = times
            output["dense_center_loss"] = True
        return output


def pairwise_iou(first, second):
    intersection = (torch.minimum(first[:, None, 1], second[None, :, 1]) -
                    torch.maximum(first[:, None, 0], second[None, :, 0])).clamp_min(0)
    union = (first[:, 1] - first[:, 0])[:, None] + (second[:, 1] - second[:, 0])[None] - intersection
    return intersection / union.clamp_min(1e-7)


def pairwise_giou(first, second):
    iou = pairwise_iou(first, second)
    intersection = (torch.minimum(first[:, None, 1], second[None, :, 1]) -
                    torch.maximum(first[:, None, 0], second[None, :, 0])).clamp_min(0)
    union = (first[:, 1] - first[:, 0])[:, None] + (second[:, 1] - second[:, 0])[None] - intersection
    enclosing = (torch.maximum(first[:, None, 1], second[None, :, 1]) -
                 torch.minimum(first[:, None, 0], second[None, :, 0])).clamp_min(1e-7)
    return iou - (enclosing - union) / enclosing


def dense_assignment(times, target):
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    if not len(target) or len(target) > len(times) or not (target[:, 1] > target[:, 0]).all():
        raise ValueError("Need 1..N positive-duration targets")
    centers = target.mean(-1)
    radii = np.minimum((target[:, 1] - target[:, 0]) / 2, 1.0)
    distance = np.abs(times[:, None] - centers[None, :])
    eligible = distance <= radii[None, :] + 1e-9
    assignments = np.full(len(times), -1, dtype=np.int64)
    has = eligible.any(-1)
    assignments[has] = np.where(eligible, distance, np.inf)[has].argmin(-1)
    anchors, targets = linear_sum_assignment(distance)
    assignments[anchors] = targets
    assert set(assignments[assignments >= 0]) == set(range(len(target)))
    return assignments


def dense_loss(logits, intervals, target, duration, times, return_components=False):
    target = torch.as_tensor(target, dtype=intervals.dtype, device=intervals.device).reshape(-1, 2)
    assigned = torch.as_tensor(dense_assignment(times.detach().cpu().numpy(), target.detach().cpu().numpy()), device=logits.device)
    positive = assigned >= 0
    labels = positive.to(logits.dtype)
    count = positive.sum()
    probability = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p_t = probability * labels + (1 - probability) * (1 - labels)
    classification = ((0.25 * labels + 0.75 * (1 - labels)) * (1 - p_t).square() * bce).sum() / count
    chosen = assigned[positive]
    boxes = intervals[positive]
    dur = torch.as_tensor(duration, device=intervals.device).clamp_min(1e-6)
    l1 = (boxes / dur - target[chosen] / dur).abs().sum(-1)
    giou = pairwise_giou(boxes, target)[torch.arange(len(boxes), device=boxes.device), chosen]
    counts = torch.bincount(chosen, minlength=len(target)).to(boxes.dtype)
    weights = 1 / (counts[chosen] * len(target))
    boundary = (weights * l1).sum()
    overlap = (weights * (1 - giou)).sum()
    total = classification + 5 * boundary + 2 * overlap
    if return_components:
        return dict(total=total, classification=classification, weighted_boundary=5 * boundary,
                    weighted_iou=2 * overlap, positive_count=count, mean_probability=probability.mean(),
                    positive_probability=probability[positive].mean(),
                    negative_probability=probability[~positive].mean() if (~positive).any() else torch.tensor(0.0, device=probability.device))
    return total


def matched_loss(logits, intervals, target, duration, return_components=False, generalized_iou=False):
    target = torch.as_tensor(target, dtype=intervals.dtype, device=intervals.device).reshape(-1, 2)
    if len(target) == 0 or len(target) > len(intervals):
        raise ValueError("Each episode needs 1..N valid target intervals")
    if not bool((target[:, 1] > target[:, 0]).all()):
        raise ValueError("Target intervals must have positive length")
    dur = torch.as_tensor(duration, device=intervals.device).clamp_min(1e-6)
    iou = pairwise_giou(intervals, target) if generalized_iou else pairwise_iou(intervals, target)
    l1 = torch.cdist(intervals / dur, target / dur, p=1)
    cost = -2 * logits.sigmoid()[:, None] + 5 * l1 + 2 * (1 - iou)
    rows, cols = linear_sum_assignment(cost.detach().float().cpu().numpy())
    rows = torch.as_tensor(rows, device=logits.device)
    cols = torch.as_tensor(cols, device=logits.device)
    labels = torch.zeros_like(logits)
    labels[rows] = 1
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    probability = logits.sigmoid()
    p_t = probability * labels + (1 - probability) * (1 - labels)
    alpha = 0.25 * labels + 0.75 * (1 - labels)
    classification = (alpha * (1 - p_t).pow(2) * bce).sum() / len(target)
    boundary = l1[rows, cols].mean()
    overlap = (1 - iou[rows, cols]).mean()
    total = classification + 5 * boundary + 2 * overlap
    if return_components:
        return dict(total=total, classification=classification, weighted_boundary=5 * boundary,
                    weighted_iou=2 * overlap, mean_probability=probability.mean(),
                    matched_probability=probability[rows].mean())
    return total


def episode_loss(output, target, duration, episode_index=0, return_components=False):
    valid = output["valid"][episode_index]
    logits = output["logits"][episode_index, valid]
    intervals = output.get("loss_intervals", output["intervals"])[episode_index, valid]
    if output.get("dense_center_loss", False):
        return dense_loss(logits, intervals, target, duration,
                          output["anchor_times"][episode_index, valid], return_components)
    return matched_loss(logits, intervals, target, duration, return_components,
                        generalized_iou=output.get("generalized_iou_loss", False))


def grounding_loss(output, targets, durations, reduction="mean"):
    values = [episode_loss(output, target, durations[b], b) for b, target in enumerate(targets)]
    result = torch.stack(values)
    return result.mean() if reduction == "mean" else result


def make_batch(episodes, observed_masks, device):
    n = max(len(take["times"]) for take, _ in episodes)
    b, d = len(episodes), episodes[0][0]["exo"].shape[1]
    exo = torch.zeros(b, n, d, device=device)
    ego = torch.zeros_like(exo)
    times = torch.zeros(b, n, device=device)
    valid = torch.zeros(b, n, dtype=torch.bool, device=device)
    observed = torch.zeros_like(valid)
    queries, durations, targets = [], [], []
    for i, ((take, query), mask) in enumerate(zip(episodes, observed_masks)):
        length = len(take["times"])
        mask_cpu = torch.as_tensor(mask, dtype=torch.bool, device="cpu")
        if mask_cpu.shape != (length,):
            raise ValueError("Acquisition mask must index exactly the frame clock")
        mask = mask_cpu.to(device)
        exo[i, :length] = take["exo"].to(device)
        received_indices = mask_cpu.nonzero(as_tuple=False).flatten()
        if len(received_indices):
            ego[i, received_indices.to(device)] = take["ego"].index_select(0, received_indices).to(device)
        observed[i, :length] = mask
        valid[i, :length] = True
        times[i, :length] = torch.as_tensor(take["times"], device=device)
        queries.append(query["query"].to(device))
        durations.append(take["duration"])
        targets.append(query["intervals"])
    batch = dict(exo=exo, query=torch.stack(queries), ego=ego, observed=observed,
                 times=times, duration=torch.tensor(durations, device=device), valid=valid)
    return batch, targets

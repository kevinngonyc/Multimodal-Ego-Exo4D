import math
import os
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from ..data.paths import (
    CAPS,
    feature_tag,
    load_media,
    load_split,
    policy_mask,
    require_unseen,
    score_predictions,
    unit_costs,
    unit_masks,
)
from ..models.grounder import build_model, decode


class Take:
    def __init__(self, take, record, labels, vocab, device, positive_radius=None):
        self.raw = take
        self.uid = take["take_uid"]
        self.duration = float(take["duration"])
        times = take["times"].float()
        self.times = times.to(device)
        self.exo = take["exo"].float().to(device)
        self.ego = take["ego"].float().to(device)
        self.queries = take["queries"]
        self.text = torch.stack([q["query"] for q in self.queries]).float().to(device)
        n_q, n_t = len(self.queries), len(times)
        y = torch.zeros(n_q, n_t, dtype=torch.bool)
        ds, de = torch.zeros(n_q, n_t), torch.zeros(n_q, n_t)
        background = len(vocab)
        frame_class = torch.full((n_t,), background, dtype=torch.long)
        frame_len = torch.full((n_t,), float("inf"))
        query_class = torch.full((n_q,), -1, dtype=torch.long)
        for n, query in enumerate(self.queries):
            ids = labels.get(query["query_id"], {}).get("step_ids", ())
            cls = vocab.get(ids[0], -1) if ids else -1
            query_class[n] = cls
            for start, end in np.asarray(query["intervals"], dtype=np.float64).reshape(-1, 2).tolist():
                inside = (times >= start) & (times <= end)
                if not bool(inside.any()):
                    inside[(times - (start + end) / 2).abs().argmin()] = True
                new = inside & ~y[n]
                y[n] |= inside
                ds[n][new] = (times[new] - start).clamp_min(0).float()
                de[n][new] = (end - times[new]).clamp_min(0).float()
                if cls >= 0:
                    shorter = inside & (frame_len > (end - start))
                    frame_class[shorter] = cls
                    frame_len[shorter] = float(end - start)
        self.y, self.ds, self.de = y.to(device), ds.to(device), de.to(device)
        if positive_radius is None:
            self.y_train = self.y
        else:
            narrow = torch.zeros_like(y)
            for n, query in enumerate(self.queries):
                for start, end in np.asarray(query["intervals"], dtype=np.float64).reshape(-1, 2).tolist():
                    center, radius = (start + end) / 2, min((end - start) / 2, positive_radius)
                    near = ((times - center).abs() <= radius + 1e-9) & y[n]
                    if not bool(near.any()):
                        near = torch.zeros_like(y[n])
                        near[(times - center).abs().argmin()] = True
                        near &= y[n]
                    narrow[n] |= near
            self.y_train = narrow.to(device)
        self.frame_class, self.query_class = frame_class.to(device), query_class.to(device)
        self.unit_mask = torch.from_numpy(unit_masks(record, n_t)).to(device)
        self.unit_cost = unit_costs(record)
        self.full_cost, self.index_bytes = int(record["full_cost"]), int(record["index_bytes"])
        self.record = record
        self.fixed = {}

    def budget(self, cap):
        return math.floor(cap * self.full_cost) - self.index_bytes


def build_vocab(labels):
    ids = sorted({i for v in labels.values() if v["split"] == "train" for i in v["step_ids"][:1]})
    return {step: index for index, step in enumerate(ids)}


def pack(paths, split, labels, vocab, device, with_uniform=True, positive_radius=None):
    data, media = load_split(paths, split), load_media(paths, split)
    takes = []
    for uid, take in data.items():
        item = Take(take, media[uid], labels, vocab, device, positive_radius)
        n_t = len(item.times)
        item.fixed["zero"] = torch.zeros(n_t, dtype=torch.bool, device=device)
        item.fixed["full"] = torch.ones(n_t, dtype=torch.bool, device=device)
        if with_uniform:
            for cap in CAPS:
                mask, spent = policy_mask(take, take["queries"][0], media[uid], cap, "uniform")
                item.fixed[f"uniform_{cap:g}"] = torch.from_numpy(mask).to(device)
                item.fixed[f"uniform_{cap:g}_bytes"] = spent
        takes.append(item)
    return takes


def sample_mask(take, rng, mix):
    n_units = len(take.unit_mask)
    kind = rng.choice(len(mix), p=mix)
    if kind == 0:
        return take.fixed["zero"]
    if kind == 1:
        return take.fixed["full"]
    chosen = np.zeros(n_units, dtype=bool)
    if kind == 2:
        chosen = rng.random(n_units) < rng.uniform(0.03, 0.9)
        if not chosen.any():
            chosen[rng.integers(n_units)] = True
    else:
        length = max(1, int(round(rng.uniform(0.04, 0.6) * n_units)))
        start = rng.integers(0, n_units - length + 1)
        chosen[start:start + length] = True
    return take.unit_mask[torch.from_numpy(chosen).to(take.unit_mask.device)].any(0)


CV_ANCHORS, CV_GAP, CV_TEMPERATURE = 256, 4.0, 0.1
CV_TARGETS = ("ego", "exo", "shifted")


def cross_view_loss(model, take, rng, context=None, target="ego"):
    if context is None:
        context = model.exo_context(take.exo, take.ego, take.times, take.duration)
    n_t = len(take.times)
    index = torch.from_numpy(np.sort(rng.choice(n_t, size=min(n_t, CV_ANCHORS), replace=False))).to(take.times.device)
    paired = index
    if target == "shifted":
        n = len(index)
        paired = torch.roll(index, int(rng.integers(n // 4, 3 * n // 4 + 1)))
    elif target not in CV_TARGETS:
        raise ValueError(target)
    frames = take.exo if target == "exo" else take.ego
    predicted, actual = model.cross_view_codes(context[index], frames[paired])
    logits = predicted @ actual.T / CV_TEMPERATURE
    times = take.times[paired]
    near = (times[:, None] - times[None]).abs() < CV_GAP
    near.fill_diagonal_(False)
    logits = logits.masked_fill(near, torch.finfo(logits.dtype).min)
    labels = torch.arange(len(index), device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss, float((logits.argmax(1) == labels).float().mean())


@torch.inference_mode()
def cross_view_accuracy(model, takes, seed=0, target="ego"):
    model.eval()
    rng = np.random.default_rng(seed)
    return 100.0 * float(np.mean([cross_view_loss(model, take, rng, target=target)[1] for take in takes]))


def compute_loss(output, take, select, weights, smoothing=0.1):
    y = take.y_train[select]
    pos = y.float()
    count = pos.sum(1).clamp_min(1)
    logits = output["fg"]
    prob = logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logits, pos, reduction="none")
    p_t = prob * pos + (1 - prob) * (1 - pos)
    focal = ((0.25 * pos + 0.75 * (1 - pos)) * (1 - p_t).square() * bce).sum(1) / count
    parts = {"fg": focal.mean()}
    neg_inf = torch.finfo(logits.dtype).min
    parts["time"] = -(torch.logsumexp(logits.masked_fill(~y, neg_inf), 1) - torch.logsumexp(logits, 1)).mean()
    others = torch.logsumexp(logits.masked_fill(y, neg_inf), 0)
    denom = torch.logaddexp(logits, others[None])
    per_query = lambda value: ((value * pos).sum(1) / count).mean()
    parts["query"] = per_query(-(logits - denom))
    ds, de = output["dist"][..., 0], output["dist"][..., 1]
    ts, te = take.ds[select], take.de[select]
    inter = torch.minimum(ds, ts) + torch.minimum(de, te)
    union = torch.maximum(ds, ts) + torch.maximum(de, te)
    iou = inter / union.clamp_min(1e-6)
    l1 = F.smooth_l1_loss(torch.log1p(ds), torch.log1p(ts), reduction="none") + F.smooth_l1_loss(torch.log1p(de), torch.log1p(te), reduction="none")
    parts["reg"] = per_query(1 - iou) + 0.5 * per_query(l1)
    parts["qual"] = per_query(F.binary_cross_entropy_with_logits(output["qual"], iou.detach(), reduction="none"))
    frame_step = output["frame_step"]
    if frame_step.ndim == 3:
        target = take.frame_class[None].expand(frame_step.shape[0], -1).reshape(-1)
        parts["frame_step"] = F.cross_entropy(frame_step.reshape(-1, frame_step.shape[-1]), target, label_smoothing=smoothing)
    else:
        parts["frame_step"] = F.cross_entropy(frame_step, take.frame_class, label_smoothing=smoothing)
    qcls = take.query_class[select]
    known = qcls >= 0
    parts["text_step"] = (F.cross_entropy(output["text_step"][known], qcls[known], label_smoothing=smoothing)
                          if bool(known.any()) else logits.sum() * 0)
    total = sum(weights.get(name, 0.0) * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}


class Ema:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1 - self.decay)
            else:
                self.shadow[key].copy_(value)


@torch.inference_mode()
def forward_take(models, take, observed, select=None, chunk=16, ego=None):
    text = take.text if select is None else take.text[select]
    if observed.ndim == 2 and len(text) > chunk:
        parts = [forward_take(models, take, observed[i:i + chunk],
                              (torch.arange(len(text), device=text.device) if select is None else select)[i:i + chunk], chunk, ego)
                 for i in range(0, len(text), chunk)]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    total = None
    payload = take.ego if ego is None else ego
    for model in models:
        out = model(take.exo, payload, observed, take.times, take.duration, text)
        keep = {k: out[k] for k in ("fg", "dist", "qual")}
        total = keep if total is None else {k: total[k] + keep[k] for k in keep}
    return {k: v / len(models) for k, v in total.items()}


def greedy_units(take, unit_score, budget):
    order = np.argsort(-unit_score, kind="stable")
    remaining, chosen = budget, np.zeros(len(unit_score), dtype=bool)
    for u in order:
        if not np.isfinite(unit_score[u]):
            continue
        if take.unit_cost[u] <= remaining:
            remaining -= take.unit_cost[u]
            chosen[u] = True
    return units_to_mask(take, chosen), spent_bytes(take, chosen), chosen


def units_to_mask(take, chosen):
    if not chosen.any():
        return take.fixed["zero"]
    return take.unit_mask[torch.from_numpy(chosen).to(take.unit_mask.device)].any(0)


def spent_bytes(take, chosen):
    return take.index_bytes + int(take.unit_cost[chosen].sum())


def unit_max(take, frame_values):
    single = frame_values.ndim == 1
    values = frame_values[None] if single else frame_values
    expanded = values[:, None, :].masked_fill(~take.unit_mask[None], float("-inf")).max(-1).values
    out = expanded.cpu().numpy().astype(np.float64)
    return out[0] if single else out


def sequential_posterior(models, take, budget, max_steps=None, ego=None, stop=None):
    n_q, n_u = len(take.queries), len(take.unit_mask)
    chosen = np.zeros((n_q, n_u), dtype=bool)
    remaining = np.full(n_q, budget, dtype=np.int64)
    active = np.ones(n_q, dtype=bool)
    kind, level = (stop.split(":") + [""])[:2] if stop else (None, "")
    unit_pos = (take.unit_mask[None] & take.y[:, None]).any(-1).cpu().numpy() if kind == "oracle" else None
    steps = 0
    while active.any() and (max_steps is None or steps < max_steps):
        index = np.flatnonzero(active)
        masks = torch.stack([units_to_mask(take, chosen[i]) for i in index])
        out = forward_take(models, take, masks, torch.from_numpy(index).to(take.times.device), ego=ego)
        scores = unit_max(take, out["fg"])
        for row, i in enumerate(index):
            score = scores[row]
            prob = 1.0 / (1.0 + np.exp(-score))
            best_bought = prob[chosen[i]].max() if chosen[i].any() else None
            score[chosen[i]] = -np.inf
            score[take.unit_cost > remaining[i]] = -np.inf
            if not np.isfinite(score).any():
                active[i] = False
                continue
            u = int(np.argmax(score))
            if kind == "abs" and prob[u] < float(level):
                active[i] = False
                continue
            if kind == "rel" and best_bought is not None and prob[u] < float(level) * best_bought:
                active[i] = False
                continue
            chosen[i, u] = True
            remaining[i] -= take.unit_cost[u]
            if kind == "oracle" and unit_pos[i, u]:
                active[i] = False
        steps += 1
    masks = torch.stack([units_to_mask(take, chosen[i]) for i in range(n_q)])
    return masks, [spent_bytes(take, chosen[i]) for i in range(n_q)]


HINDSIGHT = ("oracle_full", "oracle_change", "oracle_rise", "oracle_egorel", "oracle_egoonly", "oracle_unique",
             "oracle_unique_belief")


def hindsight_scores(models, take, cond, zero_out):
    p0 = zero_out["fg"].sigmoid()
    if cond in ("oracle_full", "oracle_change", "oracle_rise"):
        p1 = forward_take(models, take, take.fixed["full"])["fg"].sigmoid()
        return unit_max(take, {"oracle_full": p1, "oracle_change": (p1 - p0).abs(), "oracle_rise": p1 - p0}[cond])
    if cond in ("oracle_egorel", "oracle_egoonly"):
        match = take.text @ take.ego.T
        return unit_max(take, match - take.text @ take.exo.T if cond == "oracle_egoonly" else match)
    if cond not in ("oracle_unique", "oracle_unique_belief"):
        raise ValueError(cond)
    if not all(getattr(model, "cross_dim", 0) for model in models):
        raise ValueError(f"{cond} needs grounders trained with the cross-view loss")
    miss = 0.0
    for model in models:
        predicted, actual = model.cross_view_codes(model.exo_context(take.exo, take.ego, take.times, take.duration), take.ego)
        miss = miss + (1.0 - (predicted * actual).sum(-1)) / len(models)
    weight = take.unit_mask.float()
    unique = ((weight * miss[None]).sum(1) / weight.sum(1).clamp_min(1)).cpu().numpy().astype(np.float64)
    if cond == "oracle_unique":
        return np.repeat(unique[None], len(take.queries), 0)
    return unit_max(take, p0) * unique[None]


@torch.inference_mode()
def evaluate(models, takes, conditions, cap=0.25, quality_power=1.0, sequential_steps=None, selector=None, rankers=None):
    for model in models:
        model.eval()
    rows = {c: [] for c in conditions}
    spend = {c: [] for c in conditions}
    for take in takes:
        zero_out = None
        n_q = len(take.queries)
        seq = {}
        for label in conditions:
            payload, per_query_payload = None, None
            cond, own_cap = (label.rsplit("@", 1) + [None])[:2] if "@" in label else (label, None)
            if label in take.fixed:
                masks = take.fixed[label]
                spent = [take.fixed.get(label + "_bytes", take.full_cost if label == "full" else 0)] * n_q
            else:
                if zero_out is None:
                    zero_out = forward_take(models, take, take.fixed["zero"])
                budget = take.budget(float(own_cap) if own_cap else cap)
                if cond.startswith("seq_stop:"):
                    masks, spent = sequential_posterior(models, take, budget, sequential_steps, stop=cond[len("seq_stop:"):])
                elif own_cap and cond == "posterior_seq":
                    masks, spent = sequential_posterior(models, take, budget, sequential_steps)
                elif cond in ("posterior_seq", "seq_dupexo", "seq_shift", "seq_wrongquery"):
                    if budget not in seq:
                        seq[budget] = sequential_posterior(models, take, budget, sequential_steps)
                    masks, spent = seq[budget]
                    if cond == "seq_dupexo":
                        payload = take.exo
                    elif cond == "seq_shift":
                        per_query_payload = []
                        for n in range(n_q):
                            index = masks[n].nonzero(as_tuple=False).flatten()
                            shifted = take.ego.clone()
                            if len(index) > 1:
                                shifted[index] = take.ego[index.roll(len(index) // 2)]
                            per_query_payload.append(shifted)
                    elif cond == "seq_wrongquery":
                        donors = []
                        for n in range(n_q):
                            donor = n
                            for step in range(1, n_q):
                                other = (n + step) % n_q
                                if take.queries[other]["text"] != take.queries[n]["text"]:
                                    donor = other
                                    break
                            donors.append(donor)
                        masks = masks[torch.tensor(donors, device=masks.device)]
                        spent = [spent[d] for d in donors]
                elif cond == "seq_blind":
                    masks, spent = sequential_posterior(selector, take, budget, sequential_steps)
                elif cond.startswith("hybrid:"):
                    first_cap = float(cond.split(":", 1)[1])
                    if first_cap >= (float(own_cap) if own_cap else cap):
                        raise ValueError(f"{label}: the exploring purchase must use a smaller cap than the total")
                    explored = take.fixed[f"uniform_{first_cap:g}"]
                    explored_bytes = int(take.fixed[f"uniform_{first_cap:g}_bytes"])
                    remaining = math.floor((float(own_cap) if own_cap else cap) * take.full_cost) - max(explored_bytes, take.index_bytes)
                    score = unit_max(take, forward_take(models, take, explored)["fg"])
                    already = (take.unit_mask & explored[None]).any(1).cpu().numpy()
                    per_query, spent = [], []
                    for n in range(n_q):
                        chosen, left = np.zeros(len(take.unit_cost), dtype=bool), remaining
                        for u in np.argsort(-score[n], kind="stable"):
                            if not already[u] and take.unit_cost[u] <= left:
                                chosen[u] = True
                                left -= int(take.unit_cost[u])
                        per_query.append(units_to_mask(take, chosen) | explored)
                        spent.append(max(explored_bytes, take.index_bytes) + int(take.unit_cost[chosen].sum()))
                    masks = torch.stack(per_query)
                elif cond == "seq_exohist":
                    masks, spent = sequential_posterior(models, take, budget, sequential_steps, ego=take.exo)
                else:
                    per_query, spent = [], []
                    static = unit_max(take, zero_out["fg"]) if cond == "posterior_static" else None
                    hindsight = hindsight_scores(models, take, cond, zero_out) if cond in HINDSIGHT else None
                    outside = rankers[cond](take, zero_out) if rankers and cond in rankers else None
                    for n in range(n_q):
                        if cond in ("oracle_gt", "oracle_dupexo"):
                            overlap = (take.unit_mask & take.y[n][None]).sum(1).cpu().numpy().astype(np.float64)
                            score = np.where(overlap > 0, overlap / take.unit_cost, -np.inf)
                        elif cond == "posterior_static":
                            score = static[n]
                        elif cond in HINDSIGHT:
                            score = hindsight[n]
                        elif outside is not None:
                            score = outside[n]
                        elif cond == "random":
                            score = np.random.default_rng(zlib.crc32(f"{take.uid}:{n}".encode())).random(len(take.unit_mask))
                        else:
                            raise ValueError(cond)
                        mask, cost, _ = greedy_units(take, score, budget)
                        per_query.append(mask)
                        spent.append(cost)
                    masks = torch.stack(per_query)
                    if cond == "oracle_dupexo":
                        payload = take.exo
            if per_query_payload is not None:
                device = take.times.device
                parts = [forward_take(models, take, masks[n], torch.tensor([n], device=device), ego=per_query_payload[n])
                         for n in range(n_q)]
                out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            else:
                out = forward_take(models, take, masks, ego=payload)
            intervals, scores = decode(out, take.times, take.duration, quality_power)
            iv, sc = intervals.cpu().numpy(), scores.cpu().numpy()
            for n, query in enumerate(take.queries):
                rows[label].append(score_predictions(take.raw, query, iv[n], sc[n]))
                spend[label].append((take.uid, take.raw["participant_uid"], spent[n] / take.full_cost))
    return rows, {c: spend_macro(v) for c, v in spend.items()}


def spend_macro(items):
    takes, owner = {}, {}
    for uid, person, value in items:
        takes.setdefault(uid, []).append(value)
        owner[uid] = person
    people = {}
    for uid, values in takes.items():
        people.setdefault(owner[uid], []).append(float(np.mean(values)))
    return 100.0 * float(np.mean([np.mean(v) for v in people.values()]))


@torch.inference_mode()
def unit_beliefs(models, takes):
    out = {}
    for take in takes:
        result = forward_take(models, take, take.fixed["zero"])
        prob = 1.0 / (1.0 + np.exp(-unit_max(take, result["fg"])))
        for n, query in enumerate(take.queries):
            out[query["query_id"]] = [round(float(v), 6) for v in prob[n]]
    return out


def belief_training_mask(take, n, beliefs, rng, epsilon=0.15):
    score = np.asarray(beliefs[take.queries[n]["query_id"]], dtype=np.float64)
    remaining = take.budget(float(rng.choice(CAPS)))
    chosen = np.zeros(len(score), dtype=bool)
    order = list(np.argsort(-score, kind="stable"))
    while order:
        affordable = [u for u in order if take.unit_cost[u] <= remaining]
        if not affordable:
            break
        u = affordable[int(rng.integers(len(affordable)))] if rng.random() < epsilon else affordable[0]
        chosen[u] = True
        remaining -= take.unit_cost[u]
        order.remove(u)
    return units_to_mask(take, chosen)


def selection_conditions(arm, twostage=False, sparse_ego=False):
    if twostage:
        return ["uniform_0.25", "full", "posterior_static"]
    if sparse_ego:
        return ["uniform_0.25", "uniform_0.5", "full"]
    return {"joint": ["zero", "uniform_0.25", "full"], "exo": ["zero"], "ego": ["full"]}[arm]


def load_checkpoint(path, device, split=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint.get("args", {}) or {}
    if split is not None:
        require_unseen(saved, split, str(path))
    trained_on = feature_tag(saved.get("features"), saved.get("exo_crops", ()), saved.get("extra_features") or None,
                             saved.get("extra_views", ()))
    feat = os.environ.get("EGO_RETRIEVAL_FEATURES", os.environ.get("SPARSE_EVIDENCE_FEATURES", ""))
    crops_raw = os.environ.get("EGO_RETRIEVAL_EXO_CROPS", os.environ.get("SPARSE_EVIDENCE_EXO_CROPS", ""))
    extra = os.environ.get("EGO_RETRIEVAL_EXTRA_FEATURES", os.environ.get("SPARSE_EVIDENCE_EXTRA_FEATURES", ""))
    extra_views_raw = os.environ.get("EGO_RETRIEVAL_EXTRA_VIEWS", os.environ.get("SPARSE_EVIDENCE_EXTRA_VIEWS", "exo,ego"))
    selected = feature_tag(feat, [p for p in crops_raw.split(",") if p], extra or None,
                           [v for v in extra_views_raw.split(",") if v] if extra else ())
    if trained_on != selected:
        raise RuntimeError(f"{path}: trained on features '{trained_on}' but environment selects '{selected}'")
    scene_removed = os.environ.get("EGO_RETRIEVAL_SCENE_REMOVED", os.environ.get("SPARSE_EVIDENCE_SCENE_REMOVED", "")) == "1"
    if scene_removed and not checkpoint["config"].get("center_exo", False):
        raise RuntimeError(f"{path}: scene-removed exo inputs requested, but receiver was trained on plain exo features")
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint

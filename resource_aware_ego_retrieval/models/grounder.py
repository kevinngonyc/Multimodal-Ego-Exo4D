import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("joint", "exo", "ego")
FUSIONS = ("add", "gate", "replace")
PERIODS = (4.0, 16.0, 64.0, 256.0, 1024.0)
TIME_FEATURES = 2 + 2 * len(PERIODS) + 6


def remove_scene(exo: torch.Tensor, crops: int = 1) -> torch.Tensor:
    parts = exo.view(len(exo), crops, exo.shape[-1] // crops)
    change = parts - parts.mean(0, keepdim=True)
    size = change.norm(dim=-1).mean(0).clamp_min(1e-6)
    return (change / size[None, :, None]).reshape(len(exo), -1)


def time_features(times: torch.Tensor, duration: float) -> torch.Tensor:
    frac = times / max(float(duration), 1e-6)
    parts = [frac, 2 * frac - 1]
    for period in PERIODS:
        parts += [torch.sin(2 * math.pi * times / period), torch.cos(2 * math.pi * times / period)]
    for k in (1, 2, 4):
        parts += [torch.sin(2 * math.pi * k * frac), torch.cos(2 * math.pi * k * frac)]
    return torch.stack(parts, -1)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout, kernel=5):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.point = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.n1(x)
        y = self.point(F.gelu(self.conv(y.transpose(1, 2)).transpose(1, 2)))
        x = x + self.drop(y)
        y = self.n2(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.n3(x)))


class EvidenceGrounder(nn.Module):
    def __init__(self, n_steps, arm="joint", feature_dim=512, dim=256, layers=4, heads=4, dropout=0.15,
                 head_dim=128, use_route=True, use_attention=True, dist_scale=4.0, fusion="add", crops=1,
                 center_exo=False, extra_dim=0, cross_dim=0, impute=False):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        if fusion not in FUSIONS:
            raise ValueError(fusion)
        self.config = dict(n_steps=n_steps, arm=arm, feature_dim=feature_dim, dim=dim, layers=layers, heads=heads,
                           dropout=dropout, head_dim=head_dim, use_route=use_route, use_attention=use_attention,
                           dist_scale=dist_scale, fusion=fusion, crops=crops, center_exo=center_exo, extra_dim=extra_dim)
        if cross_dim or impute:
            self.config.update(cross_dim=cross_dim, impute=impute)
        if (cross_dim or impute) and arm != "joint":
            raise ValueError("cross-view prediction needs the joint arm")
        if impute and not cross_dim:
            raise ValueError("impute needs cross_dim > 0")
        self.cross_dim, self.impute = cross_dim, impute
        if extra_dim and (crops != 1 or center_exo or extra_dim >= feature_dim):
            raise ValueError("an extra feature block needs crops=1, no scene removal and a base visual block")
        self.extra_dim = extra_dim
        self.arm, self.n_steps, self.use_route, self.dist_scale = arm, n_steps, use_route, dist_scale
        self.fusion, self.center_exo = fusion, center_exo
        self.feature_dim = feature_dim
        if feature_dim % crops:
            raise ValueError("feature_dim must be a multiple of crops")
        self.crops, self.view_dim = crops, feature_dim // crops
        self.px = nn.Linear(feature_dim, dim)
        self.pe = nn.Linear(self.view_dim, dim)
        self.missing = nn.Parameter(torch.zeros(dim))
        if fusion != "add":
            self.exo_missing = nn.Parameter(torch.zeros(dim))
        if cross_dim:
            self.cv_pred = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, cross_dim))
            self.cv_ego = nn.Linear(self.view_dim, cross_dim)
            if impute:
                self.cv_token = nn.Linear(cross_dim, dim)
                nn.init.zeros_(self.cv_token.weight)
                nn.init.zeros_(self.cv_token.bias)
        self.pos = nn.Linear(TIME_FEATURES, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.feature_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        if not use_attention:
            for block in self.blocks:
                block.attn = None
        self.out_norm = nn.LayerNorm(dim)
        self.pq = nn.Sequential(nn.Linear(self.view_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.vproj = nn.Linear(dim, head_dim)
        self.gproj = nn.Linear(dim, head_dim)
        self.frame_step = nn.Linear(dim, n_steps + 1)
        self.text_step = nn.Linear(dim, n_steps)
        channels = 2 * head_dim + 5 + (2 if extra_dim else 0)
        self.head = nn.Sequential(nn.Conv1d(channels, head_dim, 3, padding=1), nn.GELU(), nn.Dropout(dropout),
                                  nn.Conv1d(head_dim, head_dim, 3, padding=1), nn.GELU())
        self.fg = nn.Conv1d(head_dim, 1, 1)
        self.reg = nn.Conv1d(head_dim, 2, 1)
        self.qual = nn.Conv1d(head_dim, 1, 1)
        self.sim_scale = nn.Parameter(torch.tensor(5.0))
        self.fg_bias = nn.Parameter(torch.tensor(-3.0))
        nn.init.zeros_(self.reg.weight)
        nn.init.zeros_(self.reg.bias)

    def scene_removed(self, exo):
        return remove_scene(exo, self.crops) if self.center_exo else exo

    def exo_context(self, exo, ego, times, duration):
        none = torch.zeros(1, len(times), dtype=torch.bool, device=times.device)
        return self.encode(exo, ego, none, times, duration, imagine=False)[0]

    def cross_view_codes(self, context, frames):
        predicted = F.normalize(self.cv_pred(context), dim=-1)
        actual = F.normalize(self.cv_ego(frames[:, :self.view_dim] * math.sqrt(self.view_dim)), dim=-1)
        return predicted, actual

    def encode(self, exo, ego, observed, times, duration, exo_keep=None, imagine=True, context=None):
        missing = self.missing
        if self.impute and imagine and not bool(observed.all()):
            if context is None:
                context = self.exo_context(exo, ego, times, duration)
            missing = self.missing + self.cv_token(F.normalize(self.cv_pred(context), dim=-1))[None]
        scale = math.sqrt(self.view_dim)
        exo = self.scene_removed(exo)
        ego = ego[:, :self.view_dim]
        token = self.pos(time_features(times, duration))[None]
        if self.arm in ("joint", "exo"):
            projected_exo = self.px(self.feature_drop(exo) * scale)[None]
            if exo_keep is not None:
                projected_exo = torch.where(exo_keep[..., None], projected_exo, self.exo_missing)
            token = token + projected_exo
        if self.arm in ("joint", "ego"):
            received = torch.where(observed.any(0)[:, None], ego, torch.zeros_like(ego))
            projected = self.pe(self.feature_drop(received) * scale)[None]
            token = token + torch.where(observed[..., None], projected, missing)
        x = self.in_drop(self.in_norm(token))
        for block in self.blocks:
            if block.attn is None:
                y = block.n1(x)
                y = block.point(F.gelu(block.conv(y.transpose(1, 2)).transpose(1, 2)))
                x = x + block.drop(y)
                x = x + block.drop(block.ff(block.n3(x)))
            else:
                x = block(x)
        return self.out_norm(x)

    def forward(self, exo, ego, observed, times, duration, queries, exo_keep=None):
        paired = observed.ndim == 2
        masks = observed if paired else observed[None]
        if self.arm == "exo":
            masks = torch.zeros_like(masks[:1])
        keep = None
        if self.arm == "joint" and self.fusion == "replace":
            keep = ~masks
        elif self.arm == "joint" and self.fusion == "gate" and exo_keep is not None:
            keep = exo_keep if exo_keep.ndim == 2 else exo_keep[None]
        context = self.exo_context(exo, ego, times, duration) if self.impute and not bool(masks.all()) else None
        v = self.encode(exo, ego, masks, times, duration, keep, context=context)
        queries, ego = queries[:, :self.view_dim], ego[:, :self.view_dim]
        g = self.pq(queries * math.sqrt(self.view_dim))
        frame_step = self.frame_step(v)
        text_step = self.text_step(g)
        vq, gq = self.vproj(v), self.gproj(g)
        n_q, n_t = len(queries), len(times)
        base = self.view_dim - self.extra_dim
        if self.arm == "ego":
            sim_x = torch.zeros(n_q, n_t, device=v.device)
        elif self.crops == 1:
            sim_x = queries[:, :base] @ self.scene_removed(exo)[:, :base].T
        else:
            sim_x = torch.einsum("qd,tkd->qtk", queries, self.scene_removed(exo).view(n_t, self.crops, self.view_dim)).amax(-1)
        extra_x = queries[:, base:] @ exo[:, base:].T if self.extra_dim and self.arm != "ego" else torch.zeros_like(sim_x)
        if keep is not None:
            sim_x = sim_x * keep.float()
            extra_x = extra_x * keep.float()
        obs = masks.float().expand(n_q, -1)
        if self.arm != "exo":
            received = torch.where(masks.any(0)[:, None], ego, torch.zeros_like(ego))
            sim_e = (queries[:, :base] @ received[:, :base].T) * obs
            extra_e = (queries[:, base:] @ received[:, base:].T) * obs if self.extra_dim else None
        else:
            sim_e = torch.zeros_like(sim_x)
            extra_e = torch.zeros_like(sim_x) if self.extra_dim else None
        if self.use_route:
            frame_logp = F.log_softmax(frame_step, -1)[..., :self.n_steps].detach()
            text_logp = F.log_softmax(text_step, -1).detach()
            route = torch.logsumexp(frame_logp + text_logp[:, None], -1)
        else:
            route = torch.zeros_like(sim_x)
        frac = (times / max(float(duration), 1e-6))[None].expand(n_q, -1)
        scalars = (sim_x, sim_e, obs, route / 5.0, frac) + ((extra_x, extra_e) if self.extra_dim else ())
        features = torch.cat((vq * gq[:, None], vq.expand(n_q, -1, -1), torch.stack(scalars, -1)), -1)
        h = self.head(features.transpose(1, 2))
        cosine = (F.normalize(vq, dim=-1) * F.normalize(gq, dim=-1)[:, None]).sum(-1)
        fg = self.fg(h).squeeze(1) + self.sim_scale * cosine + self.fg_bias
        reg_raw = self.reg(h).transpose(1, 2)
        dist = F.softplus(reg_raw) * self.dist_scale
        return dict(fg=fg, dist=dist, reg_raw=reg_raw, qual=self.qual(h).squeeze(1),
                    frame_step=frame_step if paired else frame_step[0], text_step=text_step,
                    video=v if paired else v[0], context=context,
                    features=features, hidden=h)


class EvidenceUpdate(nn.Module):
    def __init__(self, n_steps, feature_dim=512, exo_dim=256, dim=256, layers=3, heads=4, dropout=0.15, head_dim=128,
                 use_context=True, use_route=True):
        super().__init__()
        self.config = dict(n_steps=n_steps, feature_dim=feature_dim, exo_dim=exo_dim, dim=dim, layers=layers, heads=heads,
                           dropout=dropout, head_dim=head_dim, use_context=use_context, use_route=use_route)
        self.n_steps, self.feature_dim, self.use_context, self.use_route = n_steps, feature_dim, use_context, use_route
        self.pe = nn.Linear(feature_dim, dim)
        self.missing = nn.Parameter(torch.zeros(dim))
        self.context = nn.Linear(exo_dim, dim)
        self.pos = nn.Linear(TIME_FEATURES, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.feature_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(dim)
        self.pq = nn.Sequential(nn.Linear(feature_dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.vproj = nn.Linear(dim, head_dim)
        self.gproj = nn.Linear(dim, head_dim)
        self.frame_step = nn.Linear(dim, n_steps + 1)
        self.text_step = nn.Linear(dim, n_steps)
        channels = 2 * head_dim + 4
        self.head = nn.Sequential(nn.Conv1d(channels, head_dim, 3, padding=1), nn.GELU(), nn.Dropout(dropout),
                                  nn.Conv1d(head_dim, head_dim, 3, padding=1), nn.GELU())
        self.out = nn.Conv1d(head_dim, 4, 1)
        self.sim_scale = nn.Parameter(torch.tensor(5.0))

    def tower(self, context, ego, observed, times, duration):
        scale = math.sqrt(self.feature_dim)
        token = self.pos(time_features(times, duration))
        if self.use_context:
            token = token + self.context(context)
        received = torch.where(observed[:, None], ego, torch.zeros_like(ego))
        token = token + torch.where(observed[:, None], self.pe(self.feature_drop(received) * scale), self.missing.expand_as(token))
        x = self.in_drop(self.in_norm(token))[None]
        for block in self.blocks:
            x = block(x)
        return self.out_norm(x[0])

    def readout(self, v, g, gq, ego, observed, times, duration, queries, text_logp):
        vq = self.vproj(v)
        n_q = len(queries)
        obs = observed.float()[None].expand(n_q, -1)
        received = torch.where(observed[:, None], ego, torch.zeros_like(ego))
        sim_e = (queries @ received.T) * obs
        frame_step = self.frame_step(v)
        if self.use_route:
            frame_logp = F.log_softmax(frame_step, -1)[:, :self.n_steps].detach()
            route = torch.logsumexp(frame_logp[None] + text_logp[:, None], -1)
        else:
            route = torch.zeros_like(sim_e)
        frac = (times / max(float(duration), 1e-6))[None].expand(n_q, -1)
        features = torch.cat((vq[None] * gq[:, None], vq[None].expand(n_q, -1, -1),
                              torch.stack((sim_e, obs, route / 5.0, frac), -1)), -1)
        out = self.out(self.head(features.transpose(1, 2)))
        cosine = F.normalize(gq, dim=-1) @ F.normalize(vq, dim=-1).T
        out = torch.cat((out[:, :1] + (self.sim_scale * cosine)[:, None], out[:, 1:]), 1)
        return out, frame_step

    def forward(self, context, ego, observed, times, duration, queries):
        g = self.pq(queries * math.sqrt(self.feature_dim))
        gq = self.gproj(g)
        text_step = self.text_step(g)
        text_logp = F.log_softmax(text_step, -1).detach()
        nothing = torch.zeros_like(observed)
        v = self.tower(context, ego, observed, times, duration)
        v0 = self.tower(context, ego, nothing, times, duration)
        with_evidence, frame_step = self.readout(v, g, gq, ego, observed, times, duration, queries, text_logp)
        without, _ = self.readout(v0, g, gq, ego, nothing, times, duration, queries, text_logp)
        return with_evidence - without, frame_step, text_step


class TwoStage(nn.Module):
    def __init__(self, exo_config, evidence_config):
        super().__init__()
        if exo_config["arm"] != "exo":
            raise ValueError("first stage must be an exo-only grounder")
        self.config = dict(kind="twostage", exo_config=dict(exo_config), evidence_config=dict(evidence_config))
        self.exo = EvidenceGrounder(**exo_config).requires_grad_(False)
        self.evidence = EvidenceUpdate(**evidence_config)
        self.feature_dim = self.exo.feature_dim
        self.dist_scale = self.exo.dist_scale

    def train(self, mode=True):
        super().train(mode)
        self.exo.eval()
        return self

    def forward(self, exo, ego, observed, times, duration, queries):
        if observed.ndim == 2:
            rows = [self.forward(exo, ego, observed[i], times, duration, queries[i:i + 1]) for i in range(len(queries))]
            return {k: torch.cat([r[k] for r in rows]) for k in ("fg", "dist", "reg_raw", "qual")}
        with torch.no_grad():
            base = self.exo(exo, ego, torch.zeros_like(observed), times, duration, queries)
        if not bool(observed.any()):
            return dict(fg=base["fg"], dist=base["dist"], reg_raw=base["reg_raw"], qual=base["qual"],
                        frame_step=base["frame_step"], text_step=base["text_step"], video=base["video"], no_evidence=True)
        delta, frame_step, text_step = self.evidence(base["video"], ego, observed, times, duration, queries)
        reg_raw = base["reg_raw"] + delta[:, 1:3].transpose(1, 2)
        return dict(fg=base["fg"] + delta[:, 0], dist=F.softplus(reg_raw) * self.dist_scale, reg_raw=reg_raw,
                    qual=base["qual"] + delta[:, 3], frame_step=frame_step, text_step=text_step, video=base["video"])


class LateFusion(nn.Module):
    def __init__(self, exo_config, ego_config, alpha=1.0, box_alpha=1.0):
        super().__init__()
        if exo_config["arm"] != "exo" or ego_config["arm"] != "ego":
            raise ValueError("late fusion needs one exo-only and one ego-only grounder")
        self.config = dict(kind="latefusion", exo_config=dict(exo_config), ego_config=dict(ego_config),
                           alpha=alpha, box_alpha=box_alpha)
        self.exo = EvidenceGrounder(**exo_config)
        self.ego = EvidenceGrounder(**ego_config)
        self.alpha, self.box_alpha = alpha, box_alpha
        self.feature_dim, self.dist_scale = self.exo.feature_dim, self.exo.dist_scale

    def forward(self, exo, ego, observed, times, duration, queries):
        nothing = torch.zeros_like(observed if observed.ndim == 1 else observed[0])
        base = self.exo(exo, ego, nothing, times, duration, queries)
        if not bool(observed.any()):
            return base
        seen = self.ego(exo, ego, observed, times, duration, queries)
        blank = self.ego(exo, ego, nothing, times, duration, queries)
        reg_raw = base["reg_raw"] + self.box_alpha * (seen["reg_raw"] - blank["reg_raw"])
        return dict(fg=base["fg"] + self.alpha * (seen["fg"] - blank["fg"]),
                    dist=F.softplus(reg_raw) * self.dist_scale, reg_raw=reg_raw,
                    qual=base["qual"] + self.box_alpha * (seen["qual"] - blank["qual"]),
                    frame_step=base["frame_step"], text_step=base["text_step"], video=base["video"],
                    update=seen["fg"] - blank["fg"])


def build_model(config):
    if config.get("kind") == "twostage":
        return TwoStage(config["exo_config"], config["evidence_config"])
    if config.get("kind") == "latefusion":
        return LateFusion(config["exo_config"], config["ego_config"], config.get("alpha", 1.0), config.get("box_alpha", 1.0))
    return EvidenceGrounder(**config)


def decode(output, times, duration, quality_power=1.0):
    ds, de = output["dist"][..., 0], output["dist"][..., 1]
    start = (times[None] - ds).clamp_min(0)
    end = (times[None] + de).clamp_max(float(duration))
    score = output["fg"].sigmoid() * output["qual"].sigmoid().pow(quality_power)
    return torch.stack((start, end), -1), score


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

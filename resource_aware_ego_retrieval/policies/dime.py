import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _GainPolicy(nn.Module):
    def __init__(self, feature_dim: int = 512, hidden_dim: int = 64,
                 use_query: bool = True, use_history: bool = True,
                 interactions: bool = False) -> None:
        super().__init__()
        if feature_dim <= 0 or hidden_dim < 2:
            raise ValueError("feature_dim must be positive and hidden_dim >= 2")
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.use_query = use_query
        self.use_history = use_history
        self.interactions = interactions
        self.query_projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                              nn.LayerNorm(hidden_dim))
        self.exo_projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                            nn.LayerNorm(hidden_dim))
        self.ego_projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                            nn.LayerNorm(hidden_dim))
        first_width = hidden_dim if interactions else round(1.5 * hidden_dim)
        input_width = (8 if interactions else 5) * hidden_dim + 8
        self.head = nn.Sequential(nn.Linear(input_width, first_width), nn.GELU(),
                                  nn.Linear(first_width, hidden_dim), nn.GELU(),
                                  nn.Linear(hidden_dim, 1))

    def score_actions(self, query: Tensor, exo: Tensor, received_ego: Tensor,
                      observed_mask: Tensor, interval_times: Tensor,
                      marginal_cost: Tensor,
                      remaining_budget) -> Tensor:
        if exo.ndim != 2 or exo.shape[1] != self.feature_dim:
            raise ValueError("exo must have shape [N, feature_dim]")
        n = exo.shape[0]
        if query.shape != (self.feature_dim,) or received_ego.shape != exo.shape:
            raise ValueError("query/received_ego shapes do not match exo")
        if observed_mask.shape != (n,) or interval_times.shape != (n, 2):
            raise ValueError("mask/times must have shapes [N] and [N, 2]")
        if marginal_cost.shape != (n,):
            raise ValueError("marginal_cost must have shape [N]")
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        mask = observed_mask.to(device=device, dtype=torch.bool)
        x = exo.to(device=device, dtype=dtype)
        raw_ego = received_ego.to(device=device, dtype=dtype)
        exposed = mask if self.use_history else torch.zeros_like(mask)
        ego = torch.where(exposed[:, None], raw_ego, torch.zeros_like(raw_ego))
        q = query.to(device=device, dtype=dtype)
        if not self.use_query:
            q = torch.zeros_like(q)
        times = interval_times.to(device=device, dtype=dtype)
        costs = marginal_cost.to(device=device, dtype=dtype)
        remaining = torch.as_tensor(remaining_budget, device=device, dtype=dtype)
        if remaining.numel() != 1:
            raise ValueError("remaining_budget must be scalar")
        remaining = remaining.reshape(())
        for name, value in (("exo", x), ("observed ego", ego), ("query", q),
                            ("times", times), ("costs", costs),
                            ("remaining budget", remaining)):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite")
        if bool((costs < 0).any()) or bool(remaining < 0):
            raise ValueError("costs and remaining budget must be nonnegative")
        if bool((times[:, 1] < times[:, 0]).any()):
            raise ValueError("action interval end must be >= start")
        if n == 0:
            return x.new_empty((0,))

        q = self.query_projection(F.normalize(q, dim=-1))
        x = self.exo_projection(F.normalize(x, dim=-1))
        e = self.ego_projection(F.normalize(ego, dim=-1))
        e = torch.where(exposed[:, None], e, torch.zeros_like(e))
        q_rows = q.expand(n, -1)
        if self.interactions and self.use_query:
            query_weights = torch.softmax((x * q_rows).sum(-1)
                                          / math.sqrt(self.hidden_dim), dim=0)
        else:
            query_weights = x.new_full((n,), 1.0 / n)
        context = (query_weights[:, None] * x).sum(0)
        history_weights = query_weights * exposed.to(dtype)
        history_weights = history_weights / history_weights.sum().clamp_min(1e-12)
        history = (history_weights[:, None] * e).sum(0)
        residual = (history_weights[:, None] * (x - e)).sum(0)
        history_rows = history.expand(n, -1)
        context_rows = context.expand(n, -1)

        time_scale = times[:, 1].max().clamp_min(1.0)
        cost_scale = costs.sum().clamp_min(1.0)
        scalars = torch.stack((times[:, 0] / time_scale,
                               times[:, 1] / time_scale,
                               (times[:, 1] - times[:, 0]) / time_scale,
                               mask.to(dtype), costs / cost_scale,
                               (remaining / cost_scale).expand(n),
                               mask.to(dtype).mean().expand(n),
                               (costs <= remaining).to(dtype)), dim=-1)
        components = [q_rows, x, e, history_rows, context_rows]
        if self.interactions:
            components += [q_rows * x, q_rows * history_rows,
                           residual.expand(n, -1)]
        components.append(scalars)
        return self.head(torch.cat(components, dim=-1)).squeeze(-1)

    def forward(self, query: Tensor, exo: Tensor, received_ego: Tensor,
                observed_mask: Tensor, interval_times: Tensor,
                marginal_cost: Tensor, remaining_budget) -> Tensor:
        return self.score_actions(query, exo, received_ego, observed_mask,
                                  interval_times, marginal_cost, remaining_budget)


class DIMEGainPolicy(_GainPolicy):
    def __init__(self, feature_dim: int = 512, hidden_dim: int = 64,
                 use_query: bool = True, use_history: bool = True) -> None:
        super().__init__(feature_dim, hidden_dim, use_query, use_history, False)


class QueryViewGainPolicy(_GainPolicy):
    def __init__(self, feature_dim: int = 512, hidden_dim: int = 64,
                 use_query: bool = True, use_history: bool = True) -> None:
        super().__init__(feature_dim, hidden_dim, use_query, use_history, True)


def gain_regression_loss(predicted_gain: Tensor, loss_before: Tensor,
                         loss_after: Tensor, reduction: str = "mean") -> Tensor:
    target = (loss_before - loss_after).detach()
    if target.shape != predicted_gain.shape:
        raise ValueError("gain prediction and loss-change target must share shape")
    return F.mse_loss(predicted_gain, target, reduction=reduction)


@torch.no_grad()
def select_action(gains: Tensor, marginal_cost: Tensor, observed_mask: Tensor,
                  remaining_budget, *, epsilon: float = 0.0,
                  allow_stop: bool = False,
                  generator: Optional[torch.Generator] = None) -> Optional[int]:
    if gains.ndim != 1 or marginal_cost.shape != gains.shape or observed_mask.shape != gains.shape:
        raise ValueError("gains, costs and mask must be one-dimensional with equal shapes")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    costs = marginal_cost.to(device=gains.device, dtype=torch.float64)
    mask = observed_mask.to(device=gains.device, dtype=torch.bool)
    remaining = torch.as_tensor(remaining_budget, device=gains.device, dtype=torch.float64)
    if remaining.numel() != 1 or not bool(torch.isfinite(remaining).all()) or bool(remaining < 0):
        raise ValueError("remaining budget must be a finite nonnegative scalar")
    if not bool(torch.isfinite(costs).all()) or bool((costs < 0).any()):
        raise ValueError("costs must be finite and nonnegative")
    if not bool(torch.isfinite(gains).all()):
        raise ValueError("gains must be finite")
    feasible = (~mask) & (costs <= remaining.reshape(()))
    indices = feasible.nonzero(as_tuple=False).flatten()
    if not len(indices):
        return None
    if epsilon > 0 and torch.rand((), generator=generator).item() < epsilon:
        choice = int(torch.randint(len(indices), (), generator=generator))
        return int(indices[choice])
    if allow_stop and bool(gains[indices].max() <= 0):
        return None
    ratios = gains[indices] / costs[indices].clamp_min(1e-12)
    return int(indices[ratios.argmax()])


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

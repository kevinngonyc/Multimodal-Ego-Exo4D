from contextlib import contextmanager
import math
import threading
import weakref

import numpy as np
import torch
from torch.nn import functional as F

from .dime import select_action


def _broker_class():
    from ..data.media import FastMediaBroker
    return FastMediaBroker


def _random(rng) -> float:
    if isinstance(rng, torch.Generator):
        return float(torch.rand((), generator=rng))
    return float(rng.random())


def _integer(rng, count: int) -> int:
    if isinstance(rng, torch.Generator):
        return int(torch.randint(count, (), generator=rng))
    if hasattr(rng, "integers"):
        return int(rng.integers(count))
    if hasattr(rng, "randrange"):
        return int(rng.randrange(count))
    return int(rng.randint(count))


def _query_vector(query):
    return query["query"] if isinstance(query, dict) else query


def _unit_observed(unit: dict, available: np.ndarray, selected: set, index: int) -> bool:
    frames = unit["frame_indices"]
    return bool(available[frames].all()) if len(frames) else index in selected


def action_state(take: dict, query, broker, device="cpu") -> dict:
    if not broker.index_active:
        broker.feasible_actions()
    if not broker.index_active:
        raise ValueError("Policy action metadata requires an affordable paid index")
    units = broker.record["units"]
    available = np.asarray(broker.available_frame_mask(), dtype=bool)
    if available.shape != (len(take["exo"]),):
        raise ValueError("Broker frame mask does not align with feature timeline")
    if take["ego"].shape != take["exo"].shape:
        raise ValueError("Paired ego/exo features must share shape")
    selected = set(broker.selected_actions)
    dim = take["exo"].shape[-1]
    exo_rows, ego_rows, observed_rows = [], [], []
    for index, unit in enumerate(units):
        frames = torch.as_tensor(unit["frame_indices"], dtype=torch.long)
        observed = (_unit_observed(unit, available, selected, index)
                    or broker.marginal_cost(index) == 0)
        observed_rows.append(observed)
        if len(frames):
            exo_rows.append(take["exo"][frames].mean(0))
        else:
            exo_rows.append(torch.zeros(dim, dtype=take["exo"].dtype))
        if observed and len(frames):
            ego_rows.append(take["ego"][frames].mean(0))
        else:
            ego_rows.append(torch.zeros(dim, dtype=take["ego"].dtype))
    exo = torch.stack(exo_rows) if units else torch.empty((0, dim))
    ego = torch.stack(ego_rows) if units else torch.empty((0, dim))
    return dict(query=_query_vector(query).to(device), exo=exo.to(device),
                received_ego=ego.to(device),
                observed_mask=torch.tensor(observed_rows, dtype=torch.bool, device=device),
                interval_times=torch.tensor([[unit["start_sec"], unit["end_sec"]]
                                             for unit in units], dtype=torch.float32,
                                            device=device).reshape(-1, 2),
                marginal_cost=torch.tensor([broker.marginal_cost(i) for i in range(len(units))],
                                           dtype=torch.int64, device=device),
                remaining_budget=broker.remaining_bytes)


class AcquisitionStateCache:
    def __init__(self, take, query, broker, device="cpu"):
        if not broker.index_active:
            broker.feasible_actions()
        if not broker.index_active:
            raise ValueError("Policy action metadata requires an affordable paid index")
        if take["ego"].shape != take["exo"].shape:
            raise ValueError("Paired ego/exo features must share shape")
        available = np.asarray(broker.available_frame_mask(), dtype=bool)
        if available.shape != (len(take["exo"]),):
            raise ValueError("Broker frame mask does not align with feature timeline")
        self.broker = weakref.ref(broker)
        self.take, self.query_object = take, query
        self.device = torch.device(device)
        self.units = broker.record["units"]
        self.frames = [torch.as_tensor(unit["frame_indices"], dtype=torch.long) for unit in self.units]
        dim = take["exo"].shape[-1]
        rows = [take["exo"][frames].mean(0) if len(frames) else torch.zeros(dim, dtype=take["exo"].dtype)
                for frames in self.frames]
        self.exo = (torch.stack(rows) if rows else torch.empty((0, dim))).to(self.device)
        self.query = _query_vector(query).to(self.device)
        self.times = torch.tensor([[unit["start_sec"], unit["end_sec"]] for unit in self.units],
                                  dtype=torch.float32, device=self.device).reshape(-1, 2)
        self.ego = torch.zeros((len(self.units), dim), dtype=take["ego"].dtype if self.units else torch.float32,
                               device=self.device)
        self.observed = np.zeros(len(self.units), dtype=bool)
        self.previous_available = available.copy()
        self.ego_mean_count = 0
        self.exo_mean_count = sum(bool(len(frames)) for frames in self.frames)

    def state(self, take=None, query=None, broker=None, device=None):
        owner = self.broker()
        if owner is None:
            raise ValueError("The owning broker no longer exists")
        if broker is not None and broker is not owner:
            raise ValueError("Cache cannot be reused by another broker or clone")
        if take is not None and take is not self.take:
            raise ValueError("Cache cannot be reused by another take")
        if query is not None and query is not self.query_object:
            raise ValueError("Cache cannot be reused by another query")
        if device is not None and torch.device(device) != self.device:
            raise ValueError("Cache cannot change devices within a trajectory")
        if not owner.index_active:
            raise ValueError("Paid index cannot disappear from a cached trajectory")
        available = np.asarray(owner.available_frame_mask(), dtype=bool)
        if available.shape != self.previous_available.shape or np.any(self.previous_available & ~available):
            raise ValueError("Cached trajectory cannot lose received frames")
        selected = set(owner.selected_actions)
        costs = [owner.marginal_cost(i) for i in range(len(self.units))]
        observed = np.asarray([_unit_observed(unit, available, selected, i) or costs[i] == 0
                               for i, unit in enumerate(self.units)], dtype=bool)
        if np.any(self.observed & ~observed):
            raise ValueError("Cached trajectory cannot lose observed units")
        newly_observed = np.flatnonzero(observed & ~self.observed)
        updates, indices = [], []
        for index in newly_observed:
            frames = self.frames[int(index)]
            if not len(frames):
                continue
            if not bool(available[self.units[int(index)]["frame_indices"]].all()):
                raise ValueError("Observed unit contains unreceived ego frames")
            updates.append(self.take["ego"][frames].mean(0))
            indices.append(int(index))
        if indices:
            self.ego[indices] = torch.stack(updates).to(self.device)
            self.ego_mean_count += len(indices)
        self.observed = observed.copy()
        self.previous_available = available.copy()
        return dict(query=self.query, exo=self.exo.clone(), received_ego=self.ego.clone(),
                    observed_mask=torch.tensor(observed, dtype=torch.bool, device=self.device),
                    interval_times=self.times.clone(),
                    marginal_cost=torch.tensor(costs, dtype=torch.int64, device=self.device),
                    remaining_budget=owner.remaining_bytes)


_PATCH_LOCK = threading.RLock()


@contextmanager
def cached_action_states():
    with _PATCH_LOCK:
        original = globals()["action_state"]
        owner_thread = threading.get_ident()
        caches = weakref.WeakKeyDictionary()

        def dispatch(take, query, broker, device="cpu"):
            if threading.get_ident() != owner_thread:
                return original(take, query, broker, device)
            cache = caches.get(broker)
            if cache is None:
                cache = AcquisitionStateCache(take, query, broker, device)
                caches[broker] = cache
            return cache.state(take, query, broker, device)

        globals()["action_state"] = dispatch
        try:
            yield caches
        finally:
            globals()["action_state"] = original


def _observed_units(broker) -> np.ndarray:
    available = np.asarray(broker.available_frame_mask(), dtype=bool)
    selected = set(broker.selected_actions)
    return np.asarray([_unit_observed(unit, available, selected, i) or broker.marginal_cost(i) == 0
                       for i, unit in enumerate(broker.record["units"])], dtype=bool)


def run_acquisition(take: dict, query, record: dict, fraction: float,
                    policy="random", rng=None, *, stop_fraction: float = 1.0,
                    allow_stop: bool = False, epsilon: float = 0.0,
                    cache_state: bool = True):
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    if not math.isfinite(stop_fraction) or not 0 <= stop_fraction <= 1:
        raise ValueError("stop_fraction must lie in [0, 1]")
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")
    rng = np.random.default_rng(0) if rng is None else rng
    budget = math.floor(float(fraction) * int(record["full_cost"]))
    broker = _broker_class()(record, budget_bytes=budget)
    prefix_target = budget * stop_fraction
    feasible = broker.feasible_actions()
    if not feasible or broker.spent_bytes >= prefix_target:
        return broker
    units = record["units"]
    centers = np.asarray([(unit["start_sec"] + unit["end_sec"]) / 2 for unit in units])
    contiguous_anchor = _integer(rng, len(units)) if policy == "contiguous" else None
    relevance = None
    if isinstance(policy, str) and policy == "relevance":
        state = action_state(take, query, broker, "cpu")
        relevance = (F.normalize(state["exo"], dim=-1)
                     * F.normalize(state["query"], dim=-1)).sum(-1).numpy()
    if isinstance(policy, str) and policy not in {"random", "uniform", "relevance", "contiguous"}:
        raise ValueError(f"Unknown acquisition policy: {policy}")
    state_cache = None

    while feasible and broker.spent_bytes < prefix_target:
        already_observed = _observed_units(broker)
        feasible = [i for i in feasible if not already_observed[i]]
        if not feasible:
            break
        if not isinstance(policy, str):
            if epsilon > 0 and _random(rng) < epsilon:
                action = feasible[_integer(rng, len(feasible))]
            else:
                device = next(policy.parameters()).device
                with torch.no_grad():
                    if cache_state:
                        if state_cache is None:
                            state_cache = AcquisitionStateCache(take, query, broker, device)
                        state = state_cache.state()
                    else:
                        state = action_state(take, query, broker, device)
                    gains = policy.score_actions(**state)
                    forbidden = torch.ones_like(state["observed_mask"])
                    forbidden[feasible] = False
                    action = select_action(gains, state["marginal_cost"],
                                           state["observed_mask"] | forbidden,
                                           state["remaining_budget"], allow_stop=allow_stop)
            if action is None:
                break
        elif policy == "random":
            action = feasible[_integer(rng, len(feasible))]
        elif policy == "relevance":
            action = max(feasible, key=lambda i: (float(relevance[i]), -i))
        elif policy == "contiguous":
            action = min(feasible, key=lambda i: (abs(centers[i] - centers[contiguous_anchor]), i))
        else:
            observed_indices = np.flatnonzero(already_observed)
            if not len(observed_indices):
                midpoint = (float(centers.min()) + float(centers.max())) / 2
                action = min(feasible, key=lambda i: (abs(centers[i] - midpoint), i))
            else:
                action = max(feasible, key=lambda i: (float(np.abs(centers[i] - centers[observed_indices]).min()), -i))
        before = broker.spent_bytes
        broker.acquire(int(action))
        if broker.spent_bytes <= before:
            raise RuntimeError("Acquisition must make positive byte-cost progress")
        feasible = broker.feasible_actions()
    return broker


def sample_history(take: dict, query, record: dict, rng=None, *,
                   final_fraction=None, policy=None, stop_fraction=None):
    rng = np.random.default_rng(0) if rng is None else rng
    if final_fraction is None:
        final_fraction = 1.0 if _random(rng) < 0.1 else 0.5
    if policy is None:
        policy = ("random", "uniform", "relevance", "contiguous")[_integer(rng, 4)]
    if stop_fraction is None:
        stop_fraction = 0.0 if _random(rng) < 0.15 else _random(rng)
    return run_acquisition(take, query, record, final_fraction, policy, rng,
                           stop_fraction=stop_fraction)


def acquire_clone(broker, action: int):
    clone = broker.clone()
    clone.acquire(int(action))
    return clone


def full_reference_mask(take: dict) -> np.ndarray:
    return np.ones(len(take["exo"]), dtype=bool)

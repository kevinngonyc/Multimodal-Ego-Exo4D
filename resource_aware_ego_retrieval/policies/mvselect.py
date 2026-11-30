import copy
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.media import FastMediaBroker
from ..evaluation.metrics import evaluate_episode
from ..models.batch import grounding_loss, make_batch
from .acquisition import AcquisitionStateCache
from .rollout import (
    balanced_episodes,
    broker_costs,
    episodes_for,
    evaluate_plans,
    log,
    plans_for,
    runtime_sources,
    write_json,
)
from .train_dime import TRAIN_CAPS, _rng

REVISION = "beece4b1c0b6079d2a8ddd98fc5365bce896823b"


def setup_args(feat, init_prob, keep_cams=None):
    b, n, _, _, _ = feat.shape
    if isinstance(init_prob, int):
        init_prob = F.one_hot(torch.tensor(init_prob).repeat(b), num_classes=n)
    elif isinstance(init_prob, np.ndarray):
        init_prob = F.one_hot(torch.tensor(init_prob), num_classes=n)
    init_prob = init_prob.bool().to(feat.device)
    if keep_cams is None:
        keep_cams = torch.ones([b, n], dtype=torch.bool)
    keep_cams = keep_cams.to(feat.device)
    cam_candidate = ~init_prob & keep_cams
    return init_prob, keep_cams, cam_candidate


def aggregate_feat(feat, selection, aggregation="mean"):
    if selection is None:
        return feat.mean(dim=1) if aggregation == "mean" else feat.max(dim=1)[0]
    selection = selection.bool().to(feat.device)
    overall_feat = feat * selection[:, :, None, None, None]
    if aggregation == "mean":
        return overall_feat.sum(dim=1) / (selection.sum(dim=1).view(-1, 1, 1, 1) + 1e-8)
    if aggregation == "max":
        return overall_feat.max(dim=1)[0]
    raise ValueError(f"Unsupported aggregation: {aggregation}")


class CamSelect(nn.Module):
    def __init__(self, num_cam, hidden_dim, kernel_size=1, aggregation="max"):
        super().__init__()
        self.aggregation = aggregation
        if kernel_size == 1:
            stride, padding = 1, 0
        elif kernel_size == 3:
            stride, padding = 2, 1
        else:
            raise ValueError(f"Unsupported kernel_size: {kernel_size}")
        self.feat_branch = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding), nn.ReLU())
        self.cam_emb = nn.Parameter(F.normalize(torch.randn([num_cam, hidden_dim]), p=2, dim=1))
        self.emb_branch = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.action_head = nn.Linear(hidden_dim, num_cam)
        self.action_head.weight.data.fill_(0)
        self.action_head.bias.data.fill_(0)
        self.value_head = nn.Linear(hidden_dim, num_cam)
        self.value_head.weight.data.fill_(0)
        self.value_head.bias.data.fill_(0)

    def forward(self, feat, init_prob, keep_cams=None, eps_thres=0.0):
        b, n, _, _, _ = feat.shape
        init_prob, _, cam_candidate = setup_args(feat, init_prob, keep_cams)
        init_feat = aggregate_feat(feat, init_prob, self.aggregation)
        cam_emb = self.emb_branch(init_prob.float() @ self.cam_emb)
        cam_feat = self.feat_branch(init_feat).amax(dim=[2, 3])
        action_value = self.value_head(cam_emb + cam_feat)
        if random.random() > eps_thres:
            action = torch.argmax(action_value + (cam_candidate.float() - 1) * 1e3, dim=-1)
        else:
            action = torch.randint(n, [b], device=feat.device)
        action = F.one_hot(action, num_classes=n).bool()
        overall_feat = aggregate_feat(feat, init_prob + action, self.aggregation)
        return overall_feat, (torch.zeros([b], device=feat.device), action_value,
                              action, torch.zeros([b], device=feat.device))


def update_ema_variables(model, ema_model, alpha=0.99):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data = ema_param.data * alpha + param.data * (1 - alpha)
    target_mod = model.module if hasattr(model, "module") else model
    for ema_bn, bn in zip(ema_model.modules(), target_mod.modules()):
        if isinstance(bn, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            ema_bn.running_mean = ema_bn.running_mean * alpha + bn.running_mean * (1 - alpha)
            ema_bn.running_var = ema_bn.running_var * alpha + bn.running_var * (1 - alpha)


def get_eps_thres(epoch, total_epochs, eps_start=0.9, eps_end=0.05):
    return eps_end + (eps_start - eps_end) * (np.cos(epoch / total_epochs * np.pi) + 1) / 2


class MVSelectPolicy(nn.Module):
    def __init__(self, feature_dim=512, hidden_dim=128, max_actions=128):
        super().__init__()
        self.config = dict(feature_dim=feature_dim, hidden_dim=hidden_dim, max_actions=max_actions)
        self.max_actions = max_actions
        self.feature_dim = feature_dim
        self.exo_projection = nn.Linear(feature_dim, hidden_dim)
        self.query_projection = nn.Linear(feature_dim, hidden_dim)
        self.ego_projection = nn.Linear(feature_dim, hidden_dim)
        self.metadata_projection = nn.Linear(4 * max_actions + 2, hidden_dim)
        self.selector = CamSelect(max_actions + 1, hidden_dim, aggregation="max")
        self.selector.action_head.requires_grad_(False)

    def official_inputs(self, query, exo, received_ego, observed_mask,
                        interval_times, marginal_cost, remaining_budget):
        device = self.exo_projection.weight.device
        dtype = self.exo_projection.weight.dtype
        n = len(exo)
        if exo.shape != (n, self.feature_dim) or received_ego.shape != exo.shape:
            raise ValueError("Invalid observation shape")
        if not 0 < n <= self.max_actions:
            raise ValueError("Native action count exceeds fixed MVSelect capacity")
        if query.shape != (self.feature_dim,) or observed_mask.shape != (n,):
            raise ValueError("Invalid query/mask shape")
        if interval_times.shape != (n, 2) or marginal_cost.shape != (n,):
            raise ValueError("Invalid metadata shape")
        mask = observed_mask.to(device=device, dtype=torch.bool)
        exo, query = exo.to(device=device, dtype=dtype), query.to(device=device, dtype=dtype)
        ego = received_ego.to(device=device, dtype=dtype)
        ego = torch.where(mask[:, None], ego, torch.zeros_like(ego))
        times = interval_times.to(device=device, dtype=dtype)
        costs = marginal_cost.to(device=device, dtype=torch.float64)
        remaining = torch.as_tensor(remaining_budget, device=device, dtype=torch.float64)
        if remaining.numel() != 1:
            raise ValueError("Budget must be scalar")
        for value in (exo, query, ego, times, costs, remaining):
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite permitted state")
        if bool((costs < 0).any()) or bool(remaining < 0) or bool((times[:, 1] < times[:, 0]).any()):
            raise ValueError("Invalid cost, budget, or interval")
        scale = times[:, 1].max().clamp_min(1)
        byte_scale = costs.sum().clamp_min(1)
        metadata = torch.cat((times / scale, (costs / byte_scale).to(dtype)[:, None],
                              torch.ones(n, 1, device=device, dtype=dtype)), dim=1)
        metadata = F.pad(metadata, (0, 0, 0, self.max_actions - n)).flatten()
        metadata = torch.cat((metadata, (remaining / byte_scale).to(dtype).reshape(1),
                              mask.to(dtype).mean().reshape(1)))
        prior = F.relu(self.exo_projection(F.normalize(exo, dim=-1))).amax(0)
        prior = F.relu(prior + self.query_projection(F.normalize(query, dim=-1))
                       + self.metadata_projection(metadata))
        acquired = F.relu(self.ego_projection(F.normalize(ego, dim=-1)))
        acquired = torch.where(mask[:, None], acquired, torch.zeros_like(acquired))
        acquired = F.pad(acquired, (0, 0, 0, self.max_actions - n))
        feat = torch.cat((prior[None], acquired), dim=0)[None, :, :, None, None]
        selected = torch.cat((torch.ones(1, dtype=torch.bool, device=device),
                              F.pad(mask, (0, self.max_actions - n))))[None]
        legal = (~mask) & (costs <= remaining)
        keep = torch.cat((torch.ones(1, dtype=torch.bool, device=device),
                          F.pad(mask | legal, (0, self.max_actions - n))))[None]
        return feat, selected, keep

    def q_values(self, **state):
        _, (_, values, _, _) = self.selector(*self.official_inputs(**state), eps_thres=0.0)
        return values[0, 1:len(state["exo"]) + 1]

    def score_actions(self, **state):
        return self.q_values(**state).double() * state["marginal_cost"].to(
            device=self.exo_projection.weight.device, dtype=torch.float64).clamp_min(1)


def choose_action(values, feasible, rng, epsilon=0.0):
    if not feasible:
        return None
    if not 0 <= epsilon <= 1 or not bool(torch.isfinite(values).all()):
        raise ValueError("Invalid epsilon or Q values")
    if rng.random() < epsilon:
        return int(feasible[int(rng.integers(len(feasible)))])
    indices = torch.as_tensor(feasible, dtype=torch.long, device=values.device)
    return int(indices[values[indices].argmax()])


def td_target(reward, next_values, feasible, gamma=0.99):
    reward = torch.as_tensor(reward, device=next_values.device, dtype=next_values.dtype)
    if not feasible:
        return reward.detach()
    indices = torch.as_tensor(feasible, device=next_values.device, dtype=torch.long)
    return (reward + gamma * next_values[indices].max()).detach()


def sources():
    return dict(core=runtime_sources())


def legal_actions(broker, state):
    mask = state["observed_mask"].detach().cpu().numpy()
    return [int(i) for i in broker.feasible_actions() if not mask[i]]


def terminal_result(receiver, take, query, mask, device, joint=False):
    receiver.eval()
    batch, targets = make_batch([(take, query)], [mask], device)
    with torch.set_grad_enabled(joint):
        prediction = receiver(**batch)
        loss = grounding_loss(prediction, targets, batch["duration"])
    boxes = prediction["intervals"][0, :len(take["times"])].detach().cpu().numpy()
    scores = prediction["logits"][0, :len(take["times"])].detach().cpu().numpy()
    valid = boxes[:, 1] > boxes[:, 0]
    reward = evaluate_episode(boxes[valid], scores[valid], targets[0],
                              nms_threshold=0.5)["mAP"]
    if not math.isfinite(reward) or not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite terminal reward or grounding loss")
    return reward, loss


def rollout(policy, target, receiver, take, query, record, fraction, rng, device,
            epsilon, gamma=0.99, joint=False):
    broker = FastMediaBroker(record, math.floor(fraction * int(record["full_cost"])))
    if not broker.feasible_actions():
        return None
    cache = AcquisitionStateCache(take, query, broker, device)
    state = cache.state()
    feasible = legal_actions(broker, state)
    predicted, targets = [], []
    while feasible:
        values = policy.q_values(**state)
        action = choose_action(values.detach(), feasible, rng, epsilon)
        predicted.append(values[action])
        before = broker.spent_bytes
        broker.acquire(action)
        if not before < broker.spent_bytes <= broker.budget_bytes:
            raise RuntimeError("Illegal byte accounting")
        state = cache.state()
        feasible = legal_actions(broker, state)
        if feasible:
            with torch.no_grad():
                next_values = target.q_values(**state)
                targets.append(td_target(0.0, next_values, feasible, gamma))
        else:
            reward, receiver_loss = terminal_result(receiver, take, query,
                                                    broker.available_frame_mask(), device, joint)
            targets.append(values.new_tensor(reward))
    if not predicted:
        return None
    td_loss = F.smooth_l1_loss(torch.stack(predicted), torch.stack(targets).detach())
    return dict(td_loss=td_loss, receiver_loss=receiver_loss, reward=reward,
                transitions=len(predicted), terminal_receiver_evaluations=1,
                **broker_costs(broker, record))


def fit(data, media, receiver, args, provenance):
    train, dev = episodes_for(data, "train"), episodes_for(data, "dev")
    policy = MVSelectPolicy(max_actions=args.max_actions).to(args.device)
    target = copy.deepcopy(policy).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    receiver_optimizer = (torch.optim.Adam(receiver.parameters(), lr=args.receiver_lr,
                          weight_decay=1e-4) if args.joint else None)
    output = Path(args.output)
    controls = plans_for(dev, media, {"uniform": "uniform", "relevance": "relevance"}, args.seed)
    control_result = evaluate_plans(receiver, controls, args.device, args.eval_batch_size)
    best, best_epoch, stale, history = -math.inf, -1, 0, []
    started = time.monotonic()
    log("mvselect_start", parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),
        official_revision=REVISION, reward="terminal_episode_mAP", joint=args.joint)
    for epoch in range(args.epochs + 1):
        epoch_start = time.monotonic()
        epsilon = float(get_eps_thres(epoch, max(args.epochs, 1)))
        losses, task_losses, rewards = [], [], []
        counts = dict(sampled_episodes=0, updated_episodes=0, transitions=0,
                      terminal_receiver_evaluations=0, skipped_no_action=0)
        if epoch:
            policy.train()
            sampled = balanced_episodes(train, args.episodes,
                                        _rng(args.seed, epoch, 0, "mvselect_episodes"))
            for index, (take, query) in enumerate(sampled):
                rng = _rng(args.seed, epoch, index, "mvselect_rollout")
                fraction = TRAIN_CAPS[int(rng.integers(len(TRAIN_CAPS)))]
                counts["sampled_episodes"] += 1
                result = rollout(policy, target, receiver, take, query, media[take["take_uid"]],
                                 fraction, rng, args.device, epsilon, args.gamma, args.joint)
                if result is None:
                    counts["skipped_no_action"] += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                result["td_loss"].backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                if args.joint:
                    receiver_optimizer.zero_grad(set_to_none=True)
                    result["receiver_loss"].backward()
                    torch.nn.utils.clip_grad_norm_(receiver.parameters(), 1.0)
                    receiver_optimizer.step()
                update_ema_variables(policy, target, alpha=0.99)
                counts["updated_episodes"] += 1
                counts["transitions"] += result["transitions"]
                counts["terminal_receiver_evaluations"] += 1
                losses.append(float(result["td_loss"].detach()))
                task_losses.append(float(result["receiver_loss"].detach()))
                rewards.append(result["reward"])
        training_seconds = time.monotonic() - epoch_start
        row = dict(epoch=epoch, epsilon=epsilon, **counts, training_seconds=training_seconds,
                   td_loss=float(np.mean(losses)) if losses else None,
                   task_loss=float(np.mean(task_losses)) if task_losses else None,
                   terminal_reward=float(np.mean(rewards)) if rewards else None)
        if epoch == 0 or epoch % args.eval_every == 0 or epoch == args.epochs:
            evaluation_start = time.monotonic()
            policy.eval()
            plans = plans_for(dev, media, {"mvselect": policy}, args.seed)
            result, rows = evaluate_plans(receiver, plans, args.device, args.eval_batch_size)
            if args.joint:
                control_result = evaluate_plans(receiver, controls, args.device, args.eval_batch_size)
            controls_summary, controls_rows = control_result
            result["summaries"].update(controls_summary["summaries"])
            result["auc"].update(controls_summary["auc"])
            rows.update(controls_rows)
            score = result["auc"]["mvselect"]
            result["selection_score"], result["selection_policy"] = score, "mvselect"
            row.update(selection_score=score, auc=result["auc"],
                       evaluation_seconds=time.monotonic() - evaluation_start)
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                checkpoint = dict(policy=policy.state_dict(), policy_config=policy.config,
                                  receiver=receiver.state_dict() if args.joint else None,
                                  receiver_config=receiver.config, provenance=provenance,
                                  args=vars(args), epoch=epoch, selection_score=score)
                temporary = output / "policy.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(output / "policy.pt")
                write_json(output / "dev.json", dict(**result, rows=rows, epoch=epoch,
                                                      provenance=provenance))
            else:
                stale += 1
        row["seconds"] = time.monotonic() - epoch_start
        history.append(row)
        write_json(output / "history.json", dict(history=history, best_epoch=best_epoch,
                   best_score=best, elapsed_seconds=time.monotonic() - started))
        log("mvselect_epoch", **row)
        if stale >= args.patience:
            break
    if getattr(args, "timing_pilot", False):
        training = [r["training_seconds"] / r["sampled_episodes"] for r in history
                    if r["sampled_episodes"]]
        evaluations = [r["evaluation_seconds"] for r in history if "evaluation_seconds" in r]
        estimate = 1.5 * (max(training) * 30 * 1024 + max(evaluations) * 16)
        write_json(output / "timing_gate.json", dict(estimated_full_seconds=estimate,
                   allowance_seconds=7 * 3600, passed=estimate < 7 * 3600))
        if estimate >= 7 * 3600:
            raise RuntimeError("Timing pilot exceeds full-run allowance")

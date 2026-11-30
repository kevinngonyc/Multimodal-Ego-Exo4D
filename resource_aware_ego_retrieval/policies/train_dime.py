import copy
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from ..models.batch import grounding_loss, make_batch
from .acquisition import action_state, acquire_clone, run_acquisition, sample_history
from .dime import DIMEGainPolicy, QueryViewGainPolicy, gain_regression_loss, parameter_count
from .rollout import (
    balanced_episodes,
    episodes_for,
    evaluate_plans,
    log,
    plans_for,
    runtime_sources,
    save_checkpoint,
    seed_all,
    sha,
    training_mask,
    write_json,
)

POLICY_TYPES = {"dime": DIMEGainPolicy, "query_view": QueryViewGainPolicy}
TRAIN_CAPS = (0.0625, 0.125, 0.25, 0.5, 1.0)


def _rng(seed, epoch, index, stream):
    digest = hashlib.sha256(f"{seed}:{epoch}:{index}:{stream}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def epsilon_for_epoch(epoch, maximum_epochs):
    return 0.5 * max(0.0, 1.0 - (epoch - 1) / max(maximum_epochs - 1, 1))


def sample_policy_history(take, query, record, policy, *, seed, epoch, index, epsilon):
    rng = _rng(seed, epoch, index, "history")
    final_fraction = TRAIN_CAPS[int(rng.integers(len(TRAIN_CAPS)))]
    stop_fraction = 0.0 if rng.random() < 0.15 else float(rng.random())
    if rng.random() < 0.5:
        broker = sample_history(take, query, record, rng, final_fraction=final_fraction,
                                stop_fraction=stop_fraction)
        return broker, "heuristic", final_fraction
    broker = run_acquisition(take, query, record, final_fraction, policy=policy,
                             rng=rng, stop_fraction=stop_fraction, epsilon=epsilon)
    return broker, "own_policy", final_fraction


def feasible_unseen_actions(broker, state):
    observed = state["observed_mask"].detach().cpu().numpy()
    return [int(index) for index in broker.feasible_actions() if not observed[index]]


def counterfactual_losses(receiver, take, query, broker, actions, device, *, joint=False,
                          replay_mask=None):
    if not actions:
        raise ValueError("A counterfactual batch requires at least one action")
    masks = [np.asarray(broker.available_frame_mask(), dtype=bool).copy()]
    for action in actions:
        masks.append(np.asarray(acquire_clone(broker, int(action)).available_frame_mask(), dtype=bool).copy())
    if replay_mask is not None:
        masks.append(np.asarray(replay_mask, dtype=bool).copy())
    receiver.eval()
    batch, targets = make_batch([(take, query)] * len(masks), masks, device)
    with torch.set_grad_enabled(joint):
        prediction = receiver(**batch)
        losses = grounding_loss(prediction, targets, batch["duration"], reduction="none")
    if not torch.isfinite(losses).all():
        raise RuntimeError("Non-finite counterfactual grounding loss")
    before, after = losses[0], losses[1:1 + len(actions)]
    receiver_loss = None
    if joint:
        trajectory_loss = losses[:1 + len(actions)].mean()
        receiver_loss = trajectory_loss if replay_mask is None else 0.5 * trajectory_loss + 0.5 * losses[-1]
    return before.expand_as(after), after, receiver_loss


def _receiver_fingerprint(receiver):
    digest = hashlib.sha256()
    for name, tensor in sorted(receiver.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _provenance(args, receiver, joint):
    checkpoint = Path(args.receiver_checkpoint or (Path(args.output) / "receiver.pt"))
    return dict(adaptation="Variable-native-media-action signed grounding-loss gain regression",
                objective_is_certified_cmi=False,
                evaluation_scope="train/development only; no final evaluation data",
                candidate_universe="all native-media actions from each full take",
                counterfactual_actions_per_state=4,
                history_mixture={"heuristic_prefix": 0.5, "own_policy_epsilon_prefix": 0.5},
                counterfactual_dropout=False,
                joint_receiver_updates=joint,
                joint_replay_grounding_weight=0.5 if joint else 0.0,
                receiver_initial_state_sha256=_receiver_fingerprint(receiver),
                receiver_checkpoint=str(checkpoint) if checkpoint.exists() else None,
                receiver_checkpoint_sha256=sha(checkpoint) if checkpoint.exists() else None,
                manifest_sha256=sha(args.manifest) if getattr(args, "manifest", None) and Path(args.manifest).exists() else None,
                media_sha256=sha(args.media) if getattr(args, "media", None) and Path(args.media).exists() else None,
                source_sha256=runtime_sources())


def _checkpoint(path, policy, receiver, args, epoch, score, provenance, joint):
    payload = dict(policy_state_dict=policy.state_dict(), policy_class=type(policy).__name__,
                   policy_config=dict(feature_dim=policy.feature_dim, hidden_dim=policy.hidden_dim,
                                      use_query=policy.use_query, use_history=policy.use_history),
                   receiver_config=receiver.config, epoch=epoch, selection_score=float(score),
                   seed=args.seed, joint=joint, provenance=provenance, args=vars(args))
    if joint:
        payload["receiver_state_dict"] = receiver.state_dict()
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _combine_evaluation(own, own_rows, controls, control_rows, name):
    result = dict(own)
    result["summaries"] = {**controls["summaries"], **own["summaries"]}
    result["auc"] = {**controls["auc"], **own["auc"]}
    result["selection_score"] = own["auc"][name]
    result["selection_policy"] = name
    result["control_evaluation_seconds"] = controls["evaluation_seconds"]
    return result, {**control_rows, **own_rows}


def fit_policies(data, media, receiver, args, joint=False):
    if any(take["split"] not in {"train", "dev"} for take in data.values()):
        raise ValueError("Policy training accepts train/development takes only")
    train, dev = episodes_for(data, "train"), episodes_for(data, "dev")
    if not train or not dev:
        raise ValueError("Both training and development episodes are required")
    maximum_epochs = args.joint_epochs if joint else args.policy_epochs
    if maximum_epochs < 0 or args.policy_episodes <= 0 or args.eval_every <= 0 or args.patience <= 0:
        raise ValueError("Invalid epoch, sampling, evaluation or patience settings")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(args, receiver, joint)
    controls_plans = plans_for(dev, media, {"random": "random", "uniform": "uniform", "relevance": "relevance"},
                               args.seed, include_full=True)
    frozen_controls = None
    if not joint:
        frozen_controls = evaluate_plans(receiver, controls_plans, args.device, args.eval_batch_size)
    outcomes = {}
    for name, policy_type in POLICY_TYPES.items():
        seed_all(args.seed)
        current_receiver = copy.deepcopy(receiver).to(args.device).eval()
        policy = policy_type(feature_dim=current_receiver.config["feature_dim"]).to(args.device)
        policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-3)
        policy_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(policy_optimizer, mode="max", factor=0.5, patience=3)
        receiver_optimizer = torch.optim.AdamW(current_receiver.parameters(), lr=args.lr, weight_decay=1e-3) if joint else None
        receiver_scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(receiver_optimizer, mode="max", factor=0.5, patience=3)
                              if joint else None)
        prefix = ("joint_" if joint else "") + name
        checkpoint_path = output / f"{prefix}_policy.pt"
        history, stale, best_epoch, best = [], 0, -1, -math.inf
        started = time.monotonic()
        log("policy_start", policy=name, joint=joint, parameters=parameter_count(policy),
            maximum_epochs=maximum_epochs, episodes_per_epoch=args.policy_episodes)
        for epoch in range(maximum_epochs + 1):
            epoch_start = time.monotonic()
            epsilon = epsilon_for_epoch(epoch, maximum_epochs) if epoch else 0.5
            losses, receiver_losses, gains = [], [], []
            counts = dict(sampled_episodes=0, updated_states=0, counterfactual_actions=0,
                          skipped_no_action=0, heuristic_histories=0, own_policy_histories=0)
            if epoch:
                policy.train()
                sampled = balanced_episodes(train, args.policy_episodes, _rng(args.seed, epoch, 0, "episodes"))
                for index, (take, query) in enumerate(sampled):
                    counts["sampled_episodes"] += 1
                    record = media[take["take_uid"]]
                    broker, history_kind, _ = sample_policy_history(take, query, record, policy,
                                                                    seed=args.seed, epoch=epoch, index=index, epsilon=epsilon)
                    counts[f"{history_kind}_histories"] += 1
                    if not broker.feasible_actions():
                        counts["skipped_no_action"] += 1
                        continue
                    state = action_state(take, query, broker, args.device)
                    feasible = feasible_unseen_actions(broker, state)
                    if not feasible:
                        counts["skipped_no_action"] += 1
                        continue
                    candidate_rng = _rng(args.seed, epoch, index, "counterfactuals")
                    actions = candidate_rng.choice(feasible, size=min(4, len(feasible)), replace=False).tolist()
                    replay = training_mask(take, query, record, _rng(args.seed, epoch, index, "replay")) if joint else None
                    before, after, receiver_loss = counterfactual_losses(current_receiver, take, query, broker,
                                                                         actions, args.device, joint=joint, replay_mask=replay)
                    predicted = policy.score_actions(**state)[actions]
                    loss = gain_regression_loss(predicted, before, after)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite policy gain regression loss")
                    policy_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    policy_optimizer.step()
                    if joint:
                        receiver_optimizer.zero_grad(set_to_none=True)
                        receiver_loss.backward()
                        torch.nn.utils.clip_grad_norm_(current_receiver.parameters(), 1.0)
                        receiver_optimizer.step()
                        receiver_losses.append(float(receiver_loss.detach()))
                    losses.append(float(loss.detach()))
                    gains.extend((before - after).detach().cpu().tolist())
                    counts["updated_states"] += 1
                    counts["counterfactual_actions"] += len(actions)
            record = dict(epoch=epoch, epsilon=epsilon, **counts,
                          gain_regression_loss=float(np.mean(losses)) if losses else None,
                          receiver_grounding_loss=float(np.mean(receiver_losses)) if receiver_losses else None,
                          target_gain_mean=float(np.mean(gains)) if gains else None,
                          target_gain_std=float(np.std(gains)) if gains else None,
                          harmful_target_fraction=float(np.mean(np.asarray(gains) < 0)) if gains else None,
                          policy_lr=policy_optimizer.param_groups[0]["lr"])
            if epoch == 0 or epoch % args.eval_every == 0 or epoch == maximum_epochs:
                policy.eval()
                own_plans = plans_for(dev, media, {name: policy}, args.seed, include_full=True)
                own, own_rows = evaluate_plans(current_receiver, own_plans, args.device, args.eval_batch_size)
                controls, control_rows = (evaluate_plans(current_receiver, controls_plans, args.device, args.eval_batch_size)
                                          if joint else frozen_controls)
                result, rows = _combine_evaluation(own, own_rows, controls, control_rows, name)
                score = result["selection_score"]
                record.update(selection_score=score, auc=result["auc"],
                              exo_map=result["summaries"]["exo@0"]["participant_macro"]["mAP"],
                              full_map=result["summaries"]["full@1"]["participant_macro"]["mAP"])
                if score > best:
                    best, best_epoch, stale = score, epoch, 0
                    _checkpoint(checkpoint_path, policy, current_receiver, args, epoch, score, provenance, joint)
                    write_json(output / f"{prefix}_dev.json", dict(**result, epoch=epoch, rows=rows,
                                                                  provenance=provenance))
                else:
                    stale += 1
                policy_scheduler.step(score)
                if receiver_scheduler is not None:
                    receiver_scheduler.step(score)
            record["seconds"] = time.monotonic() - epoch_start
            history.append(record)
            write_json(output / f"{prefix}_history.json", dict(history=history, best_epoch=best_epoch,
                       best_score=best, elapsed_seconds=time.monotonic() - started, provenance=provenance))
            log("policy_epoch", policy=name, joint=joint, **record)
            if stale >= args.patience:
                break
        outcomes[name] = dict(checkpoint=str(checkpoint_path), best_epoch=best_epoch, selection_score=best,
                              epochs_completed=history[-1]["epoch"],
                              updated_states=sum(item["updated_states"] for item in history),
                              counterfactual_actions=sum(item["counterfactual_actions"] for item in history))
        log("policy_complete", policy=name, joint=joint, **outcomes[name])
    write_json(output / ("joint_policy_summary.json" if joint else "policy_summary.json"), outcomes)
    return outcomes


def fit_uniform_receiver(data, media, receiver, args):
    if any(take["split"] not in {"train", "dev"} for take in data.values()):
        raise ValueError("Uniform receiver training accepts train/development takes only")
    train, dev = episodes_for(data, "train"), episodes_for(data, "dev")
    if not train or not dev:
        raise ValueError("Both training and development episodes are required")
    if args.joint_epochs < 0 or args.policy_episodes <= 0 or args.eval_every <= 0 or args.patience <= 0:
        raise ValueError("Invalid epoch, sampling, evaluation or patience settings")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    prefix = "joint_uniform_receiver"
    checkpoint_path = output / f"{prefix}.pt"
    seed_all(args.seed)
    current_receiver = copy.deepcopy(receiver).to(args.device).eval()
    optimizer = torch.optim.AdamW(current_receiver.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    provenance = _provenance(args, receiver, joint=True)
    provenance.update(adaptation="Matched uniform-policy receiver training control",
                      history_mixture={"uniform_prefix": 1.0},
                      learned_selector=False, utility_regression_loss=False,
                      selection_policy="uniform")
    plans = plans_for(dev, media, {"uniform": "uniform", "random": "random", "relevance": "relevance"},
                      args.seed, include_full=True)
    history, stale, best_epoch, best = [], 0, -1, -math.inf
    started = time.monotonic()
    log("uniform_receiver_start", maximum_epochs=args.joint_epochs, episodes_per_epoch=args.policy_episodes)
    for epoch in range(args.joint_epochs + 1):
        epoch_start = time.monotonic()
        losses = []
        counts = dict(sampled_episodes=0, updated_states=0, counterfactual_actions=0, skipped_no_action=0)
        if epoch:
            sampled = balanced_episodes(train, args.policy_episodes, _rng(args.seed, epoch, 0, "episodes"))
            for index, (take, query) in enumerate(sampled):
                counts["sampled_episodes"] += 1
                record = media[take["take_uid"]]
                history_rng = _rng(args.seed, epoch, index, "history")
                final_fraction = TRAIN_CAPS[int(history_rng.integers(len(TRAIN_CAPS)))]
                stop_fraction = 0.0 if history_rng.random() < 0.15 else float(history_rng.random())
                broker = run_acquisition(take, query, record, final_fraction, policy="uniform",
                                         rng=history_rng, stop_fraction=stop_fraction)
                if not broker.feasible_actions():
                    counts["skipped_no_action"] += 1
                    continue
                state = action_state(take, query, broker, args.device)
                feasible = feasible_unseen_actions(broker, state)
                if not feasible:
                    counts["skipped_no_action"] += 1
                    continue
                candidate_rng = _rng(args.seed, epoch, index, "counterfactuals")
                actions = candidate_rng.choice(feasible, size=min(4, len(feasible)), replace=False).tolist()
                replay = training_mask(take, query, record, _rng(args.seed, epoch, index, "replay"))
                _, _, loss = counterfactual_losses(current_receiver, take, query, broker, actions,
                                                   args.device, joint=True, replay_mask=replay)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(current_receiver.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach()))
                counts["updated_states"] += 1
                counts["counterfactual_actions"] += len(actions)
        record = dict(epoch=epoch, **counts, receiver_grounding_loss=float(np.mean(losses)) if losses else None,
                      receiver_lr=optimizer.param_groups[0]["lr"])
        if epoch == 0 or epoch % args.eval_every == 0 or epoch == args.joint_epochs:
            result, rows = evaluate_plans(current_receiver, plans, args.device, args.eval_batch_size)
            score = result["auc"]["uniform"]
            result["selection_score"] = score
            result["selection_policy"] = "uniform"
            record.update(selection_score=score, auc=result["auc"],
                          exo_map=result["summaries"]["exo@0"]["participant_macro"]["mAP"],
                          full_map=result["summaries"]["full@1"]["participant_macro"]["mAP"])
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                save_checkpoint(checkpoint_path, current_receiver, epoch, score, args,
                                extra=dict(provenance=provenance, joint=True, policy="uniform"))
                write_json(output / f"{prefix}_dev.json", dict(**result, epoch=epoch, rows=rows,
                                                              provenance=provenance))
            else:
                stale += 1
            scheduler.step(score)
        record["seconds"] = time.monotonic() - epoch_start
        history.append(record)
        write_json(output / f"{prefix}_history.json", dict(history=history, best_epoch=best_epoch,
                   best_score=best, elapsed_seconds=time.monotonic() - started, provenance=provenance))
        log("uniform_receiver_epoch", **record)
        if stale >= args.patience:
            break
    outcome = dict(checkpoint=str(checkpoint_path), best_epoch=best_epoch, selection_score=best,
                   epochs_completed=history[-1]["epoch"],
                   updated_states=sum(item["updated_states"] for item in history),
                   counterfactual_actions=sum(item["counterfactual_actions"] for item in history))
    write_json(output / f"{prefix}_summary.json", outcome)
    log("uniform_receiver_complete", **outcome)
    return outcome

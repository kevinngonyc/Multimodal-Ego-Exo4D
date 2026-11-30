import argparse
import functools
from pathlib import Path
import time
from types import SimpleNamespace

from ..data.dataset import load_dataset
from ..data.paths import Paths, add_extra_block, apply_scene_removal, participant_fold, replace_features, write_json
from ..models.adapter import GrounderAdapter
from ..policies import mvselect, oof, train_dime
from ..policies.rollout import load_media, seed_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--receiver", required=True, nargs="+")
    parser.add_argument("--method", required=True, choices=("dime", "mvselect"))
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--with-query-view", action="store_true")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--holdout", type=int, default=-1)
    parser.add_argument("--oof-receivers", nargs="+", default=None)
    parser.add_argument("--belief", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    crossfit = args.folds > 0
    if crossfit and not (args.folds >= 2 and 0 <= args.holdout < args.folds):
        raise ValueError("--folds K needs --holdout k with 0 <= k < K")
    paths = Paths(args.inputs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_dataset(paths.manifest, paths.features, splits=("train", "dev"))
    if crossfit:
        before = len(data)
        data = {uid: take for uid, take in data.items()
                if take["split"] == "dev" or participant_fold(take["participant_uid"], args.folds) != args.holdout}
        write_json(out / "fold.json", dict(folds=args.folds, holdout=args.holdout))
        print(f"cross-fitting: fold {args.holdout} of {args.folds} removed ({before - len(data)} recordings); "
              f"{sum(t['split'] == 'train' for t in data.values())} training recordings left", flush=True)
    if paths.feature_override is not None:
        replace_features(data, paths.feature_override, paths.exo_crops)
    if paths.scene_removed_inputs:
        apply_scene_removal(data, paths.n_crops)
    if paths.extra is not None:
        add_extra_block(data, paths.extra, paths.extra_views)
    if args.belief and not args.oof_receivers:
        raise ValueError("--belief needs --oof-receivers")
    belief_channels = 0
    if args.belief:
        belief_channels = oof.BELIEF_CHANNELS
    write_json(out / "policy_inputs.json", dict(scene_removed=paths.scene_removed_inputs,
                                                extra_features=paths.extra.name if paths.extra else "",
                                                extra_views=list(paths.extra_views),
                                                out_of_fold_receivers=[str(p) for p in (args.oof_receivers or [])],
                                                belief_channels=belief_channels))
    media, _ = load_media(paths.media_train_dev, data=data)
    receiver = GrounderAdapter.from_checkpoints(
        args.receiver, split=f"held{args.holdout}of{args.folds}" if crossfit else None).requires_grad_(False)
    if args.oof_receivers:
        k_oof = len(args.oof_receivers)
        if crossfit and args.folds != k_oof:
            raise ValueError("--oof-receivers must use the same participant folds as --folds")
        take_folds = oof.train_fold_map(data, k_oof)
        if crossfit and args.holdout in set(take_folds.values()):
            raise RuntimeError("the held-out fold is still among the training recordings")
        folds = {j: GrounderAdapter.from_checkpoints([ckpt], split=f"held{j}of{k_oof}").requires_grad_(False)
                 for j, ckpt in enumerate(args.oof_receivers) if j in set(take_folds.values())}
        receiver = oof.OutOfFoldReceiver(receiver, folds, take_folds)
        print(f"out-of-fold rewards: {len(take_folds)} TRAIN recordings routed to folds {sorted(folds)}; "
              f"development episodes scored by {args.receiver}", flush=True)
    if args.belief:
        table = oof.load_heldout_beliefs([Path(p).parent for p in args.oof_receivers])
        train_ids = {q["query_id"] for t in data.values() if t["split"] == "train" for q in t["queries"]}
        missing = train_ids - set(table)
        if missing:
            raise ValueError(f"{len(missing)} training queries have no out-of-fold chunk belief")
        table = {q: table[q] for q in train_ids}
        table.update(oof.unit_belief_table(receiver.selection, {u: t for u, t in data.items() if t["split"] == "dev"}, media))
        write_json(out / "belief_table.json", table)
        oof.install_belief_inputs(table)
        print(f"belief inputs: {len(train_ids)} TRAIN queries (out of fold), {len(table) - len(train_ids)} development queries", flush=True)
    settings = SimpleNamespace(
        seed=args.seed, manifest=str(paths.manifest), features=str(paths.features), media=str(paths.media_train_dev),
        receiver_checkpoint=str(args.receiver[0]), output=str(out / f"{args.method}_training"), device="cuda", joint=False,
        policy_epochs=args.epochs, joint_epochs=args.epochs, epochs=args.epochs, policy_episodes=args.episodes,
        episodes=args.episodes, eval_every=args.eval_every, patience=args.patience,
        lr=3e-4 if args.method == "dime" else 1e-4, receiver_lr=0.0, gamma=0.99, max_actions=128, eval_batch_size=16,
        timing_pilot=False, adapter="resource_aware_ego_retrieval", scope="train/dev only",
        auxiliary_query_view_policy=args.with_query_view)
    seed_all(args.seed)
    if args.method == "dime":
        if not args.with_query_view:
            base_policy = train_dime.DIMEGainPolicy
            train_dime.POLICY_TYPES = {
                "dime": (lambda feature_dim, **kw: base_policy(feature_dim=feature_dim + belief_channels, **kw))
                if belief_channels else base_policy
            }
        outcome = train_dime.fit_policies(data, media, receiver, settings, joint=False)
    else:
        feature_dim = int(receiver.config["feature_dim"]) + belief_channels
        if feature_dim != 512:
            mvselect.MVSelectPolicy = functools.partial(mvselect.MVSelectPolicy, feature_dim=feature_dim)
        Path(settings.output).mkdir(parents=True, exist_ok=True)
        provenance = dict(official_revision=mvselect.REVISION, source_sha256=mvselect.sources(),
                          receiver_checkpoints=[str(p) for p in args.receiver],
                          receiver_class="EvidenceGrounder via GrounderAdapter", fixed_receiver=True,
                          reward="terminal_episode_mAP",
                          feature_dim=feature_dim,
                          features=str(paths.feature_override) if paths.feature_override else "CLIP ViT-B/32",
                          out_of_fold_receivers=[str(p) for p in (args.oof_receivers or [])],
                          belief_channels=belief_channels)
        mvselect.fit(data, media, receiver, settings, provenance)
        outcome = dict(checkpoint=str(Path(settings.output) / "policy.pt"))
    write_json(out / "baseline_done.json", dict(method=args.method, outcome=outcome, receivers=[str(p) for p in args.receiver],
                                                out_of_fold_receivers=[str(p) for p in (args.oof_receivers or [])],
                                                belief_channels=belief_channels, route_counts=dict(oof.ROUTE_COUNTS),
                                                seconds=time.monotonic() - started, seed=args.seed,
                                                folds=args.folds, holdout=args.holdout,
                                                scene_removed_inputs=paths.scene_removed_inputs))
    print(f"done {args.method} in {time.monotonic() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

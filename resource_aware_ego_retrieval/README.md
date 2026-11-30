# Resource-Aware Ego Retrieval

Single-grounder architecture for budgeted egocentric clip retrieval in temporal action localization from exocentric and partial egocentric video.

A shared temporal grounder (`EvidenceGrounder`) consumes frozen 2 Hz CLIP ViT-L/14 and LaViLa-Large features from the full exocentric video together with whatever keyframe-delimited (~8 s) egocentric clips have arrived so far, using a learned missing-ego embedding at unrequested steps. Starting from an empty ego history, each step requests the affordable clip with the highest predicted foreground belief and updates predictions as bytes arrive until the transmission budget is reached.

## Directory Layout

- `data/` — Dataset manifest/shard validation, byte-accurate keyframe media broker, and feature loading (`validation.py`, `dataset.py`, `media.py`, `paths.py`)
- `features/` — Frozen 2 Hz CLIP and LaViLa feature extractors (`extract_clip.py`, `extract_lavila.py`)
- `models/` — Partial-ego temporal grounder and frozen baseline adapter (`grounder.py`, `batch.py`, `adapter.py`)
- `policies/` — Belief-driven/heuristic acquisition, DIME, MVSelect, and out-of-fold routing (`dime.py`, `acquisition.py`, `rollout.py`, `train_dime.py`, `mvselect.py`, `oof.py`)
- `evaluation/` — Segment localization metrics (1D NMS, mAP, participant bootstrap) and leakage verification (`metrics.py`, `fast_eval.py`, `verify_no_leak.py`)
- `scripts/` — CLI entrypoints for training, baseline fitting, budgeted evaluation, causal controls, and K-fold pooling

## Setup

```bash
pip install -r resource_aware_ego_retrieval/requirements.txt
```

Run commands from the repository root (`Multimodal-Ego-Exo4D/`).

## Expected Inputs Layout

Pass `--inputs <dir>` pointing to a directory structured as:

```text
<inputs>/
├── dataset_manifest.json
├── final_evaluation_manifest.json
├── media_manifest.json
├── media_test_manifest.json
└── features/
    └── <take_uid>.pt
```

Select replacement CLIP + LaViLa features via environment variables:

```bash
export EGO_RETRIEVAL_FEATURES=/path/to/features_clip_l14_336
export EGO_RETRIEVAL_EXTRA_FEATURES=/path/to/features_lavila_large
export EGO_RETRIEVAL_EXTRA_VIEWS=exo,ego
```

## Usage

Train the partial-ego grounder:

```bash
python -m resource_aware_ego_retrieval.scripts.train_grounder \
  --inputs <inputs> --out <run_dir> \
  --seed 777 --arm joint --mask-mix 0.2,0.3,0.35,0.15 --exo-blackout 0.2
```

Train K-fold cross-fitted grounders (`held0of3`, `held1of3`, `held2of3`):

```bash
python -m resource_aware_ego_retrieval.scripts.train_grounder \
  --inputs <inputs> --out <fold_run_dir> \
  --seed 777 --arm joint --folds 3 --holdout 0 --score-heldout \
  --mask-mix 0.2,0.3,0.35,0.15 --exo-blackout 0.2
```

Verify zero leakage on unrequested ego frames:

```bash
python -m resource_aware_ego_retrieval.evaluation.verify_no_leak \
  --inputs <inputs> --ckpt <run_dir>/best.pt --split dev --takes 6
```

Train learned acquisition baselines (DIME or MVSelect with out-of-fold receiver rewards):

```bash
python -m resource_aware_ego_retrieval.scripts.train_baselines \
  --inputs <inputs> --out <baseline_dir> \
  --method dime --receiver <run_dir>/best.pt \
  --oof-receivers <fold0>/best.pt <fold1>/best.pt <fold2>/best.pt
```

Evaluate budgeted retrieval with exact byte accounting:

```bash
python -m resource_aware_ego_retrieval.scripts.eval_retrieval \
  --inputs <inputs> --out <eval_dir> --split dev \
  --group seed777=<run_dir>/best.pt
```

Run fast-evaluator causal controls (`seq_shift`, `seq_dupexo`, `seq_wrongquery`, `seq_exohist`) and pool cross-fit folds:

```bash
python -m resource_aware_ego_retrieval.scripts.eval_controls \
  --inputs <inputs> --out <ctrl_dir> --ckpt <run_dir>/best.pt --split dev \
  --conditions zero,uniform_0.25,full,posterior_seq,seq_dupexo,seq_shift,seq_wrongquery,seq_exohist

python -m resource_aware_ego_retrieval.scripts.pool_crossfit \
  --runs <fold0_ctrl> <fold1_ctrl> <fold2_ctrl> --out <pooled.json>
```

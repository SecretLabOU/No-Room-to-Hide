# No Room to Hide: code and aggregate results

This repository reproduces every number in the paper's tables and figures from public data. It contains code and
aggregate results only. It ships no data: both datasets are downloaded from their owners, under their licenses.

## Layout

| Path | Paper | Contents |
|---|---|---|
| `motion/` | Sec. IV | Download (`fetch_alyx.py`), cleaning (`prep_alyx.py`), shallow attackers (`analysis.py`), post hoc analyses (`posthoc.py`, `posthoc2.py`), strength sweep (`sweep.py`) |
| `rooms/` | Sec. V | Download (`fetch_arkitscenes.py`), frozen plan (`PLAN.txt`), shallow attackers (`analysis.py`), post hoc checks (`posthoc_checks.py`, `posthoc.py`), strength sweep (`sweep.py`) |
| `neural/` | Sec. VI | Frozen plans (`PLAN.md`; the strength sweep's `SWEEP_PLAN.md`), deviations and implementation notes (`DEVIATIONS.md`), provenance (`PROVENANCE.md`), motion tensors (`prepare_motion.py`, `sweep_prepare_motion.py`), neural motion attacker (`motion_attack.py`) and its post hoc analyses (`motion_posthoc.py`), scene-context room attacker (`rooms_attack.py`), its ablations (`rooms_ablation.py`) and grid sweep (`rooms_sweep.py`), paired comparisons (`paired.py`) |
| `paper/` | Tables I and II, Figs. 1 and 2 | `make_tables.py`, `make_example_figure.py`, `make_sweep_figure.py` |
| `results/` | | Aggregate results: `motion.json`, `rooms.json`, the post hoc and sweep results (`motion_posthoc*.json`, `rooms_posthoc.json`, `sweep_*.json`), `neural/*.json` (including `neural/paired.json`), `neural/reruns/`, `neural/superseded/`, and `audit/` (outputs of a second implementation, written from the specification without the analysis code: the replication checks of Secs. IV and V and, added post hoc, the bedroom flags over all 549 validation scans and the room bootstrap over clusters of nearby visit IDs. That implementation is not part of this release) |
| `data/` | | Downloads go here (not committed) |

## Names in the code

| Paper | Code key |
|---|---|
| Raw | `raw` |
| Band-limiting (BL), low-pass below 4 Hz | `lp4` |
| Body normalization (BN) | `m4ii` (`m4i`: BN without removing mean hand offsets) |
| BL and BN | `lp4_m4ii` |
| Raw means (each raw 10-s window replaced by its mean) | `static` |
| Label hiding | every room condition (labels are never released) |
| Quantization to a 0.10, 0.25, or 0.50 m grid | `q0.10`, `q0.25`, `q0.50` |
| 0.25 m grid, then jitter / dithered 0.25 m grid | `q0.25+jitter` / `dither0.25_suppl` (shallow) or `dither0.25` (neural) |
| Neural motion attacker / neural room attacker | D1 / D2 in `neural/PLAN.md` |
| Set transformer / per-box network (Sec. VI, Fig. 2d) | `context` / `per_box` |
| Ablations: attention over the four numbers alone / with positions / per-box network given positions and orientations | `context_sizes` / `context_no_orientation` / `per_box_all_inputs` |
| Head height centered / +Reach (Table I, Fig. 2c) | `head_centred` / `m4i` |
| "Pilot" (in code and plans) | the shallow-attacker studies of Secs. IV and V |

## Data (not included)

- **Who Is Alyx?** v2.1 (Rack et al., Frontiers in Virtual Reality 2023; Zenodo doi:10.5281/zenodo.8379914), CC BY-NC-SA 4.0.
  `motion/fetch_alyx.py` downloads the 69 needed motion files (5.7 GB) from the dataset's server and checks every md5.
- **ARKitScenes** 3D detection annotations (Baruch et al., NeurIPS Datasets and Benchmarks 2021), under Apple's
  license (see the dataset's LICENSE file). Save the official split file
  `https://raw.githubusercontent.com/apple/ARKitScenes/main/threedod/3dod_train_val_splits.csv` as
  `data/3dod_train_val_splits.csv`; `rooms/fetch_arkitscenes.py` downloads only the box annotations.

## Setup

The code needs Python 3.12 or newer. The results were produced with Python 3.14.4.

```
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

Motion study (CPU; about 7 minutes on 40 threads):
```
python -I motion/fetch_alyx.py data/alyx
python -I motion/prep_alyx.py data/alyx/raw data/alyx/derived_v2
python -I motion/analysis.py data/alyx/derived_v2 results private data/alyx/meta/summary.csv
python -I motion/posthoc.py data/alyx/derived_v2 private/per_user.npz results/motion_posthoc.json
```
Room study (CPU; plan frozen in `rooms/PLAN.txt` before any model was trained):
```
python -I rooms/fetch_arkitscenes.py data/3dod_train_val_splits.csv data/arkitscenes
python -I rooms/analysis.py data/arkitscenes data/3dod_train_val_splits.csv rooms/PLAN.txt results/rooms.json
python -I rooms/posthoc_checks.py data/arkitscenes data/3dod_train_val_splits.csv results/rooms.json
python -I rooms/posthoc.py results/rooms_posthoc.json
```
Neural attackers (plan frozen in `neural/PLAN.md` before training; one NVIDIA RTX 4090 per job):
```
python -I neural/prepare_motion.py data/alyx/derived_v2 --selftest
python -I neural/prepare_motion.py data/alyx/derived_v2 neural/data/motion_primary --channels primary
python -I neural/prepare_motion.py data/alyx/derived_v2 neural/data/motion_ext --channels extended
python -I neural/motion_attack.py neural/data/motion_primary results/neural/motion_cnn.json --arch resnet
python -I neural/motion_attack.py neural/data/motion_ext results/neural/motion_cnn_orientation.json --arch resnet
python -I neural/motion_attack.py neural/data/motion_primary results/neural/motion_gru.json --arch gru
python -I neural/motion_attack.py neural/data/motion_ext results/neural/motion_gru_orientation.json --arch gru
python -I neural/rooms_attack.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/rooms_transformer.json
```
Post hoc analyses and the strength sweep (`neural/DEVIATIONS.md`, items 14 to 17; plan frozen in `neural/SWEEP_PLAN.md`).
They are bound by single-core CPU speed, so run them in parallel; set `OMP_NUM_THREADS=1` for the room jobs:
```
python -I motion/posthoc2.py data/alyx/derived_v2 private/per_user.npz results/motion_posthoc2.json
python -I motion/sweep.py data/alyx/derived_v2 results/sweep_motion_shallow.json
python -I rooms/sweep.py results/sweep_rooms_shallow.json
python -I neural/motion_posthoc.py neural/data/motion_primary neural/private/motion_cnn_per_user.json results/neural/motion_posthoc_cnn.json --arch resnet
python -I neural/motion_posthoc.py neural/data/motion_ext neural/private/motion_cnn_orientation_per_user.json results/neural/motion_posthoc_cnn_ext.json --arch resnet
python -I neural/rooms_ablation.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/rooms_ablation_raw.json --conditions raw
python -I neural/rooms_ablation.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/rooms_ablation_q050.json --conditions q0.50
python -I neural/sweep_prepare_motion.py data/alyx/derived_v2 neural/data/motion_sweep --conditions raw,lp12,lp8,lp2,lp1,lp05,m4i,static
python -I neural/motion_attack.py neural/data/motion_sweep results/neural/sweep_motion_cnn_bl.json --arch resnet --conditions raw,lp12,lp8,lp2,lp1,lp05
python -I neural/motion_attack.py neural/data/motion_sweep results/neural/sweep_motion_cnn_bn.json --arch resnet --conditions raw,m4i,static
python -I neural/rooms_sweep.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/sweep_rooms_q0.05.json --steps 0.05 --check
python -I neural/rooms_sweep.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/sweep_rooms_q0.75.json --steps 0.75
python -I neural/rooms_sweep.py data/arkitscenes data/3dod_train_val_splits.csv results/neural/sweep_rooms_q1.00.json --steps 1.00
python -I neural/paired.py      # paired comparisons; asserts every reproduction check
```
Tables and figures (`make_example_figure.py` needs the ARKitScenes annotations, Ghostscript, and `pdfcrop`):
```
python -I paper/make_tables.py
python -I paper/make_example_figure.py
python -I paper/make_sweep_figure.py
```

## Integrity

- `neural/SWEEP_PLAN.md`, the strength sweep's plan, was frozen before any sweep run and is byte-identical to the
  original. Its sha256 is recorded in every sweep results file except the two CNN sweeps
  (`results/neural/sweep_motion_cnn_bl.json`, `sweep_motion_cnn_bn.json`), which `neural/motion_attack.py` wrote
  with the first plan's hash.
- Both analysis plans were frozen before any model was trained. The copies here differ from the frozen originals
  only in names and paths: an internal project codename was removed, internal minimizer labels became the paper's
  terms, and file paths follow this repository's layout. The originals' sha256, which the results files record:
  `a0d37bd52e25bfa2c33181bc8596881002ea20ee9b74ab9369d899c58d591863` (`rooms/PLAN.txt`) and `1204caec88051b4ce5081cc10eca55e9e2f5f5a25e3f638364360c12830e32b4` (`neural/PLAN.md`). These copies' sha256: `4f5af2c0f48255ef6094f11aabf712d110da8532416fa54373fea510b16ea172` and
  `6d0f834e20f738b918b924039b61d779820445161a27d0eea75cf5d9db9137ee`.
- `results/neural/reruns/` holds reruns of one motion and one room configuration from scratch; they match the reported
  seed-0 results exactly.
- `neural/DEVIATIONS.md` lists every deviation from the neural plan and every implementation detail the plan left
  open. The room attacker was rerun once, with the shallow study's exact test noise and saved test predictions. The
  first run is kept in `results/neural/superseded/`. `neural/PROVENANCE.md` gives code, data, and software hashes.
- The results files record the sha256 of the code as it ran. The copies here differ from it only in paths and names:
  each change is an exact replacement in the export, and paths recorded in the results files (the command line and
  code-hash keys) are rewritten to this layout in the same way.
- Hardware used: shallow attackers on a 40-thread Intel Xeon E5-2673 v4 CPU; neural attackers on one NVIDIA GeForce
  RTX 4090 (24 GB) per job, in a workstation with an Intel Xeon W-2235 CPU and 256 GB of RAM.

## License

Code: Apache License 2.0 (`LICENSE`). The datasets keep their own licenses and are not redistributed here.

# Provenance of the neural-attacker results

All runs used one GPU host, November 9, 2026 (US Central), with the plan frozen at 19:33:46 (sha256 `1204caec…30e32b4`
in every results file).

- **Hardware.** 2x NVIDIA GeForce RTX 4090 (24 GB; driver 595.99.02), Intel Xeon W-2235, 256 GB RAM (251 GB usable),
  Ubuntu 26.04.1. One GPU per job: D1 on GPU 0, D2 on GPU 1.
- **Software.** Python 3.14.4, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, torch 2.15.0+cu132 (CUDA 13.2,
  cuDNN 9.26.0). cuDNN determinism was not forced. The reproduction reruns below nevertheless matched exactly.

## Code (sha256)

The host copies that ran equal the local files. They were compared on 2026-11-09 at 22:25, before any edit.

| File | sha256 | Used by |
|---|---|---|
| `neural/prepare_motion.py` | `312c21ff8a3aeea4aa057dcc9c1f3ab68a39f0c7c506382b07895ca33d24501a` | D1 tensors |
| `neural/motion_attack.py` | `f6f7d45df3c2ea8cf314fa6e84b5465c9bd091a9ebde42e637881f2b342b40e9` | D1 (all four runs) |
| `motion/analysis.py` | `b8da9c06e0daeab6a158a9bf26de7fdcdb5362a8d55827b3c74353cd83daad6e` | imported by `prepare_motion.py` |
| `neural/rooms_attack.py` (first run) | `64a69623c84fd3cbf74bdc97f360642233261bc1cb989096e26f9d68e73d0a50` | D2 first run (superseded) |
| `neural/rooms_attack.py` (rerun) | `e107b9bbbb323d4de191bc5a0fc5091d2900fe4f38f576c96753a94cb0880dd9` | D2 reported run (also recorded in its results file) |
| `rooms/analysis.py` | `cb85aeae2f5dea16476b40e0d2630a87fa99a9d64b83ee04671f82214b5a5cf6` | imported by `rooms_attack.py` |

## D1 input tensors (sha256, built by `prepare_motion.py` after its self-test passed)

| Tensor | sha256 |
|---|---|
| `neural/data/motion_primary/raw.npz` | `e3c275f284e4e57db55045aa1b2f40e54ee6d18da0ab65f1a5d4ee9e13616783` |
| `neural/data/motion_primary/lp4.npz` | `6c2f030ebd2fb55af834f78e84987a4bdf55f88b1e20be8ea4e4740e8947a35c` |
| `neural/data/motion_primary/m4ii.npz` | `57c6d7067da2bb08e46729f06693f86b664927ebc4706eacbe80343f991667cf` |
| `neural/data/motion_primary/lp4_m4ii.npz` | `6ffff91e8f75f2417ee2a8086805b01893293fcd73b818eda81aafc1682cccdc` |
| `neural/data/motion_ext/raw.npz` | `33041a403220d1e7dfb5be1281a4909688b89a83e526b39dbb4a37d65c6b6f1b` |
| `neural/data/motion_ext/lp4.npz` | `8c5f4286b0ae95b26eeaf0b2fade2be5da864fe7a9263bf29e4b3968eda011c8` |
| `neural/data/motion_ext/m4ii.npz` | `368b4273003e57559568ad16812583d2d7aec2225b94ab1b1a9455438269545e` |
| `neural/data/motion_ext/lp4_m4ii.npz` | `70aaca5a6ad1b6dd7facb9b2ed109f22c5b30c8a7941de27a1648aababfff6d9` |

## Runs (results-file times)

| Output | Finished | Runtime |
|---|---|---|
| tensor self-test, then the primary and extended tensors | 19:34:59, 19:36:28, 19:36:58 | |
| `results/neural/motion_cnn.json` (CNN, 18 channels) | 19:52:37 | 938 s |
| `results/neural/motion_cnn_orientation.json` (CNN, 46 channels) | 20:10:15 | 1,056 s |
| `results/neural/motion_gru.json` (GRU, 18 channels) | 20:22:01 | 704 s |
| `results/neural/motion_gru_orientation.json` (GRU, 46 channels) | 20:35:34 | 810 s |
| `results/neural/superseded/rooms_transformer_run1.json` (D2 first run, superseded; `DEVIATIONS.md` item 1) | 21:35:11 | 7,238 s |
| `results/neural/rooms_transformer.json` (D2 rerun, reported) | 2026-11-10 00:14 (started 2026-11-09 22:28) | 6,379 s |

## Reproduction checks

- `results/neural/reruns/motion_cnn_rerun.json` reran the D1 CNN (18 channels; raw and BN; seed 0) from scratch on GPU 0. Every reported
  number matched exactly.
- `results/neural/reruns/rooms_transformer_rerun.json` reran the D2 first-run code (raw and 0.50 m; seed 0) from scratch on GPU 1. Every reported
  number matched exactly.
- The D2 rerun with the reported code is checked against the first run in `DEVIATIONS.md`, item 1.
- An independent audit recomputed every D1 mean and seed-0 interval from the per-user files and found no difference.

## Post hoc analyses and the strength sweep (`DEVIATIONS.md`, items 14 to 17)

The same host and software were used, on November 9-10, 2026. Several jobs ran on each GPU at once, because jobs
there are bound by single-core CPU speed. Times are in UTC, from each results file's own provenance block.

| Output | Code as run (sha256) | Ran |
|---|---|---|
| `results/neural/motion_posthoc_cnn.json`, `motion_posthoc_cnn_ext.json` | `neural/motion_posthoc.py` `2ccbf8c05ee62f66a56c0fd335ee891c53f7c5dc978fa19cb08786f2efed4001` | 05:06-05:24 |
| `results/neural/rooms_ablation_raw.json`, `rooms_ablation_q050.json` | `neural/rooms_ablation.py` `a1f57e109741c83a35280d27595df1e182148a0680f4869b9ccb5df9028f27e1` (see below) | 05:22-05:51 |
| `results/neural/sweep_motion_cnn_bl.json`, `sweep_motion_cnn_bn.json` | `neural/motion_attack.py` (as above), on tensors from `neural/sweep_prepare_motion.py` `81aedcf1767e3d6b27fb1e951cc11f0cf47f4523f59377765e240c26a89a3627` | 972 s and 526 s |
| `results/neural/sweep_rooms_q0.05.json`, `q0.75`, `q1.00` | `neural/rooms_sweep.py` `b8e0072334e8d06ed7792001ebcbfd04f72b7fce27db5f0149c3877442175764` | 05:22-05:39 |
| `results/motion_posthoc2.json` | `motion/posthoc2.py` `bbe007be996f72abbc02c10156b0678a06ca3ee89cf9776356c56bff30fa66c7` | CPU, 06:02-06:05 |
| `results/sweep_motion_shallow.json` | `motion/sweep.py` `2660ace64866987b4e2c2ea91d4ddd1b2b5369399e55904a953ea043b2d37bc6` (block votes added, `DEVIATIONS.md` item 18) | CPU, 08:13-08:16 |
| `results/sweep_rooms_shallow.json` | `rooms/sweep.py` `d309652622283f709279f33f4e7710c35b9f4d5239716f562e5ef965bfb94b22` | CPU, 05:40-05:59 |

- **Sweep plan.** `SWEEP_PLAN.md` has sha256 `cd98def9650f250fc3e6b266181d4de2491f28d2f622b07f99b40e206d708c7b`. It
  was frozen before the first sweep run. Every sweep results file records this hash except the two CNN sweeps
  (`sweep_motion_cnn_bl.json`, `sweep_motion_cnn_bn.json`), which come from `neural/motion_attack.py` and record
  `PLAN.md`'s hash.
- **`motion/sweep.py` rerun.** The first run (05:59-06:03, code `0c878d16d876...`) had no block
  votes. The rerun added them. Every field of the first run's output came out identical.
- **`neural/rooms_ablation.py` after the run.** Its docstring was corrected after the run, to give the true name of the
  predictions file. Nothing else changed, and the current file's sha256 is
  `26289ee109f5e56469ff170dc1b6f2362608437650e43e1dd97ad4efe04b2c70`.
- **CPU scripts.** These three were rerun after provenance blocks and stronger checks were added. Every number
  matched the earlier outputs exactly.
- **Reproduction controls**, each asserted by `neural/paired.py`:
  - the post hoc CNN script retrains the planned raw models, and its naive oblivious attacker reproduces the planned
    per-user results exactly;
  - both CNN sweeps retrain the planned raw model and reproduce it exactly;
  - the ablation's seed-0 full context model and the grid sweep's 0.50 m control reproduce the reported D2 rerun's
    predictions exactly.

# Neural-attacker experiments (GPU): analysis plan

**Status: FROZEN on 2026-11-09 (US Central), before any model was trained on the full data.** Only CPU smoke tests
on tiny subsets (4 users, 2 epochs; 150 training scans) had run, and none of their accuracies were used to change this
plan. Each results JSON records this file's sha256. Any later change goes in the dated "Deviations" section at the end.

These experiments fill Section VI and Table III of the paper. They use the same data, test splits, conditions, and
metrics as the CPU pilots, so that any difference comes from the attacker. Results go to `results/neural/*.json`, which
`paper/make_tables.py` reads into Table III.

## Shared rules

- **No tuning on test data.** Hyperparameters are fixed below. Epoch selection uses a validation split carved from the
  training data only.
- **Attackers.** Every condition gets a retrained (adaptive) attacker trained on that condition's minimized data. D1
  also scores the raw-trained model on each minimized test set (oblivious attacker).
- **Seeds.** Training seeds 0, 1, 2. The primary result is seed 0; the other seeds' headline numbers are reported.
- **Uncertainty.** 95% percentile bootstrap intervals (10,000 resamples; models not refit), over users for D1 (the
  pilot's resamples, numpy default_rng(0)) and over test scenes for D2 (default_rng(20261108)), as in the pilots.
- **Data handling.** Who Is Alyx? (CC BY-NC-SA 4.0) and ARKitScenes annotations (Apple non-commercial license) are used
  for non-commercial research only. Copies on the GPU host live in one project directory and are deleted when the experiments end.
  Per-user outputs stay in git-ignored `neural/private/`.
- **Commitment.** If a neural attacker does worse than the pilot's RF or LR, or if BL or BN reduces it more than the
  pilot found, the paper reports that.

## D1. Neural motion attacker (Who Is Alyx?, 34 users)

- **Data and conditions.** The pilot's cleaned 90 Hz streams and per-frame body-relative streams (`motion/analysis.py`,
  head-yaw frame), built by `neural/prepare_motion.py`, whose self-test reproduces the pilot's features exactly. Conditions:
  raw, BL (low-pass < 4 Hz), BN (M4(ii)), and BL + BN, applied identically in training and test.
- **Windows.** The pilot's 10-s non-overlapping windows (same window list, 3-s edge trim). Longer observation is
  covered by aggregation (below); separate 30-s and 60-s windows are not run.
- **Inputs (two co-primary sets).** A 900 x C matrix per window, standardized per channel with training-day
  statistics: the pilot's 18 primary channels (six hand coordinates, head height, their seven velocities, two hand
  speeds, head horizontal speed, yaw rate), and the 46 extended channels (adding head and controller orientation).
- **Models.** A 1D residual CNN (4 residual blocks, kernel 7, widths 64-64-128-128, batch norm, ReLU, global average
  pooling, dropout 0.1, linear head) and a 2-layer GRU (hidden 128, mean-pooled). Table III reports the CNN on the
  primary channels, which matches the pilot's features; the other three runs are reported in the text.
- **Training.** Train on one day, test on the other, both directions. AdamW (lr 1e-3, weight decay 1e-4), batch 128,
  40 epochs, cosine schedule, label smoothing 0.1, bfloat16 autocast. Validation: the last 15% of each user's
  training-day windows; the epoch with the best validation accuracy is kept.
- **Metrics.** Window top-1 and session majority vote (ties broken by summed probability), averaged over directions and
  users, exactly as in the pilot. Aggregation: majority vote over blocks of 1, 6, 12, 30, and 90 consecutive windows
  (10 s to 15 min) and over the whole session. Oblivious attacker: the raw-trained model and raw normalization applied
  to each minimized test set.
- **Questions.** (a) How much stronger is the neural attacker than RF/LR on raw motion? (b) Do BL, BN, or both reduce
  its session-level accuracy, for retrained and for oblivious attackers? (c) How does aggregation change the picture?
- **Context, not a target.** Rack et al. (2023) reported 95% with 2 min of motion on all 71 users at 15 fps after model
  selection. That setting differs from this one.

## D2. Scene-context attacker for hidden furniture labels (ARKitScenes)

- **Data and split.** The pilot's split (`rooms/analysis.py`): official training fold (4,483 scans, 1,477
  scenes); one scan per scene of the validation fold (183 scenes, 2,023 boxes) for testing. Labels hidden in every
  condition. Validation: 10% of training scenes (147), chosen by numpy default_rng(12345), held out by scene.
- **Input.** All boxes of a scan as a set. Per box: the pilot's four numbers (sorted horizontal extents, vertical
  extent, base height), the centroid's horizontal position relative to the mean of the scan's released centroids, and
  the orientation of its longer horizontal axis as (cos 2a, sin 2a), released unquantized.
- **Models.** Context: a transformer encoder without positional encoding (permutation-equivariant), 4 layers, width
  128, 4 heads, dropout 0.1, per-box head over the 17 classes. Per-box ablation: the same width and depth without
  attention, given only the pilot's four numbers (the like-for-like comparison with the RF).
- **Training.** AdamW (lr 3e-4, weight decay 1e-2), 80 epochs, batches of 32 scans, cosine schedule. Augmentation on
  the raw training geometry before minimization: random rotation about the vertical axis, horizontal translation
  (uniform within 2 m), and dropout of 10% of boxes.
- **Conditions.** Raw; quantization of every released number except orientation (sizes, base height, and horizontal
  positions) at 0.10, 0.25, and 0.50 m; 0.25 m with jitter added after quantization; dithered 0.25 m. Test-set noise
  uses the pilot's seeds (1002 for jitter, 2002 for dither); training noise is drawn afresh each epoch.
- **Metrics.** Top-1 and macro-F1 over test boxes; per-class recall; bedroom and bathroom flags (precision, recall), as
  in the pilot.
- **Questions.** (a) Does scene context raise label recovery above the per-box models and the RF? (b) Does quantization
  hurt less when context is available? (c) Which classes gain from context?

## D3. Linking two scans of the same room (not run in this round)

Retrieval of another scan of the same scene (same visit; no home ID exists) from unlabeled boxes. Deferred.

## Hardware and software (as run)

- GPU host: 2x NVIDIA GeForce RTX 4090 (24 GB each), Intel Xeon W-2235 (6 cores, 12 threads), 251 GB RAM, Ubuntu
  26.04.1. Python 3.14.4, PyTorch 2.15.0 (CUDA 13.2), numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1.
- One GPU per job: D1 on GPU 0 and D2 on GPU 1, in parallel. Everything lives in one project directory on the host.
- The CPU pilots ran on a workstation with an Intel Xeon E5-2673 v4 (40 threads) and 125 GB RAM, no GPU.

## Runs and outputs (read by `paper/make_tables.py`)

| Output | Run |
|---|---|
| `results/neural/motion_cnn.json` | D1, CNN, primary channels (Table III) |
| `results/neural/motion_cnn_orientation.json` | D1, CNN, extended channels |
| `results/neural/motion_gru.json` | D1, GRU, primary channels |
| `results/neural/motion_gru_orientation.json` | D1, GRU, extended channels |
| `results/neural/rooms_transformer.json` | D2, context and per-box models |

## Deviations

(none yet)

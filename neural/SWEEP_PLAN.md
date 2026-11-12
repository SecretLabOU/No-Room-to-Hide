# Level sweep: analysis plan

**Status: FROZEN on 2026-11-09 (US Central), before any sweep run.** The sweep is post hoc relative to `PLAN.md` and to
the pilots' plans. It was added after their results were seen, at the authors' request, to show how exposure changes
with the strength of each minimizer. This file fixes the levels, attackers, metrics, and reporting before any sweep
result exists. Its sha256 is recorded in `SWEEP_PLAN.sha256` and in the sweep's outputs. The paper marks every sweep
result as post hoc.

## Question

How does a retrained attacker's success change as each minimizer gets stronger, and how much does each level distort
the data? Utility is not measured: no level is claimed to keep or break any function. Distortion is reported as an
objective quantity beside exposure.

## Levels (all are reported; none is dropped after the results are seen)

- **Band-limiting (motion).** Zero-phase fourth-order Butterworth low-pass, as in the pilot, at 12, 8, 4, 2, 1, and
  0.5 Hz. The 4 Hz level is the planned BL; 12, 4, and 1 Hz already exist for the shallow attackers.
- **Body normalization (motion), as a ladder of its steps.**
  1. Head height centred in each window.
  2. Plus hand positions divided by the session's reach (the pilot's M4(i)).
  3. Plus removal of each session's mean hand offsets (M4(ii), the planned BN).
  4. Window means only: every stream replaced by its window mean and every rate set to 0, so no motion is left (the
     pilot's supplementary "static").
- **Quantization (rooms).** Grid steps of 0.05 m (the bounds quantization WebXR suggests), 0.10, 0.25, 0.50, 0.75,
  and 1.00 m, on sizes, base height, and, for the context model, horizontal positions. Labels are hidden at every
  level.

## Attackers (all retrained on each level; settings as planned, never tuned)

- **Motion.**
  - RF and LR on the pilot's 126 features (18 channels).
  - The CNN on the 18 per-frame channels (`gpu/motion_deep.py`, 3 seeds).
  - Head-centring results come from `gpu/motion_posthoc.py` and `scripts/posthoc_motion2.py` (`DEVIATIONS.md`,
    item 14).
- **Rooms.**
  - RF and GBT on the four numbers.
  - The scene-context transformer and the per-box network (`gpu/rooms_deep.py` settings, 3 seeds).
  - The 0.10, 0.25, and 0.50 m levels reuse the reported runs.

## Metrics

- **Motion:** session majority-vote accuracy and window accuracy, with 95% intervals from the pilot's 10,000 user
  resamples.
- **Rooms:** top-1 accuracy with 95% intervals from the pilot's 10,000 scene resamples, and bedroom and bathroom flags
  (precision, recall).
- **Networks:** seed 0 with the mean of three seeds.
- **Protection** is defined as in the paper: the 95% interval of the attacker's accuracy reaches chance (2.9%, motion)
  or the majority-class rate (rooms).

## Distortion beside exposure (objective, not utility)

- **Motion:**
  - hand-position RMS change in cm, after rendering normalized streams on the canonical body as the pilot's utility
    proxy does;
  - the fraction of hand-velocity variance kept;
  - head-height RMS change in cm.
- **Rooms:**
  - mean absolute error of each box's top height in cm (base height plus vertical extent, released versus true);
  - mean relative error of its footprint area.

## Outputs and presentation

- `gpu/results/sweep_motion_cnn_bl.json` and `gpu/results/sweep_motion_cnn_bn.json`, from `gpu/motion_deep.py` on
  `gpu/sweep_prepare_motion.py` tensors. Each retrains raw first and must reproduce the reported raw per-user results.
- `gpu/results/sweep_rooms_<step>.json` from `gpu/rooms_sweep.py`, for 0.05, 0.75, and 1.00 m.
- `posthoc/sweep_motion_shallow.json` and `posthoc/sweep_rooms_shallow.json` from CPU scripts. They refit every level
  and must reproduce the pilots' recorded results at the levels the pilots ran.
- One figure: exposure against level for each minimizer, with distortion on a second axis. It replaces Table III. The
  text states every level's rationale and reports the full curves, including the levels where exposure falls.

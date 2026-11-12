# Deviations from PLAN.md, and implementation notes

The frozen plan, `PLAN.md`, is never edited, so its sha256 (`1204caec…30e32b4`) still matches the hash that every
results file records. A public copy differs from it only in names and paths, as that copy's README states.
The plan's own "Deviations" section therefore still reads "(none yet)", and deviations are logged here.
Dates are US Central. The items come from the results audit run after the first runs (November 9, 2026).

## Changes to what was run or reported

1. **D2 rerun (2026-11-09, 22:28).** The first D2 run used the pilot's test-noise seeds (1002 jitter, 2002 dither)
   but drew the noise scan by scan, alternating the four numbers and the positions. So only 18 (jitter) and 395
   (dither) of the 2,023 per-box test rows equaled the pilot's, and the RF and the networks were not scored on the
   same test inputs in those two rows. The run also saved no test predictions, so no paired comparison was possible.
   The rerun changes only these points:
   - the four numbers get the pilot's own test draw, one 2,023 x 4 draw in the pilot's test-box order, and the
     positions get a further 2,023 x 2 draw from the same generator;
   - the script asserts that the four numbers the models see at test time equal the pilot's test arrays in every
     condition, and that the per-class test counts equal the pilot's recorded confusion matrix;
   - every model's test predictions go to `neural/private/rooms_deep_predictions.npz` (git-ignored);
   - the results file records the code hashes, the command line, timestamps, and package versions.

   Training draws its noise from the training generator, which never depended on the test draw. So training is
   unchanged, and the raw and quantized rows should come out identical to the first run, while the jitter and dither
   rows change. That is what happened: on 2026-11-10 every raw and grid row came out identical to the first run, per class and per room flag included. The jitter and dither rows changed by at most 1.2 points per seed. The first run is kept as `results/neural/superseded/rooms_transformer_run1.json`.
2. **Paired comparisons.** `neural/paired.py` computes paired differences after the runs:
   - D1 from the saved per-user results, with the pilot's 10,000 user resamples;
   - D2 from the saved test predictions, with the pilot's 10,000 scene resamples, and with the pilot's RF and GBT
     refit (deterministic, checked against the pilot's recorded accuracy).

   These answer the plan's questions (a) to (c). No new hypothesis is tested. "Seed mean" averages the three seeds
   before differencing. A difference counts as nonzero only if its 95% interval excludes 0 strictly.
3. **Table III became Fig. 2.** The planned Table III, best shallow versus neural attackers at a few conditions, was
   replaced by Fig. 2, which shows the RF, LR, CNN, per-box network, and set transformer at every sweep level
   (items 17 and 19).
   - The text compares the CNN with LR, the pilot's stronger motion attacker by session accuracy at every condition
     except window means (`static`).
   - For rooms, "best shallow attacker" means the better of the RF and the GBT by top-1 accuracy at each condition.
   - Section VI reports room results as means of three seeds, levels and differences alike, except seed-0 recalls and
     flag counts at 0.50 m, which it labels as such. Motion results are seed 0, as planned, with the other seeds
     named, except in the Minimizer strength paragraph, whose CNN numbers are three-seed means. The section's opening
     states this convention once
     ("We report seed 0 for motion and three-seed means for rooms and the sweep").

## Implementation details the plan left open (no rerun)

4. **D1 standardization** uses the training part of the training day: the 85% left after the validation split,
   accumulated in float32. The plan's wording is "training-day statistics". No test-day data are involved.
5. **D1 architectures.**
   - The CNN has a stride-2 stem (Conv1d, kernel 7, batch norm, ReLU) before the four residual blocks, with block
     strides 1, 2, 2, 2 and 1x1 projection shortcuts.
   - The GRU uses dropout 0.1 between its layers and before the head.
6. **D1 oblivious attacker** is the raw-trained model with raw normalization, as planned. Under BN, the inputs are in
   reach units with a centred head height, while the normalization is in centimetres. The inputs therefore fall far
   outside the training range, and the network sends nearly every window to one user. Its chance-level accuracy
   measures this input mismatch, not identity removed by BN. The CPU oblivious RF and LR collapse the same way.
7. **D1 aggregation blocks** are N consecutive 10-s analysis windows, not contiguous clock time:
   - they can span gaps in the valid data (47% of 90-window blocks);
   - each session's trailing windows that do not fill a block are dropped (1.0% of windows at 6-window blocks, 19.5%
     at 90-window blocks);
   - under BN, reach and offsets are session-wide constants.

   The block-vote code is the same as for the CPU block votes in Fig. 2a (item 18).
8. **D1 epoch selection** uses validation windows from the training session, as planned. The networks also train on
   85% of the training-day windows, while the pilot's RF and LR use all of them. Both choices handicap the networks
   relative to the shallow attackers.
9. **D1 ties.** Under bfloat16 autocast, exact ties in the logits go to the lowest class index. In a CPU proxy this
   changed 0.4% of argmaxes.
10. **D2 augmentation, as implemented.**
    - Horizontal translation is U(-2, 2) m per axis: a square, so up to 2.83 m.
    - Box dropout keeps every box when fewer than 2 would survive, an effective rate of 9.4%.
    - Base heights are not recomputed when dropout removes the box that sets the floor.
11. **D2 sets** contain only boxes of the 17 classes, as in the pilot. The 37 boxes outside the taxonomy (stairs,
    built-in cabinets) in 28 training scans are excluded. Test scans are complete.
12. **D2 inputs.**
    - The orientation is that of the box's longer raw horizontal axis, released unquantized as planned. When the
      quantized extents tie, it still shows which way the longer one points.
    - The context model also receives positions. Its gain over the per-box model therefore comes from the released
      layout as a whole (positions, orientations, and attention), not from attention alone.
    - The planned analysis ran no attention-free model with all 8 inputs. Item 15 adds one post hoc.
13. **D2 per-box network** trains on 4,035 of the 4,483 training scans; the rest are used for validation. The RF
    uses the whole training fold. The comparison is like-for-like in features, not in training data.

## Post hoc analyses added after the audit (not planned)

The paper marked these with a dagger until November 10, 2026. The authors then dropped the symbol and any
mention of which analyses were planned, since the results stand either way. This file keeps that record.

14. **Motion: what body normalization (BN) does to the attackers** (`neural/motion_posthoc.py` on GPU 0 for the CNN on
    both channel sets; `motion/posthoc2.py` on the CPU for the pilot's RF and LR). The audit found two things.
    First, the planned oblivious attacker collapses under BN because BN changes the data's units (item 6). Second,
    BN's per-window head-height centring removes absolute head height, a cue that drifts between days.
    - An oblivious attacker that re-standardizes its input. The raw-trained model is applied to BN and BL+BN test
      data whose channels (CNN) or features (RF, LR) are matched, without labels, to the test day's own mean and
      standard deviation (CNN) or to the training day's raw ones (RF, LR, moment matching). No retraining.
    - A head-centred attacker, retrained on raw motion with head height centred in each window: BN's first step
      alone (the third in the code's order).
    - The CNN script first retrains the raw model exactly as `neural/motion_attack.py` does and checks that its per-user
      results, and those of the planned oblivious attacker, equal the reported ones. The CPU script checks its naive
      oblivious attacker against `results/motion_posthoc.json`.
15. **Rooms: where the context model's gain comes from** (`neural/rooms_ablation.py`, at raw geometry and at 0.50 m, three
    seeds). The ablations are attention over the four numbers only, attention over the four numbers and positions
    without orientation, and a per-box network with all eight inputs. They are trained with `rooms_attack.py`'s own
    `fit()`, with only the model class swapped. A seed-0 run of the full context model must reproduce the reported
    predictions exactly.
16. **Paired comparisons for items 14 and 15** come from `neural/paired.py` and `motion/posthoc2.py`.
    They use the same resamples and rules as item 2. Two more were added later, also post hoc, in
    `results/neural/paired.json`. `motion.pilot_extended_minus_primary` gives the pilot's gain from adding
    orientation (46 minus 18 channels), behind Section IV's "Adding orientation raised LR": LR's session gain
    excludes 0 both raw and under BL and BN, and the RF's only raw. `rooms.*.grid_steps` gives the paired cost of each
    grid step, behind Section VI's "each grid coarser than 0.10 m lowered the top-1 accuracy of the per-box attackers
    further".
    Two earlier steps include 0 (the RF from 0.05 to 0.10 m, the GBT from raw to 0.05 m), so the text does not claim
    them. Every earlier field of the file came out identical in the rerun.
17. **Level sweep (2026-11-09, at the authors' request).** It shows how exposure changes with each minimizer's
    strength, beside an objective measure of distortion. It follows its own plan, `SWEEP_PLAN.md`, frozen before any
    sweep run (sha256 in `PROVENANCE.md` and in the sweep outputs).
    - **Motion, low-pass cutoffs** of 12, 8, 4, 2, 1, and 0.5 Hz.
    - **Motion, normalization ladder:** head-centring, M4(i), M4(ii), and window means only.
    - **Rooms, grid steps** of 0.05, 0.10, 0.25, 0.50, 0.75, and 1.00 m.
    - **Attackers:** the shallow ones (CPU) and the CNN, per-box network, and set transformer (GPU, three seeds).

    Every level is reported. Distortion is not utility, and the paper measures no function. Unlike `SWEEP_PLAN.md`,
    the Discussion's Utility paragraph states expected costs by application type without measuring them, for example
    that BN divides out the reach a rehabilitation app tracks and that a 1.00 m grid erases most box footprints.
18. **Block votes for Fig. 2a and Section IV.** The CPU block votes first came from the refit in
    `motion/posthoc.py`, which matched the pilot except for one LR session vote under BN (one user-direction,
    1.5 points, `results/motion_posthoc.json` `refit_vs_pilot`), so Fig. 2a ended LR under BN at 85.3% while Table I
    gives 86.8%. `motion/sweep.py` reproduces the pilot exactly (it runs LR on one thread, as the pilot
    did). It now also scores the block votes for raw motion and BN, from the same refit, and
    `paper/make_tables.py` and `paper/make_sweep_figure.py` read them from `results/sweep_motion_shallow.json`.
    Every earlier field of that file came out identical in the rerun. The whole-session and single-window block
    votes equal the reported session and window accuracies exactly (`checks.aggregation_endpoints`). One text number
    moved: LR under BN from 1 min of test motion, 37.1% to 37.2%.
19. **How the paper presents the sweep, against `SWEEP_PLAN.md`.**
    - The plan lists window means only as the fourth step of the BN ladder. As in the pilot's "static" condition, it
      averages raw windows, not BN's output, so it keeps absolute head height and is not cumulative. The paper says so,
      and Fig. 2c draws it apart from the cumulative steps.
    - Fig. 2 shows networks as three-seed means, not seed 0 beside the mean, and leaves out the GBT curve (the text
      uses the better of the RF and GBT where it compares with them).
    - Distortion appears as rows of numbers under each panel, not on a second axis.
    - The text gives one rationale for the levels as a whole, not one per level.
    - In the paper, motion is scored by session accuracy and rooms by top-1 accuracy, except the RF's bedroom flags
      at 1.00 m and its bathroom flags at 0.75 m (32 scenes, 17 correctly, against none at 0.50 and 1.00 m). Window accuracy, seed-0 values, bedroom and bathroom flags at every grid step, and footprint-area
      error are in the released results: `results/sweep_motion_shallow.json` (`results[level][clf].window_acc`),
      `results/sweep_rooms_shallow.json` (`results[step][clf].room_level`, `distortion[step].footprint_area_rel_err`),
      and `results/neural/sweep_*.json` (`per_seed`, `room_level`).
    - The CNN block votes of `PLAN.md` D1(c) appear in the text at 1 min only. The full curves are in
      `results/neural/motion_cnn.json` (`aggregation`).
    - Section VI does not claim that the per-box network clears the majority-class rate at 1.00 m, although Fig. 2d
      plots its three-seed mean above it. That mean excludes the rate (+2.1 [0.2, 4.1]), and so does seed 1 (41.7%
      [39.6, 43.9] against 38.2%). Seed 0, the planned primary, does not (+1.3 [-1.5, 4.2],
      `results/neural/paired.json` `rooms.seed0.sweep.q1.00.minus_majority.per_box`), and neither does seed 2 (39.5%
      [37.0, 42.0]). The set transformer clears the rate with every seed, which `paper/make_tables.py` asserts.

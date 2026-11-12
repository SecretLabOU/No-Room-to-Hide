"""Motion tensors for the level sweep (neural/SWEEP_PLAN.md), built by neural/prepare_motion.py's own code.

Usage:
  python -I neural/sweep_prepare_motion.py <derived_v2_dir> <out_dir> --conditions raw,lp12,lp8,lp2,lp1,lp05,m4i,static

It adds the low-pass cutoffs 8, 2, and 0.5 Hz to the pilot's band table (same zero-phase fourth-order Butterworth
design, motion/analysis.py sos_for) and then runs prepare_motion.py unchanged. The other conditions are the pilot's:
lp12, lp1, m4i (head-height centring and reach scaling), and static (window means only).
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("prepare_motion", os.path.join(HERE, "prepare_motion.py"))
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

EXTRA = {"lp8": ("lowpass", 8.0), "lp2": ("lowpass", 2.0), "lp05": ("lowpass", 0.5)}
for key, band in EXTRA.items():
    assert key not in pm.pilot.BANDS and key not in pm.COND, key
    pm.pilot.BANDS[key] = band
    pm.COND[key] = (key, None)          # (band, body normalization), as prepare_motion.COND stores pilot.CONDITIONS

if __name__ == "__main__":
    pm.main()

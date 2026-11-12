"""Build per-frame window tensors for the deep motion attacker (D1) from the pilot's cleaned streams.

Usage:
  python -I neural/prepare_motion.py <derived_v2_dir> <out_dir> [--conditions raw,lp4,m4ii,lp4_m4ii] [--channels primary|extended]
  python -I neural/prepare_motion.py <derived_v2_dir> --selftest     # checks equality with the pilot's features

It loads motion/analysis.py by path and reuses body_relative, analysis_windows, sos_for, derive, and window_stats,
and mirrors the pilot's run_condition line for line, so the deep attacker sees exactly the windows and conditions of
the CPU pilot. --selftest recomputes the pilot's summary features from these tensors for two sessions and every
condition and asserts they match process_session's output.

Writes <out_dir>/<condition>.npz with
  W     (n_windows, 900, C) float32   per-frame channels (C = 18 primary or 46 extended, pilot channel order)
  user  (n_windows,)        int       player id
  day   (n_windows,)        int       1 or 2 (day 1 = the earlier session)
  sess  (n_windows,)        int       index into `files`
  files (n_sessions,)       str
Data are licensed (CC BY-NC-SA 4.0): keep <out_dir> out of the repository (neural/data/ is git-ignored).
"""
import argparse
import glob
import importlib.util
import os
import sys

import numpy as np
from scipy.signal import sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT_PATH = os.path.join(os.path.dirname(HERE), "motion", "analysis.py")
spec = importlib.util.spec_from_file_location("pilot", PILOT_PATH)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

COND = {key: (band, m4) for key, _label, band, m4, _group, _r in pilot.CONDITIONS}


def session_tensors(fn, conditions):
    """Per-frame window tensors (n_win, WIN, 46) for each condition, exactly as pilot.process_session builds W."""
    d = np.load(fn)
    Xraw = pilot.body_relative(d)
    segs, starts = pilot.analysis_windows(d["valid"])
    sos_cache = {b: pilot.sos_for(b) for b in pilot.BANDS}
    widx = [np.arange(w - segs[si][0], w - segs[si][0] + pilot.WIN) for si, w in starts]
    out = {}
    for key in conditions:
        band, m4 = COND[key]
        proc = []
        for a, b in segs:
            Xs = Xraw[a:b].copy()
            if band is not None:
                Xs = sosfiltfilt(sos_cache[band], Xs, axis=0, padtype="odd", padlen=min(pilot.PADLEN, len(Xs) - 1))
            proc.append(Xs)
        if m4 in ("i", "ii"):
            hands = np.concatenate([proc[si][ix, 0:6] for (si, _), ix in zip(starts, widx)])
            dist = np.concatenate([np.linalg.norm(hands[:, 0:3], axis=1), np.linalg.norm(hands[:, 3:6], axis=1)])
            reach = np.percentile(dist, 95)
            offs = (hands / reach).mean(0) if m4 == "ii" else np.zeros(6)
            for Xs in proc:
                Xs[:, 0:6] = Xs[:, 0:6] / reach - offs
        der = [pilot.derive(Xs) for Xs in proc]
        W = np.stack([der[si][ix] for (si, _), ix in zip(starts, widx)])
        if m4 in ("i", "ii"):
            W[:, :, 6] -= W[:, :, 6].mean(1, keepdims=True)
        if m4 == "static":
            W[:, :, pilot.LEVEL_IDX] = W[:, :, pilot.LEVEL_IDX].mean(1, keepdims=True)
            W[:, :, pilot.RATE_IDX] = 0.0
        out[key] = W
    return out


def sessions(derived):
    """Same session selection and day assignment as pilot.main()."""
    sess = {}
    for fn in sorted(glob.glob(os.path.join(derived, "p*_*.npz"))):
        player, dt = os.path.basename(fn)[1:-4].split("_")
        sess.setdefault(player, []).append((dt, fn))
    rows = []
    for p in sorted(p for p, v in sess.items() if len(v) == 2):
        (d1, f1), (d2, f2) = sorted(sess[p])
        rows += [(f1, int(p), 1), (f2, int(p), 2)]
    return rows


def selftest(derived):
    rows = sessions(derived)
    files = [r[0] for r in rows]
    consts = [pilot.session_constants(f) for f in files[:2]]
    pop = {"reach": float(np.median([c["reach"] for c in consts])),
           "hand_mean": np.mean([c["hand_mean"] for c in consts], 0).tolist(),
           "head_y": float(np.mean([c["head_y"] for c in consts]))}
    keys = [k for k, *_ in pilot.CONDITIONS]
    for fn in files[:2]:
        ref = pilot.process_session((fn, pop))
        mine = session_tensors(fn, keys)
        for key in keys:
            band, m4 = COND[key]
            F = pilot.window_stats(mine[key]).reshape(len(mine[key]), len(pilot.CHANNELS), len(pilot.STATS))
            if m4 in ("i", "ii"):
                F[:, 6, 0] = 0.0
            if m4 == "static":
                F[:, pilot.LEVEL_IDX, 1] = 0.0
                F[:, pilot.LEVEL_IDX, 2:] = F[:, pilot.LEVEL_IDX, 0:1]
                F[:, pilot.RATE_IDX, :] = 0.0
            F = F.astype(np.float32)
            for fs, ch in pilot.FEATURE_SETS.items():
                a = F[:, ch, :].reshape(len(F), -1)
                b = ref["features"][fs][key]
                assert a.shape == b.shape and np.array_equal(a, b), (fn, key, fs, float(np.abs(a - b).max()))
        print("selftest ok:", os.path.basename(fn), len(keys), "conditions x", len(pilot.FEATURE_SETS), "feature sets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("derived")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--conditions", default="raw,lp4,m4ii,lp4_m4ii")
    ap.add_argument("--channels", default="primary", choices=list(pilot.FEATURE_SETS))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit-users", type=int, default=0, help="first N users only (smoke tests)")
    ap.add_argument("--win-seconds", type=float, default=10.0, help="window length (pilot: 10 s)")
    a = ap.parse_args()
    if a.win_seconds != 10.0:      # the pilot's window helpers read these module globals at call time
        pilot.WIN = int(a.win_seconds * pilot.FS)
    if a.selftest:
        selftest(a.derived)
        return
    if not a.out:
        sys.exit("give an output directory")
    os.makedirs(a.out, exist_ok=True)
    rows = sessions(a.derived)
    if a.limit_users:
        rows = rows[:2 * a.limit_users]
    conds = a.conditions.split(",")
    ch = pilot.FEATURE_SETS[a.channels]
    acc = {k: [] for k in conds}
    user, day, sess = [], [], []
    for i, (fn, p, dy) in enumerate(rows):
        T = session_tensors(fn, conds)
        n = len(T[conds[0]])
        for k in conds:
            acc[k].append(T[k][:, :, ch].astype(np.float32))
        user.append(np.full(n, p))
        day.append(np.full(n, dy))
        sess.append(np.full(n, i))
        print(f"{i + 1}/{len(rows)} {os.path.basename(fn)} {n} windows", flush=True)
    meta = dict(user=np.concatenate(user), day=np.concatenate(day), sess=np.concatenate(sess),
                files=np.array([os.path.basename(r[0]) for r in rows]),
                channels=np.array([pilot.CHANNELS[c] for c in ch]))
    for k in conds:
        np.savez(os.path.join(a.out, f"{k}.npz"), W=np.concatenate(acc[k]), **meta)
        print("wrote", k, flush=True)


if __name__ == "__main__":
    main()

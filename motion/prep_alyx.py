"""Clean and resample the Who-is-Alyx 90 Hz-group motion CSVs.

For every session (player, recording date) this writes one .npz with, on a
uniform 90 Hz grid:
  H, L, R   world positions of head (HMD), left and right controller [cm]
  yaw       unwrapped head heading [rad] (robust to looking up/down, see below)
  valid     True where every device had a clean pose
  ndt       native frame interval around each grid point [ms] (nuisance check only)
The derived files stay in data/ (not committed; CC BY-NC-SA).

Cleaning rules (documented in README):
  * a frame is invalid if any position or HMD quaternion value is NaN, or the HMD
    quaternion norm is off by more than 0.02 (the recorder's quaternions are
    corrupted for ~0.1% of frames);
  * tracking jumps: frame-to-frame speed > 5 m/s (head) or > 15 m/s (either
    controller), or heading change > 2000 deg/s; every raw frame within 0.5 s of
    such a jump is invalidated, as is the first 0.25 s after any NaN run;
  * resampling: linear interpolation between valid raw frames; a grid point is
    valid only if its two neighbouring valid raw frames are <= 0.1 s apart.
Heading: OpenVR convention, local -z is forward and +y is up.  With f and u the
world-frame forward and up vectors of the HMD, h = u_y*f - f_y*u is horizontal
and lies in the head's sagittal plane, so yaw = atan2(h_x, h_z) stays defined
when the user looks straight down or up (where the plain projection of f fails).

Usage: python -I prep_alyx.py RAW_DIR OUT_DIR
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

FS = 90.0
MAX_BRIDGE_S = 0.10
GLITCH_GUARD_S = 0.5
NAN_GUARD_S = 0.25
THR_HEAD_MS = 5.0     # m/s
THR_HAND_MS = 15.0    # m/s
THR_YAW_DPS = 2000.0  # deg/s
DEV = {"H": "hmd", "L": "left_controller", "R": "right_controller"}
COLS = ["timestamp", "delta_time_ms"] + ["%s_pos_%s" % (d, a) for d in DEV.values() for a in "xyz"] + \
       ["%s_rot_%s" % (d, a) for d in DEV.values() for a in "xyzw"]
THR_ROT_DPS = 2000.0  # deg/s; controller-orientation jumps are bridged, not invalidated


def heading(q):
    rot = Rot.from_quat(q)  # scalar-last (x, y, z, w)
    f = rot.apply([0.0, 0.0, -1.0])
    u = rot.apply([0.0, 1.0, 0.0])
    h = u[:, 1:2] * f - f[:, 1:2] * u
    return np.arctan2(h[:, 0], h[:, 2])


def guard(mask_events, t, half_width):
    """Invalidate every frame within half_width seconds of an event frame."""
    out = np.zeros(len(t), bool)
    ev = np.where(mask_events)[0]
    if len(ev) == 0:
        return out
    lo = np.searchsorted(t, t[ev] - half_width, side="left")
    hi = np.searchsorted(t, t[ev] + half_width, side="right")
    diff = np.zeros(len(t) + 1, int)
    np.add.at(diff, lo, 1)
    np.add.at(diff, hi, -1)
    return np.cumsum(diff[:-1]) > 0


def clean_file(fn):
    df = pd.read_csv(fn, usecols=COLS)
    t0_abs = pd.Timestamp(df["timestamp"].iloc[0])
    t = df["delta_time_ms"].to_numpy(float) / 1000.0
    keep = np.concatenate([[True], np.diff(t) > 0])  # drop non-increasing stamps (none expected)
    df, t = df[keep], t[keep]
    P = {k: df[["%s_pos_%s" % (d, a) for a in "xyz"]].to_numpy(float) for k, d in DEV.items()}
    q = df[["hmd_rot_%s" % a for a in "xyzw"]].to_numpy(float)
    n = len(t)
    nan = np.zeros(n, bool)
    for X in P.values():
        nan |= np.isnan(X).any(1)
    nan |= np.isnan(q).any(1)
    qn = np.linalg.norm(q, axis=1)
    badq = ~nan & (np.abs(qn - 1.0) > 0.02)
    ok = ~nan & ~badq
    stats = {"n_raw": int(n), "dur_min": float((t[-1] - t[0]) / 60), "median_dt_ms": float(np.median(np.diff(t)) * 1000),
             "frac_nan": float(nan.mean()), "frac_badquat": float(badq.mean())}
    # tracking jumps (between consecutive raw frames that both have data)
    dt = np.diff(t)
    events = np.zeros(n, bool)
    for k, X in P.items():
        both = ~np.isnan(X[1:]).any(1) & ~np.isnan(X[:-1]).any(1)
        sp = np.zeros(n - 1)
        sp[both] = np.linalg.norm(X[1:][both] - X[:-1][both], axis=1) / dt[both] / 100.0
        thr = THR_HEAD_MS if k == "H" else THR_HAND_MS
        e = np.concatenate([[False], sp > thr])
        stats["n_jump_" + k] = int(e.sum())
        events |= e
    yaw = np.full(n, np.nan)
    yaw[ok] = np.unwrap(heading(q[ok] / qn[ok, None]))
    iv = np.where(ok)[0]
    dy = np.abs(np.diff(yaw[iv])) / np.diff(t[iv])
    ey = np.zeros(n, bool)
    ey[iv[1:][np.degrees(dy) > THR_YAW_DPS]] = True
    stats["n_jump_yaw"] = int(ey.sum())
    events |= ey
    # first NAN_GUARD_S after each NaN run
    nan_end = np.zeros(n, bool)
    nan_end[1:] = nan[:-1] & ~nan[1:]
    bad = ~ok | guard(events, t, GLITCH_GUARD_S)
    # the guard is symmetric; its backward half mostly covers frames that are NaN anyway
    bad |= guard(nan_end, t, NAN_GUARD_S)
    valid_raw = ~bad
    stats["frac_raw_valid"] = float(valid_raw.mean())
    # orientations (used only by the extended, stronger-attacker feature set).  Bad
    # quaternions (NaN, norm off by > 0.02, or > 2000 deg/s jumps) are bridged by
    # interpolation between good ones; they do not change the validity mask.
    Q, qgood = {}, {}
    for k, d in DEV.items():
        qq = df[["%s_rot_%s" % (d, a) for a in "xyzw"]].to_numpy(float)
        nq = np.linalg.norm(qq, axis=1)
        good = ~np.isnan(qq).any(1) & (np.abs(nq - 1.0) <= 0.02)
        qq[good] /= nq[good, None]
        ig = np.where(good)[0]
        # sign continuity, then flag angular jumps
        sgn = np.ones(len(ig))
        dots = np.sum(qq[ig[1:]] * qq[ig[:-1]], axis=1)
        flip = np.concatenate([[False], dots < 0])
        sgn[np.cumsum(flip) % 2 == 1] = -1.0
        qq[ig] *= sgn[:, None]
        ang = 2 * np.arccos(np.clip(np.abs(dots), 0, 1)) / np.diff(t[ig])
        jump = np.zeros(n, bool)
        jump[ig[1:][np.degrees(ang) > THR_ROT_DPS]] = True
        good &= ~jump
        Q[k], qgood[k] = qq, good
        stats["frac_badquat_" + k] = float(1 - good.mean())
    return t, t0_abs, P, yaw, valid_raw, stats, Q, qgood


def resample_quat(t, q, good, tg):
    tv = t[good]
    qv = q[good].copy()
    # re-impose sign continuity on the good subsequence
    dots = np.sum(qv[1:] * qv[:-1], axis=1)
    flip = np.concatenate([[False], dots < 0])
    qv[np.cumsum(flip) % 2 == 1] *= -1.0
    i1 = np.clip(np.searchsorted(tv, tg, side="right"), 1, len(tv) - 1)
    i0 = i1 - 1
    w = np.clip((tg - tv[i0]) / (tv[i1] - tv[i0]), 0.0, 1.0)
    out = qv[i0] + w[:, None] * (qv[i1] - qv[i0])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, (tv[i1] - tv[i0]) > MAX_BRIDGE_S


def resample(t, P, yaw, valid_raw):
    tv = t[valid_raw]
    tg = np.arange(np.ceil(tv[0] * FS) / FS, tv[-1], 1.0 / FS)
    i1 = np.searchsorted(tv, tg, side="right")
    i1 = np.clip(i1, 1, len(tv) - 1)
    i0 = i1 - 1
    gap = tv[i1] - tv[i0]
    w = np.clip((tg - tv[i0]) / gap, 0.0, 1.0)
    valid = gap <= MAX_BRIDGE_S
    out = {}
    for k, X in P.items():
        Xv = X[valid_raw]
        out[k] = Xv[i0] + w[:, None] * (Xv[i1] - Xv[i0])
    yv = yaw[valid_raw]
    out["yaw"] = yv[i0] + w * (yv[i1] - yv[i0])
    # native frame interval around each grid point (raw stamps, valid or not)
    j = np.clip(np.searchsorted(t, tg, side="right"), 1, len(t) - 1)
    out["ndt"] = (t[j] - t[j - 1]) * 1000.0
    out["valid"] = valid
    return tg, out


def process_session(args):
    player, date, files, out_dir = args
    parts = []
    stats_all = []
    for fn in files:
        t, t0_abs, P, yaw, valid_raw, st, Q, qgood = clean_file(fn)
        tg, S = resample(t, P, yaw, valid_raw)
        for k in DEV:
            S["q" + k], longgap = resample_quat(t, Q[k], qgood[k], tg)
            st["frac_valid_grid_with_quat_gap_gt_0.1s_" + k] = float((longgap & S["valid"]).mean())
        st["file"] = os.path.basename(fn)
        st["frac_grid_valid"] = float(S["valid"].mean())
        stats_all.append(st)
        parts.append((t0_abs, tg, S))
    parts.sort(key=lambda p: p[0])
    # concatenate parts (player 67 day 1 has two files after a SteamVR crash),
    # separated by one invalid sample so that no filter or window crosses the cut
    keys = ["H", "L", "R", "yaw", "ndt", "valid", "qH", "qL", "qR"]
    cat = {k: [] for k in keys}
    tt = []
    t_off = 0.0
    for i, (_, tg, S) in enumerate(parts):
        if i > 0:
            for k in keys:
                sep = np.zeros((1,) + S[k].shape[1:], S[k].dtype)
                if k.startswith("q"):
                    sep[0, 3] = 1.0  # identity rotation; the sample is invalid anyway
                cat[k].append(sep)
            tt.append(np.array([t_off]))
            t_off += 1.0 / FS
        for k in keys:
            cat[k].append(S[k])
        tt.append(tg - tg[0] + t_off)
        t_off = tt[-1][-1] + 1.0 / FS
    res = {k: np.concatenate(v) for k, v in cat.items()}
    res["t"] = np.concatenate(tt)
    fn_out = os.path.join(out_dir, "p%s_%s.npz" % (player, date))
    np.savez(fn_out, H=res["H"].astype(np.float32), L=res["L"].astype(np.float32), R=res["R"].astype(np.float32),
             yaw=res["yaw"].astype(np.float64), ndt=res["ndt"].astype(np.float32), valid=res["valid"], t=res["t"],
             qH=res["qH"].astype(np.float32), qL=res["qL"].astype(np.float32), qR=res["qR"].astype(np.float32))
    return {"player": player, "date": date, "n_grid": int(len(res["t"])), "frac_valid": float(res["valid"].mean()),
            "parts": stats_all}


def main():
    raw, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    sessions = {}
    for fn in sorted(glob.glob(os.path.join(raw, "players", "*", "*", "vr-controllers*.csv"))):
        player, date = fn.split(os.sep)[-3], fn.split(os.sep)[-2]
        sessions.setdefault((player, date), []).append(fn)
    jobs = [(p, d, fs, out_dir) for (p, d), fs in sorted(sessions.items())]
    with Pool(min(35, len(jobs))) as pool:
        res = pool.map(process_session, jobs)
    with open(os.path.join(out_dir, "prep_stats.json"), "w") as f:
        json.dump(res, f, indent=1)
    for r in res:
        print(r["player"], r["date"], r["n_grid"], "%.4f" % r["frac_valid"],
              " ".join("%s:jH%d,jL%d,jR%d,jY%d" % (s["file"], s["n_jump_H"], s["n_jump_L"], s["n_jump_R"], s["n_jump_yaw"]) for s in r["parts"]))


if __name__ == "__main__":
    main()

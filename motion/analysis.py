"""Motion study: cross-day identification under minimizers on "Who is Alyx?".

Cross-session closed-set identification of 34 users (90 Hz group) from 10 s
windows of head-and-controller motion, under band-limiting and body-normalization
conditions that are applied to the per-frame streams BEFORE window features are
computed.  Windows, feature sets and classifiers are identical across conditions.

Feature sets
  primary   the specified set: hand positions relative to the head in a head-yaw
            frame, head height, their velocities, hand speeds, head horizontal
            speed and yaw rate (18 channels x 7 window statistics = 126 features)
  extended  primary + head pitch/roll proxies and controller orientation in the
            head-yaw frame, with their rates (46 channels, 322 features); a
            stronger-attacker robustness check, not part of the specified design

Usage: python -I analysis.py DERIVED_DIR RESULTS_DIR [PRIVATE_DIR] [SUMMARY_CSV]
  DERIVED_DIR  output of prep_alyx.py (data/alyx/derived_v2; not committed)
  RESULTS_DIR  aggregate results only (motion.json, motion.csv)
  PRIVATE_DIR  optional; per-user outputs (kept out of the project)
  SUMMARY_CSV  optional; dataset demographics, used only for a head-height check
"""
import csv
import glob
import json
import os
import sys
import time
from datetime import date
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as Rot
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 90.0
WIN = int(10 * FS)          # 10 s windows, non-overlapping in train and test
EDGE = int(3 * FS)          # trimmed at both ends of every contiguous valid segment
PADLEN = int(3 * FS)        # odd-extension padding for the zero-phase filters
ORDER = 4                   # Butterworth order per pass (sosfiltfilt doubles it)
N_BOOT = 10000
SEED = 0
N_JOBS = 40

BANDS = {
    "lp1": ("lowpass", 1.0),
    "bp1_4": ("bandpass", (1.0, 4.0)),
    "bp4_12": ("bandpass", (4.0, 12.0)),
    "hp12": ("highpass", 12.0),
    "lp4": ("lowpass", 4.0),
    "lp12": ("lowpass", 12.0),
}
# key, label, band, body normalization, group, renderable pose stream?
CONDITIONS = [
    ("raw", "Raw", None, None, "primary", True),
    ("lp1", "Band < 1 Hz", "lp1", None, "primary", True),
    ("bp1_4", "Band 1-4 Hz", "bp1_4", None, "primary", False),
    ("bp4_12", "Band 4-12 Hz", "bp4_12", None, "primary", False),
    ("hp12", "Band > 12 Hz", "hp12", None, "primary", False),
    ("m4i", "M4(i): window head-height centering + reach scaling", None, "i", "primary", True),
    ("m4ii", "M4(ii): M4(i) + session mean hand-offset removal", None, "ii", "primary", True),
    ("lp4_m4ii", "Low-pass < 4 Hz + M4(ii)", "lp4", "ii", "primary", True),
    ("lp4", "Low-pass < 4 Hz", "lp4", None, "supplementary", True),
    ("lp12", "Low-pass < 12 Hz", "lp12", None, "supplementary", True),
    ("lp4_m4i", "Low-pass < 4 Hz + M4(i)", "lp4", "i", "supplementary", True),
    ("static", "Window means only (posture/proportions, no motion)", None, "static", "supplementary", True),
]
LEVEL = ["L_lat", "L_up", "L_fwd", "R_lat", "R_up", "R_fwd", "head_y"]
ORI = ["head_fwd_up", "head_right_up"] + ["%s%s_%s" % (h, v, a) for h in "LR" for v in ("fwd", "up") for a in ("lat", "up", "fwd")]
CHANNELS = (LEVEL + ["v_" + n for n in LEVEL] + ["speed_L", "speed_R", "head_hspeed", "yaw_rate"]
            + ORI + ["v_" + n for n in ORI])          # 7 + 7 + 4 + 14 + 14 = 46
LEVEL_IDX = list(range(0, 7)) + list(range(18, 32))   # channels that are positions/directions
RATE_IDX = list(range(7, 18)) + list(range(32, 46))   # channels that are rates
FEATURE_SETS = {"primary": list(range(0, 18)), "extended": list(range(0, 46))}
STATS = ["mean", "std", "p05", "p25", "p50", "p75", "p95"]


def sos_for(band):
    kind, fc = BANDS[band]
    return butter(ORDER, fc, btype=kind, fs=FS, output="sos")


def body_relative(d):
    """Per-frame streams (24 columns): L(3) R(3) hands minus head in the head-yaw frame
    (lateral +right, up, forward) [cm]; head_y; head_x, head_z (world, for speed);
    yaw (unwrapped heading); 14 orientation direction cosines (head forward/right
    vertical components; controller forward (-z) and up (+y) axes in the head-yaw frame)."""
    H, L, R = d["H"].astype(np.float64), d["L"].astype(np.float64), d["R"].astype(np.float64)
    yaw = d["yaw"].astype(np.float64)
    c, s = np.cos(yaw), np.sin(yaw)

    def align(V):
        return np.stack([-(c * V[:, 0] - s * V[:, 2]), V[:, 1], s * V[:, 0] + c * V[:, 2]], 1)

    rH = Rot.from_quat(d["qH"].astype(np.float64))
    ori = [rH.apply([0.0, 0.0, -1.0])[:, 1:2], rH.apply([1.0, 0.0, 0.0])[:, 1:2]]
    for k in ("qL", "qR"):
        rc = Rot.from_quat(d[k].astype(np.float64))
        ori += [align(rc.apply([0.0, 0.0, -1.0])), align(rc.apply([0.0, 1.0, 0.0]))]
    return np.concatenate([align(L - H), align(R - H), H[:, 1:2], H[:, 0:1], H[:, 2:3], yaw[:, None]] + ori, 1)


def segments(valid):
    v = np.concatenate([[False], valid, [False]])
    dv = np.diff(v.astype(int))
    starts, ends = np.flatnonzero(dv == 1), np.flatnonzero(dv == -1)
    return [(a, b) for a, b in zip(starts, ends) if b - a >= WIN + 2 * EDGE]


def window_starts(a, b):
    return np.arange(a + EDGE, b - EDGE - WIN + 1, WIN)


def derive(Xs):
    """46 per-frame feature channels (order = CHANNELS) from processed streams of one segment."""
    g = lambda x: np.gradient(x, 1.0 / FS, axis=0)
    pos = Xs[:, :7]
    vel = g(pos)
    spL = np.linalg.norm(vel[:, 0:3], axis=1)
    spR = np.linalg.norm(vel[:, 3:6], axis=1)
    hsp = np.hypot(g(Xs[:, 7]), g(Xs[:, 8]))
    yr = g(Xs[:, 9])
    ori = Xs[:, 10:24]
    return np.concatenate([pos, vel, spL[:, None], spR[:, None], hsp[:, None], yr[:, None], ori, g(ori)], 1)


def window_stats(W):
    """W: (n_win, WIN, n_ch) -> (n_win, n_ch * 7), channel-major, STATS-minor."""
    pct = np.percentile(W, [5, 25, 50, 75, 95], axis=1)
    F = np.stack([W.mean(1), W.std(1), pct[0], pct[1], pct[2], pct[3], pct[4]], 2)
    return F.reshape(len(W), -1)


def analysis_windows(valid):
    segs = segments(valid)
    return segs, [(si, w) for si, (a, b) in enumerate(segs) for w in window_starts(a, b)]


def session_constants(fn):
    """Raw per-session reach, mean hand offsets and head height (descriptive values and
    the canonical body used to render normalized streams for the utility proxy)."""
    d = np.load(fn)
    X = body_relative(d)
    segs, starts = analysis_windows(d["valid"])
    idx = np.concatenate([np.arange(w, w + WIN) for _, w in starts])
    dist = np.concatenate([np.linalg.norm(X[idx, 0:3], axis=1), np.linalg.norm(X[idx, 3:6], axis=1)])
    return {"reach": float(np.percentile(dist, 95)), "hand_mean": X[idx, 0:6].mean(0).tolist(),
            "head_y": float(X[idx, 6].mean())}


def process_session(args):
    fn, pop = args
    d = np.load(fn)
    Xraw = body_relative(d)
    segs, starts = analysis_windows(d["valid"])
    ndt = d["ndt"].astype(np.float64)
    sos_cache = {b: sos_for(b) for b in BANDS}
    out = {"file": os.path.basename(fn), "n_windows": len(starts), "features": {fs: {} for fs in FEATURE_SETS},
           "utility": {}}
    # nuisance check: native frame-interval statistics of the same windows
    Wt = np.stack([ndt[w:w + WIN] for _, w in starts])[:, :, None]
    out["timing_only"] = window_stats(Wt).astype(np.float32)
    widx = [np.arange(w - segs[si][0], w - segs[si][0] + WIN) for si, w in starts]

    def run_condition(band, m4):
        proc = []
        for a, b in segs:
            Xs = Xraw[a:b].copy()
            if band is not None:
                Xs = sosfiltfilt(sos_cache[band], Xs, axis=0, padtype="odd", padlen=min(PADLEN, len(Xs) - 1))
            proc.append(Xs)
        reach = None
        if m4 in ("i", "ii"):
            hands = np.concatenate([proc[si][ix, 0:6] for (si, _), ix in zip(starts, widx)])
            dist = np.concatenate([np.linalg.norm(hands[:, 0:3], axis=1), np.linalg.norm(hands[:, 3:6], axis=1)])
            reach = np.percentile(dist, 95)              # per-session arm-reach estimate
            offs = (hands / reach).mean(0) if m4 == "ii" else np.zeros(6)
            for Xs in proc:
                Xs[:, 0:6] = Xs[:, 0:6] / reach - offs
        der = [derive(Xs) for Xs in proc]
        W = np.stack([der[si][ix] for (si, _), ix in zip(starts, widx)])  # (n_win, WIN, 46)
        if m4 in ("i", "ii"):
            W[:, :, 6] -= W[:, :, 6].mean(1, keepdims=True)    # window head-height centering
        if m4 == "static":
            W[:, :, LEVEL_IDX] = W[:, :, LEVEL_IDX].mean(1, keepdims=True)
            W[:, :, RATE_IDX] = 0.0
        return W, reach

    Wraw = None
    for key, label, band, m4, group, renderable in CONDITIONS:
        W, reach = run_condition(band, m4)
        if key == "raw":
            Wraw = W
        F = window_stats(W).reshape(len(W), len(CHANNELS), len(STATS))
        # features that are constant by construction are set exactly, so that float rounding
        # residue (~1e-14) is not blown up to unit variance by the LR standardizer
        if m4 in ("i", "ii"):
            F[:, 6, 0] = 0.0                       # window mean of window-centred head height
        if m4 == "static":
            F[:, LEVEL_IDX, 1] = 0.0               # no within-window variation
            F[:, LEVEL_IDX, 2:] = F[:, LEVEL_IDX, 0:1]
            F[:, RATE_IDX, :] = 0.0
        F = F.astype(np.float32)
        for fs, ch in FEATURE_SETS.items():
            out["features"][fs][key] = F[:, ch, :].reshape(len(W), -1)
        # ---- signal proxy on the hand trajectories (relative to head, head-yaw frame) ----
        hr, hp = Wraw[:, :, 0:6].reshape(-1, 6), W[:, :, 0:6].reshape(-1, 6).copy()
        vr, vp = Wraw[:, :, 7:13].reshape(-1, 6), W[:, :, 7:13].reshape(-1, 6).copy()
        yr_, yp = Wraw[:, :, 6].reshape(-1), W[:, :, 6].reshape(-1).copy()
        if m4 in ("i", "ii"):
            # variance proxy: undo the per-session gain (M4 keeps motion up to a per-user scale)
            hs, vs = hp * reach, vp * reach
            # displacement proxy: render on a canonical body (population reach, offsets, head height)
            hp = hp * pop["reach"] + (np.asarray(pop["hand_mean"]) if m4 == "ii" else 0.0)
            yp = yp + pop["head_y"]
        else:
            hs, vs = hp, vp
        u = {"pos_var_retained": float(hs.var(0).sum() / hr.var(0).sum()),
             "vel_var_retained": float(vs.var(0).sum() / vr.var(0).sum())}
        if renderable:
            dh = hp - hr
            u["hand_rms_change_cm"] = float(np.sqrt(np.mean(np.concatenate([(dh[:, 0:3] ** 2).sum(1), (dh[:, 3:6] ** 2).sum(1)]))))
            u["head_height_rms_change_cm"] = float(np.sqrt(np.mean((yp - yr_) ** 2)))
        out["utility"][key] = u
    return out


def make_clf(name):
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=N_JOBS, random_state=SEED)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def evaluate(Xtr, ytr, Xte, yte, clf_name, users):
    clf = make_clf(clf_name)
    clf.fit(Xtr, ytr)
    P = clf.predict_proba(Xte)
    classes = clf.classes_
    pred = classes[P.argmax(1)]
    acc, mv = {}, {}
    for u in users:
        m = yte == u
        acc[u] = float(np.mean(pred[m] == u))
        counts = np.array([np.sum(pred[m] == c) for c in classes])
        top = np.flatnonzero(counts == counts.max())
        win = top[np.argmax(P[m][:, top].sum(0))] if len(top) > 1 else top[0]   # ties: summed probability
        mv[u] = float(classes[win] == u)
    return acc, mv, float(np.mean(pred == yte)), pred


DATES = {}  # (user, day) -> date ordinal, filled in main(); used by the recording-date diagnostic


def date_diagnostic(yte, pred, tr, te, users):
    """For misclassified test windows: mean |date(train session of predicted user) - date(test
    session)| in days, and the same quantity expected if the wrong user were drawn uniformly."""
    obs, exp = [], []
    for u in users:
        m = (yte == u) & (pred != u)
        if not m.any():
            continue
        dte = DATES[(u, te)]
        others = np.array([abs(DATES[(v, tr)] - dte) for v in users if v != u], float)
        obs += [abs(DATES[(v, tr)] - dte) for v in pred[m]]
        exp += [others.mean()] * int(m.sum())
    return obs, exp


def software_versions():
    import platform
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__}


def boot_ci(per_user, idx):
    bs = np.asarray(per_user)[idx].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


DIRECTIONS = ((1, 2), (2, 1))
_SHARED = {}  # feature matrices for the forked LR workers


def _lr_job(args):
    from threadpoolctl import threadpool_limits
    name, tr, te = args
    X, y, day, users = _SHARED["mats"][name], _SHARED["y"], _SHARED["day"], _SHARED["users"]
    with threadpool_limits(limits=1):
        res = evaluate(X[day == tr], y[day == tr], X[day == te], y[day == te], "lr", users)
    return name, tr, te, res


def summarize(fits, y, day, users, boot_idx):
    """fits: {(tr, te): (acc, mv, micro, pred)} -> summary dict, per-user acc, per-user MV."""
    dirs = {}
    obs, exp = [], []
    for tr, te in DIRECTIONS:
        acc, mv, micro, pred = fits[(tr, te)]
        dirs["%d->%d" % (tr, te)] = {"acc": acc, "mv": mv, "micro": micro}
        o, e = date_diagnostic(y[day == te], pred, tr, te, users)
        obs += o
        exp += e
    acc_u = np.array([np.mean([dirs[k]["acc"][u] for k in dirs]) for u in users])
    mv_u = np.array([np.mean([dirs[k]["mv"][u] for k in dirs]) for u in users])
    r = {"window_acc": float(acc_u.mean()), "window_acc_ci95": boot_ci(acc_u, boot_idx),
         "majority_vote_acc": float(mv_u.mean()), "majority_vote_acc_ci95": boot_ci(mv_u, boot_idx),
         "per_direction": {k: {"window_acc": float(np.mean(list(v["acc"].values()))), "micro_window_acc": v["micro"],
                               "majority_vote_acc": float(np.mean(list(v["mv"].values())))} for k, v in dirs.items()},
         "errors_recording_date_gap_days": {"observed_mean": float(np.mean(obs)) if obs else None,
                                            "expected_mean_if_uniform": float(np.mean(exp)) if exp else None,
                                            "n_errors": len(obs)}}
    return r, acc_u, mv_u


def main():
    t_start = time.time()
    derived, res_dir = sys.argv[1], sys.argv[2]
    priv = sys.argv[3] if len(sys.argv) > 3 else None
    summary_csv = sys.argv[4] if len(sys.argv) > 4 else None
    os.makedirs(res_dir, exist_ok=True)
    if priv:
        os.makedirs(priv, exist_ok=True)
    sess = {}
    for fn in sorted(glob.glob(os.path.join(derived, "p*_*.npz"))):
        player, dt = os.path.basename(fn)[1:-4].split("_")
        sess.setdefault(player, []).append((dt, fn))
    users = sorted(p for p, v in sess.items() if len(v) == 2)
    day_of, gaps, files = {}, [], []
    for p in users:
        (d1, f1), (d2, f2) = sorted(sess[p])
        day_of[f1], day_of[f2] = 1, 2
        files += [f1, f2]
        gaps.append((date.fromisoformat(d2) - date.fromisoformat(d1)).days)
        DATES[(p, 1)], DATES[(p, 2)] = date.fromisoformat(d1).toordinal(), date.fromisoformat(d2).toordinal()
    with Pool(min(34, len(files))) as pool:
        consts = pool.map(session_constants, files)
    pop = {"reach": float(np.median([c["reach"] for c in consts])),
           "hand_mean": np.mean([c["hand_mean"] for c in consts], 0).tolist(),
           "head_y": float(np.mean([c["head_y"] for c in consts]))}
    with Pool(min(34, len(files))) as pool:
        outs = pool.map(process_session, [(f, pop) for f in files])
    t_feat = time.time()
    print("features done in %.1f s" % (t_feat - t_start), flush=True)

    player_of = {f: os.path.basename(f)[1:-4].split("_")[0] for f in files}
    y = np.concatenate([np.full(o["n_windows"], player_of[f]) for f, o in zip(files, outs)])
    day = np.concatenate([np.full(o["n_windows"], day_of[f]) for f, o in zip(files, outs)])
    n_users = len(users)
    boot_idx = np.random.default_rng(SEED).integers(0, n_users, size=(N_BOOT, n_users))

    # ---- all feature matrices (identical windows and labels) ----
    variants = [("all_bands", ["lp1", "bp1_4", "bp4_12", "hp12"]), ("bands_below_12Hz", ["lp1", "bp1_4", "bp4_12"]),
                ("bands_below_4Hz", ["lp1", "bp1_4"])]
    mats = {}
    for fs in FEATURE_SETS:
        for key, *_ in CONDITIONS:
            mats[(fs, key)] = np.concatenate([o["features"][fs][key] for o in outs]).astype(np.float64)
    # attacker-strength check: a band-aware attacker sees the primary features of each band of
    # the raw stream side by side; does adding the > 4 Hz (or > 12 Hz) bands add identity?
    for name, keys in variants:
        mats[("bandaware", name)] = np.concatenate(
            [np.concatenate([o["features"]["primary"][k] for k in keys], 1) for o in outs]).astype(np.float64)
    mats[("timing", "timing_only")] = np.concatenate([o["timing_only"] for o in outs]).astype(np.float64)
    # ---- fits: LR in parallel (forked workers, single-threaded BLAS), then RF (40 threads each) ----
    _SHARED.update(mats=mats, y=y, day=day, users=users)
    jobs = [(name, tr, te) for name in mats if name[0] != "timing" for tr, te in DIRECTIONS]
    jobs.sort(key=lambda j: -mats[j[0]].shape[1])  # widest (slowest) fits first
    t0 = time.time()
    with __import__("multiprocessing").get_context("fork").Pool(36) as pool:
        lr_out = pool.map(_lr_job, jobs, chunksize=1)
    fits = {(name, "lr"): {} for name in mats}
    for name, tr, te, res in lr_out:
        fits[(name, "lr")][(tr, te)] = res
    print("LR fits done in %.0f s" % (time.time() - t0), flush=True)
    t0 = time.time()
    for name, X in mats.items():
        fits[(name, "rf")] = {(tr, te): evaluate(X[day == tr], y[day == tr], X[day == te], y[day == te], "rf", users)
                              for tr, te in DIRECTIONS}
    print("RF fits done in %.0f s" % (time.time() - t0), flush=True)
    t_fit = time.time()

    results, per_user = {}, {}
    for fs in FEATURE_SETS:
        results[fs] = {}
        for key, *_ in CONDITIONS:
            results[fs][key] = {}
            for clf_name in ("rf", "lr"):
                r, acc_u, mv_u = summarize(fits[((fs, key), clf_name)], y, day, users, boot_idx)
                results[fs][key][clf_name] = r
                per_user[(fs, key, clf_name)] = (acc_u, mv_u)
                print("%-8s %-9s %-3s window %.3f [%.3f, %.3f]  MV %.3f [%.3f, %.3f]" % (
                    fs, key, clf_name, r["window_acc"], *r["window_acc_ci95"], r["majority_vote_acc"],
                    *r["majority_vote_acc_ci95"]), flush=True)
        # paired differences (same users, same bootstrap resamples)
        refs = {"lp4_m4ii": ["raw", "lp4"], "lp4_m4i": ["raw", "lp4"]}
        for key, *_ in CONDITIONS:
            for clf_name in ("rf", "lr"):
                a, m = per_user[(fs, key, clf_name)]
                for ref in refs.get(key, ["raw"]):
                    a0, m0 = per_user[(fs, ref, clf_name)]
                    rr = results[fs][key][clf_name]
                    rr["diff_window_vs_" + ref] = float((a - a0).mean())
                    rr["diff_window_vs_%s_ci95" % ref] = boot_ci(a - a0, boot_idx)
                    rr["diff_mv_vs_" + ref] = float((m - m0).mean())
                    rr["diff_mv_vs_%s_ci95" % ref] = boot_ci(m - m0, boot_idx)
    checks = {}
    mb = {}
    for name, keys in variants:
        for clf_name in ("rf", "lr"):
            r, acc_u, mv_u = summarize(fits[(("bandaware", name), clf_name)], y, day, users, boot_idx)
            mb["%s__%s" % (name, clf_name)] = r
            per_user[("bandaware", name, clf_name)] = (acc_u, mv_u)
            print("band-aware %-17s %s window %.3f [%.3f, %.3f] MV %.3f" % (name, clf_name, r["window_acc"],
                  *r["window_acc_ci95"], r["majority_vote_acc"]), flush=True)
    for clf_name in ("rf", "lr"):
        a, m = per_user[("bandaware", "all_bands", clf_name)]
        for other in ("bands_below_12Hz", "bands_below_4Hz"):
            a0, m0 = per_user[("bandaware", other, clf_name)]
            mb["all_minus_%s__%s" % (other, clf_name)] = {
                "diff_window": float((a - a0).mean()), "diff_window_ci95": boot_ci(a - a0, boot_idx),
                "diff_mv": float((m - m0).mean()), "diff_mv_ci95": boot_ci(m - m0, boot_idx)}
    checks["band_aware_attacker_primary_features"] = mb
    # nuisance check: can the native frame timing alone identify users across days?
    checks["timing_only_rf"] = summarize(fits[(("timing", "timing_only"), "rf")], y, day, users, boot_idx)[0]
    print("timing-only check: window %.3f MV %.3f" % (checks["timing_only_rf"]["window_acc"],
                                                       checks["timing_only_rf"]["majority_vote_acc"]), flush=True)
    # descriptive checks on the anthropometric cue
    hy = {player_of[f]: {} for f in files}
    for f, c in zip(files, consts):
        hy[player_of[f]][day_of[f]] = c["head_y"]
    dhead = np.array([abs(hy[u][2] - hy[u][1]) for u in users])
    checks["head_height_day_to_day_abs_change_cm"] = {"median": float(np.median(dhead)), "max": float(dhead.max()),
                                                      "n_users_over_10cm": int((dhead > 10).sum())}
    if summary_csv:
        rep = {}
        with open(summary_csv) as f:
            for row in csv.DictReader(f):
                try:
                    rep[str(int(row["player_id"]))] = float(row["height in cm"])
                except (ValueError, KeyError):
                    pass
        uu = [u for u in users if str(int(u)) in rep]
        hm = np.array([(hy[u][1] + hy[u][2]) / 2 for u in uu])
        hr_ = np.array([rep[str(int(u))] for u in uu])
        checks["head_height_vs_reported_height"] = {"pearson_r": float(np.corrcoef(hm, hr_)[0, 1]), "n": len(uu)}
    util = {}
    for key, *_ in CONDITIONS:
        rows = [o["utility"][key] for o in outs]
        util[key] = {m: {"mean": float(np.mean([r[m] for r in rows])), "min": float(np.min([r[m] for r in rows])),
                         "max": float(np.max([r[m] for r in rows]))} for m in rows[0]}
    reach_raw = np.array([c["reach"] for c in consts])
    wpu = [int(((y == u) & (day == d_)).sum()) for u in users for d_ in (1, 2)]
    meta = {
        "dataset": "Who is Alyx? (Rack et al. 2023, Frontiers in Virtual Reality, doi:10.3389/frvir.2023.1272234)",
        "dataset_version": "GitHub cschell/who-is-alyx tag v2.1 (commit eecdd254), Zenodo doi:10.5281/zenodo.8379914",
        "license": "CC BY-NC-SA 4.0",
        "subset": "players 42-76 (fixed-rate recordings, nominal 90 Hz) with two sessions on different days",
        "n_users": n_users, "chance": 1.0 / n_users, "users": users,
        "days_between_sessions": {"median": float(np.median(gaps)), "min": int(min(gaps)), "max": int(max(gaps))},
        "windows": {"day1": int((day == 1).sum()), "day2": int((day == 2).sum())},
        "windows_per_user_session": {"min": int(min(wpu)), "median": float(np.median(wpu)), "max": int(max(wpu))},
        "window_s": WIN / FS, "edge_trim_s": EDGE / FS, "fs_hz": FS,
        "filters": "Butterworth order %d per pass, zero-phase sosfiltfilt (forward-backward: order %d, -6 dB at the edges), odd padding %d samples" % (ORDER, 2 * ORDER, PADLEN),
        "bands_hz": {k: v[1] for k, v in BANDS.items()},
        "feature_sets": {fs: {"channels": [CHANNELS[i] for i in ch], "stats": STATS, "n_features": len(ch) * len(STATS)}
                         for fs, ch in FEATURE_SETS.items()},
        "classifiers": {"rf": "RandomForestClassifier(n_estimators=500, max_features='sqrt', random_state=0)",
                        "lr": "StandardScaler + LogisticRegression(C=1.0, lbfgs, multinomial, max_iter=5000)"},
        "bootstrap": "%d resamples of the 34 users, percentile 95%% CI; models are not refit per resample" % N_BOOT,
        "population_constants_for_utility_rendering": pop,
        "raw_session_reach_cm_p95": {"median": float(np.median(reach_raw)), "min": float(reach_raw.min()), "max": float(reach_raw.max())},
        "runtime_s": {"features": round(t_feat - t_start, 1), "fits": round(t_fit - t_feat, 1),
                      "total": round(time.time() - t_start, 1)},
        "software": software_versions(),
    }
    out = {"meta": meta,
           "conditions": [{"key": k, "label": lab, "band": b, "body_norm": m4, "group": g} for k, lab, b, m4, g, _ in CONDITIONS],
           "results": results, "checks": checks, "utility_proxy": util}
    with open(os.path.join(res_dir, "motion.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(res_dir, "motion.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature_set", "condition", "label", "group", "classifier", "window_acc", "window_ci_lo", "window_ci_hi",
                    "mv_acc", "mv_ci_lo", "mv_ci_hi", "diff_window_vs_raw", "diff_window_ci_lo", "diff_window_ci_hi",
                    "diff_mv_vs_raw", "diff_mv_ci_lo", "diff_mv_ci_hi", "window_acc_1to2", "window_acc_2to1",
                    "hand_pos_var_retained", "hand_vel_var_retained", "hand_rms_change_cm", "head_height_rms_change_cm", "chance"])
        f4 = lambda v: "%.4f" % v
        for fs in FEATURE_SETS:
            for key, label, band, m4, group, _ in CONDITIONS:
                u = util[key]
                for clf_name, r in results[fs][key].items():
                    w.writerow([fs, key, label, group, clf_name, f4(r["window_acc"]), *map(f4, r["window_acc_ci95"]),
                                f4(r["majority_vote_acc"]), *map(f4, r["majority_vote_acc_ci95"]),
                                f4(r["diff_window_vs_raw"]), *map(f4, r["diff_window_vs_raw_ci95"]),
                                f4(r["diff_mv_vs_raw"]), *map(f4, r["diff_mv_vs_raw_ci95"]),
                                f4(r["per_direction"]["1->2"]["window_acc"]), f4(r["per_direction"]["2->1"]["window_acc"]),
                                "%.5f" % u["pos_var_retained"]["mean"], "%.5f" % u["vel_var_retained"]["mean"],
                                "%.2f" % u["hand_rms_change_cm"]["mean"] if "hand_rms_change_cm" in u else "",
                                "%.2f" % u["head_height_rms_change_cm"]["mean"] if "head_height_rms_change_cm" in u else "",
                                f4(1.0 / n_users)])
        r = checks["timing_only_rf"]
        w.writerow(["timing_only", "timing_only", "Nuisance check: native frame-interval statistics only", "check", "rf",
                    f4(r["window_acc"]), *map(f4, r["window_acc_ci95"]), f4(r["majority_vote_acc"]),
                    *map(f4, r["majority_vote_acc_ci95"])] + [""] * 8 + [""] * 4 + [f4(1.0 / n_users)])
    if priv:
        np.savez(os.path.join(priv, "per_user.npz"), users=np.array(users),
                 **{"%s__%s__%s__acc" % k: v[0] for k, v in per_user.items()},
                 **{"%s__%s__%s__mv" % k: v[1] for k, v in per_user.items()})
    print("total runtime %.1f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()

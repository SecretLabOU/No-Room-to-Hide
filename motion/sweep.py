"""Level sweep for the shallow motion attackers (neural/SWEEP_PLAN.md).

Usage:
  python -I motion/sweep.py data/alyx/derived_v2 results/sweep_motion_shallow.json

Adds the low-pass cutoffs 8, 2, and 0.5 Hz to the pilot's conditions (same filter design) and runs the pilot's own
feature pipeline (motion/analysis.py process_session) and classifiers (RF, LR; 18 channels, 126 features) for every
sweep level: raw; low-pass at 12, 8, 4, 2, 1, 0.5 Hz; and the body-normalization ladder M4(i), M4(ii), and window
means only. Head-centring alone comes from motion/posthoc2.py. Each attacker is retrained on each level.
Distortion is the pilot's utility proxy (hand-position and head-height RMS change in cm after rendering on the
canonical body, and the fraction of hand-velocity variance kept), averaged over sessions. Levels the pilot already ran
must reproduce results/motion.json exactly. For raw motion and M4(ii), it also scores votes over consecutive
blocks of 1, 6, 12, 30, and 90 test windows and over the whole session (Fig. 2a), from the same exact refit. The first
post hoc refit missed one LR vote under M4(ii) (deviations log, item 18). Writes aggregate results only.
"""
import glob
import importlib.util
import json
import multiprocessing
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("pilot", os.path.join(ROOT, "motion", "analysis.py"))
pilot = importlib.util.module_from_spec(spec)
sys.modules["pilot"] = pilot          # so worker processes can resolve the pilot's functions by name
spec.loader.exec_module(pilot)

EXTRA = {"lp8": ("lowpass", 8.0), "lp2": ("lowpass", 2.0), "lp05": ("lowpass", 0.5)}
for key, band in EXTRA.items():
    pilot.BANDS[key] = band
    pilot.CONDITIONS.append((key, f"Low-pass < {band[1]:g} Hz (sweep)", key, None, "sweep", True))
LEVELS = ["raw", "lp12", "lp8", "lp4", "lp2", "lp1", "lp05", "m4i", "m4ii", "static"]
BLOCKS = [1, 6, 12, 30, 90, 0]        # windows per vote (10 s to 15 min); 0 = the whole session
AGG_LEVELS = ("raw", "m4ii")
_SHARED = {}
def provenance(started, code):
    """Code hashes, command line, package versions, and times, for the results file."""
    import datetime
    import hashlib
    import platform
    import scipy
    import sklearn
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    return {"argv": sys.argv[1:], "started_utc": started,
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "code_sha256": {name: sha(path) for name, path in code.items()},
            "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                         "scikit-learn": sklearn.__version__}}


def now():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")



def vote(P, classes):
    pred = P.argmax(1)
    counts = np.bincount(pred, minlength=len(classes))
    top = np.flatnonzero(counts == counts.max())
    return classes[top[np.argmax(P[:, top].sum(0))]] if len(top) > 1 else classes[top[0]]


def per_user_scores(P, classes, yte, users, blocks=()):
    """Window and majority-vote accuracy per user and, for each b in blocks, the fraction of consecutive b-window
    blocks whose vote names the user (b = 0: the whole session's vote)."""
    pred = classes[P.argmax(1)]
    acc, mv, bv = {}, {}, {b: {} for b in blocks}
    for u in users:
        m = np.flatnonzero(yte == u)
        acc[u] = float(np.mean(pred[m] == u))
        mv[u] = float(vote(P[m], classes) == u)
        for b in blocks:
            bv[b][u] = mv[u] if b == 0 else float(np.mean([vote(P[m[k * b:(k + 1) * b]], classes) == u
                                                            for k in range(len(m) // b)]))
    return acc, mv, bv


def fit_job(args):
    from threadpoolctl import threadpool_limits
    level, clf, tr, te = args
    X, y, day, users = _SHARED["X"], _SHARED["y"], _SHARED["day"], _SHARED["users"]
    with threadpool_limits(limits=1 if clf == "lr" else None):
        m = pilot.make_clf(clf)
        m.fit(X[level][day == tr], y[day == tr])
        out = per_user_scores(m.predict_proba(X[level][day == te]), m.classes_, y[day == te], users,
                              BLOCKS if level in AGG_LEVELS else ())
    return (level, clf, tr, te), out


def ci(per_user, idx):
    bs = np.asarray(per_user)[idx].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    derived, out_json = sys.argv[1], sys.argv[2]
    started = now()
    sess = {}
    for fn in sorted(glob.glob(os.path.join(derived, "p*_*.npz"))):
        player, dt = os.path.basename(fn)[1:-4].split("_")
        sess.setdefault(player, []).append((dt, fn))
    users = sorted(p for p, v in sess.items() if len(v) == 2)
    day_of, files = {}, []
    for p in users:
        (d1, f1), (d2, f2) = sorted(sess[p])
        day_of[f1], day_of[f2] = 1, 2
        files += [f1, f2]
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(min(34, len(files))) as pool:
        consts = pool.map(pilot.session_constants, files)
    pop = {"reach": float(np.median([c["reach"] for c in consts])),
           "hand_mean": np.mean([c["hand_mean"] for c in consts], 0).tolist(),
           "head_y": float(np.mean([c["head_y"] for c in consts]))}
    with ctx.Pool(min(34, len(files))) as pool:
        outs = pool.map(pilot.process_session, [(f, pop) for f in files])
    player_of = {f: os.path.basename(f)[1:-4].split("_")[0] for f in files}
    y = np.concatenate([np.full(o["n_windows"], player_of[f]) for f, o in zip(files, outs)])
    day = np.concatenate([np.full(o["n_windows"], day_of[f]) for f, o in zip(files, outs)])
    X = {c: np.concatenate([o["features"]["primary"][c] for o in outs]).astype(np.float64) for c in LEVELS}
    _SHARED.update(X=X, y=y, day=day, users=users)
    boot = np.random.default_rng(pilot.SEED).integers(0, len(users), size=(pilot.N_BOOT, len(users)))
    jobs = [(c, clf, tr, te) for c in LEVELS for clf in ("rf", "lr") for tr, te in pilot.DIRECTIONS]
    results = {}
    with ctx.Pool(min(20, len([j for j in jobs if j[1] == "lr"]))) as pool:
        for key, out in pool.imap_unordered(fit_job, [j for j in jobs if j[1] == "lr"]):
            results[key] = out
            print("done", key, flush=True)
    for j in jobs:
        if j[1] == "rf":
            key, out = fit_job(j)
            results[key] = out
            print("done", key, flush=True)
    pilot_res = json.load(open(os.path.join(ROOT, "results", "motion.json")))
    res = {"note": "level sweep (neural/SWEEP_PLAN.md); post hoc; aggregate results only",
           "sweep_plan_sha256": __import__("hashlib").sha256(open(os.path.join(ROOT, "neural",
                                                                              "SWEEP_PLAN.md"), "rb").read()).hexdigest(),
           "levels": LEVELS, "cutoffs_hz": {"lp12": 12, "lp8": 8, "lp4": 4, "lp2": 2, "lp1": 1, "lp05": 0.5},
           "results": {}, "distortion": {}, "checks": {}, "blocks_windows": BLOCKS, "aggregation": {}}
    per = {}
    for c in LEVELS:
        for clf in ("rf", "lr"):
            dirs = [results[(c, clf, tr, te)] for tr, te in pilot.DIRECTIONS]
            a = np.array([np.mean([d[0][u] for d in dirs]) for u in users])
            v = np.array([np.mean([d[1][u] for d in dirs]) for u in users])
            per[(c, clf)] = (a, v)
            res["results"].setdefault(c, {})[clf] = {"window_acc": float(a.mean()), "window_acc_ci95": ci(a, boot),
                                                     "majority_vote_acc": float(v.mean()),
                                                     "majority_vote_acc_ci95": ci(v, boot)}
            if c in pilot_res["results"]["primary"]:
                ref = pilot_res["results"]["primary"][c][clf]
                res["checks"].setdefault("vs_pilot", {}).setdefault(c, {})[clf] = {
                    "window": res["results"][c][clf]["window_acc"] - ref["window_acc"],
                    "session": res["results"][c][clf]["majority_vote_acc"] - ref["majority_vote_acc"]}
            if c in AGG_LEVELS:
                ag = res["aggregation"].setdefault(c, {}).setdefault(clf, {})
                for b in BLOCKS:
                    g = np.array([np.mean([d[2][b][u] for d in dirs]) for u in users])
                    ag[str(b)] = {"acc": float(g.mean()), "ci95": ci(g, boot)}
                res["checks"].setdefault("aggregation_endpoints", {}).setdefault(c, {})[clf] = {
                    "block_1_minus_window": ag["1"]["acc"] - res["results"][c][clf]["window_acc"],
                    "whole_session_minus_majority_vote": ag["0"]["acc"] - res["results"][c][clf]["majority_vote_acc"]}
        us = [o["utility"][c] for o in outs]
        res["distortion"][c] = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
        if c in pilot_res.get("utility_proxy", {}):
            ref = pilot_res["utility_proxy"][c]
            res["checks"].setdefault("distortion_vs_pilot", {})[c] = {
                k: res["distortion"][c][k] - ref[k]["mean"] for k in res["distortion"][c] if k in ref}
    # paired differences against raw (same users, the pilot's resamples); a change counts only if its interval excludes 0
    def est(d):
        c = ci(d, boot)
        return {"value": float(np.mean(d)), "ci95": c, "excludes_0": bool(c[0] > 0 or c[1] < 0)}
    res["paired_vs_raw"] = {c: {clf: {"window": est(per[(c, clf)][0] - per[("raw", clf)][0]),
                                      "session": est(per[(c, clf)][1] - per[("raw", clf)][1])}
                                for clf in ("rf", "lr")} for c in LEVELS if c != "raw"}
    res["provenance"] = provenance(started, {"motion/sweep.py": os.path.abspath(__file__),
                                              "motion/analysis.py": os.path.join(ROOT, "motion", "analysis.py")})
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_json)


if __name__ == "__main__":
    main()

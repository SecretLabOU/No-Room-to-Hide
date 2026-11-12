"""Post hoc shallow motion analyses, added after the neural-attacker audit (neural/DEVIATIONS.md, item 14). Not planned.

Usage:
  python -I motion/posthoc2.py data/alyx/derived_v2 private/per_user.npz results/motion_posthoc2.json

The pilot's features, windows, classifiers, tie rule, and user bootstrap (default_rng(0), 10,000 x 34), for the
pilot's 18 channels (primary) and its 46 (extended, orientation added):
1. Head-centred attacker: RF and LR retrained on raw-motion features with head height centred in each window, the
   third step of body normalization (BN) alone. The window mean of head height is set to 0 and its percentiles are
   taken relative to that mean, exactly as BN's features treat the centred channel.
2. Oblivious attackers that re-standardize their input: RF and LR trained on raw features and tested on BN and BL+BN
   features after moment matching. Each test-day feature is shifted and scaled so that its mean and standard deviation
   over all test-day windows (all users; no labels) equal the training day's raw ones; features that are constant on
   the test day are set to the training mean. No retraining. The naive oblivious attacker of the first post hoc
   analysis (motion/posthoc.py) is scored too, as a check.
3. Paired differences: head-centred minus raw and minus BN, and re-standardized minus retrained BN, against the
   pilot's per-user results; re-standardized minus naive oblivious, both computed here.
Writes aggregate results only.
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

HEAD = pilot.CHANNELS.index("head_y")                 # 6 in both feature sets
NS = len(pilot.STATS)
MEAN, PCTS = pilot.STATS.index("mean"), [pilot.STATS.index(s) for s in ("p05", "p25", "p50", "p75", "p95")]
MINIMIZED = ["m4ii", "lp4_m4ii"]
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


def per_user_scores(P, classes, yte, users):
    pred = classes[P.argmax(1)]
    acc, mv = {}, {}
    for u in users:
        m = np.flatnonzero(yte == u)
        acc[u] = float(np.mean(pred[m] == u))
        mv[u] = float(vote(P[m], classes) == u)
    return acc, mv


def head_centred(X):
    """Raw features -> features of head height centred in each window (channel-major, STATS-minor columns)."""
    Xc = X.copy()
    base = HEAD * NS
    for k in PCTS:
        Xc[:, base + k] = X[:, base + k] - X[:, base + MEAN]
    Xc[:, base + MEAN] = 0.0
    return Xc


def moment_match(Xte, Xtr):
    """Label-free: give each test feature the training day's mean and SD (constant test features -> training mean)."""
    mu_te, sd_te = Xte.mean(0), Xte.std(0)
    mu_tr, sd_tr = Xtr.mean(0), Xtr.std(0)
    Z = np.where(sd_te > 0, (Xte - mu_te) / np.where(sd_te > 0, sd_te, 1.0), 0.0)
    return Z * sd_tr + mu_tr


def fit_job(args):
    """One (feature set, variant, classifier, direction) fit; returns per-user scores for every requested test set."""
    from threadpoolctl import threadpool_limits
    fs, variant, clf, tr, te = args
    X, y, day, users = _SHARED["X"], _SHARED["y"], _SHARED["day"], _SHARED["users"]
    Xtr = X[fs][variant][day == tr]
    with threadpool_limits(limits=1 if clf == "lr" else None):
        m = pilot.make_clf(clf)
        m.fit(Xtr, y[day == tr])
        yte = y[day == te]
        out = {variant: per_user_scores(m.predict_proba(X[fs][variant][day == te]), m.classes_, yte, users)}
        if variant == "raw":
            for c in MINIMIZED:
                Xte = X[fs][c][day == te]
                out[f"oblivious_{c}"] = per_user_scores(m.predict_proba(Xte), m.classes_, yte, users)
                out[f"oblivious_restd_{c}"] = per_user_scores(m.predict_proba(moment_match(Xte, Xtr)), m.classes_,
                                                              yte, users)
    return (fs, variant, clf, tr, te), out


def ci(per_user, idx):
    bs = np.asarray(per_user)[idx].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def est(v, idx):
    c = ci(v, idx)
    return {"value": float(np.mean(v)), "ci95": c, "excludes_0": bool(c[0] > 0 or c[1] < 0)}


def main():
    derived, per_user_npz, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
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
    X = {fs: {c: np.concatenate([o["features"][fs][c] for o in outs]).astype(np.float64) for c in ["raw"] + MINIMIZED}
         for fs in pilot.FEATURE_SETS}
    for fs in X:
        X[fs]["head_centred"] = head_centred(X[fs]["raw"])
        # BN leaves head height unscaled and centres it per window, so its head-height features must equal these
        hc_cols = slice(HEAD * NS, (HEAD + 1) * NS)
        assert np.abs(X[fs]["head_centred"][:, hc_cols] - X[fs]["m4ii"][:, hc_cols]).max() < 1e-3, fs
    _SHARED.update(X=X, y=y, day=day, users=users)
    boot = np.random.default_rng(pilot.SEED).integers(0, len(users), size=(pilot.N_BOOT, len(users)))
    jobs = [(fs, v, clf, tr, te) for fs in X for v in ("raw", "head_centred") for clf in ("rf", "lr")
            for tr, te in pilot.DIRECTIONS]
    results = {}
    lr_jobs = [j for j in jobs if j[2] == "lr"]
    with ctx.Pool(len(lr_jobs)) as pool:             # LR fits in parallel, one thread each
        for key, out in pool.imap_unordered(fit_job, lr_jobs):
            results[key] = out
            print("done", key, flush=True)
    for j in jobs:                                    # RF fits one at a time, each on all cores
        if j[2] == "rf":
            key, out = fit_job(j)
            results[key] = out
            print("done", key, flush=True)

    pu = np.load(per_user_npz)
    assert [str(u) for u in pu["users"]] == users
    res = {"note": "post hoc, added after the neural-attacker audit; aggregate results only",
           "head_channel": pilot.CHANNELS[HEAD], "levels": {}, "paired": {}, "checks": {}}
    per = {}
    for fs in X:
        for clf in ("rf", "lr"):
            kinds = {"raw": "raw", "head_centred": "head_centred"}
            kinds.update({f"oblivious_{c}": "raw" for c in MINIMIZED})
            kinds.update({f"oblivious_restd_{c}": "raw" for c in MINIMIZED})
            for kind, variant in kinds.items():
                dirs = [results[(fs, variant, clf, tr, te)][kind] for tr, te in pilot.DIRECTIONS]
                a = np.array([np.mean([d[0][u] for d in dirs]) for u in users])
                v = np.array([np.mean([d[1][u] for d in dirs]) for u in users])
                per[(fs, clf, kind)] = (a, v)
                res["levels"].setdefault(fs, {}).setdefault(kind, {})[clf] = {
                    "window_acc": float(a.mean()), "window_acc_ci95": ci(a, boot),
                    "majority_vote_acc": float(v.mean()), "majority_vote_acc_ci95": ci(v, boot)}
            # the refit raw attacker against the pilot's reported per-user results
            a_p, v_p = pu[f"{fs}__raw__{clf}__acc"], pu[f"{fs}__raw__{clf}__mv"]
            a, v = per[(fs, clf, "raw")]
            res["checks"].setdefault("refit_raw_vs_pilot_max_abs", {}).setdefault(fs, {})[clf] = {
                "window": float(np.abs(a - a_p).max()), "session": float(np.abs(v - v_p).max())}
            # paired differences (window and session), against the pilot's reported per-user results
            ref = {"raw": (a_p, v_p), "m4ii": (pu[f"{fs}__m4ii__{clf}__acc"], pu[f"{fs}__m4ii__{clf}__mv"]),
                   "lp4_m4ii": (pu[f"{fs}__lp4_m4ii__{clf}__acc"], pu[f"{fs}__lp4_m4ii__{clf}__mv"])}
            hc = per[(fs, clf, "head_centred")]
            pairs = {"head_centred_minus_raw": (hc, ref["raw"]), "head_centred_minus_bn": (hc, ref["m4ii"])}
            for c in MINIMIZED:
                pairs[f"restd_minus_naive_{c}"] = (per[(fs, clf, f"oblivious_restd_{c}")], per[(fs, clf, f"oblivious_{c}")])
                pairs[f"restd_minus_retrained_{c}"] = (per[(fs, clf, f"oblivious_restd_{c}")], ref[c])
            for name, ((a1, v1), (a0, v0)) in pairs.items():
                res["paired"].setdefault(name, {}).setdefault(fs, {})[clf] = {"window": est(a1 - a0, boot),
                                                                             "session": est(v1 - v0, boot)}
    # the naive oblivious attacker must reproduce the first post hoc analysis (primary features)
    first = json.load(open(os.path.join(ROOT, "results", "motion_posthoc.json")))["oblivious"]
    res["checks"]["naive_oblivious_vs_motion_posthoc"] = {
        c: {clf: res["levels"]["primary"][f"oblivious_{c}"][clf]["majority_vote_acc"] - first[c][clf]["majority_vote_acc"]
            for clf in ("rf", "lr")} for c in MINIMIZED}
    res["provenance"] = provenance(started, {"motion/posthoc2.py": os.path.abspath(__file__),
                                              "motion/analysis.py": os.path.join(ROOT, "motion", "analysis.py")})
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_json)


if __name__ == "__main__":
    main()

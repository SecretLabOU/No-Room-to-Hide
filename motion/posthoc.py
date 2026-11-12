"""Post hoc motion analyses added after the planned analyses (not pre-specified).

Usage:
  python -I motion/posthoc.py data/alyx/derived_v2 private/per_user.npz results/motion_posthoc.json

1. Oblivious attackers: RF and LR trained on raw-motion features and tested on minimized features (BL, BN, BL+BN),
   beside the pilot's retrained attackers (refit here with the pilot's code and settings).
2. Aggregation: accuracy against the amount of test data, majority vote over blocks of 1, 6, 12, 30, and 90
   consecutive 10-s windows and over the whole session, for raw, BL, BN, and BL+BN (retrained attackers).
3. Paired differences from the pilot's per-user results (private/per_user.npz): band-aware attacker with the
   bands below 12 Hz minus the bands below 4 Hz, and each minimizer's session change versus raw.
Features, windows, classifiers, the tie rule, and the user bootstrap (default_rng(0), 10,000 x 34) are the pilot's.
Writes aggregate results only.
"""
import glob
import importlib.util
import json
import os
import sys
from datetime import date
import multiprocessing

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("pilot", os.path.join(ROOT, "motion", "analysis.py"))
pilot = importlib.util.module_from_spec(spec)
sys.modules["pilot"] = pilot          # so worker processes can resolve the pilot's functions by name
spec.loader.exec_module(pilot)

CONDS = ["raw", "lp4", "m4ii", "lp4_m4ii"]
BLOCKS = [1, 6, 12, 30, 90, 0]          # windows per block; 0 = whole session


def vote(P, classes):
    pred = P.argmax(1)
    counts = np.bincount(pred, minlength=len(classes))
    top = np.flatnonzero(counts == counts.max())
    return classes[top[np.argmax(P[:, top].sum(0))]] if len(top) > 1 else classes[top[0]]


def per_user_scores(P, classes, yte, users, block=0):
    """Window accuracy and majority-vote accuracy per user; with block > 0, vote over consecutive blocks."""
    pred = classes[P.argmax(1)]
    acc, mv = {}, {}
    for u in users:
        m = np.flatnonzero(yte == u)
        acc[u] = float(np.mean(pred[m] == u))
        if block == 0:
            mv[u] = float(vote(P[m], classes) == u)
        else:
            nb = len(m) // block
            mv[u] = float(np.mean([vote(P[m[b * block:(b + 1) * block]], classes) == u for b in range(nb)]))
    return acc, mv


def ci(per_user, idx):
    bs = np.asarray(per_user)[idx].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    derived, per_user_npz, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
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
    X = {c: np.concatenate([o["features"]["primary"][c] for o in outs]).astype(np.float64) for c in CONDS}
    boot = np.random.default_rng(pilot.SEED).integers(0, len(users), size=(pilot.N_BOOT, len(users)))

    res = {"note": "post hoc; aggregate results only", "conditions": CONDS, "blocks": BLOCKS,
           "window_s": 10, "retrained": {}, "oblivious": {}, "aggregation": {}}
    acc_u = {}
    for clf in ("rf", "lr"):
        per = {("ret", c): [] for c in CONDS}
        per.update({("obl", c): [] for c in CONDS[1:]})
        agg = {(c, b): [] for c in CONDS for b in BLOCKS}
        for tr, te in pilot.DIRECTIONS:
            models = {}
            for c in CONDS:
                m = pilot.make_clf(clf)
                m.fit(X[c][day == tr], y[day == tr])
                models[c] = m
            yte = y[day == te]
            for c in CONDS:
                P = models[c].predict_proba(X[c][day == te])
                classes = models[c].classes_
                per[("ret", c)].append(per_user_scores(P, classes, yte, users))
                for b in BLOCKS:
                    agg[(c, b)].append(per_user_scores(P, classes, yte, users, b)[1])
                if c != "raw":
                    Po = models["raw"].predict_proba(X[c][day == te])
                    per[("obl", c)].append(per_user_scores(Po, models["raw"].classes_, yte, users))
            print(clf, tr, "->", te, "done", flush=True)
        for (kind, c), dirs in per.items():
            a = np.array([np.mean([d[0][u] for d in dirs]) for u in users])
            v = np.array([np.mean([d[1][u] for d in dirs]) for u in users])
            res["retrained" if kind == "ret" else "oblivious"].setdefault(c, {})[clf] = {
                "window_acc": float(a.mean()), "window_acc_ci95": ci(a, boot),
                "majority_vote_acc": float(v.mean()), "majority_vote_acc_ci95": ci(v, boot)}
            acc_u[(kind, c, clf)] = (a, v)
        for (c, b), dirs in agg.items():
            v = np.array([np.mean([d[u] for d in dirs]) for u in users])
            res["aggregation"].setdefault(c, {}).setdefault(clf, {})[str(b)] = {"acc": float(v.mean()),
                                                                                "ci95": ci(v, boot)}
    # paired: oblivious minus retrained, per minimizer
    res["oblivious_minus_retrained"] = {}
    for c in CONDS[1:]:
        for clf in ("rf", "lr"):
            (ao, vo), (ar, vr) = acc_u[("obl", c, clf)], acc_u[("ret", c, clf)]
            res["oblivious_minus_retrained"].setdefault(c, {})[clf] = {
                "window": float((ao - ar).mean()), "window_ci95": ci(ao - ar, boot),
                "session": float((vo - vr).mean()), "session_ci95": ci(vo - vr, boot)}
    # paired differences from the pilot's per-user results
    pu = np.load(per_user_npz)
    assert [str(u) for u in pu["users"]] == users
    res["pilot_paired"] = {}
    for clf in ("rf", "lr"):
        for metric in ("acc", "mv"):
            d = pu[f"bandaware__bands_below_12Hz__{clf}__{metric}"] - pu[f"bandaware__bands_below_4Hz__{clf}__{metric}"]
            res["pilot_paired"].setdefault("bandaware_below12_minus_below4", {}).setdefault(clf, {})[metric] = {
                "diff": float(d.mean()), "ci95": ci(d, boot)}
            for c in CONDS[1:]:
                d = pu[f"primary__{c}__{clf}__{metric}"] - pu[f"primary__raw__{clf}__{metric}"]
                res["pilot_paired"].setdefault(f"{c}_minus_raw", {}).setdefault(clf, {})[metric] = {
                    "diff": float(d.mean()), "ci95": ci(d, boot)}
    # agreement of the refit retrained attackers with the pilot (RF is bit-reproducible; LR may differ slightly)
    pr = json.load(open(os.path.join(ROOT, "results", "motion.json")))["results"]["primary"]
    res["refit_vs_pilot"] = {c: {clf: {"window": res["retrained"][c][clf]["window_acc"] - pr[c][clf]["window_acc"],
                                       "session": res["retrained"][c][clf]["majority_vote_acc"]
                                       - pr[c][clf]["majority_vote_acc"]} for clf in ("rf", "lr")} for c in CONDS}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(res, open(out_json, "w"), indent=1)
    print("wrote", out_json)


if __name__ == "__main__":
    main()

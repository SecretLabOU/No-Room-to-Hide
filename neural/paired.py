"""Paired comparisons for the neural attackers, computed after the runs (neural/DEVIATIONS.md, item 2).

Usage:  python -I neural/paired.py [--motion-only]
Reads   neural/private/motion_{cnn,cnn_orientation,gru,gru_orientation}_per_user.json   neural per-user results
        private/per_user.npz                          the shallow attackers' per-user results (motion/analysis.py)
        neural/private/rooms_deep_predictions.npz     neural test predictions in the shallow study's test-box order
        data/arkitscenes and data/3dod_train_val_splits.csv, to refit the RF and GBT (asserted to match results/rooms.json)
Writes  results/neural/paired.json (aggregates only)

Motion: per-user values (averaged over the two train/test directions, as in the pilot), differences per user, and the
pilot's 10,000 user resamples (numpy default_rng(0)) for percentile 95% intervals.
Rooms: differences on the pilot's 10,000 test-scene resamples (default_rng(20261108)), as rooms/analysis.py.
"seed_mean" averages the three training seeds before differencing (motion: per user; rooms: per resample).
A difference is called nonzero only if its interval excludes 0 strictly ("excludes_0").
"""
import argparse
import hashlib
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRIV = os.path.join(HERE, "private")
OUT = os.path.join(ROOT, "results", "neural", "paired.json")
PILOT_PER_USER = os.path.join(ROOT, "private", "per_user.npz")
SPATIAL = os.path.join(ROOT, "rooms", "analysis.py")
SPATIAL_RESULTS = os.path.join(ROOT, "results", "rooms.json")
ARKIT = os.path.join(ROOT, "data", "arkitscenes")
SPLIT_CSV = os.path.join(ROOT, "data", "3dod_train_val_splits.csv")
SEEDS = ["0", "1", "2"]
CONDS = ["raw", "lp4", "m4ii", "lp4_m4ii"]
MOTION_RUNS = {"cnn_primary": ("motion_cnn", "primary"), "cnn_extended": ("motion_cnn_orientation", "extended"),
               "gru_primary": ("motion_gru", "primary"), "gru_extended": ("motion_gru_orientation", "extended")}
POSTHOC_RUNS = {"cnn_primary": ("motion_posthoc_cnn", "motion_cnn"),
                "cnn_extended": ("motion_posthoc_cnn_ext", "motion_cnn_orientation")}
ABLATIONS = ["context_sizes", "context_no_orientation", "per_box_all_inputs"]
ABLATION_FILES = {"raw": "rooms_ablation_raw_predictions.npz", "q0.50": "rooms_ablation_q050_predictions.npz"}
SWEEP_STEPS = {"q0.05": 0.05, "q0.75": 0.75, "q1.00": 1.00}        # neural/SWEEP_PLAN.md (0.10-0.50 are ROOM_CONDS)
METRICS = {"session": ("majority_vote", "mv"), "window": ("window_acc", "acc")}
ROOM_CONDS = ["raw", "q0.10", "q0.25", "q0.50", "q0.25+jitter", "dither0.25"]
PILOT_NAME = {"dither0.25": "dither0.25_suppl"}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def interval(reps):
    lo, hi = np.percentile(np.asarray(reps, float), [2.5, 97.5])
    return [float(lo), float(hi)]


def est(point, reps):
    c = interval(reps)
    return {"value": float(point), "ci95": c, "excludes_0": bool(c[0] > 0 or c[1] < 0)}


# ------------------------------------------------------------------------------------------------ motion
def motion():
    pu = np.load(PILOT_PER_USER)
    users = [str(u) for u in pu["users"]]
    idx = np.random.default_rng(0).integers(0, len(users), size=(10000, len(users)))   # the pilot's resamples
    u_est = lambda x: est(np.mean(x), np.asarray(x, float)[idx].mean(1))
    out = {"unit": "user (34), both directions averaged", "bootstrap": "10,000 user resamples, default_rng(0)",
           "inputs_sha256": {"pilot_per_user.npz": sha256(PILOT_PER_USER)}}
    for run, (name, fs) in MOTION_RUNS.items():
        path = os.path.join(PRIV, f"{name}_per_user.json")
        with open(path) as f:
            nu = json.load(f)
        assert [str(u) for u in nu["users"]] == users, run
        out["inputs_sha256"][os.path.basename(path)] = sha256(path)
        r = {"pilot_feature_set": fs}
        for metric, (nkey, pkey) in METRICS.items():
            ret = {c: {s: np.array(nu["retrained"][c][s][nkey]) for s in SEEDS} for c in CONDS}
            obl = {c: {s: np.array(nu["oblivious"][c][s][nkey]) for s in SEEDS} for c in CONDS[1:]}
            pil = {c: {k: pu[f"{fs}__{c}__{k}__{pkey}"] for k in ("rf", "lr")} for c in CONDS}
            for c in CONDS:   # seed mean, per user
                ret[c]["seed_mean"] = np.mean([ret[c][s] for s in SEEDS], 0)
            for c in CONDS[1:]:
                obl[c]["seed_mean"] = np.mean([obl[c][s] for s in SEEDS], 0)
            # the pilot attacker with the higher session accuracy at each condition (the planned "best shallow", DEVIATIONS item 3)
            best = {c: max(("rf", "lr"), key=lambda k: pu[f"{fs}__{c}__{k}__mv"].mean()) for c in CONDS}
            m = {"levels": {}, "oblivious": {}, "condition_minus_raw": {}, "oblivious_minus_retrained": {},
                 "neural_minus_pilot": {}, "pilot_best": best,
                 "pilot_condition_minus_raw": {c: {k: u_est(pil[c][k] - pil["raw"][k]) for k in ("rf", "lr")}
                                               for c in CONDS[1:]}}
            for s in ("0", "seed_mean"):
                key = "seed0" if s == "0" else s
                m["levels"][key] = {c: u_est(ret[c][s]) for c in CONDS}
                m["oblivious"][key] = {c: u_est(obl[c][s]) for c in CONDS[1:]}
                m["condition_minus_raw"][key] = {c: u_est(ret[c][s] - ret["raw"][s]) for c in CONDS[1:]}
                m["oblivious_minus_retrained"][key] = {c: u_est(obl[c][s] - ret[c][s]) for c in CONDS[1:]}
                m["neural_minus_pilot"][key] = {c: {**{k: u_est(ret[c][s] - pil[c][k]) for k in ("rf", "lr")},
                                                    "best": u_est(ret[c][s] - pil[c][best[c]])} for c in CONDS}
            m["per_seed_levels"] = {c: {s: float(ret[c][s].mean()) for s in SEEDS} for c in CONDS}
            m["per_seed_condition_minus_raw"] = {c: {s: u_est(ret[c][s] - ret["raw"][s]) for s in SEEDS}
                                                 for c in CONDS[1:]}
            r[metric] = m
        out[run] = r
    out["posthoc"] = motion_posthoc(users, u_est)
    out["sweep_cnn"] = motion_sweep(users, u_est)
    # Sec. IV "Orientation raised identification" (post hoc): the pilot's 46 channels minus its 18, per user
    out["pilot_extended_minus_primary"] = {
        c: {k: {metric: u_est(pu[f"extended__{c}__{k}__{pkey}"] - pu[f"primary__{c}__{k}__{pkey}"])
                for metric, (_, pkey) in METRICS.items()} for k in ("rf", "lr")} for c in ("raw", "lp4_m4ii")}
    return out


def motion_sweep(users, u_est):
    """Level sweep for the CNN on the 18 channels (neural/SWEEP_PLAN.md): every level against raw, paired by user."""
    files = {"planned": "motion_cnn_per_user.json", "bl": "sweep_motion_cnn_bl_per_user.json",
             "bn": "sweep_motion_cnn_bn_per_user.json", "hc": "motion_posthoc_cnn_per_user.json"}
    data = {}
    for k, f in files.items():
        path = os.path.join(PRIV, f)
        if not os.path.exists(path):
            return {"missing": f}
        with open(path) as fh:
            data[k] = json.load(fh)
        assert [str(u) for u in data[k]["users"]] == users, f
    src = {"raw": ("planned", "retrained", "raw"), "lp4": ("planned", "retrained", "lp4"),
           "m4ii": ("planned", "retrained", "m4ii"), "head_centred": ("hc", "head_centred", None)}
    src.update({c: ("bl", "retrained", c) for c in ("lp12", "lp8", "lp2", "lp1", "lp05")})
    src.update({c: ("bn", "retrained", c) for c in ("m4i", "static")})
    out = {}
    for metric, (nkey, _) in METRICS.items():
        def arr(level):
            f, a, b = src[level]
            d = data[f][a] if b is None else data[f][a][b]
            v = {s: np.array(d[s][nkey]) for s in SEEDS}
            v["seed_mean"] = np.mean([v[s] for s in SEEDS], 0)
            return v
        raw = arr("raw")
        for b in ("bl", "bn"):     # the sweeps retrained raw first; it must equal the planned raw model
            for s in SEEDS:
                assert np.array_equal(np.array(data[b]["retrained"]["raw"][s][nkey]), raw[s]), (b, s)
        m = {}
        for level in src:
            v = arr(level)
            m[level] = {"seed_mean": u_est(v["seed_mean"]), "seed0": u_est(v["0"]),
                        "per_seed": {s: float(v[s].mean()) for s in SEEDS}}
            if level != "raw":
                m[level]["minus_raw_seed_mean"] = u_est(v["seed_mean"] - raw["seed_mean"])
                m[level]["minus_raw_seed0"] = u_est(v["0"] - raw["0"])
        out[metric] = m
    return out


def motion_posthoc(users, u_est):
    """Post hoc CNN analyses (neural/motion_posthoc.py): head-centred attacker and re-standardizing oblivious attacker."""
    out = {}
    for run, (ph, planned) in POSTHOC_RUNS.items():
        path = os.path.join(PRIV, f"{ph}_per_user.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            q = json.load(f)
        with open(os.path.join(PRIV, f"{planned}_per_user.json")) as f:
            pl = json.load(f)
        assert [str(u) for u in q["users"]] == users, run
        r = {"inputs_sha256": {os.path.basename(path): sha256(path)}}
        for metric, (nkey, _) in METRICS.items():
            arr = lambda d: {**{s: np.array(d[s][nkey]) for s in SEEDS},
                             "seed_mean": np.mean([np.array(d[s][nkey]) for s in SEEDS], 0)}
            hc, raw, bn = arr(q["head_centred"]), arr(pl["retrained"]["raw"]), arr(pl["retrained"]["m4ii"])
            for s in SEEDS:      # the post hoc script retrains the raw model; it and its naive oblivious attacker
                assert np.array_equal(np.array(q["raw"][s][nkey]), raw[s]), (run, metric, s)    # must equal the plan's
                for c in ("m4ii", "lp4_m4ii"):
                    assert np.array_equal(np.array(q[f"oblivious_{c}"][s][nkey]),
                                          np.array(pl["oblivious"][c][s][nkey])), (run, metric, c, s)
            m = {}
            for key, s in (("seed0", "0"), ("seed_mean", "seed_mean")):
                m.setdefault("head_centred", {})[key] = u_est(hc[s])
                m.setdefault("head_centred_minus_raw", {})[key] = u_est(hc[s] - raw[s])
                m.setdefault("head_centred_minus_bn", {})[key] = u_est(hc[s] - bn[s])
                for c in ("m4ii", "lp4_m4ii"):
                    rs, nv = arr(q[f"oblivious_restd_{c}"]), arr(q[f"oblivious_{c}"])
                    rt = arr(pl["retrained"][c])
                    m.setdefault("oblivious_restd", {}).setdefault(key, {})[c] = u_est(rs[s])
                    m.setdefault("restd_minus_naive", {}).setdefault(key, {})[c] = u_est(rs[s] - nv[s])
                    m.setdefault("restd_minus_retrained", {}).setdefault(key, {})[c] = u_est(rs[s] - rt[s])
            m["per_seed_head_centred"] = {s: float(hc[s].mean()) for s in SEEDS}
            r[metric] = m
        out[run] = r
    return out


# ------------------------------------------------------------------------------------------------ rooms
def rooms():
    spec = importlib.util.spec_from_file_location("spilot", SPATIAL)
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    sp.N_JOBS = os.cpu_count() or 4
    with open(SPATIAL_RESULTS) as f:
        pilot = json.load(f)["results"]
    videos, C, S, R, lab, vix, *_ = sp.load(ARKIT, SPLIT_CSV)
    X4, _, _ = sp.features(C, S, R, vix, len(videos), 2, 1.0)
    split = sp.split_by_scene(videos, X4, lab, vix)
    yte, sob, n_sc = split["yte"], split["scene_of_box"], split["n_sc"]
    pred_path = os.path.join(PRIV, "rooms_deep_predictions.npz")
    pr = np.load(pred_path)
    assert np.array_equal(pr["yte"], yte) and np.array_equal(pr["scene_of_box"], sob), "test boxes differ"
    assert np.array_equal(pr["te_idx"], split["te_idx"]), "test-box order differs"
    rng = np.random.default_rng(sp.BOOT_SEED)        # the pilot's scene resamples
    W = np.empty((sp.B, n_sc))
    for b in range(sp.B):
        W[b] = np.bincount(rng.integers(0, n_sc, n_sc), minlength=n_sc)

    def reps(p):
        cm = sp.scene_confusions(sob, yte, p, n_sc)
        acc, mac, rec, _ = sp.metrics_from_cm(cm.sum(0))
        racc, rmac, rrec, _ = sp.metrics_from_cm((W @ cm.reshape(n_sc, -1)).reshape(-1, sp.K, sp.K))
        return {"acc": (acc, racc), "macro_f1": (mac, rmac), "recall": (rec, rrec)}

    # the pilot's attackers, refit (deterministic) and checked against the pilot's recorded accuracy
    conds = sp.make_conditions(split["Xtr"], split["Xte"])
    shallow = {}
    for c in ROOM_CONDS:
        Ctr, Cte = conds[PILOT_NAME.get(c, c)]
        for att in ("RF", "GBT"):
            p = sp.make_attacker(att).fit(Ctr, split["ytr"]).predict(Cte).astype(int)
            rec = pilot[f"{PILOT_NAME.get(c, c)}|primary|{att}"]["accuracy"]
            assert abs(float((p == yte).mean()) - rec) < 1e-12, (c, att, float((p == yte).mean()), rec)
            shallow[(c, att)] = reps(p)
            print(f"refit {att} {c}: {float((p == yte).mean()):.4f} (pilot {rec:.4f})", flush=True)
    neural = {(m, c, s): reps(pr[f"{m}__{c}__s{s}"].astype(int))
              for m in ("context", "per_box") for c in ROOM_CONDS for s in SEEDS}
    sweep_path = os.path.join(ROOT, "results", "sweep_rooms_shallow.json")
    sweep_steps = []
    for c, st in SWEEP_STEPS.items():               # level sweep (neural/rooms_sweep.py), when present
        path = os.path.join(PRIV, f"sweep_rooms_{c}_predictions.npz")
        if not os.path.exists(path):
            continue
        sw = np.load(path)
        assert np.array_equal(sw["yte"], yte) and np.array_equal(sw["te_idx"], split["te_idx"]), path
        Ctr, Cte = sp.q(split["Xtr"], st), sp.q(split["Xte"], st)
        with open(sweep_path) as f:
            cpu = json.load(f)["results"][c]
        for att in ("RF", "GBT"):
            p = sp.make_attacker(att).fit(Ctr, split["ytr"]).predict(Cte).astype(int)
            assert abs(float((p == yte).mean()) - cpu[att]["accuracy"]) < 1e-12, (c, att)
            shallow[(c, att)] = reps(p)
        for m in ("context", "per_box"):
            for sd in SEEDS:
                neural[(m, c, sd)] = reps(sw[f"{m}__{c}__s{sd}"].astype(int))
        if "context_check__q0.50__s0" in sw.files:     # the sweep's control must reproduce the reported run exactly
            assert np.array_equal(sw["context_check__q0.50__s0"], pr["context__q0.50__s0"]), "sweep control differs"
        sweep_steps.append((c, sha256(path)))
    if sweep_steps:     # the sweep was run with its 0.50 m control (--check, in the q0.05 job); it must be there
        assert any("context_check__q0.50__s0" in np.load(os.path.join(PRIV, f"sweep_rooms_{c}_predictions.npz")).files
                   for c, _ in sweep_steps), "sweep control run missing"
    majority = reps(np.full(len(yte), int(np.bincount(split["ytr"]).argmax())))
    abl_conds, missing = [], []
    for c, fname in ABLATION_FILES.items():        # post hoc ablations (neural/rooms_ablation.py), when present
        path = os.path.join(PRIV, fname)
        if not os.path.exists(path):
            missing.append(fname)
            continue
        if os.path.exists(path):
            ab = np.load(path)
            assert np.array_equal(ab["yte"], yte) and np.array_equal(ab["te_idx"], split["te_idx"]), fname
            # enforced here: the ablation's full-model control must reproduce the reported predictions exactly
            assert np.array_equal(ab[f"context_full_check__{c}__s0"], pr[f"context__{c}__s0"]), f"{fname}: control differs"
            for m in ABLATIONS:
                for s in SEEDS:
                    neural[(m, c, s)] = reps(ab[f"{m}__{c}__s{s}"].astype(int))
            abl_conds.append((c, fname, sha256(path)))

    def mean_seeds(m, c, key):
        pts = [neural[(m, c, s)][key][0] for s in SEEDS]
        rs = [neural[(m, c, s)][key][1] for s in SEEDS]
        return np.mean(pts, 0), np.mean(rs, 0)

    def get(spec, c, key, seeds):
        if spec in ("RF", "GBT"):
            return shallow[(c, spec)][key]
        return neural[(spec, c, "0")][key] if seeds == "seed0" else mean_seeds(spec, c, key)

    def diff(a, b, c, key, seeds, cb=None):
        pa, ra = get(a, c, key, seeds)
        pb, rb = get(b, cb or c, key, seeds)
        return est(pa - pb, ra - rb)

    def did(a, b, c, key, seeds):
        """(a at c minus a raw) minus (b at c minus b raw): how much less a loses to the condition than b."""
        (pac, rac), (par, rar) = get(a, c, key, seeds), get(a, "raw", key, seeds)
        (pbc, rbc), (pbr, rbr) = get(b, c, key, seeds), get(b, "raw", key, seeds)
        return est((pac - par) - (pbc - pbr), (rac - rar) - (rbc - rbr))

    best = {c: max(("RF", "GBT"), key=lambda k: shallow[(c, k)]["acc"][0]) for c in ROOM_CONDS}
    out = {"unit": "test scene (183), all its boxes together", "bootstrap": "10,000 scene resamples, default_rng(20261108)",
           "inputs_sha256": {"rooms_deep_predictions.npz": sha256(pred_path)}, "shallow_best": best,
           "shallow": {c: {k: {"accuracy": float(shallow[(c, k)]["acc"][0]),
                               "macro_f1": float(shallow[(c, k)]["macro_f1"][0])} for k in ("RF", "GBT")}
                       for c in ROOM_CONDS}}
    for seeds in ("seed0", "seed_mean"):
        o = {}
        for key in ("acc", "macro_f1"):
            o[key] = {
                "levels": {m: {c: est(*get(m, c, key, seeds)) for c in ROOM_CONDS} for m in ("context", "per_box")},
                "context_minus_per_box": {c: diff("context", "per_box", c, key, seeds) for c in ROOM_CONDS},
                "context_minus_shallow_best": {c: diff("context", best[c], c, key, seeds) for c in ROOM_CONDS},
                "per_box_minus_shallow_best": {c: diff("per_box", best[c], c, key, seeds) for c in ROOM_CONDS},
                "per_box_minus_RF": {c: diff("per_box", "RF", c, key, seeds) for c in ROOM_CONDS},
                "condition_minus_raw": {m: {c: diff(m, m, c, key, seeds, cb="raw") for c in ROOM_CONDS[1:]}
                                        for m in ("context", "per_box", "RF", "GBT")},
                "loss_difference_context_vs_per_box": {c: did("context", "per_box", c, key, seeds)
                                                       for c in ROOM_CONDS[1:]},
                "loss_difference_context_vs_RF": {c: did("context", "RF", c, key, seeds) for c in ROOM_CONDS[1:]},
                "noise_minus_q0.25": {m: {c: diff(m, m, c, key, seeds, cb="q0.25")
                                          for c in ("q0.25+jitter", "dither0.25")}
                                      for m in ("context", "per_box", "RF")},
            }
        # which classes gain from context (recall, context minus per-box), at each condition
        o["recall_context_minus_per_box"] = {}
        for c in ROOM_CONDS:
            pa, ra = get("context", c, "recall", seeds)
            pb, rb = get("per_box", c, "recall", seeds)
            o["recall_context_minus_per_box"][c] = {}
            for i, name in enumerate(sp.CLASSES):
                d = ra[:, i] - rb[:, i]
                d = d[np.isfinite(d)]
                o["recall_context_minus_per_box"][c][name] = est(pa[i] - pb[i], d)
        o["sweep"] = {}
        for c in [k for k, _ in sweep_steps] + ["raw", "q0.10", "q0.25", "q0.50"]:
            best_c = max(("RF", "GBT"), key=lambda k: shallow[(c, k)]["acc"][0])
            o["sweep"][c] = {
                "levels": {m: est(*get(m, c, "acc", seeds)) for m in ("context", "per_box", "RF", "GBT")},
                "shallow_best": best_c,
                "context_minus_per_box": diff("context", "per_box", c, "acc", seeds),
                "context_minus_shallow_best": diff("context", best_c, c, "acc", seeds),
                "minus_majority": {m: est(get(m, c, "acc", seeds)[0] - majority["acc"][0],
                                          get(m, c, "acc", seeds)[1] - majority["acc"][1])
                                   for m in ("context", "per_box", "RF", "GBT")}}
        # Sec. VI: what each coarser grid step costs, step by step (post hoc)
        grids = ["raw", "q0.05", "q0.10", "q0.25", "q0.50", "q0.75", "q1.00"]
        if all(c in o["sweep"] for c in grids):
            o["grid_steps"] = {f"{b}_minus_{a}": {m: diff(m, m, b, "acc", seeds, cb=a)
                                                  for m in ("RF", "GBT", "per_box", "context")}
                               for a, b in zip(grids, grids[1:])}
        o["ablation"] = {c: {
            "levels": {m: est(*get(m, c, "acc", seeds)) for m in ABLATIONS},
            "context_sizes_minus_per_box": diff("context_sizes", "per_box", c, "acc", seeds),
            "no_orientation_minus_context_sizes": diff("context_no_orientation", "context_sizes", c, "acc", seeds),
            "context_minus_no_orientation": diff("context", "context_no_orientation", c, "acc", seeds),
            "per_box_all_inputs_minus_per_box": diff("per_box_all_inputs", "per_box", c, "acc", seeds),
            "context_minus_per_box_all_inputs": diff("context", "per_box_all_inputs", c, "acc", seeds)}
            for c, _, _ in abl_conds}
        out[seeds] = o
    out["ablation_inputs_sha256"] = {fname: h for _, fname, h in abl_conds}
    out["sweep_inputs_sha256"] = {f"sweep_rooms_{c}_predictions.npz": h for c, h in sweep_steps}
    out["ablation_control_reproduces_reported"] = {c: True for c, _, _ in abl_conds}      # asserted above
    if missing:
        out["ablation_missing"] = missing
        print("note: ablation predictions not found:", missing, flush=True)
    # box counts per test scene, by room type (the bathroom mechanism the audit identified)
    counts = np.bincount(sob, minlength=n_sc)
    bath = np.zeros(n_sc, bool)
    np.logical_or.at(bath, sob, np.isin(yte, [sp.CIDX["toilet"], sp.CIDX["bathtub"]]))
    out["test_scene_box_counts"] = {"bathroom_median": float(np.median(counts[bath])),
                                    "other_median": float(np.median(counts[~bath])),
                                    "n_bathroom": int(bath.sum()), "n_other": int((~bath).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion-only", action="store_true")
    a = ap.parse_args()
    res = {"note": "computed after the runs from saved per-user results and test predictions (DEVIATIONS.md, item 2)",
           "motion": motion()}
    if not a.motion_only:
        res["rooms"] = rooms()
    elif os.path.exists(OUT):
        with open(OUT) as f:
            old = json.load(f)
        if "rooms" in old:
            res["rooms"] = old["rooms"]
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

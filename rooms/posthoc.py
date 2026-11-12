"""Post hoc room analyses added after the planned analyses (not pre-specified).

Usage:  python -I rooms/posthoc.py results/rooms_posthoc.json

Uses the spatial pilot's loader, features, split, quantizer, RF settings, and scene bootstrap
(rooms/analysis.py; default_rng(20261108), 10,000 resamples). All attackers see the pilot's four numbers.
1. Oblivious attacker: the RF trained on raw geometry, tested on each minimized test set (pilot conditions).
2. A 0.05 m grid (the step WebXR suggests for bounds), retrained RF.
3. Meta's Scene Model label set: bed->BED, sofa->COUCH, table->TABLE, tv_monitor->SCREEN, cabinet and shelf->STORAGE,
   all other classes->OTHER (Meta has no chair, toilet, sink, or bathtub label); retrained RF, raw and 0.25 m.
4. Averaging attack on dithered releases: the attacker averages K fresh dithered 0.25 m releases of each test box,
   adds s/2 (the mean offset of floor quantization under uniform dither), and applies the raw-trained RF.
   Persistent dither (one draw per box, reused) cannot be averaged away; its accuracy is the pilot's dither row.
5. Function cost: absolute error of each test box's top height (base + vertical extent) under quantization.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("spilot", os.path.join(ROOT, "rooms", "analysis.py"))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
DATA = os.path.join(ROOT, "data", "arkitscenes")
SPLIT = os.path.join(ROOT, "data", "3dod_train_val_splits.csv")
META = {"bed": "BED", "sofa": "COUCH", "table": "TABLE", "tv_monitor": "SCREEN", "cabinet": "STORAGE",
        "shelf": "STORAGE"}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    out_json = sys.argv[1]
    sp.N_JOBS = os.cpu_count() or 4
    videos, C, S, R, lab, vix, *_ = sp.load(DATA, SPLIT)
    X4, floor, _ = sp.features(C, S, R, vix, len(videos), 2, 1.0)
    s = sp.split_by_scene(videos, X4, lab, vix)
    Xtr, ytr, Xte, yte, sob, nsc = s["Xtr"], s["ytr"], s["Xte"], s["yte"], s["scene_of_box"], s["n_sc"]
    rng = np.random.default_rng(sp.BOOT_SEED)
    W = np.empty((sp.B, nsc))
    for b in range(sp.B):
        W[b] = np.bincount(rng.integers(0, nsc, nsc), minlength=nsc)

    def summ(p, y=yte, k=sp.K):
        cm = np.zeros((nsc, k, k))
        np.add.at(cm, (sob, y, p), 1.0)
        full = cm.sum(0)
        acc, mac, _, _ = sp.metrics_from_cm(full)
        racc, rmac, _, _ = sp.metrics_from_cm((W @ cm.reshape(nsc, k * k)).reshape(-1, k, k))
        return {"accuracy": float(acc), "accuracy_ci": ci(racc), "macro_f1": float(mac), "macro_f1_ci": ci(rmac)}

    res = {"note": "post hoc", "oblivious": {}, "retrained_extra": {}}
    conds = sp.make_conditions(Xtr, Xte)
    raw_rf = sp.make_attacker("RF").fit(Xtr, ytr)
    # 1. oblivious attacker (trained on raw)
    for key, (_, te) in conds.items():
        p = raw_rf.predict(te).astype(int)
        r = summ(p)
        r["room_level"] = sp.room_indicators(sob, yte, p, nsc, W)
        res["oblivious"][key] = r
    # 2. 0.05 m grid, retrained
    m = sp.make_attacker("RF").fit(sp.q(Xtr, 0.05), ytr)
    res["retrained_extra"]["q0.05"] = summ(m.predict(sp.q(Xte, 0.05)).astype(int))
    # 3. Meta's Scene Model label set
    meta_names = ["STORAGE", "BED", "COUCH", "TABLE", "SCREEN", "OTHER"]
    to_meta = np.array([meta_names.index(META.get(c, "OTHER")) for c in sp.CLASSES])
    mtr, mte = to_meta[ytr], to_meta[yte]
    res["meta_labels"] = {"mapping": {c: META.get(c, "OTHER") for c in sp.CLASSES},
                          "majority_class": meta_names[int(np.bincount(mtr).argmax())],
                          "majority_accuracy": float(np.mean(mte == np.bincount(mtr).argmax()))}
    for key, (tr, te) in [("raw", (Xtr, Xte)), ("q0.25", (sp.q(Xtr, 0.25), sp.q(Xte, 0.25)))]:
        m = sp.make_attacker("RF").fit(tr, mtr)
        p = m.predict(te).astype(int)
        r = summ(p, mte, len(meta_names))
        bed = meta_names.index("BED")
        t_s = np.zeros(nsc, bool)
        p_s = np.zeros(nsc, bool)
        np.logical_or.at(t_s, sob, mte == bed)
        np.logical_or.at(p_s, sob, p == bed)
        r["bed_scenes"] = {"true": int(t_s.sum()), "flagged": int(p_s.sum()), "correct": int((t_s & p_s).sum())}
        res["meta_labels"][key] = r
    # 4. averaging attack on fresh-dither releases (0.25 m)
    st = 0.25
    arng = np.random.default_rng(31337)
    res["dither_averaging"] = {"step_m": st, "persistent_dither_note": "equals the pilot's dither0.25_suppl row"}
    for K in (1, 2, 5, 10, 25):
        est = np.mean([sp.q(Xte + arng.uniform(-st / 2, st / 2, Xte.shape), st) for _ in range(K)], 0) + st / 2
        p = raw_rf.predict(est).astype(int)
        res["dither_averaging"][str(K)] = summ(p)
    # 5. function cost: error of the top height under quantization
    top = Xte[:, 3] + Xte[:, 2]
    res["top_height_error_cm"] = {}
    for st in (0.05, 0.10, 0.25, 0.50):
        qtop = sp.q(Xte[:, 3], st) + sp.q(Xte[:, 2], st)
        err = np.abs(qtop - top) * 100
        tab = yte == sp.CIDX["table"]
        res["top_height_error_cm"][f"q{st:.2f}"] = {"all_mean": float(err.mean()), "all_median": float(np.median(err)),
                                                   "table_mean": float(err[tab].mean()),
                                                   "table_median_true_top_m": float(np.median(top[tab])),
                                                   "table_median_released_top_m": float(np.median(qtop[tab]))}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv["accuracy"] if isinstance(vv, dict) and "accuracy" in vv else vv) for kk, vv in v.items()}) for k, v in res.items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()

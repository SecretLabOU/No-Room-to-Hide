"""Grid-step sweep for the shallow room attackers (neural/SWEEP_PLAN.md).

Usage:
  python -I rooms/sweep.py results/sweep_rooms_shallow.json

The pilot's data, split, features (four numbers), RF and GBT, and scene bootstrap (rooms/analysis.py), with
every value rounded down to grid steps of 0.05, 0.10, 0.25, 0.50, 0.75, and 1.00 m (labels hidden), retrained at each
step. Distortion per step, over the test boxes: the mean absolute error of each box's top height (base height plus
vertical extent) in cm and the mean relative error of its footprint area (product of the horizontal extents). Steps
the pilot ran must reproduce its recorded accuracy. Writes aggregate results only.
"""
import hashlib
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
STEPS = [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]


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


def main():
    out_json = sys.argv[1]
    started = now()
    sp.N_JOBS = os.cpu_count() or 4
    videos, C, S, R, lab, vix, *_ = sp.load(DATA, SPLIT)
    X4, _, _ = sp.features(C, S, R, vix, len(videos), 2, 1.0)
    split = sp.split_by_scene(videos, X4, lab, vix)
    Xtr, ytr, Xte, yte = split["Xtr"], split["ytr"], split["Xte"], split["yte"]
    sob, n_sc = split["scene_of_box"], split["n_sc"]
    rng = np.random.default_rng(sp.BOOT_SEED)
    W = np.empty((sp.B, n_sc))
    for b in range(sp.B):
        W[b] = np.bincount(rng.integers(0, n_sc, n_sc), minlength=n_sc)
    with open(os.path.join(ROOT, "results", "rooms.json")) as f:
        pilot = json.load(f)["results"]
    with open(os.path.join(ROOT, "results", "rooms_posthoc.json")) as f:
        q005 = json.load(f)["retrained_extra"]["q0.05"]
    with open(os.path.join(ROOT, "neural", "SWEEP_PLAN.md"), "rb") as f:
        plan_sha = hashlib.sha256(f.read()).hexdigest()
    top = Xte[:, 3] + Xte[:, 2]
    area = Xte[:, 0] * Xte[:, 1]
    res = {"note": "level sweep (neural/SWEEP_PLAN.md); post hoc; aggregate results only", "sweep_plan_sha256": plan_sha,
           "steps_m": STEPS, "results": {}, "distortion": {}, "checks": {}}
    for st in STEPS:
        key = f"q{st:.2f}"
        Qtr, Qte = sp.q(Xtr, st), sp.q(Xte, st)
        for att in ("RF", "GBT"):
            p = sp.make_attacker(att).fit(Qtr, ytr).predict(Qte).astype(int)
            summ, _, _ = sp.summarize(sp.scene_confusions(sob, yte, p, n_sc), W)
            summ["room_level"] = sp.room_indicators(sob, yte, p, n_sc, W)
            res["results"].setdefault(key, {})[att] = summ
            ref = pilot.get(f"{key}|primary|{att}", {}).get("accuracy")
            if ref is None and key == "q0.05" and att == "RF":
                ref = q005["accuracy"]
            if ref is not None:
                res["checks"][f"{key}|{att}"] = summ["accuracy"] - ref
            print(f"{key} {att}: {summ['accuracy']:.4f}", flush=True)
        qtop = Qte[:, 3] + Qte[:, 2]
        qarea = Qte[:, 0] * Qte[:, 1]
        pos = area > 0
        res["distortion"][key] = {"top_height_mae_cm": float(100 * np.mean(np.abs(qtop - top))),
                                  "footprint_area_rel_err": float(np.mean(np.abs(qarea[pos] - area[pos]) / area[pos])),
                                  "boxes_with_zero_footprint": int(np.sum(qarea == 0))}
    res["provenance"] = provenance(started, {"rooms/sweep.py": os.path.abspath(__file__),
                                              "rooms/analysis.py": os.path.join(ROOT, "rooms", "analysis.py")})
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_json, "| checks:", res["checks"])


if __name__ == "__main__":
    main()

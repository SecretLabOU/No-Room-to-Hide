"""Grid-step sweep for the neural room attackers (neural/SWEEP_PLAN.md).

Usage:
  python -I neural/rooms_sweep.py <arkitscenes_dir> <split_csv> <out_json> --steps 0.05 [--seeds 0,1,2] [--epochs 80]
         [--private-dir neural/private] [--check] [--smoke]

Trains the reported scene-context transformer and per-box network (neural/rooms_attack.py: data, split, validation scenes,
augmentation, fit(), scoring; imported by path) on boxes quantized to each grid step s: sizes, base height, and
horizontal positions are rounded down to multiples of s, orientation is released unquantized, and labels are hidden,
exactly as rooms_attack.py's q0.10, q0.25, and q0.50 conditions. Only the quantizer is generalized to any s.
--check adds a seed-0 context run at 0.50 m that must reproduce neural/private/rooms_deep_predictions.npz exactly.
Test predictions go to <private-dir>/<out name>_predictions.npz (pilot test-box order).
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rooms_deep", os.path.join(HERE, "rooms_attack.py"))
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
sp = rd.sp
_minimize = rd.minimize


def minimize(s, cond, rng, noise=None):
    """rooms_deep.minimize, with quantization at any grid step 'q<step>' (identical to it at 0.10, 0.25, 0.50)."""
    if cond.startswith("q") and "+" not in cond:
        st = float(cond[1:])
        f4, xy = sp.q(s["f4"].copy(), st), sp.q(s["xy"].copy(), st)
        rel = xy - xy.mean(0, keepdims=True)
        return np.column_stack([f4, rel, np.cos(2 * s["ang"]), np.sin(2 * s["ang"])]).astype(np.float32)
    return _minimize(s, cond, rng, noise)


rd.minimize = minimize                 # rooms_deep.fit() looks the function up at call time


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("split_csv")
    ap.add_argument("out_json")
    ap.add_argument("--steps", required=True, help="comma-separated grid steps in metres")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--private-dir", default=os.path.join(HERE, "private"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0, started = time.time(), now()
    train_all, test, split, perm = rd.scans(a.data_dir, a.split_csv)
    visits = sorted({s["visit"] for s in train_all})
    vr = np.random.default_rng(12345)                         # the same validation scenes as rooms_attack.py
    val_visits = set(vr.choice(visits, size=max(1, len(visits) // 10), replace=False).tolist())
    train = [s for s in train_all if s["visit"] not in val_visits]
    val = [s for s in train_all if s["visit"] in val_visits]
    if a.smoke:
        train, val = train[:150], val[:30]
    yte, sob, n_sc = split["yte"], split["scene_of_box"], split["n_sc"]
    brng = np.random.default_rng(rd.BOOT_SEED)
    W = np.empty((rd.B, n_sc))
    for b in range(rd.B):
        W[b] = np.bincount(brng.integers(0, n_sc, n_sc), minlength=n_sc)
    seeds = [int(s) for s in a.seeds.split(",")]
    epochs = 2 if a.smoke else a.epochs
    plan = os.path.join(HERE, "SWEEP_PLAN.md")
    res = {"experiment": "D2 grid-step sweep (neural/SWEEP_PLAN.md)", "post_hoc": True, "smoke": a.smoke,
           "sweep_plan_sha256": sha256(plan), "plan_sha256": sha256(os.path.join(HERE, "PLAN.md")),
           "provenance": {"argv": sys.argv[1:], "started_utc": started,
                          "code_sha256": {"neural/rooms_sweep.py": sha256(os.path.abspath(__file__)),
                                          "neural/rooms_attack.py": sha256(os.path.join(HERE, "rooms_attack.py")),
                                          "rooms/analysis.py": sha256(rd.SP_PATH)}},
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor()}
    runs = [(f"q{float(x):.2f}", m, sd) for x in a.steps.split(",") for m in ("context", "per_box") for sd in seeds]
    if a.check:
        runs.append(("q0.50", "context_check", seeds[0]))
    preds = {}
    for cond, model_name, seed in runs:
        tfeats = [minimize(s, cond, None) for s in test]
        context = model_name != "per_box"
        model, log = rd.fit(train, val, cond, context, seed, epochs, dev)
        P = np.concatenate(rd.predict(model, tfeats, dev))[perm]
        p = P.argmax(1)
        preds[f"{model_name}__{cond}__s{seed}"] = p.astype(np.int8)
        cm = sp.scene_confusions(sob, yte, p, n_sc)
        summ, _, _ = sp.summarize(cm, W)
        summ["room_level"] = sp.room_indicators(sob, yte, p, n_sc, W)
        summ["seed"], summ["train_log"] = seed, log
        res.setdefault(model_name, {}).setdefault(cond, {"per_seed": []})["per_seed"].append(summ)
        print(f"  [{now()}] {model_name} {cond} seed {seed}: top-1 {summ['accuracy']:.3f}", flush=True)
    for model_name, conds in res.items():
        if isinstance(conds, dict) and model_name in ("context", "per_box", "context_check"):
            for cond, r in conds.items():
                r.update({k: v for k, v in r["per_seed"][0].items() if k not in ("seed", "train_log")})
    rep_path = os.path.join(a.private_dir, "rooms_deep_predictions.npz")
    if a.check and os.path.exists(rep_path) and not a.smoke:
        rep = np.load(rep_path)
        res["reproduction_q0.50_context_seed0"] = bool(np.array_equal(preds[f"context_check__q0.50__s{seeds[0]}"],
                                                                      rep[f"context__q0.50__s{seeds[0]}"]))
    res["runtime_s"] = time.time() - t0
    res["provenance"]["finished_utc"] = now()
    os.makedirs(a.private_dir, exist_ok=True)
    pred_path = os.path.join(a.private_dir, os.path.basename(a.out_json)[:-5] + "_predictions.npz")
    np.savez_compressed(pred_path, yte=yte.astype(np.int8), te_idx=split["te_idx"], **preds)
    res["provenance"]["predictions_sha256"] = sha256(pred_path)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out_json, "| reproduction:", res.get("reproduction_q0.50_context_seed0"))


if __name__ == "__main__":
    main()

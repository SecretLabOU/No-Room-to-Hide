"""Post hoc ablations of the scene-context room attacker, added after the results audit (neural/DEVIATIONS.md, item 15).

Usage:
  python -I neural/rooms_ablation.py <arkitscenes_dir> <split_csv> <out_json> [--conditions raw,q0.50] [--seeds 0,1,2]
         [--epochs 80] [--private-dir neural/private] [--smoke]

Which released inputs give the context model its gain over the per-box model? Each variant is trained with
rooms_attack.py's own fit() (imported by path; only the model class is swapped), data, minimization, augmentation,
epochs, and scoring:
  context_sizes            attention over the scan's boxes, each given only the four numbers
  context_no_orientation   attention, four numbers plus horizontal position (no orientation)
  per_box_all_inputs       no attention, all eight inputs (four numbers, position, orientation)
  context_full_check       the reported context model (attention, all eight inputs), seed 0 only: a reproduction
                           check that must match neural/private/rooms_deep_predictions.npz exactly
The reported models are the other two corners: context (attention, eight inputs) and per_box (no attention, four).
Test predictions go to <private-dir>/<results file name>_predictions.npz (pilot test-box order) for paired
comparisons; neural/paired.py reads rooms_ablation_raw_predictions.npz and
rooms_ablation_q050_predictions.npz (README.md lists the commands).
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
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rooms_deep", os.path.join(HERE, "rooms_attack.py"))
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
sp = rd.sp
SetModel = rd.SetModel                      # the reported model class, kept before rd.SetModel is swapped below

VARIANTS = {"context_sizes": (4, True), "context_no_orientation": (6, True), "per_box_all_inputs": (8, False),
            "context_full_check": (8, True)}


class Ablation(SetModel):
    """SetModel reading the first `din` released columns, with or without attention across the scan's boxes."""

    def __init__(self, din, ncls, context):
        super().__init__(din, ncls, context)
        if not context and din != 4:        # SetModel fixes the per-box input at the four numbers; widen it
            self.din = din
            self.embed = nn.Sequential(nn.Linear(din, 128), nn.GELU(), nn.Linear(128, 128))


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
    ap.add_argument("--conditions", default="raw,q0.50")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--private-dir", default=os.path.join(HERE, "private"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0, started = time.time(), now()
    train_all, test, split, perm = rd.scans(a.data_dir, a.split_csv)
    visits = sorted({s["visit"] for s in train_all})
    vr = np.random.default_rng(12345)                       # the same validation scenes as rooms_attack.py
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
    res = {"experiment": "D2 post hoc ablations (neural/DEVIATIONS.md, item 15)", "post_hoc": True, "smoke": a.smoke,
           "plan_sha256": sha256(os.path.join(HERE, "PLAN.md")),
           "provenance": {"argv": sys.argv[1:], "started_utc": started,
                          "code_sha256": {"neural/rooms_ablation.py": sha256(os.path.abspath(__file__)),
                                          "neural/rooms_attack.py": sha256(os.path.join(HERE, "rooms_attack.py")),
                                          "rooms/analysis.py": sha256(rd.SP_PATH)}},
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
           "variants": {k: {"inputs": v[0], "attention": v[1]} for k, v in VARIANTS.items()}}
    preds = {}
    for cond in a.conditions.split(","):
        tn = rd.test_noise(cond, len(yte))
        tfeats = [rd.minimize(s, cond, None, None if tn is None else (tn[0][s["te_rows"]], tn[1][s["te_rows"]]))
                  for s in test]
        for name, (din, context) in VARIANTS.items():
            per_seed = []
            for seed in (seeds[:1] if name == "context_full_check" else seeds):
                rd.SetModel = (lambda _din, ncls, _ctx, din=din, context=context: Ablation(din, ncls, context))
                try:
                    model, log = rd.fit(train, val, cond, context, seed, epochs, dev)
                finally:
                    rd.SetModel = SetModel
                P = np.concatenate(rd.predict(model, tfeats, dev))[perm]
                p = P.argmax(1)
                preds[f"{name}__{cond}__s{seed}"] = p.astype(np.int8)
                cm = sp.scene_confusions(sob, yte, p, n_sc)
                summ, _, _ = sp.summarize(cm, W)
                summ["room_level"] = sp.room_indicators(sob, yte, p, n_sc, W)
                summ["seed"], summ["train_log"] = seed, log
                per_seed.append(summ)
                print(f"  [{now()}] {name} {cond} seed {seed}: top-1 {summ['accuracy']:.3f}", flush=True)
            r = {k: v for k, v in per_seed[0].items() if k not in ("seed", "train_log")}
            r["per_seed"] = per_seed
            res.setdefault(name, {})[cond] = r
    # reproduction check: the full context model must reproduce the reported run's predictions exactly
    rep_path = os.path.join(a.private_dir, "rooms_deep_predictions.npz")
    if os.path.exists(rep_path) and not a.smoke:
        rep = np.load(rep_path)
        res["reproduction"] = {c: bool(np.array_equal(preds[f"context_full_check__{c}__s{seeds[0]}"],
                                                      rep[f"context__{c}__s{seeds[0]}"]))
                               for c in a.conditions.split(",")}
    res["runtime_s"] = time.time() - t0
    res["provenance"]["finished_utc"] = now()
    os.makedirs(a.private_dir, exist_ok=True)
    pred_path = os.path.join(a.private_dir, os.path.basename(a.out_json)[:-5] + "_predictions.npz")
    np.savez_compressed(pred_path, yte=yte.astype(np.int8), te_idx=split["te_idx"], **preds)
    res["provenance"]["predictions_sha256"] = sha256(pred_path)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out_json, "and", pred_path, "| reproduction:", res.get("reproduction"))


if __name__ == "__main__":
    main()

"""Post hoc neural motion analyses, added after the results audit (neural/DEVIATIONS.md, item 14). Not pre-specified.

Usage:
  python -I neural/motion_posthoc.py <tensor_dir> <reported_per_user_json> <out_json> [--arch resnet|gru] [--seeds 0,1,2]
         [--epochs 40] [--private-dir DIR] [--smoke]
<tensor_dir> holds raw.npz, m4ii.npz, and lp4_m4ii.npz from neural/prepare_motion.py. <reported_per_user_json> is the
planned run's per-user output (neural/private/motion_*_per_user.json), used to check that the retrained raw model and
the planned oblivious attacker are reproduced exactly.

For every seed and direction, with motion_attack.py's own training, scoring, and bootstrap (imported by path):
1. The raw-trained model, retrained exactly as in motion_attack.py, is scored on BN and BL+BN test data twice: with the
   raw training statistics (the planned oblivious attacker, reproduced) and with every channel standardized by the
   test day's own mean and standard deviation over all its windows (an oblivious attacker that re-standardizes its
   input: it uses no labels and does not retrain).
2. An attacker retrained on raw motion with head height centred in each window (the third step of BN alone, which
   removes absolute head height) is scored like the planned retrained attackers, with aggregation.
Writes aggregate results to <out_json> and per-user values to <private-dir>.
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
spec = importlib.util.spec_from_file_location("motion_deep", os.path.join(HERE, "motion_attack.py"))
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)
HEAD = 6                       # channel index of head height in both channel sets (motion/analysis.py CHANNELS)
MINIMIZED = ["m4ii", "lp4_m4ii"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def standardized(Wx, mean, sd):
    return torch.from_numpy(((Wx - mean) / sd).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tensor_dir")
    ap.add_argument("reported_per_user")
    ap.add_argument("out_json")
    ap.add_argument("--arch", default="resnet", choices=["resnet", "gru"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--private-dir", default=os.path.join(HERE, "private"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0, started = time.time(), now()
    seeds = [int(s) for s in a.seeds.split(",")]
    data = {c: np.load(os.path.join(a.tensor_dir, f"{c}.npz")) for c in ["raw"] + MINIMIZED}
    user, day = data["raw"]["user"], data["raw"]["day"]
    for c in MINIMIZED:
        assert np.array_equal(data[c]["user"], user) and np.array_equal(data[c]["day"], day), c
    assert str(data["raw"]["channels"][HEAD]) == "head_y", data["raw"]["channels"][HEAD]
    W = {c: data[c]["W"] for c in ["raw"] + MINIMIZED}
    if a.smoke:
        keep = np.concatenate([np.flatnonzero((user == u) & (day == dy))[:12] for u in np.unique(user) for dy in (1, 2)])
        W = {c: w[keep] for c, w in W.items()}
        user, day = user[keep], day[keep]
    W["head_centred"] = W["raw"].copy()
    W["head_centred"][:, :, HEAD] -= W["head_centred"][:, :, HEAD].mean(1, keepdims=True)
    users = sorted(np.unique(user).tolist())
    classes = np.array(users)
    cidx = {u: i for i, u in enumerate(users)}
    boot = np.random.default_rng(md.BOOT_SEED).integers(0, len(users), size=(md.N_BOOT, len(users)))
    Y = lambda ix: torch.from_numpy(np.array([cidx[u] for u in user[ix]], dtype=np.int64))
    epochs = 2 if a.smoke else a.epochs
    kinds = ["raw", "head_centred"] + [f"oblivious_{c}" for c in MINIMIZED] + [f"oblivious_restd_{c}" for c in MINIMIZED]
    per = {k: {} for k in kinds}                           # kind -> seed -> per-user (window, session)
    agg = {}
    logs = {}
    for seed in seeds:
        res = {k: {} for k in kinds}
        blocks = {b: {} for b in md.BLOCKS}
        for tr, te in md.DIRECTIONS:
            itr, iva = md.split_val(np.flatnonzero(day == tr), user)
            ite = np.flatnonzero(day == te)
            key = f"{tr}->{te}"
            models, stats = {}, {}
            for c in ("raw", "head_centred"):
                flat = W[c][itr].reshape(-1, W[c].shape[-1])
                stats[c] = (flat.mean(0), flat.std(0) + 1e-6)          # exactly as motion_attack.py
                T = lambda ix, c=c: standardized(W[c][ix], *stats[c])
                models[c], logs.setdefault(c, {}).setdefault(seed, {})[key] = md.fit(
                    a.arch, T(itr), Y(itr), T(iva), Y(iva), len(users), seed, epochs, dev)
                P = md.predict(models[c], T(ite), dev)
                res[c][key] = md.score(P, classes, user[ite], users)
                if c == "head_centred":
                    for b in md.BLOCKS:
                        blocks[b][key] = md.score(P, classes, user[ite], users, b)
            for c in MINIMIZED:
                Xo = standardized(W[c][ite], *stats["raw"])            # planned oblivious attacker
                res[f"oblivious_{c}"][key] = md.score(md.predict(models["raw"], Xo, dev), classes, user[ite], users)
                flat = W[c][ite].reshape(-1, W[c].shape[-1])           # test day only, all users, no labels
                Xs = standardized(W[c][ite], flat.mean(0), flat.std(0) + 1e-6)
                res[f"oblivious_restd_{c}"][key] = md.score(md.predict(models["raw"], Xs, dev), classes,
                                                            user[ite], users)
            print(f"  [{now()}] seed {seed} {key}: raw session "
                  f"{np.mean(list(res['raw'][key][1].values())):.3f}, head-centred "
                  f"{np.mean(list(res['head_centred'][key][1].values())):.3f}, oblivious BN "
                  f"{np.mean(list(res['oblivious_m4ii'][key][1].values())):.3f} -> re-standardized "
                  f"{np.mean(list(res['oblivious_restd_m4ii'][key][1].values())):.3f}", flush=True)
        for k in kinds:
            s, pu = md.summarize(res[k], users, boot)
            per[k][seed] = (s, pu)
        agg[seed] = {str(b): dict(zip(("acc", "ci95"), (lambda v: (float(v.mean()), md.ci(v, boot)))(
            np.array([np.mean([blocks[b][k][1][u] for k in blocks[b]]) for u in users])))) for b in md.BLOCKS}

    # reproduction check against the planned run (same code, seeds, and data)
    with open(a.reported_per_user) as f:
        rep = json.load(f)
    check = {}
    for seed in seeds:
        for k, (path) in (("raw", ("retrained", "raw")), ("oblivious_m4ii", ("oblivious", "m4ii")),
                          ("oblivious_lp4_m4ii", ("oblivious", "lp4_m4ii"))):
            r = rep[path[0]][path[1]][str(seed)]
            mine = per[k][seed][1]
            check[f"{k}|seed{seed}"] = max(float(np.max(np.abs(np.array(mine["window_acc"]) - np.array(r["window_acc"])))),
                                           float(np.max(np.abs(np.array(mine["majority_vote"]) -
                                                               np.array(r["majority_vote"])))))
    out = {"experiment": "D1 post hoc (neural/DEVIATIONS.md, item 14): oblivious re-standardization and head-centred raw",
           "post_hoc": True, "arch": a.arch, "smoke": a.smoke,
           "channels": [str(c) for c in data["raw"]["channels"]],
           "plan_sha256": sha256(os.path.join(HERE, "PLAN.md")),
           "provenance": {"argv": sys.argv[1:], "started_utc": started,
                          "code_sha256": {"neural/motion_posthoc.py": sha256(os.path.abspath(__file__)),
                                          "neural/motion_attack.py": sha256(os.path.join(HERE, "motion_attack.py"))}},
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
           "primary_seed": seeds[0],
           "reproduction_max_abs_diff": check,
           "reproduces_planned_run": all(v == 0.0 for v in check.values())}
    for k in kinds:
        s0 = per[k][seeds[0]][0]
        out[k] = dict(s0, per_seed=[{"seed": s, "window_acc": per[k][s][0]["window_acc"],
                                     "majority_vote_acc": per[k][s][0]["majority_vote_acc"]} for s in seeds])
    out["head_centred"]["train_log"] = logs["head_centred"]
    out["aggregation_head_centred"] = agg[seeds[0]]
    out["runtime_s"] = time.time() - t0
    out["provenance"]["finished_utc"] = now()
    os.makedirs(a.private_dir, exist_ok=True)
    private = {"users": users, **{k: {str(s): per[k][s][1] for s in seeds} for k in kinds}}
    with open(os.path.join(a.private_dir, os.path.basename(a.out_json)[:-5] + "_per_user.json"), "w") as f:
        json.dump(private, f)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", a.out_json, f"({out['runtime_s']:.0f} s); reproduces planned run: {out['reproduces_planned_run']}")


if __name__ == "__main__":
    main()

"""D2: scene-context attacker for hidden furniture labels on ARKitScenes (neural/PLAN.md).

Usage:
  python -I neural/rooms_attack.py <arkitscenes_dir> <split_csv> <out_json> [--conditions raw,q0.10,q0.25,q0.50,q0.25+jitter,dither0.25]
         [--context both|on|off] [--seeds 0,1,2] [--epochs 80] [--private-dir neural/private] [--smoke]
<arkitscenes_dir> is the annotation folder (data/arkitscenes, with Training/ and Validation/ subfolders).

Reuses rooms/analysis.py by path: load(), features() (+z up), split_by_scene(), q(), and its scoring
(scene_confusions, summarize, room_indicators) with the pilot's scene bootstrap (default_rng(20261108), 10,000).
The test set is the pilot's: one scan per validation scene (183 scenes, 2,023 boxes); labels are hidden everywhere.
The script checks that its test boxes, labels, and minimized test values of the four numbers equal the pilot's
(including the pilot's jitter and dither test noise), and writes every model's test predictions, in the pilot's
test-box order, to <private-dir>/rooms_deep_predictions.npz for paired comparisons (neural/paired.py).

Per box the model sees the pilot's four numbers (sorted horizontal extents, vertical extent, base height), plus,
with context on, the centroid's horizontal position relative to the mean of the scan's (released) centroids and the
orientation of the longer horizontal axis as (cos 2a, sin 2a). Minimization applies to every released number except
the orientation: quantization q_s(v) = s * floor(v / s) on sizes, base height, and absolute horizontal positions;
jitter U(-s/2, s/2) added after 0.25 m quantization; dithering adds it before. Context off = a per-box MLP on the
pilot's four numbers (the ablation). Training augments the raw geometry (rotation about the vertical axis, horizontal
translation, 10% box dropout) and then applies the minimizer, as a defense-aware attacker holding raw labeled scans of
other homes would.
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SP_PATH = os.path.join(ROOT, "rooms", "analysis.py")
PILOT_RESULTS = os.path.join(ROOT, "results", "rooms.json")
spec = importlib.util.spec_from_file_location("spilot", SP_PATH)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)

B, BOOT_SEED = 10000, 20261108
TEST_NOISE_SEEDS = {"q0.25+jitter": 1002, "dither0.25": 2002}     # the pilot's test seeds
PILOT_NAME = {"dither0.25": "dither0.25_suppl"}                     # condition names in the pilot's make_conditions


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ data
def scans(data_dir, split_csv):
    videos, C, S, R, lab, vix, *_ = sp.load(data_dir, split_csv)
    X4, floor, _ = sp.features(C, S, R, vix, len(videos), 2, 1.0)
    split = sp.split_by_scene(videos, X4, lab, vix)
    # orientation of the longer horizontal box axis (rows of R are box axes in world coordinates; +z up)
    n = len(C)
    iv = np.abs(R[:, :, 2]).argmax(1)
    keep = np.ones((n, 3), bool)
    keep[np.arange(n), iv] = False
    hax = R[keep].reshape(n, 2, 3)
    hs = S[keep].reshape(n, 2)
    major = hax[np.arange(n), hs.argmax(1)]
    ang = np.arctan2(major[:, 1], major[:, 0])

    def group(idx):
        out = []
        for v in np.unique(vix[idx]):
            ib = idx[vix[idx] == v]
            out.append({"video": int(v), "visit": videos[v]["visit_id"], "box_idx": ib, "f4": X4[ib].astype(np.float64),
                        "xy": C[ib, :2].astype(np.float64), "ang": ang[ib], "y": lab[ib].astype(np.int64)})
        return out

    tr, te = group(split["tr_idx"]), group(split["te_idx"])
    # test boxes in the pilot's order (te_idx) for scoring with its scene_of_box
    order = np.concatenate([s["box_idx"] for s in te])
    pos = {b: i for i, b in enumerate(order)}
    perm = np.array([pos[b] for b in split["te_idx"]])
    # scoring relies on this alignment: model outputs (scan order) permuted by perm must match the pilot's test arrays
    assert np.array_equal(np.concatenate([s["f4"] for s in te])[perm], split["Xte"]), "test features differ from pilot"
    assert np.array_equal(np.concatenate([s["y"] for s in te])[perm], split["yte"]), "test-box order mismatch"
    assert len(te) == split["n_sc"], "expected one test scan per scene"
    # an independent check: per-class test counts equal the row sums of the pilot's recorded raw confusion matrix
    with open(PILOT_RESULTS) as f:
        pilot_cm = np.array(json.load(f)["confusion_raw_primary_RF"])
    assert np.array_equal(np.bincount(split["yte"], minlength=sp.K), pilot_cm.sum(1)), "test labels differ from pilot"
    # rows of each test scan's boxes in the pilot's test arrays (for the pilot's test noise)
    row = {b: i for i, b in enumerate(split["te_idx"])}
    for s in te:
        s["te_rows"] = np.array([row[b] for b in s["box_idx"]])
    return tr, te, split, perm


def test_noise(cond, n_te):
    """The pilot's test noise. The four numbers get one (n_te, 4) uniform draw in the pilot's test-box order from the
    pilot's test seed, exactly as rooms/analysis.py make_conditions draws it; horizontal positions get a
    further (n_te, 2) draw from the same generator. None for conditions without noise."""
    if cond not in TEST_NOISE_SEEDS:
        return None
    rng = np.random.default_rng(TEST_NOISE_SEEDS[cond])
    return rng.uniform(-0.125, 0.125, (n_te, 4)), rng.uniform(-0.125, 0.125, (n_te, 2))


def minimize(s, cond, rng, noise=None):
    """Released numbers for one scan under a condition; returns (n_boxes, 8) features.
    noise: fixed uniform draws (four numbers, positions) for the scan's boxes (the test set); otherwise the draws
    come from rng, four numbers first, then positions."""
    f4, xy = s["f4"].copy(), s["xy"].copy()
    if cond == "raw":
        pass
    elif cond in ("q0.10", "q0.25", "q0.50"):
        st = float(cond[1:])
        f4, xy = sp.q(f4, st), sp.q(xy, st)
    elif cond == "q0.25+jitter":
        f4 = sp.q(f4, 0.25) + (noise[0] if noise is not None else rng.uniform(-0.125, 0.125, f4.shape))
        xy = sp.q(xy, 0.25) + (noise[1] if noise is not None else rng.uniform(-0.125, 0.125, xy.shape))
    elif cond == "dither0.25":
        f4 = sp.q(f4 + (noise[0] if noise is not None else rng.uniform(-0.125, 0.125, f4.shape)), 0.25)
        xy = sp.q(xy + (noise[1] if noise is not None else rng.uniform(-0.125, 0.125, xy.shape)), 0.25)
    else:
        raise ValueError(cond)
    rel = xy - xy.mean(0, keepdims=True)
    return np.column_stack([f4, rel, np.cos(2 * s["ang"]), np.sin(2 * s["ang"])]).astype(np.float32)


def augment(s, rng):
    """Rotation about the vertical axis, horizontal translation, and 10% box dropout, on raw geometry."""
    keep = rng.random(len(s["y"])) >= 0.10
    if keep.sum() < 2:
        keep[:] = True
    th = rng.uniform(0, 2 * np.pi)
    c0 = s["xy"][keep].mean(0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (s["xy"][keep] - c0) @ rot.T + c0 + rng.uniform(-2.0, 2.0, 2)
    return {"f4": s["f4"][keep], "xy": xy, "ang": s["ang"][keep] + th, "y": s["y"][keep]}


def batchify(feats, ys, dev):
    L = max(len(f) for f in feats)
    X = np.zeros((len(feats), L, feats[0].shape[1]), np.float32)
    Y = np.full((len(feats), L), -100, np.int64)
    M = np.ones((len(feats), L), bool)          # True = padding
    for i, (f, y) in enumerate(zip(feats, ys)):
        X[i, :len(f)], Y[i, :len(f)], M[i, :len(f)] = f, y, False
    return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(M).to(dev)


# ------------------------------------------------------------------------------------------------ model
class SetModel(nn.Module):
    def __init__(self, din, ncls, context, d=128, layers=4, heads=4, p=0.1):
        super().__init__()
        self.context = context
        self.din = din if context else 4
        self.embed = nn.Sequential(nn.Linear(self.din, d), nn.GELU(), nn.Linear(d, d))
        if context:
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:   # per-box ablation: same width and depth, no attention across boxes
            self.enc = nn.Sequential(*[nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p),
                                                     nn.Linear(2 * d, d)) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ncls))

    def forward(self, x, pad):
        h = self.embed(x[..., :self.din])
        if self.context:
            h = self.enc(h, src_key_padding_mask=pad)
        else:
            for blk in self.enc:
                h = h + blk(h)
        return self.head(h)


@torch.no_grad()
def predict(model, feats, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(feats), bs):
        fb = feats[i:i + bs]
        X, _, M = batchify(fb, [np.zeros(len(f), np.int64) for f in fb], dev)
        P = torch.softmax(model(X, M).float(), -1).cpu().numpy()
        out += [P[j, :len(f)] for j, f in enumerate(fb)]
    return out


def fit(train, val, cond, context, seed, epochs, dev, bs=32, lr=3e-4, wd=1e-2):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SetModel(8, sp.K, context).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(train) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    vrng = np.random.default_rng(10_000 + seed)
    vfeats = [minimize(s, cond, vrng) for s in val]
    vy = np.concatenate([s["y"] for s in val])
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        tot, nb = 0.0, 0
        for i in range(0, len(order), bs):
            batch = [augment(train[j], rng) for j in order[i:i + bs]]
            X, Y, M = batchify([minimize(s, cond, rng) for s in batch], [s["y"] for s in batch], dev)
            loss = F.cross_entropy(model(X, M).reshape(-1, sp.K), Y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        va = float((np.concatenate(predict(model, vfeats, dev)).argmax(1) == vy).mean())
        log.append({"epoch": ep + 1, "train_loss": tot / max(1, nb), "val_acc": va})
        if va > best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("split_csv")
    ap.add_argument("out_json")
    ap.add_argument("--conditions", default="raw,q0.10,q0.25,q0.50,q0.25+jitter,dither0.25")
    ap.add_argument("--context", default="both", choices=["both", "on", "off"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--private-dir", default=os.path.join(HERE, "private"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0, started = time.time(), now()
    train_all, test, split, perm = scans(a.data_dir, a.split_csv)
    visits = sorted({s["visit"] for s in train_all})
    vr = np.random.default_rng(12345)
    val_visits = set(vr.choice(visits, size=max(1, len(visits) // 10), replace=False).tolist())
    train = [s for s in train_all if s["visit"] not in val_visits]
    val = [s for s in train_all if s["visit"] in val_visits]
    if a.smoke:
        train, val = train[:150], val[:30]
    print(f"train {len(train)} scans, val {len(val)} scans ({len(val_visits)} scenes), test {len(test)} scans", flush=True)
    yte = split["yte"]
    scene_of_box, n_sc = split["scene_of_box"], split["n_sc"]
    brng = np.random.default_rng(BOOT_SEED)
    W = np.empty((B, n_sc))
    for b in range(B):
        W[b] = np.bincount(brng.integers(0, n_sc, n_sc), minlength=n_sc)
    plan = os.path.join(HERE, "PLAN.md")
    try:
        import scipy
        import sklearn
        extra = {"scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    except ImportError:
        extra = {}
    res = {"experiment": "D2 scene-context attacker", "smoke": a.smoke,
           "plan_sha256": sha256(plan),
           "provenance": {"argv": sys.argv[1:], "started_utc": started,
                          "code_sha256": {"neural/rooms_attack.py": sha256(os.path.abspath(__file__)),
                                          "rooms/analysis.py": sha256(SP_PATH)},
                          "pilot_results_sha256": sha256(PILOT_RESULTS),
                          "test_noise": "the pilot's test draws for the four numbers (seeds 1002 jitter, 2002 dither, "
                                        "one (n, 4) draw in the pilot's test-box order), then an (n, 2) draw for "
                                        "positions from the same generator"},
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), **extra},
           "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
           "n_train_scans": len(train), "n_val_scans": len(val), "n_test_scans": len(test),
           "n_test_boxes": int(len(yte))}
    contexts = {"both": [True, False], "on": [True], "off": [False]}[a.context]
    epochs = 2 if a.smoke else a.epochs
    pilot_te = {k: v[1] for k, v in sp.make_conditions(split["Xtr"], split["Xte"]).items()}
    preds = {}
    for context in contexts:
        tag = "context" if context else "per_box"
        res[tag] = {}
        for cond in a.conditions.split(","):
            tn = test_noise(cond, len(yte))
            tfeats = [minimize(s, cond, None, None if tn is None else (tn[0][s["te_rows"]], tn[1][s["te_rows"]]))
                      for s in test]
            # the four numbers the models see at test time are the pilot's test values for this condition
            assert np.array_equal(np.concatenate([f[:, :4] for f in tfeats])[perm],
                                  pilot_te[PILOT_NAME.get(cond, cond)].astype(np.float32)), cond
            per_seed = []
            for seed in [int(s) for s in a.seeds.split(",")]:
                model, log = fit(train, val, cond, context, seed, epochs, dev)
                P = np.concatenate(predict(model, tfeats, dev))[perm]
                p = P.argmax(1)
                preds[f"{tag}__{cond}__s{seed}"] = p.astype(np.int8)
                preds[f"prob__{tag}__{cond}__s{seed}"] = P.astype(np.float16)
                cm = sp.scene_confusions(scene_of_box, yte, p, n_sc)
                summ, _, _ = sp.summarize(cm, W)
                summ["room_level"] = sp.room_indicators(scene_of_box, yte, p, n_sc, W)
                summ["seed"], summ["train_log"] = seed, log
                per_seed.append(summ)
                print(f"  [{now()}] {tag} {cond} seed {seed}: top-1 {summ['accuracy']:.3f} "
                      f"macro-F1 {summ['macro_f1']:.3f}", flush=True)
            r = {k: v for k, v in per_seed[0].items() if k not in ("seed", "train_log")}
            r["per_seed"] = per_seed
            res[tag][cond] = r
    # Table III reads the context model's results at the top level
    for cond, r in res.get("context", {}).items():
        res[cond] = r
    res["runtime_s"] = time.time() - t0
    res["provenance"]["finished_utc"] = now()
    os.makedirs(a.private_dir, exist_ok=True)
    pred_path = os.path.join(a.private_dir, "rooms_deep_smoke_predictions.npz" if a.smoke
                             else "rooms_deep_predictions.npz")
    np.savez_compressed(pred_path, yte=yte.astype(np.int8), scene_of_box=scene_of_box.astype(np.int16),
                        te_idx=split["te_idx"], **preds)
    res["provenance"]["predictions_sha256"] = sha256(pred_path)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out_json, "and", pred_path)


if __name__ == "__main__":
    main()

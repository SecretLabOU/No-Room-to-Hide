"""D1: neural motion attacker on Who Is Alyx? windows (neural/PLAN.md).

Usage:
  python -I neural/motion_attack.py <tensor_dir> <out_json> [--arch resnet|gru] [--conditions raw,lp4,m4ii,lp4_m4ii]
         [--seeds 0,1,2] [--epochs 40] [--smoke] [--private-dir DIR]
<tensor_dir> holds <condition>.npz files from neural/prepare_motion.py (primary or extended channels).

For every seed and direction (train on one day, test on the other) it trains one model per condition (retrained,
i.e. adaptive, attackers) and scores the raw-trained model on each minimized test set (oblivious attackers).
Scoring is the CPU pilot's (motion/analysis.py: evaluate, summarize): per-user window top-1 and session majority
vote (ties broken by summed probability), averaged over directions and users, with 95% percentile bootstrap
intervals over users using the pilot's resamples (numpy default_rng(0), 10,000 x 34). Aggregation: majority vote
over blocks of 1, 6, 12, 30, and 90 consecutive windows and over the whole session, as in Fig. 2.
The primary result is the seed-0 model; every seed's headline numbers are kept under "per_seed".
Per-user outputs go to --private-dir (git-ignored), not into the results JSON.
"""
import argparse
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
N_BOOT, BOOT_SEED = 10000, 0
DIRECTIONS = ((1, 2), (2, 1))
BLOCKS = [1, 6, 12, 30, 90, 0]       # windows per block; 0 = whole session


# ------------------------------------------------------------------------------------------------ models
class Block(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))
                   if (cin != cout or stride != 1) else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.sc(x))


class ResNet1D(nn.Module):
    """4 residual blocks, kernel 7, widths 64-64-128-128, global average pooling, dropout 0.1."""

    def __init__(self, cin, ncls, widths=(64, 64, 128, 128), k=7, p=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, widths[0], k, stride=2, padding=k // 2, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        blocks, c = [], widths[0]
        for i, w in enumerate(widths):
            blocks.append(Block(c, w, k, 1 if i == 0 else 2))
            c = w
        self.body = nn.Sequential(*blocks)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(c, ncls)

    def forward(self, x):                      # x: (B, T, C)
        h = self.body(self.stem(x.transpose(1, 2)))
        return self.head(self.drop(h.mean(-1)))


class GRUNet(nn.Module):
    """2-layer GRU, hidden 128, mean-pooled over time."""

    def __init__(self, cin, ncls, h=128, p=0.1):
        super().__init__()
        self.gru = nn.GRU(cin, h, num_layers=2, batch_first=True, dropout=p)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(h, ncls)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(self.drop(out.mean(1)))


# ------------------------------------------------------------------------------------------------ scoring (pilot)
def vote(P, classes):
    pred = P.argmax(1)
    counts = np.bincount(pred, minlength=len(classes))
    top = np.flatnonzero(counts == counts.max())
    return classes[top[np.argmax(P[:, top].sum(0))]] if len(top) > 1 else classes[top[0]]


def score(P, classes, yte, users, block=0):
    """motion/analysis.py: evaluate(); with block > 0, majority vote over consecutive blocks of windows."""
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
    return acc, mv, float(np.mean(pred == yte))


def ci(per_user, idx):
    bs = np.asarray(per_user)[idx].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarize(dirs, users, boot_idx):
    acc_u = np.array([np.mean([dirs[k][0][u] for k in dirs]) for u in users])
    mv_u = np.array([np.mean([dirs[k][1][u] for k in dirs]) for u in users])
    return ({"window_acc": float(acc_u.mean()), "window_acc_ci95": ci(acc_u, boot_idx),
             "majority_vote_acc": float(mv_u.mean()), "majority_vote_acc_ci95": ci(mv_u, boot_idx),
             "per_direction": {k: {"window_acc": float(np.mean(list(v[0].values()))), "micro_window_acc": v[2],
                                   "majority_vote_acc": float(np.mean(list(v[1].values())))} for k, v in dirs.items()}},
            {"window_acc": acc_u.tolist(), "majority_vote": mv_u.tolist()})


# ------------------------------------------------------------------------------------------------ training
def split_val(idx, user, frac=0.15):
    """Validation = the last `frac` of each user's training-day windows (time order is file order)."""
    tr, va = [], []
    for u in np.unique(user[idx]):
        iu = idx[user[idx] == u]
        k = max(1, int(round(frac * len(iu))))
        tr.append(iu[:-k])
        va.append(iu[-k:])
    return np.concatenate(tr), np.concatenate(va)


@torch.no_grad()
def predict(model, X, dev, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(torch.softmax(model(xb).float(), 1).cpu())
    return torch.cat(out).numpy()


def fit(arch, Xtr, ytr, Xva, yva, ncls, seed, epochs, dev, bs=128, lr=1e-3, wd=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)            # whole training day fits on a 24 GB GPU
    cin = Xtr.shape[-1]
    model = (ResNet1D(cin, ncls) if arch == "resnet" else GRUNet(cin, ncls)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(Xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    g = torch.Generator().manual_seed(seed)
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        tot = 0.0
        for i in range(0, len(Xtr), bs):
            j = perm[i:i + bs]
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(model(Xtr[j]).float(), ytr[j], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(j)
        va = float((predict(model, Xva, dev).argmax(1) == yva.numpy()).mean())
        log.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_acc": va})
        if va > best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, log


def run_all(tensor_dir, conds, arch, seeds, epochs, dev, smoke):
    data = {c: np.load(os.path.join(tensor_dir, f"{c}.npz")) for c in conds}
    user, day = data[conds[0]]["user"], data[conds[0]]["day"]
    for c in conds:
        assert np.array_equal(data[c]["user"], user) and np.array_equal(data[c]["day"], day), c
    W = {c: data[c]["W"] for c in conds}
    if smoke:  # a few windows per user-session, for a quick end-to-end check
        keep = np.concatenate([np.flatnonzero((user == u) & (day == dy))[:12] for u in np.unique(user) for dy in (1, 2)])
        W = {c: w[keep] for c, w in W.items()}
        user, day = user[keep], day[keep]
    users = sorted(np.unique(user).tolist())
    classes = np.array(users)
    cidx = {u: i for i, u in enumerate(users)}
    boot_idx = np.random.default_rng(BOOT_SEED).integers(0, len(users), size=(N_BOOT, len(users)))
    Y = lambda ix: torch.from_numpy(np.array([cidx[u] for u in user[ix]], dtype=np.int64))
    out = {"retrained": {}, "oblivious": {}, "aggregation": {}}
    private = {"users": users}
    for seed in seeds:
        ret = {c: {} for c in conds}
        obl = {c: {} for c in conds if c != "raw"}
        agg = {c: {b: {} for b in BLOCKS} for c in conds}
        logs = {c: {} for c in conds}
        for tr, te in DIRECTIONS:
            itr, iva = split_val(np.flatnonzero(day == tr), user)
            ite = np.flatnonzero(day == te)
            key = f"{tr}->{te}"
            stats, models = {}, {}
            for c in conds:
                flat = W[c][itr].reshape(-1, W[c].shape[-1])
                stats[c] = (flat.mean(0), flat.std(0) + 1e-6)
                T = lambda ix, c=c, s=c: torch.from_numpy(((W[c][ix] - stats[s][0]) / stats[s][1]).astype(np.float32))
                models[c], logs[c][key] = fit(arch, T(itr), Y(itr), T(iva), Y(iva), len(users), seed, epochs, dev)
                P = predict(models[c], T(ite), dev)
                ret[c][key] = score(P, classes, user[ite], users)
                for b in BLOCKS:
                    agg[c][b][key] = score(P, classes, user[ite], users, b)
                print(f"  {arch} seed {seed} {key} {c}: window {np.mean(list(ret[c][key][0].values())):.3f} "
                      f"session {np.mean(list(ret[c][key][1].values())):.3f}", flush=True)
            for c in obl:   # oblivious: the raw-trained model (and raw normalization) on minimized test data
                Xo = torch.from_numpy(((W[c][ite] - stats["raw"][0]) / stats["raw"][1]).astype(np.float32))
                obl[c][key] = score(predict(models["raw"], Xo, dev), classes, user[ite], users)
        for c in conds:
            s, pu = summarize(ret[c], users, boot_idx)
            s["train_log"] = logs[c]
            out["retrained"].setdefault(c, {})[seed] = s
            private.setdefault("retrained", {}).setdefault(c, {})[seed] = pu
            out["aggregation"].setdefault(c, {})[seed] = {
                str(b): dict(zip(("acc", "ci95"), (lambda v: (float(v.mean()), ci(v, boot_idx)))(
                    np.array([np.mean([agg[c][b][k][1][u] for k in agg[c][b]]) for u in users])))) for b in BLOCKS}
        for c in obl:
            s, pu = summarize(obl[c], users, boot_idx)
            out["oblivious"].setdefault(c, {})[seed] = s
            private.setdefault("oblivious", {}).setdefault(c, {})[seed] = pu
    return out, private


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tensor_dir")
    ap.add_argument("out_json")
    ap.add_argument("--arch", default="resnet", choices=["resnet", "gru"])
    ap.add_argument("--conditions", default="raw,lp4,m4ii,lp4_m4ii")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--private-dir", default=os.path.join(HERE, "private"),
                    help="per-user outputs (kept out of results/ and out of git)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    conds = a.conditions.split(",")
    assert conds[0] == "raw", "raw must come first (the oblivious attacker is the raw-trained model)"
    seeds = [int(s) for s in a.seeds.split(",")]
    out, private = run_all(a.tensor_dir, conds, a.arch, seeds, 2 if a.smoke else a.epochs, dev, a.smoke)
    channels = [str(c) for c in np.load(os.path.join(a.tensor_dir, f"{conds[0]}.npz"))["channels"]]
    p0 = seeds[0]
    res = {"experiment": "D1 neural motion attacker", "arch": a.arch, "smoke": a.smoke, "channels": channels,
           "plan_sha256": hashlib.sha256(open(os.path.join(HERE, "PLAN.md"), "rb").read()).hexdigest(),
           "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
           "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
           "primary_seed": p0}
    for c in conds:   # Table III reads res[condition]: the primary seed's retrained result
        r = {k: v for k, v in out["retrained"][c][p0].items() if k != "train_log"}
        r["per_seed"] = [{"seed": s, "window_acc": out["retrained"][c][s]["window_acc"],
                          "majority_vote_acc": out["retrained"][c][s]["majority_vote_acc"],
                          "train_log": out["retrained"][c][s]["train_log"]} for s in seeds]
        res[c] = r
    res["oblivious"] = {c: dict(out["oblivious"][c][p0], per_seed=[
        {"seed": s, "window_acc": out["oblivious"][c][s]["window_acc"],
         "majority_vote_acc": out["oblivious"][c][s]["majority_vote_acc"]} for s in seeds]) for c in out["oblivious"]}
    res["aggregation"] = {c: out["aggregation"][c][p0] for c in conds}
    res["runtime_s"] = time.time() - t0
    os.makedirs(a.private_dir, exist_ok=True)
    json.dump(private, open(os.path.join(a.private_dir, os.path.basename(a.out_json)[:-5] + "_per_user.json"), "w"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    json.dump(res, open(a.out_json, "w"), indent=1)
    print("wrote", a.out_json, f"({res['runtime_s']:.0f} s)")


if __name__ == "__main__":
    main()

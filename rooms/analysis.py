#!/usr/bin/env python3
"""Room study: when furniture boxes are released with labels generalized to OTHER (label hiding), can an attacker
recover each box's hidden label from its geometry, and how much does geometry quantization reduce that?

The analysis plan is PLAN.txt in this folder (frozen before any model was fit); its sha256 is recorded in the output.
Data: ARKitScenes 3DOD box annotations only (fetch_arkitscenes.py). Downloaded files are parsed as JSON, nothing else.

Usage (always python3 -I):
  analysis.py DATA_DIR SPLIT_CSV PLAN_TXT OUT_JSON [--frame-check-only]
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score

CLASSES = ["cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer", "toilet", "bathtub", "oven",
           "dishwasher", "fireplace", "stool", "chair", "table", "tv_monitor", "sofa"]  # official taxonomy.py order
CIDX = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
REPORT_CLASSES = ["bed", "sofa", "table", "chair", "toilet", "bathtub"]
FEATURES = ["horiz_major_m", "horiz_minor_m", "vertical_m", "base_height_m"]
FEATURE_SETS = {"primary": [0, 1, 2, 3], "secondary_size_only": [0, 1, 2], "base_height_only": [3]}
N_JOBS = 40
B = 10000
BOOT_SEED = 20261108
JITTER_SEEDS = (1001, 1002)   # (training, test)
DITHER_SEEDS = (2001, 2002)   # (training, test), supplementary condition
EPS = 1e-9


# ----------------------------------------------------------------------------------------------- loading
def norm_label(lab):
    for d in (" ", "-", "/"):  # same normalization as the official tenFpsDataLoader.extract_gt
        lab = lab.replace(d, "_")
    return lab


def load(data_dir, split_csv):
    with open(split_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["fold"] in ("Training", "Validation")]
    rows.sort(key=lambda r: int(r["video_id"]))
    videos, C, S, R, lab, vix, other_labels = [], [], [], [], [], [], collections.Counter()
    uids = []
    drops = collections.Counter()
    for r in rows:
        fn = os.path.join(data_dir, r["fold"], f"{r['video_id']}_3dod_annotation.json")
        with open(fn, "rb") as f:
            doc = json.loads(f.read().decode("utf-8"))  # untrusted data: parsed, never executed
        v = {"video_id": r["video_id"], "visit_id": r["visit_id"], "fold": r["fold"],
             "skipped": bool(doc.get("skipped")), "label_version": doc.get("label_version"),
             "n_raw": len(doc.get("data") or []), "n_geom_valid": 0, "n_examples": 0}
        vi = len(videos)
        for b in doc.get("data") or []:
            try:
                oa = b["segments"]["obbAligned"]
                c = np.asarray(oa["centroid"], float).reshape(3)
                s = np.asarray(oa["axesLengths"], float).reshape(3)
                rm = np.asarray(oa["normalizedAxes"], float).reshape(3, 3)
            except (KeyError, TypeError, ValueError):
                drops["box_missing_obbAligned"] += 1
                continue
            if not (np.isfinite(c).all() and np.isfinite(s).all() and np.isfinite(rm).all()):
                drops["box_nonfinite"] += 1
                continue
            if (s <= 0).any():
                drops["box_nonpositive_extent"] += 1
                continue
            if np.abs(rm @ rm.T - np.eye(3)).max() > 1e-3:
                drops["box_nonorthonormal_axes"] += 1
                continue
            l = norm_label(str(b.get("label", "")))
            C.append(c); S.append(s); R.append(rm); vix.append(vi); uids.append(str(b.get("uid")))
            v["n_geom_valid"] += 1
            if l in CIDX:
                lab.append(CIDX[l]); v["n_examples"] += 1
            else:
                lab.append(-1); other_labels[l] += 1
        videos.append(v)
    return (videos, np.array(C), np.array(S), np.array(R), np.array(lab), np.array(vix), drops, other_labels,
            uids)


def uid_repeats(videos, vix, uids):
    """Boxes (in visits with >= 2 videos) whose uid also occurs in another video of the same visit."""
    by_visit = collections.defaultdict(lambda: collections.defaultdict(set))
    for i, u in enumerate(uids):
        v = videos[vix[i]]
        by_visit[v["visit_id"]][v["video_id"]].add(u)
    shared = total = 0
    for vis, vids in by_visit.items():
        if vis == "NA" or len(vids) < 2:
            continue
        for a, ua in vids.items():
            others = set().union(*[ub for b, ub in vids.items() if b != a])
            total += len(ua)
            shared += len(ua & others)
    return {"boxes_checked": total, "boxes_with_uid_in_another_video_of_same_visit": shared}


# ----------------------------------------------------------------------------------------------- geometry
def up_geometry(C, S, R, k, sgn):
    """Rows of R are the box axes in world coordinates (official compute_box_3d: corners = R^T @ local)."""
    a = np.abs(R[:, :, k])                     # |component of each box axis along world axis k|
    hc = sgn * C[:, k]
    half = 0.5 * (S * a).sum(1)                # half-extent of the box along the up axis
    return hc - half, hc + half, a


def video_min(values, vix, n_videos):
    out = np.full(n_videos, np.inf)
    np.minimum.at(out, vix, values)
    return out


def video_max(values, vix, n_videos):
    out = np.full(n_videos, -np.inf)
    np.maximum.at(out, vix, values)
    return out


def features(C, S, R, vix, n_videos, k=2, sgn=1.0):
    n = len(C)
    bottom, top, a = up_geometry(C, S, R, k, sgn)
    iv = a.argmax(1)
    vert = S[np.arange(n), iv]
    keep = np.ones((n, 3), bool)
    keep[np.arange(n), iv] = False
    hor = S[keep].reshape(n, 2)
    floor = video_min(bottom, vix, n_videos)     # lowest box bottom of the video
    base = bottom - floor[vix]
    tilt = np.degrees(np.arccos(np.clip(a.max(1), -1, 1)))
    return np.column_stack([hor.max(1), hor.min(1), vert, base]), floor, tilt


def frame_check(videos, C, S, R, lab, vix, data_dir):
    nv = len(videos)
    out = {"method": "obbAligned frame; rows of normalizedAxes are box axes (official compute_box_3d)."}
    ang = {}
    for k, name in enumerate("xyz"):
        dev = np.degrees(np.arccos(np.clip(np.abs(R[:, :, k]).max(1), -1, 1)))
        ang[name] = {"frac_within_1deg": float(np.mean(dev < 1)), "frac_within_5deg": float(np.mean(dev < 5)),
                     "max_deg": float(dev.max())}
    out["box_axis_alignment_by_world_axis"] = ang
    # floor-cluster sign test for each candidate axis and sign: share of a video's boxes whose bottom lies within
    # 5 cm of the video's lowest bottom (videos with >= 3 boxes)
    nper = np.bincount(vix, minlength=nv)
    sel_v = nper >= 3
    sign_test = {}
    for k, name in enumerate("xyz"):
        for sgn, sname in ((1.0, "+"), (-1.0, "-")):
            bottom, _, _ = up_geometry(C, S, R, k, sgn)
            fl = video_min(bottom, vix, nv)
            near = (bottom - fl[vix]) < 0.05
            share = np.bincount(vix, weights=near, minlength=nv)[sel_v] / nper[sel_v]
            sign_test[sname + name] = {"median_share_of_boxes_on_lowest_level": float(np.median(share)),
                                       "mean_share": float(np.mean(share))}
    bz_p, tz_p, _ = up_geometry(C, S, R, 2, 1.0)
    fl_p = video_min(bz_p, vix, nv)
    ce_p = video_max(tz_p, vix, nv)
    share_p = (np.bincount(vix, weights=(bz_p - fl_p[vix]) < 0.05, minlength=nv)[sel_v] / nper[sel_v])
    share_m = (np.bincount(vix, weights=(ce_p[vix] - tz_p) < 0.05, minlength=nv)[sel_v] / nper[sel_v])
    out["floor_cluster_sign_test"] = {
        "videos_with_ge3_boxes": int(sel_v.sum()), "by_candidate_up": sign_test,
        "frac_videos_where_plus_z_floor_share_exceeds_minus_z": float(np.mean(share_p > share_m)),
        "frac_videos_tied": float(np.mean(share_p == share_m))}
    # tool frame (segments.obb, cm, dominantNormal (0,1,0)) -> obbAligned rigid fit per video: where does +y go?
    ups, res = [], []
    for v in videos:
        fn = os.path.join(data_dir, v["fold"], f"{v['video_id']}_3dod_annotation.json")
        with open(fn, "rb") as f:
            doc = json.loads(f.read().decode("utf-8"))
        P, Q, dn = [], [], collections.Counter()
        for b in doc.get("data") or []:
            try:
                P.append(np.asarray(b["segments"]["obb"]["centroid"], float) / 100.0)
                Q.append(np.asarray(b["segments"]["obbAligned"]["centroid"], float))
                dn[tuple(b["segments"].get("dominantNormal") or [])] += 1
            except (KeyError, TypeError, ValueError):
                continue
        if len(P) < 4:
            continue
        P, Q = np.array(P), np.array(Q)
        Pc, Qc = P - P.mean(0), Q - Q.mean(0)
        U, _, Vt = np.linalg.svd(Pc.T @ Qc)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        A = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        if np.linalg.matrix_rank(Pc, tol=1e-6) < 3:
            continue
        ups.append(A @ np.array([0.0, 1.0, 0.0]))
        res.append(float(np.sqrt(((Qc - Pc @ A.T) ** 2).sum(1)).max()))
    ups = np.array(ups)
    out["tool_frame_to_obbAligned"] = {
        "videos_fitted": int(len(ups)), "max_residual_m": float(max(res)),
        "frac_videos_tool_plus_y_maps_to_plus_z": float(np.mean(ups[:, 2] > 0.999)),
        "frac_videos_tool_plus_y_maps_to_minus_z": float(np.mean(ups[:, 2] < -0.999))}
    # semantic sanity check (labels used only here, never as features): median base height by class, +z vs -z
    sanity = {}
    for sgn, sname in ((1.0, "+z"), (-1.0, "-z")):
        X, _, _ = features(C, S, R, vix, nv, 2, sgn)
        sanity[sname] = {c: float(np.median(X[lab == i, 3])) for i, c in enumerate(CLASSES)
                         if c in ("bed", "sofa", "toilet", "bathtub", "refrigerator", "tv_monitor", "shelf")}
    out["median_base_height_by_class_m"] = sanity
    return out


# ----------------------------------------------------------------------------------------------- conditions
def q(v, s):
    return s * np.floor(v / s + EPS)


def make_conditions(Xtr, Xte):
    conds = collections.OrderedDict()
    conds["raw"] = (Xtr, Xte)
    for s in (0.10, 0.25, 0.50):
        conds[f"q{s:.2f}"] = (q(Xtr, s), q(Xte, s))
    r_tr, r_te = np.random.default_rng(JITTER_SEEDS[0]), np.random.default_rng(JITTER_SEEDS[1])
    conds["q0.25+jitter"] = (q(Xtr, 0.25) + r_tr.uniform(-0.125, 0.125, Xtr.shape),
                             q(Xte, 0.25) + r_te.uniform(-0.125, 0.125, Xte.shape))
    d_tr, d_te = np.random.default_rng(DITHER_SEEDS[0]), np.random.default_rng(DITHER_SEEDS[1])
    conds["dither0.25_suppl"] = (q(Xtr + d_tr.uniform(-0.125, 0.125, Xtr.shape), 0.25),
                                 q(Xte + d_te.uniform(-0.125, 0.125, Xte.shape), 0.25))
    return conds


def make_attacker(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, random_state=0,
                                      n_jobs=N_JOBS)
    if name == "GBT":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                                              min_samples_leaf=20, l2_regularization=0.0, early_stopping=False,
                                              random_state=0)
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------- metrics
def scene_confusions(scene_of_box, y, p, n_scenes):
    cm = np.zeros((n_scenes, K, K))
    np.add.at(cm, (scene_of_box, y, p), 1.0)
    return cm


def metrics_from_cm(cm):
    """cm: (..., K, K) with rows = true, cols = predicted."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup = cm.sum(-1)
    pred = cm.sum(-2)
    tot = sup.sum(-1)
    acc = tp.sum(-1) / tot
    denom = sup + pred
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.where(present, denom, 1), 0.0)
    macro = (f1 * present).sum(-1) / present.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(sup > 0, tp / np.where(sup > 0, sup, 1), np.nan)
        precision = np.where(pred > 0, tp / np.where(pred > 0, pred, 1), np.nan)
    return acc, macro, recall, precision


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [None, None]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize(cm_scene, W):
    full = cm_scene.sum(0)
    acc, mac, rec, prec = metrics_from_cm(full)
    reps = (W @ cm_scene.reshape(len(cm_scene), K * K)).reshape(-1, K, K)
    racc, rmac, rrec, rprec = metrics_from_cm(reps)
    out = {"accuracy": float(acc), "accuracy_ci": ci(racc), "macro_f1": float(mac), "macro_f1_ci": ci(rmac),
           "per_class": {}}
    for i, c in enumerate(CLASSES):
        out["per_class"][c] = {"support": int(full[i].sum()), "n_predicted": int(full[:, i].sum()),
                               "recall": None if np.isnan(rec[i]) else float(rec[i]),
                               "recall_ci": ci(rrec[:, i]),
                               "precision": None if np.isnan(prec[i]) else float(prec[i]),
                               "precision_ci": ci(rprec[:, i]),
                               "boot_reps_with_support": int(np.isfinite(rrec[:, i]).sum())}
    return out, racc, rmac


def room_indicators(scene_of_box, y, p, n_scenes, W):
    res = {}
    defs = {"bedroom (bed)": [CIDX["bed"]], "bathroom (toilet or bathtub)": [CIDX["toilet"], CIDX["bathtub"]]}
    for name, cls in defs.items():
        t = np.zeros(n_scenes, bool)
        pr = np.zeros(n_scenes, bool)
        np.logical_or.at(t, scene_of_box, np.isin(y, cls))
        np.logical_or.at(pr, scene_of_box, np.isin(p, cls))
        tp = (t & pr).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec_r = (W @ tp) / (W @ pr.astype(float))
            rec_r = (W @ tp) / (W @ t.astype(float))
        res[name] = {"n_scenes": int(n_scenes), "n_true": int(t.sum()), "n_predicted": int(pr.sum()),
                     "n_true_positive": int(tp.sum()), "prevalence": float(t.mean()),
                     "precision": float(tp.sum() / pr.sum()) if pr.sum() else None, "precision_ci": ci(prec_r),
                     "recall": float(tp.sum() / t.sum()) if t.sum() else None, "recall_ci": ci(rec_r)}
    return res


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("split_csv")
    ap.add_argument("plan_txt")
    ap.add_argument("out_json")
    ap.add_argument("--frame-check-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    videos, C, S, R, lab, vix, drops, other_labels, uids = load(args.data_dir, args.split_csv)
    nv = len(videos)
    print(f"loaded {nv} videos, {len(C)} geometrically valid boxes, {int((lab >= 0).sum())} in the 17 classes "
          f"({time.time() - t0:.1f} s)")

    fc = frame_check(videos, C, S, R, lab, vix, args.data_dir)
    print(json.dumps(fc, indent=1))
    if args.frame_check_only:
        return
    UP_K, UP_SGN = 2, 1.0   # +z: decided by frame_check (see PLAN.txt and the JSON "frame_check" block)

    X_all, floor, tilt = features(C, S, R, vix, nv, UP_K, UP_SGN)
    sp = split_by_scene(videos, X_all, lab, vix)
    (train_v, test_v, train_v_one, train_visits, test_visits, cross, excl, test_unused, tr_idx, te_idx, Xtr, ytr,
     Xte, yte, one_sub, scene_of_box, n_sc) = (sp[k] for k in (
        "train_v", "test_v", "train_v_one", "train_visits", "test_visits", "cross", "excl", "test_unused", "tr_idx",
        "te_idx", "Xtr", "ytr", "Xte", "yte", "one_sub", "scene_of_box", "n_sc"))
    is_ex = lab >= 0
    print(f"train: {len(train_v)} videos, {len(train_visits)} scenes, {len(tr_idx)} boxes; "
          f"test: {len(test_v)} videos (= scenes), {len(te_idx)} boxes")
    main_rest(args, t0, videos, C, lab, vix, drops, other_labels, uids, fc, tilt, nv, train_v, test_v, train_v_one,
              train_visits, test_visits, cross, excl, test_unused, tr_idx, te_idx, Xtr, ytr, Xte, yte, one_sub,
              scene_of_box, n_sc, is_ex)


def split_by_scene(videos, X_all, lab, vix):
    """Scene = visit_id. Training fold -> training, Validation fold -> test (one video per scene)."""
    folds_of_visit = collections.defaultdict(set)
    for v in videos:
        folds_of_visit[v["visit_id"]].add(v["fold"])
    cross = sorted(k for k, f in folds_of_visit.items() if len(f) > 1 and k != "NA")
    excl = collections.Counter()
    train_v, test_cand = [], collections.defaultdict(list)
    for i, v in enumerate(videos):
        if v["skipped"]:
            excl[f"{v['fold']}: skipped"] += 1
            continue
        if v["n_examples"] == 0:
            excl[f"{v['fold']}: no box in the 17 classes"] += 1
            continue
        if v["fold"] == "Training":
            if v["visit_id"] == "NA":
                excl["Training: visit_id NA"] += 1
                continue
            if v["visit_id"] in cross:
                excl["Training: visit also in Validation"] += 1
                continue
            train_v.append(i)
        else:
            assert v["visit_id"] != "NA"
            test_cand[v["visit_id"]].append(i)
    test_v = sorted(min(ix, key=lambda j: int(videos[j]["video_id"])) for ix in test_cand.values())
    test_unused = sum(len(ix) for ix in test_cand.values()) - len(test_v)
    train_visits = sorted({videos[i]["visit_id"] for i in train_v})
    test_visits = sorted({videos[i]["visit_id"] for i in test_v})
    assert not set(train_visits) & set(test_visits)
    # one video per training scene (sensitivity check): lowest eligible video_id
    tr_by_visit = collections.defaultdict(list)
    for i in train_v:
        tr_by_visit[videos[i]["visit_id"]].append(i)
    train_v_one = sorted(min(ix, key=lambda j: int(videos[j]["video_id"])) for ix in tr_by_visit.values())

    is_ex = lab >= 0
    tr_mask = is_ex & np.isin(vix, train_v)
    te_mask = is_ex & np.isin(vix, test_v)
    tr_one_mask_full = is_ex & np.isin(vix, train_v_one)
    tr_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(te_mask)
    Xtr, ytr, Xte, yte = X_all[tr_idx], lab[tr_idx], X_all[te_idx], lab[te_idx]
    one_sub = np.isin(tr_idx, np.flatnonzero(tr_one_mask_full))     # rows of Xtr that are in train_v_one
    scene_ids = {vis: j for j, vis in enumerate(test_visits)}
    scene_of_box = np.array([scene_ids[videos[vix[i]]["visit_id"]] for i in te_idx])
    n_sc = len(test_visits)
    return {"train_v": train_v, "test_v": test_v, "train_v_one": train_v_one, "train_visits": train_visits,
            "test_visits": test_visits, "cross": cross, "excl": excl, "test_unused": test_unused, "tr_idx": tr_idx,
            "te_idx": te_idx, "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte, "one_sub": one_sub,
            "scene_of_box": scene_of_box, "n_sc": n_sc}


def build(data_dir, split_csv):
    """Load, compute features with up = +z, and split; used by posthoc_checks.py."""
    videos, C, S, R, lab, vix, drops, other_labels, uids = load(data_dir, split_csv)
    X_all, floor, tilt = features(C, S, R, vix, len(videos), 2, 1.0)
    sp = split_by_scene(videos, X_all, lab, vix)
    sp["videos"] = videos
    return sp


def main_rest(args, t0, videos, C, lab, vix, drops, other_labels, uids, fc, tilt, nv, train_v, test_v, train_v_one,
              train_visits, test_visits, cross, excl, test_unused, tr_idx, te_idx, Xtr, ytr, Xte, yte, one_sub,
              scene_of_box, n_sc, is_ex):
    # ---------------- diagnostics (descriptive)
    order = sorted(range(nv), key=lambda i: int(videos[i]["video_id"]))
    sandwiched = 0
    for a, b, c in zip(order, order[1:], order[2:]):
        if videos[b]["fold"] == "Training" and videos[a]["fold"] == "Validation" and videos[c]["fold"] == "Validation":
            sandwiched += 1
    nbox_test_video = np.bincount(vix[te_idx], minlength=nv)[test_v]
    diag = {
        "videos_in_csv": nv, "geom_valid_boxes": int(len(C)), "box_drops": dict(drops),
        "non_taxonomy_labels_dropped": dict(other_labels),
        "video_exclusions": dict(excl), "visits_in_both_folds": cross,
        "visits_in_both_folds_training_videos_dropped": int(excl["Training: visit also in Validation"]),
        "test_videos_not_used_one_per_scene": int(test_unused),
        "train": {"videos": len(train_v), "scenes": len(train_visits), "boxes": int(len(tr_idx)),
                  "videos_one_per_scene": len(train_v_one), "boxes_one_per_scene": int(one_sub.sum())},
        "test": {"videos": len(test_v), "scenes": n_sc, "boxes": int(len(te_idx)),
                 "boxes_per_scene_median": float(np.median(nbox_test_video)),
                 "boxes_per_scene_range": [int(nbox_test_video.min()), int(nbox_test_video.max())],
                 "scenes_with_1_box": int((nbox_test_video == 1).sum()),
                 "scenes_with_lt3_boxes": int((nbox_test_video < 3).sum())},
        "class_counts_train": {c: int((ytr == i).sum()) for i, c in enumerate(CLASSES)},
        "class_counts_test": {c: int((yte == i).sum()) for i, c in enumerate(CLASSES)},
        "test_scenes_with_class": {c: int(len({scene_of_box[j] for j in np.flatnonzero(yte == i)}))
                                   for i, c in enumerate(CLASSES)},
        "box_uid_repeats_across_videos_of_a_scene": uid_repeats(videos, vix, uids),
        "frac_test_boxes_base_height_lt_5cm": float(np.mean(Xte[:, 3] < 0.05)),
        "frac_train_boxes_base_height_lt_5cm": float(np.mean(Xtr[:, 3] < 0.05)),
        "training_videos_whose_video_id_neighbours_are_both_validation": sandwiched,
        "tilt_deg_of_examples": {"gt1": int((tilt[is_ex] > 1).sum()), "gt5": int((tilt[is_ex] > 5).sum()),
                                 "gt10": int((tilt[is_ex] > 10).sum()), "max": float(tilt[is_ex].max())},
        "feature_medians_by_class_train": {c: [float(np.median(Xtr[ytr == i, f])) for f in range(4)]
                                           for i, c in enumerate(CLASSES)},
        "feature_order": FEATURES,
    }

    # ---------------- bootstrap weights (shared by every prediction set -> paired comparisons)
    rng = np.random.default_rng(BOOT_SEED)
    W = np.empty((B, n_sc))
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, n_sc, n_sc), minlength=n_sc)

    conds = make_conditions(Xtr, Xte)
    results, reps, preds_store = {}, {}, {}
    fit_log = []

    def evaluate(key, p):
        cm_s = scene_confusions(scene_of_box, yte, p, n_sc)
        summ, racc, rmac = summarize(cm_s, W)
        # cross-check the point estimate against scikit-learn
        skf1 = f1_score(yte, p, average="macro", labels=sorted(set(yte) | set(p)), zero_division=0)
        assert abs(skf1 - summ["macro_f1"]) < 1e-9, (key, skf1, summ["macro_f1"])
        summ["room_level"] = room_indicators(scene_of_box, yte, p, n_sc, W)
        results[key] = summ
        reps[key] = (racc, rmac)

    # majority-class baseline
    maj = int(np.bincount(ytr, minlength=K).argmax())
    evaluate("majority|all|none", np.full(len(yte), maj))
    diag["majority_class"] = CLASSES[maj]

    for cname, (Ctr, Cte) in conds.items():
        diag.setdefault("n_distinct_test_feature_vectors", {})[cname] = int(len(np.unique(np.round(Cte, 9), axis=0)))
        for fset, cols in FEATURE_SETS.items():
            for att in ("RF", "GBT"):
                t1 = time.time()
                m = make_attacker(att).fit(Ctr[:, cols], ytr)
                p = m.predict(Cte[:, cols]).astype(int)
                fit_log.append({"condition": cname, "features": fset, "attacker": att, "s": round(time.time() - t1, 2)})
                key = f"{cname}|{fset}|{att}"
                evaluate(key, p)
                preds_store[key] = p
                print(f"{key:45s} acc {results[key]['accuracy']:.3f} macroF1 {results[key]['macro_f1']:.3f} "
                      f"({time.time() - t1:.1f} s)", flush=True)
                del m
        if cname in ("raw", "q0.25"):   # sensitivity: one video per training scene
            m = make_attacker("RF").fit(Ctr[one_sub][:, FEATURE_SETS["primary"]], ytr[one_sub])
            p = m.predict(Cte[:, FEATURE_SETS["primary"]]).astype(int)
            key = f"{cname}|primary|RF_train_one_video_per_scene"
            evaluate(key, p)
            print(f"{key:45s} acc {results[key]['accuracy']:.3f} macroF1 {results[key]['macro_f1']:.3f}", flush=True)
            del m

    # ---------------- paired differences (same bootstrap resamples)
    def pdiff(a, b):
        da = reps[a][0] - reps[b][0]
        dm = reps[a][1] - reps[b][1]
        return {"a": a, "b": b,
                "accuracy_diff": results[a]["accuracy"] - results[b]["accuracy"], "accuracy_diff_ci": ci(da),
                "macro_f1_diff": results[a]["macro_f1"] - results[b]["macro_f1"], "macro_f1_diff_ci": ci(dm)}

    diffs = []
    for att in ("RF", "GBT"):
        for fset in FEATURE_SETS:
            for cname in conds:
                if cname != "raw":
                    diffs.append(pdiff(f"{cname}|{fset}|{att}", f"raw|{fset}|{att}"))
            diffs.append(pdiff(f"q0.25+jitter|{fset}|{att}", f"q0.25|{fset}|{att}"))
            diffs.append(pdiff(f"dither0.25_suppl|{fset}|{att}", f"q0.25|{fset}|{att}"))
        for cname in conds:
            diffs.append(pdiff(f"{cname}|primary|{att}", f"{cname}|base_height_only|{att}"))
            diffs.append(pdiff(f"{cname}|primary|{att}", f"{cname}|secondary_size_only|{att}"))
            diffs.append(pdiff(f"{cname}|primary|{att}", "majority|all|none"))
    for cname in conds:
        diffs.append(pdiff(f"{cname}|primary|GBT", f"{cname}|primary|RF"))
    diffs.append(pdiff("raw|primary|RF_train_one_video_per_scene", "raw|primary|RF"))
    diffs.append(pdiff("q0.25|primary|RF_train_one_video_per_scene", "q0.25|primary|RF"))

    # raw confusion matrix (primary RF), aggregate counts only
    p_raw = preds_store["raw|primary|RF"]
    cm_raw = np.zeros((K, K), int)
    np.add.at(cm_raw, (yte, p_raw), 1)
    p_q25 = preds_store["q0.25|primary|RF"]
    cm_q25 = np.zeros((K, K), int)
    np.add.at(cm_q25, (yte, p_q25), 1)

    with open(args.plan_txt, "rb") as f:
        plan_sha = hashlib.sha256(f.read()).hexdigest()
    out = {
        "question": "Can an attacker recover the hidden (M8: generalized to OTHER) label of a released furniture box "
                    "from its geometry alone, and how much does M9 coarsening reduce that?",
        "plan_file": os.path.basename(args.plan_txt), "plan_sha256": plan_sha,
        "data": {"dataset": "ARKitScenes (Baruch et al. / Dehghan et al., NeurIPS Datasets and Benchmarks 2021)",
                 "assets_used": "3DOD box annotation JSONs only (segments.obbAligned + label)",
                 "split_csv": os.path.basename(args.split_csv)},
        "frame_check": fc, "up_axis": "+z of obbAligned",
        "classes": CLASSES, "features": FEATURES, "feature_sets": {k: [FEATURES[i] for i in v]
                                                                   for k, v in FEATURE_SETS.items()},
        "conditions": list(conds.keys()),
        "condition_definitions": {
            "raw": "unchanged features",
            "q0.10/q0.25/q0.50": "every feature v -> s*floor(v/s), s in metres",
            "q0.25+jitter": "q0.25(v) + U(-0.125, 0.125) per feature and box; rng seeds 1001 (train), 1002 (test)",
            "dither0.25_suppl": "SUPPLEMENTARY (not in spec): q0.25(v + U(-0.125, 0.125)); rng seeds 2001, 2002"},
        "attackers": {"RF": str(make_attacker("RF")), "GBT": str(make_attacker("GBT"))},
        "bootstrap": {"B": B, "seed": BOOT_SEED, "unit": "test scene (visit_id), all its boxes together",
                      "ci": "95% percentile; models not refit"},
        "diagnostics": diag, "results": results, "paired_differences": diffs,
        "confusion_raw_primary_RF": cm_raw.tolist(), "confusion_q0.25_primary_RF": cm_q25.tolist(),
        "fit_log": fit_log,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "platform": platform.platform()},
        "runtime_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out_json} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()

"""Write the paper's tables and in-text number macros from the JSON results (no hand-copied numbers).

Usage:  python -I paper/make_tables.py
Reads   results/motion.json, results/rooms.json   (planned analyses)
        results/audit/*.json      (checks against the second implementation)
        results/*.json            (post hoc and sweep results of the shallow attackers)
        results/neural/*.json     (neural attackers, their post hoc analyses, and neural/paired.py output)
Writes  paper/generated/table_motion.tex, generated/table_rooms.tex, generated/numbers.tex
It asserts every reproduction check it reads and every interval the text calls a change.
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = HERE
PRELIM = os.path.join(os.path.dirname(PAPER), "results")
OUT = os.path.join(PAPER, "generated")
os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(*p)))
motion, rooms = J(PRELIM, "motion.json"), J(PRELIM, "rooms.json")
mph, rph = J(PRELIM, "motion_posthoc.json"), J(PRELIM, "rooms_posthoc.json")
PH2 = os.path.join(PRELIM, "motion_posthoc2.json")
ph2 = J(PH2) if os.path.exists(PH2) else None     # post hoc, after the neural-attacker audit
P, X = motion["results"]["primary"], motion["results"]["extended"]
BA = motion["checks"]["band_aware_attacker_primary_features"]
R = rooms["results"]


def pct(v):
    return f"{100 * v:.1f}"


def ceil_to(v, nd):
    """A maximum the text bounds ("at most", "within"), rounded up so the printed bound never understates it."""
    return f"{math.ceil(v * 10 ** nd - 1e-9) / 10 ** nd:.{nd}f}"


def ci(c):
    return r"{\scriptsize[" + f"{100 * c[0]:.1f}, {100 * c[1]:.1f}" + "]}"


N_USERS = 34
CP_LO_ALL = 0.025 ** (1 / N_USERS)      # exact (Clopper-Pearson) 95% lower bound when all 34 users are identified


def cell(v, c=None):
    if c and c[0] == c[1] == 1.0 and v == 1.0:      # degenerate bootstrap: every resample is 100%
        return pct(v) + r"\," + ci([CP_LO_ALL, 1.0]) + r"$^*$"
    return pct(v) + (r"\," + ci(c) if c else "")


# ------------------------------------------------------------------------------------------------ Table I (motion)
def mrow(label, rf, lr, wkey="window_acc", skey="majority_vote_acc"):
    return (f"{label} & {cell(rf[wkey], rf[wkey + '_ci95'])} & {cell(lr[wkey], lr[wkey + '_ci95'])} & "
            f"{cell(rf[skey], rf[skey + '_ci95'])} & {cell(lr[skey], lr[skey + '_ci95'])} \\\\")


obl = mph["oblivious"]
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Cross-day identification of " + str(motion["meta"]["n_users"]) + r" users (percent, 95\% intervals, "
         r"chance " + pct(motion["meta"]["chance"]) + r"\%). $^*$Exact interval.}",
         r"\label{tab:motion}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccc@{}}",
         r"\toprule", r" & \multicolumn{2}{c}{Window (10\,s) top-1} & \multicolumn{2}{c}{Session majority vote} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Attacker and condition & RF & LR & RF & LR \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Retrained on each condition}} \\"]
assert [c["group"] for c in motion["conditions"] if c["key"] == "lp4"] == ["supplementary"]     # BL alone: supplementary
for key, label in (("raw", "Raw"), ("lp4", "BL"), ("m4ii", "BN"), ("lp4_m4ii", "BL and BN")):
    lines.append(mrow(r"\quad " + label, P[key]["rf"], P[key]["lr"]))
lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Oblivious, trained on raw motion}} \\"]
for key, label in (("lp4", "BL"), ("m4ii", "BN"), ("lp4_m4ii", "BL and BN")):
    lines.append(mrow(r"\quad " + label, obl[key]["rf"], obl[key]["lr"]))
if ph2:
    L2 = ph2["levels"]["primary"]
    for key, label in (("m4ii", "BN, input re-standardized"), ("lp4_m4ii", "BL and BN, input re-standardized")):
        lines.append(mrow(r"\quad " + label, L2[f"oblivious_restd_{key}"]["rf"], L2[f"oblivious_restd_{key}"]["lr"]))
lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Stronger attackers, retrained}} \\"]
if ph2:
    lines.append(mrow(r"\quad Head height centered, raw", L2["head_centred"]["rf"], L2["head_centred"]["lr"]))
lines += [
          mrow(r"\quad Orientation added, raw", X["raw"]["rf"], X["raw"]["lr"]),
          mrow(r"\quad Orientation added, BL and BN", X["lp4_m4ii"]["rf"], X["lp4_m4ii"]["lr"]),
]
if ph2:
    L2x = ph2["levels"]["extended"]
    lines.append(mrow(r"\quad Orientation added, head height centered", L2x["head_centred"]["rf"], L2x["head_centred"]["lr"]))
lines += [
          mrow(r"\quad Band-aware, bands below 12\,Hz", BA["bands_below_12Hz__rf"], BA["bands_below_12Hz__lr"]),
          mrow(r"\quad Band-aware, bands below 4\,Hz", BA["bands_below_4Hz__rf"], BA["bands_below_4Hz__lr"]),
          r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(os.path.join(OUT, "table_motion.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------------ Table II (rooms)
ro, rx, meta = rph["oblivious"], rph["retrained_extra"], rph["meta_labels"]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Recovery of hidden labels in " + str(R["raw|primary|RF"]["room_level"]["bedroom (bed)"]["n_scenes"])
         + r" held-out scenes (percent, 95\% intervals).}",
         r"\label{tab:rooms}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccc@{}}",
         r"\toprule", r" & \multicolumn{2}{c}{Retrained RF} & Oblivious \\", r"\cmidrule(lr){2-3}",
         r"Condition & Top-1 & Macro-F1 & Top-1 \\", r"\midrule",
         f"Majority class & {pct(R['majority|all|none']['accuracy'])} & {pct(R['majority|all|none']['macro_f1'])} & -- \\\\"]
for key, label, o in (("raw", "Raw geometry", None), ("q0.05", "0.05\\,m grid", None),
                      ("q0.10", "0.10\\,m grid", "q0.10"), ("q0.25", "0.25\\,m grid", "q0.25"),
                      ("q0.50", "0.50\\,m grid", "q0.50"), ("q0.25+jitter", "0.25\\,m, then jitter", "q0.25+jitter"),
                      ("round", "\\quad attacker rounds first", None),
                      ("dither0.25_suppl", "Dithered 0.25\\,m", "dither0.25_suppl")):
    if key == "q0.05":
        r = rx["q0.05"]
    elif key == "round":
        jr = rooms["posthoc"]["jitter_rounding_attacker"]
        r = {"accuracy": jr["accuracy"], "accuracy_ci": None, "macro_f1": jr["macro_f1"]}
    else:
        r = R[f"{key}|primary|RF"]
    ov = pct(ro[o]["accuracy"]) if o else ("--" if key != "raw" else pct(R["raw|primary|RF"]["accuracy"]))
    lines.append(f"{label} & {cell(r['accuracy'], r.get('accuracy_ci'))} & {pct(r['macro_f1'])} & {ov} \\\\")
lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Meta Scene Model labels}} \\",
          f"\\quad Majority class (STORAGE) & {pct(meta['majority_accuracy'])} & -- & -- \\\\",
          f"\\quad Raw geometry & {cell(meta['raw']['accuracy'], meta['raw']['accuracy_ci'])} & "
          f"{pct(meta['raw']['macro_f1'])} & -- \\\\",
          f"\\quad 0.25\\,m grid & {cell(meta['q0.25']['accuracy'], meta['q0.25']['accuracy_ci'])} & "
          f"{pct(meta['q0.25']['macro_f1'])} & -- \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "table_rooms.tex"), "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------------ Section VI
# Table III was replaced by Fig. 2 (paper/make_sweep_figure.py). Section VI's numbers are macros, below. Motion
# numbers are seed 0 (neural/PLAN.md: seed 0 is primary) with the other seeds named in the text, except the Minimizer
# strength paragraph's CNN numbers (swCnn*), which are three-seed means; room numbers are means of the three seeds,
# levels and differences alike, except the seed-0 recalls and flag counts at 0.50 m, which the text labels as such.
GPU = os.path.join(PRELIM, "neural")
gload = lambda f: J(GPU, f) if os.path.exists(os.path.join(GPU, f)) else None
md, mde, mg, mge = (gload(f"{n}.json") for n in ("motion_cnn", "motion_cnn_orientation", "motion_gru", "motion_gru_orientation"))
rd, npd = gload("rooms_transformer.json"), gload("paired.json")
TBDC = r"\tbdc"
old_table = os.path.join(OUT, "table_deep.tex")
if os.path.exists(old_table):
    os.remove(old_table)


def best_rooms(key, metric="accuracy"):
    return max(R[f"{key}|primary|RF"][metric], R[f"{key}|primary|GBT"][metric])


def neural_numbers():
    """In-text numbers for Section VI. A macro the text needs but cannot be computed stays undefined, and
    the paper's build check then fails on the undefined control sequence."""
    out = {}
    zf = lambda v: "0.0" if abs(100 * v) < 0.05 else f"{100 * v:.1f}"          # zero-safe: never "-0.0"
    pts = zf
    sgn = lambda v: "0.0" if abs(100 * v) < 0.05 else f"{100 * v:+.1f}"

    def put(name, e, signed=False):
        out[name] = (sgn if signed else pts)(e["value"])
        out[name + "lo"], out[name + "hi"] = zf(e["ci95"][0]), zf(e["ci95"][1])

    def put_drop(name, e):          # a loss, as a positive number with its interval (which must exclude 0)
        assert e["ci95"][1] < 0, (name, e)
        out[name] = pts(-e["value"])
        out[name + "lo"], out[name + "hi"] = zf(-e["ci95"][1]), zf(-e["ci95"][0])

    if md and npd and "motion" in npd:
        cs, cw = npd["motion"]["cnn_primary"]["session"], npd["motion"]["cnn_primary"]["window"]
        out["nCnnWinRaw"], out["nCnnSesRaw"] = pts(md["raw"]["window_acc"]), pts(md["raw"]["majority_vote_acc"])
        out["nCnnSesRawSeedOne"] = pts(md["raw"]["per_seed"][1]["majority_vote_acc"])
        out["nCnnSesRawSeedTwo"] = pts(md["raw"]["per_seed"][2]["majority_vote_acc"])
        put("nCnnWinGainLR", cw["neural_minus_pilot"]["seed0"]["raw"]["lr"])            # "a gain of", so unsigned
        assert cw["neural_minus_pilot"]["seed0"]["raw"]["lr"]["excludes_0"] and cw["neural_minus_pilot"]["seed0"]["raw"]["lr"]["value"] > 0
        put("nCnnSesGapLR", cs["neural_minus_pilot"]["seed0"]["raw"]["lr"], signed=True)
        assert cs["neural_minus_pilot"]["seed0"]["raw"]["lr"]["ci95"][1] <= 0      # "did not identify more users per session", and
        assert cs["neural_minus_pilot"]["seed0"]["raw"]["lr"]["value"] <= 0        # the value too (Sec. VI Motion)
        out["nCnnSesBN"] = pts(md["m4ii"]["majority_vote_acc"])
        put("nCnnSesBNd", cs["condition_minus_raw"]["seed0"]["m4ii"], signed=True)
        assert cs["condition_minus_raw"]["seed0"]["m4ii"]["excludes_0"] and cs["condition_minus_raw"]["seed0"]["m4ii"]["value"] > 0   # "raised it"
        put("nCnnSesBLd", cs["condition_minus_raw"]["seed0"]["lp4"], signed=True)
        # Sec. VI Motion, "Neither minimizer lowered the retrained CNN's session accuracy": BL here, BN above
        assert cs["condition_minus_raw"]["seed0"]["lp4"]["ci95"][1] >= 0
        assert cs["condition_minus_raw"]["seed0"]["lp4"]["value"] == 0             # "since BL left it unchanged"
        for c in ("raw", "lp4_m4ii"):          # Sec. IV "Adding orientation raised LR": 46 minus 18 channels
            e = npd["motion"]["pilot_extended_minus_primary"][c]["lr"]["session"]
            assert e["value"] > 0 and e["excludes_0"], (c, e)
        for run in ("gru_primary", "cnn_extended", "gru_extended"):                # "did worse than LR on the same channels"
            assert npd["motion"][run]["session"]["neural_minus_pilot"]["seed0"]["raw"]["lr"]["ci95"][1] < 0, run
        out["nCnnAggRawOne"] = pts(md["aggregation"]["raw"]["6"]["acc"])           # PLAN.md D1(c), seed 0, 1 min
        out["nCnnAggBNOne"] = pts(md["aggregation"]["m4ii"]["6"]["acc"])
        put("nCnnWinBNd", cw["condition_minus_raw"]["seed0"]["m4ii"], signed=True)
        assert not cw["condition_minus_raw"]["seed0"]["m4ii"]["excludes_0"]       # "Per window, BN did not detectably change the CNN's accuracy"
        out["nCnnOblBNSes"] = pts(md["oblivious"]["m4ii"]["majority_vote_acc"])
        for run, name in ((mg, "nGruSesRaw"), (mde, "nCnnExtSesRaw"), (mge, "nGruExtSesRaw")):
            if run:
                out[name] = pts(run["raw"]["majority_vote_acc"])
        ph = npd["motion"].get("posthoc", {})
        if "cnn_primary" in ph:                      # post hoc (neural/motion_posthoc.py)
            q = ph["cnn_primary"]["session"]
            out["nCnnHcSes"] = pts(q["head_centred"]["seed0"]["value"])
            put("nCnnHcGain", q["head_centred_minus_raw"]["seed0"], signed=True)
            assert q["head_centred_minus_raw"]["seed0"]["excludes_0"]
            put("nCnnHcOverBN", q["head_centred_minus_bn"]["seed0"])
            assert q["head_centred_minus_bn"]["seed0"]["value"] > 0 and q["head_centred_minus_bn"]["seed0"]["excludes_0"]
            out["nCnnRestdBNSes"] = pts(q["oblivious_restd"]["seed0"]["m4ii"]["value"])
            put("nCnnRestdGain", q["restd_minus_naive"]["seed0"]["m4ii"], signed=True)
            assert q["restd_minus_naive"]["seed0"]["m4ii"]["excludes_0"]               # "re-standardizing its input ... raised it to"
            # abstract, "protected only against raw-trained attackers that did not re-standardize their input": the CNN too
            assert md["oblivious"]["m4ii"]["majority_vote_acc_ci95"][0] <= motion["meta"]["chance"]
            assert q["oblivious_restd"]["seed0"]["m4ii"]["ci95"][0] > motion["meta"]["chance"]
        sc = npd["motion"].get("sweep_cnn", {}).get("session")
        if sc:
            put("swCnnLpHalfVsRaw", sc["lp05"]["minus_raw_seed_mean"], signed=True)
            out["swCnnRawMean"] = pts(sc["raw"]["seed_mean"]["value"])
            for lev in ("head_centred", "m4i", "m4ii"):              # "No BN step lowered session-level identification"
                assert sc[lev]["minus_raw_seed_mean"]["ci95"][1] >= 0, lev
            put("swCnnStaticVsRaw", sc["static"]["minus_raw_seed_mean"], signed=True)
            out["swCnnLpHalf"], out["swCnnStatic"] = pts(sc["lp05"]["seed_mean"]["value"]), pts(sc["static"]["seed_mean"]["value"])
            assert sc["static"]["minus_raw_seed_mean"]["ci95"][1] < 0                  # "Window means did lower identification"
            # Sec. VI Minimizer strength, "so even window means did not protect users against any of the three": the
            # CNN's three-seed mean stays above chance at window means and at every milder setting of Fig. 2b and 2c
            assert all(v["seed_mean"]["ci95"][0] > motion["meta"]["chance"] for v in sc.values())
    if rd and npd and "rooms" in npd:
        # the levels (rooms_deep.json) and the paired comparisons must come from the same run's predictions
        assert npd["rooms"]["inputs_sha256"]["rooms_deep_predictions.npz"] == rd["provenance"]["predictions_sha256"]
        rm = npd["rooms"]["seed_mean"]["acc"]
        ctx, box = rd["context"], rd["per_box"]
        lv = lambda m, c: pts(rm["levels"][m][c]["value"])
        for key, word in (("raw", "Raw"), ("q0.25", "Qquarter"), ("q0.50", "Qhalf"), ("q0.25+jitter", "Jitter"),
                          ("dither0.25", "Dither")):
            out[f"nCtx{word}"], out[f"nBox{word}"] = lv("context", key), lv("per_box", key)
        # Sec. VI Rooms, "the set transformer still recovered ... and ..., against ... on the grid alone": jitter and
        # dithering at 0.25 m lowered its three-seed mean by no detectable amount
        assert not any(e["excludes_0"] for e in rm["noise_minus_q0.25"]["context"].values())
        put("nCtxGainShallow", rm["context_minus_shallow_best"]["raw"])                  # "more than" and "above", so unsigned
        put("nCtxGainShallowQhalf", rm["context_minus_shallow_best"]["q0.50"])
        assert rm["context_minus_shallow_best"]["raw"]["excludes_0"] and rm["context_minus_shallow_best"]["q0.50"]["excludes_0"]
        e10 = rm["condition_minus_raw"]["context"]["q0.10"]
        assert not e10["excludes_0"] and not npd["rooms"]["seed0"]["acc"]["condition_minus_raw"]["context"]["q0.10"]["excludes_0"]  # "lost nothing detectable on a 0.10 m grid"
        put("nCtxDiffQten", e10, signed=True)
        put_drop("nCtxDropQhalf", rm["condition_minus_raw"]["context"]["q0.50"])
        put_drop("nBoxDropQhalf", rm["condition_minus_raw"]["per_box"]["q0.50"])
        put("nCtxLessLossQhalf", rm["loss_difference_context_vs_per_box"]["q0.50"])
        assert all(rm["loss_difference_context_vs_per_box"][q]["ci95"][0] > 0 for q in ("q0.25", "q0.50"))   # "less than the per-box network on coarser ones"
        vs_rf = [rm["per_box_minus_RF"][c]["value"] for c in ("raw", "q0.10", "q0.25", "q0.50")]
        out["nBoxMinusRFmin"], out["nBoxMinusRFmax"] = sgn(min(vs_rf)), sgn(max(vs_rf))
        vs_best = [rm["per_box_minus_shallow_best"][c] for c in ("raw", "q0.10", "q0.25", "q0.50")]
        assert all(e["ci95"][0] <= 0 for e in vs_best), vs_best      # "never detectably beat the better of the RF and GBT"
        out["nBoxMinusBestmin"] = sgn(min(e["value"] for e in vs_best))
        out["nBoxMinusBestmax"] = sgn(max(e["value"] for e in vs_best))
        # seed-0 flags and recalls (the text labels them seed 0)
        bath, bed = "bathroom (toilet or bathtub)", "bedroom (bed)"
        rl = ctx["q0.50"]["room_level"]
        assert rl[bath]["n_predicted"] > 0 and rl[bed]["n_predicted"] > 0
        out["nCtxBathFlagQhalf"] = str(rl[bath]["n_predicted"])
        out["nCtxBathCorrectQhalf"] = str(rl[bath]["n_true_positive"])
        for key, word in (("raw", ""), ("q0.50", "Qhalf")):
            out[f"nCtxBedFlagged{word}"] = str(ctx[key]["room_level"][bed]["n_predicted"])
            out[f"nCtxBedCorrect{word}"] = str(ctx[key]["room_level"][bed]["n_true_positive"])
        assert rl[bed]["n_predicted"] == rl[bed]["n_true_positive"]           # "as bedrooms, all correctly"
        # the abstract: at 0.50 m the transformer "found most bathrooms" (every seed), "which the random forest missed entirely"
        assert all(sd["room_level"][bath]["n_true_positive"] > sd["room_level"][bath]["n_true"] / 2 for sd in ctx["q0.50"]["per_seed"])
        assert R["q0.50|primary|RF"]["room_level"][bath]["n_predicted"] == 0
        out["nCtxToiletRecQhalf"] = pts(ctx["q0.50"]["per_class"]["toilet"]["recall"])
        out["nCtxTubRecQhalf"] = pts(ctx["q0.50"]["per_class"]["bathtub"]["recall"])
        # "which the RF, GBT, and per-box network never predicted": the RF, the GBT, and every seed of the per-box network.
        # The per-box network given positions and orientations, and attention over the four numbers alone, did predict
        # both classes (rooms_ablation_q050.json), so the text names the three attackers it means.
        assert all(R[f"q0.50|primary|{a}"]["per_class"][k]["n_predicted"] == 0 for a in ("RF", "GBT")
                   for k in ("toilet", "bathtub"))
        assert all(sd["per_class"][k]["n_predicted"] == 0 for sd in box["q0.50"]["per_seed"] for k in ("toilet", "bathtub"))
        # post hoc ablations (neural/rooms_ablation.py; means of three seeds)
        abl = npd["rooms"]["seed_mean"].get("ablation", {})
        for c, word in (("q0.50", "Qhalf"), ("raw", "Raw")):
            if c in abl:
                A = abl[c]
                out[f"abSizes{word}"] = pts(A["levels"]["context_sizes"]["value"])
                out[f"abNoOri{word}"] = pts(A["levels"]["context_no_orientation"]["value"])
                out[f"abBoxAll{word}"] = pts(A["levels"]["per_box_all_inputs"]["value"])
                put(f"abAttnGain{word}", A["context_sizes_minus_per_box"])                # "added", so unsigned
                put(f"abPosGain{word}", A["no_orientation_minus_context_sizes"])
                if c == "q0.50":
                    for k in ("context_sizes_minus_per_box", "no_orientation_minus_context_sizes"):
                        assert A[k]["ci95"][0] > 0, k                                       # the text says "added"
                put(f"abOriGain{word}", A["context_minus_no_orientation"], signed=True)
                if c == "q0.50":
                    assert not A["context_minus_no_orientation"]["excludes_0"]   # "orientation added nothing detectable"
                    allin = (A["context_minus_per_box_all_inputs"], npd["rooms"]["seed0"]["ablation"]["q0.50"]["context_minus_per_box_all_inputs"])
                    assert all(x["ci95"][0] > 0 for x in allin)           # "scored ... points [...] below the set transformer" (seed mean and seed 0)
                    put("abCtxOverBoxAllQhalf", allin[0])
                put(f"abBoxAllGain{word}", A["per_box_all_inputs_minus_per_box"], signed=True)
        # Sec. VI Rooms, "so reading the whole scan is what let the set transformer beat every per-box attacker on every
        # grid we tried": the RF, the GBT, and the per-box network at every condition and sweep grid (seed mean and seed 0),
        # and the per-box network given positions and orientations at raw geometry and 0.50 m
        for w in ("seed_mean", "seed0"):
            for k in ("context_minus_per_box", "context_minus_shallow_best"):
                assert all(e["ci95"][0] > 0 for e in npd["rooms"][w]["acc"][k].values()), (w, k)
                assert all(v[k]["ci95"][0] > 0 for v in npd["rooms"][w]["sweep"].values()), (w, k)
            assert all(npd["rooms"][w]["ablation"][c]["context_minus_per_box_all_inputs"]["ci95"][0] > 0 for c in ("raw", "q0.50")), w
        bc = npd["rooms"].get("test_scene_box_counts")
        if bc:
            out["rBathScanBoxes"], out["rOtherScanBoxes"] = f"{bc['bathroom_median']:.0f}", f"{bc['other_median']:.0f}"
        sw = npd["rooms"]["seed_mean"].get("sweep", {})
        if "q1.00" in sw:
            out["swCtxGridOne"] = pts(sw["q1.00"]["levels"]["context"]["value"])
            put("swCtxOverMajGridOne", sw["q1.00"]["minus_majority"]["context"])          # "above", so unsigned
            assert sw["q1.00"]["minus_majority"]["context"]["excludes_0"]             # "above the majority-class rate"
            put("swRFOverMajGridOne", sw["q1.00"]["minus_majority"]["RF"], signed=True)
            assert not sw["q1.00"]["minus_majority"]["RF"]["excludes_0"]     # "the RF's top-1 interval reached the majority-class rate"
            # the text no longer compares the per-box network with that rate: its seed mean and seed 1 exclude it, seeds 0
            # and 2 do not (neural/DEVIATIONS.md item 19). The transformer stays above it with every seed.
            s100 = gload("sweep_rooms_q1.00.json")
            assert s100 and all(sd["accuracy_ci"][0] > R["majority|all|none"]["accuracy"] for sd in s100["context"]["q1.00"]["per_seed"])
            assert npd["rooms"]["seed0"]["sweep"]["q1.00"]["minus_majority"]["context"]["excludes_0"]
            # Sec. VI Minimizer strength, "Even the 1.00 m grid did not protect box labels against the set transformer":
            # no grid we tried protected box labels against it (seed mean and seed 0)
            assert all(v["minus_majority"]["context"]["ci95"][0] > 0 for w in ("seed_mean", "seed0")
                       for v in npd["rooms"][w]["sweep"].values())
    return out


# ------------------------------------------------------------------------------------------------ text macros
pp = mph["pilot_paired"]
rl = lambda key: R[f"{key}|primary|RF"]["room_level"]
pc = lambda key: R[f"{key}|primary|RF"]["per_class"]
pdiff = {(d["a"], d["b"]): d for d in rooms["paired_differences"]}
cp = rooms["posthoc"]["exact_intervals_for_degenerate_bootstrap"]
cp_bed = next(e["clopper_pearson_95"] for e in cp if e["result"] == "raw|primary|RF"
              and e.get("room_indicator", "").startswith("bedroom") and e["metric"] == "precision")
up = motion["utility_proxy"]
mag = lambda v: f"{abs(100 * v):.1f}"
nums = {
    # motion, planned
    "mRawWinRF": pct(P["raw"]["rf"]["window_acc"]), "mRawWinLR": pct(P["raw"]["lr"]["window_acc"]),
    "mRawSesRF": pct(P["raw"]["rf"]["majority_vote_acc"]), "mRawSesLR": pct(P["raw"]["lr"]["majority_vote_acc"]),
    "mBLWinRF": pct(P["lp4"]["rf"]["window_acc"]), "mBLWinLR": pct(P["lp4"]["lr"]["window_acc"]),
    "mBLSesRF": pct(P["lp4"]["rf"]["majority_vote_acc"]), "mBLSesLR": pct(P["lp4"]["lr"]["majority_vote_acc"]),
    "mBNWinRF": pct(P["m4ii"]["rf"]["window_acc"]), "mBNWinLR": pct(P["m4ii"]["lr"]["window_acc"]),
    "mBNSesRF": pct(P["m4ii"]["rf"]["majority_vote_acc"]), "mBNSesLR": pct(P["m4ii"]["lr"]["majority_vote_acc"]),
    "mBothSesRF": pct(P["lp4_m4ii"]["rf"]["majority_vote_acc"]), "mBothSesLR": pct(P["lp4_m4ii"]["lr"]["majority_vote_acc"]),
    "mBNdWinRF": mag(pp["m4ii_minus_raw"]["rf"]["acc"]["diff"]), "mBNdWinLR": mag(pp["m4ii_minus_raw"]["lr"]["acc"]["diff"]),
    "mBNdSesRF": f"{100 * pp['m4ii_minus_raw']['rf']['mv']['diff']:+.1f}",
    "mBNdSesLR": f"{100 * pp['m4ii_minus_raw']['lr']['mv']['diff']:+.1f}",
    "mBNdSesRFlo": f"{100 * pp['m4ii_minus_raw']['rf']['mv']['ci95'][0]:.1f}",
    "mBNdSesRFhi": f"{100 * pp['m4ii_minus_raw']['rf']['mv']['ci95'][1]:.1f}",
    "mBNdSesLRlo": f"{100 * pp['m4ii_minus_raw']['lr']['mv']['ci95'][0]:.1f}",
    "mBNdSesLRhi": f"{100 * pp['m4ii_minus_raw']['lr']['mv']['ci95'][1]:.1f}",
    "mBLVelKept": f"{100 * up['lp4']['vel_var_retained']['mean']:.1f}", "mBLHandRMS": f"{up['lp4']['hand_rms_change_cm']['mean']:.2f}",
    "mBNHandRMS": f"{up['m4ii']['hand_rms_change_cm']['mean']:.1f}", "mBNHeadRMS": f"{up['m4ii']['head_height_rms_change_cm']['mean']:.1f}",
    "mExtRawSesLR": pct(X["raw"]["lr"]["majority_vote_acc"]), "mExtBothSesLR": pct(X["lp4_m4ii"]["lr"]["majority_vote_acc"]),
    "mExtRawWinLR": pct(X["raw"]["lr"]["window_acc"]), "mExtBothWinLR": pct(X["lp4_m4ii"]["lr"]["window_acc"]),
    "mTimingWin": pct(motion["checks"]["timing_only_rf"]["window_acc"]),
    "mHeightR": f"{motion['checks']['head_height_vs_reported_height']['pearson_r']:.2f}",
    "mHeadShiftMax": f"{motion['checks']['head_height_day_to_day_abs_change_cm']['max']:.0f}",
    "mHeadShiftN": str(motion["checks"]["head_height_day_to_day_abs_change_cm"]["n_users_over_10cm"]),
    # motion, band-aware and post hoc
    "mBandFourSesRF": pct(BA["bands_below_4Hz__rf"]["majority_vote_acc"]), "mBandFourSesLR": pct(BA["bands_below_4Hz__lr"]["majority_vote_acc"]),
    "mBandGainSesRF": mag(pp["bandaware_below12_minus_below4"]["rf"]["mv"]["diff"]),
    "mBandGainSesLR": mag(pp["bandaware_below12_minus_below4"]["lr"]["mv"]["diff"]),
    "mBandGainSesRFlo": mag(pp["bandaware_below12_minus_below4"]["rf"]["mv"]["ci95"][0]),
    "mBandGainSesLRlo": mag(pp["bandaware_below12_minus_below4"]["lr"]["mv"]["ci95"][0]),
    "mOblBNSesRF": pct(obl["m4ii"]["rf"]["majority_vote_acc"]), "mOblBNSesLR": pct(obl["m4ii"]["lr"]["majority_vote_acc"]),
    "mOblBLSesRF": pct(obl["lp4"]["rf"]["majority_vote_acc"]), "mOblBLSesLR": pct(obl["lp4"]["lr"]["majority_vote_acc"]),
    # rooms, planned
    "rRawRF": pct(R["raw|primary|RF"]["accuracy"]), "rRawGBT": pct(R["raw|primary|GBT"]["accuracy"]),
    "rRawFone": pct(R["raw|primary|RF"]["macro_f1"]), "rMajority": pct(R["majority|all|none"]["accuracy"]),
    "rSizeOnlyRF": pct(R["raw|secondary_size_only|RF"]["accuracy"]),
    "rQtenRF": pct(R["q0.10|primary|RF"]["accuracy"]), "rQquarterRF": pct(R["q0.25|primary|RF"]["accuracy"]),
    "rQhalfRF": pct(R["q0.50|primary|RF"]["accuracy"]),
    "rQtenDiff": mag(pdiff[("q0.10|primary|RF", "raw|primary|RF")]["accuracy_diff"]),
    "rQquarterDiff": mag(pdiff[("q0.25|primary|RF", "raw|primary|RF")]["accuracy_diff"]),
    "rQhalfDiff": mag(pdiff[("q0.50|primary|RF", "raw|primary|RF")]["accuracy_diff"]),
    "rJitterRF": pct(R["q0.25+jitter|primary|RF"]["accuracy"]), "rDitherRF": pct(R["dither0.25_suppl|primary|RF"]["accuracy"]),
    "rRoundedJitterRF": pct(rooms["posthoc"]["jitter_rounding_attacker"]["accuracy"]),
    "rTestScenes": str(rl("raw")["bedroom (bed)"]["n_scenes"]),
    "rBedFlagged": str(rl("raw")["bedroom (bed)"]["n_predicted"]), "rBedTrue": str(rl("raw")["bedroom (bed)"]["n_true"]),
    "rBedRec": pct(rl("raw")["bedroom (bed)"]["recall"]), "rBedFlagsCPlo": f"{100 * cp_bed[0]:.1f}",
    "rBedPrecQquarter": pct(rl("q0.25")["bedroom (bed)"]["precision"]), "rBedRecQquarter": pct(rl("q0.25")["bedroom (bed)"]["recall"]),
    "rBedRecQhalf": pct(rl("q0.50")["bedroom (bed)"]["recall"]),
    "rBathPrec": pct(rl("raw")["bathroom (toilet or bathtub)"]["precision"]), "rBathRec": pct(rl("raw")["bathroom (toilet or bathtub)"]["recall"]),
    "rBathPrecQquarter": pct(rl("q0.25")["bathroom (toilet or bathtub)"]["precision"]),
    "rBathRecQquarter": pct(rl("q0.25")["bathroom (toilet or bathtub)"]["recall"]),
    "rBathTrue": str(rl("q0.50")["bathroom (toilet or bathtub)"]["n_true"]),
    "rBathFlagsQhalf": str(rl("q0.50")["bathroom (toilet or bathtub)"]["n_predicted"]),
    "rBedRecallRaw": pct(pc("raw")["bed"]["recall"]), "rBedRecallQquarter": pct(pc("q0.25")["bed"]["recall"]),
    "rToiletRecallRaw": pct(pc("raw")["toilet"]["recall"]), "rToiletRecallQquarter": pct(pc("q0.25")["toilet"]["recall"]),
    "rTubRecallQquarter": pct(pc("q0.25")["bathtub"]["recall"]), "rWasherRecallRaw": pct(pc("raw")["washer"]["recall"]),
    "rWasherRecallQquarter": pct(pc("q0.25")["washer"]["recall"]),
    # rooms, post hoc
    "rOblQten": pct(ro["q0.10"]["accuracy"]), "rOblQquarter": pct(ro["q0.25"]["accuracy"]), "rOblQhalf": pct(ro["q0.50"]["accuracy"]),
    "rQfiveRF": pct(rx["q0.05"]["accuracy"]),
    "rMetaMajority": pct(meta["majority_accuracy"]), "rMetaRaw": pct(meta["raw"]["accuracy"]),
    "rMetaQquarter": pct(meta["q0.25"]["accuracy"]),
    "rMetaBedFlagged": str(meta["raw"]["bed_scenes"]["flagged"]), "rMetaBedCorrect": str(meta["raw"]["bed_scenes"]["correct"]),
    "rDitherAvgTen": pct(rph["dither_averaging"]["10"]["accuracy"]), "rDitherAvgOne": pct(rph["dither_averaging"]["1"]["accuracy"]),
    "rTopErrQquarter": f"{rph['top_height_error_cm']['q0.25']['all_mean']:.0f}",
    "rTopErrQhalf": f"{rph['top_height_error_cm']['q0.50']['all_mean']:.0f}",
    "rFixtureMin": str(math.floor(min(100 * pc('raw')[c]['recall'] for c in ('bed', 'bathtub', 'sink', 'stove', 'tv_monitor')) + 1e-9)),   # "at least"
    "rTableTopTrue": f"{rph['top_height_error_cm']['q0.25']['table_median_true_top_m']:.2f}",
    "rTableTopQquarter": f"{rph['top_height_error_cm']['q0.25']['table_median_released_top_m']:.2f}",
}
nums.update(neural_numbers())
meta_m, dd = motion["meta"], motion["meta"]["days_between_sessions"]
nums.update({"mChance": pct(meta_m["chance"]),
             "mDaysMedian": f"{dd['median']:.0f}", "mDaysMin": f"{dd['min']:.0f}", "mDaysMax": f"{dd['max']:.0f}",
             "mWinDayOne": f"{meta_m['windows']['day1']:,}", "mWinDayTwo": f"{meta_m['windows']['day2']:,}",
             "mHeadShiftMed": f"{motion['checks']['head_height_day_to_day_abs_change_cm']['median']:.1f}"})
dg = rooms["diagnostics"]
nums.update({"rSplitScans": f"{dg['videos_in_csv']:,}", "rTrainScans": f"{dg['train']['videos']:,}", "rTrainScenes": f"{dg['train']['scenes']:,}",
             "rTrainBoxes": f"{dg['train']['boxes']:,}", "rTestBoxes": f"{dg['test']['boxes']:,}"})
one = [e for e in rooms["paired_differences"] if e["a"].endswith("RF_train_one_video_per_scene")]
assert len(one) == 2, one
nums["rOneScanMaxDiff"] = ceil_to(100 * max(abs(e['accuracy_diff']) for e in one), 1)
assert all(e["accuracy_diff_ci"][0] <= 0 <= e["accuracy_diff_ci"][1] for e in one)     # "did not detectably change accuracy"
# checks against the second implementation, written from the specification alone (primary features)
AUD = os.path.join(PRELIM, "audit")
side = J(AUD, "compare_with_analyst.json")["side_by_side"]
nums["mReplWinMax"] = ceil_to(100 * max(abs(v['audit_window'] - v['analyst_window']) for v in side.values()), 2)
ses_dirs = max(abs(v["audit_mv"] - v["analyst_mv"]) for v in side.values()) * 2 * N_USERS     # in user-directions
assert abs(ses_dirs - round(ses_dirs)) < 1e-9, ses_dirs
nums["mReplSesMax"] = str(round(ses_dirs))
rows = J(AUD, "spatial_audit_compare.json")["rows"]
assert all(r["diff_pp"] == 0.0 for r in rows                                  # "reproduced the deterministic RF results exactly"
           if r["analyst_key"] in ("raw|primary|RF", "q0.10|primary|RF", "q0.25|primary|RF", "q0.50|primary|RF"))
noise = [r for r in rows if r["analyst_key"] in ("q0.25+jitter|primary|RF", "dither0.25_suppl|primary|RF")]
assert len(noise) == 2, noise     # the RF only: the audit's GBT used another learning rate and differs even without noise
nums["rReplNoiseMax"] = ceil_to(max(abs(r['diff_pp']) for r in noise), 2)
av = J(AUD, "spatial_audit_posthoc.json")["all_validation_videos|raw|rf"]
nums["rValScans"] = str(av["videos"])
nums["rBedAllCorrect"], nums["rBedAllFlagged"] = (str(av["room_per_video_counts"]["bed"][k]) for k in ("tp", "pred_videos"))
# homes (post hoc): the data name no home, so the audit resampled clusters of scenes with nearby visit IDs instead of
# scenes. Its scene-level rows must be the paper's intervals, so the shift is measured against what the text reports.
bb = J(AUD, "spatial_audit_blockboot.json")
CONDS = ("raw", "q0.25", "q0.50")
assert all(abs(x - 100 * y) < 1e-9 for c in CONDS for x, y in zip(bb["scene (as pre-specified)"][f"{c}__primary__rf"]["acc_ci"],
                                                                  R[f"{c}|primary|RF"]["accuracy_ci"]))
shift = max(abs(x - y) for k, v in bb.items() if not k.startswith("scene") for c in CONDS
            for x, y in zip(v[f"{c}__primary__rf"]["acc_ci"], bb["scene (as pre-specified)"][f"{c}__primary__rf"]["acc_ci"]))
assert len(bb) == 4 and shift < 1.0, (len(bb), shift)
nums["rHomeShiftMax"] = ceil_to(shift, 2)
# Sec. I, "Body normalization looks protective against an oblivious attacker that treats minimized data as raw, and so
# does a 0.50 m grid judged by per-box accuracy, but they stop looking protective once the attacker re-standardizes its
# input or retrains" (Sec. III definition, which the oblivious RF meets only at 0.50 m; BN's oblivious attackers are
# asserted with the post hoc results below)
assert ro["q0.50"]["accuracy_ci"][1] < R["majority|all|none"]["accuracy"]
assert all(R[f"{q}|primary|RF"]["accuracy_ci"][0] > R["majority|all|none"]["accuracy"] for q in ("q0.10", "q0.25", "q0.50"))
for k in ("lp4", "m4ii", "lp4_m4ii"):    # Sec. IV Results, "Neither BL nor BN protected users against the retrained RF
    for c in ("rf", "lr"):               # and LR, which still identified most of them from one session", and Sec. VII Utility (BN)
        assert P[k][c]["majority_vote_acc_ci95"][0] > motion["meta"]["chance"] and 2 * P[k][c]["majority_vote_acc"] > 1, (k, c)
for c in ("rf", "lr"):
    assert -3 * pp["m4ii_minus_raw"][c]["acc"]["diff"] >= P["raw"][c]["window_acc"], c     # Sec. I "cut window accuracy by a third or more"
    assert obl["lp4"][c]["majority_vote_acc"] == P["lp4"][c]["majority_vote_acc"], c       # "retrained and oblivious attackers alike"
assert pp["m4ii_minus_raw"]["lr"]["acc"]["ci95"][1] < pp["m4ii_minus_raw"]["lr"]["mv"]["ci95"][0]   # "LR's window-level loss also fades"
for k in ("raw", "q0.25"):               # Sec. V Results, "Box sizes and heights alone revealed most hidden labels and
    b = rl(k)["bedroom (bed)"]           # bedrooms to the retrained RF, even on a 0.25 m grid"
    assert 2 * R[f"{k}|primary|RF"]["accuracy"] > 1 and 2 * b["n_true_positive"] > b["n_true"], k
assert rl("raw")["bedroom (bed)"]["n_true_positive"] == rl("raw")["bedroom (bed)"]["n_predicted"]   # "all correctly", "all ... scenes it flagged ... had one"
jr = rooms["posthoc"]["jitter_rounding_attacker"]      # "rounding each released value to the grid recovers the quantized values exactly"
assert jr["rounded_train_equals_q0.25_exactly"] and jr["rounded_test_equals_q0.25_exactly"] and jr["max_abs_diff_m"] == 0.0
assert R["raw|primary|GBT"]["accuracy"] >= R["raw|primary|RF"]["accuracy"]                         # "and the GBT did as well"
assert pc("q0.25")["bed"]["recall"] == pc("raw")["bed"]["recall"]                                   # "the retrained RF's bed recall stayed at"
bq, br = rl("q0.25")["bedroom (bed)"], rl("raw")["bedroom (bed)"]      # "its bedroom flags held": the 0.25 m and raw intervals overlap
assert bq["recall_ci"][1] >= br["recall_ci"][0] and bq["precision_ci"][1] >= cp_bed[0], bq
bath = "bathroom (toilet or bathtub)"                  # "A 0.50 m grid cut its ... bathroom flags to none"
assert rl("q0.50")[bath]["n_predicted"] == 0 and rl("raw")[bath]["recall_ci"][0] > rl("q0.50")[bath]["recall_ci"][1]
assert meta["raw"]["bed_scenes"]["correct"] == meta["raw"]["bed_scenes"]["flagged"]                 # Meta labels, "all ... of its bedroom flags were correct"
assert ro["q0.10"]["accuracy_ci"][1] < R["q0.10|primary|RF"]["accuracy_ci"][0]                     # "much more", at 0.10 m too
# Sec. VII Utility, "BN and both grids left users identifiable or labels recoverable": BN in the Sec. IV Results loop
# above, the 0.25 m grid here, and the 1.00 m grid in neural_numbers() (the set transformer above the majority-class rate)
assert R["q0.25|primary|RF"]["accuracy_ci"][0] > R["majority|all|none"]["accuracy"]
# Sec. VIII, "retrained attackers that vote over a session or read whole scans recover most of the lost accuracy":
# more than half of what the oblivious attacker lost, for BN per session and for the 0.25 and 0.50 m grids
for c in ("rf", "lr"):
    lost = P["raw"][c]["majority_vote_acc"] - obl["m4ii"][c]["majority_vote_acc"]
    assert P["m4ii"][c]["majority_vote_acc"] - obl["m4ii"][c]["majority_vote_acc"] > lost / 2, c
if npd and "rooms" in npd:
    for q in ("q0.25", "q0.50"):
        lost = R["raw|primary|RF"]["accuracy"] - ro[q]["accuracy"]
        assert npd["rooms"]["seed_mean"]["acc"]["levels"]["context"][q]["value"] - ro[q]["accuracy"] > lost / 2, q
# Sec. VII, "A retrained attacker learns from minimized data and recovers most of what was lost, and for motion, voting
# over a session makes up for the remaining window-level loss": more than half of what the oblivious attacker lost, per
# window under BN (alone and after BL) for the RF and LR, and per box for the retrained RF on each grid
for k in ("m4ii", "lp4_m4ii"):
    for c in ("rf", "lr"):
        lost = P["raw"][c]["window_acc"] - obl[k][c]["window_acc"]
        assert P[k][c]["window_acc"] - obl[k][c]["window_acc"] > lost / 2, (k, c)
for q in ("q0.10", "q0.25", "q0.50"):
    lost = R["raw|primary|RF"]["accuracy"] - ro[q]["accuracy"]
    assert R[f"{q}|primary|RF"]["accuracy"] - ro[q]["accuracy"] > lost / 2, q
# change claims in Sections IV and V: each interval must exclude 0 (or, for per-class and room recall, which have no
# paired interval, the two intervals must not overlap)
for c in ("rf", "lr"):
    assert pp["bandaware_below12_minus_below4"][c]["mv"]["ci95"][0] > 0, c        # "paired intervals exclude 0"
    assert pp["m4ii_minus_raw"][c]["acc"]["ci95"][1] < 0, c                       # "lost ... points of window accuracy"
for q in ("q0.10", "q0.25", "q0.50"):                                             # "the retrained RF, which lost"
    assert pdiff[(f"{q}|primary|RF", "raw|primary|RF")]["accuracy_diff_ci"][1] < 0, q
for k in ("q0.25+jitter", "dither0.25_suppl"):                                    # "lowered the RF to", "lowered recovery to"
    assert pdiff[(f"{k}|primary|RF", "q0.25|primary|RF")]["accuracy_diff_ci"][1] < 0, k
assert pc("raw")["toilet"]["recall_ci"][0] > pc("q0.25")["toilet"]["recall_ci"][1]                    # "toilet recall fell"
assert rl("raw")["bedroom (bed)"]["recall_ci"][0] > rl("q0.50")["bedroom (bed)"]["recall_ci"][1]     # "cut its bedroom recall"
# the oblivious room RF (post hoc): above the majority-class rate at 0.25 m, far below the retrained RF, and its
# bedroom flags still beat the base rate
lo, hi = ro["q0.25"]["accuracy_ci"]
assert lo > R["majority|all|none"]["accuracy"]                               # "still above the majority-class rate"
nums["rOblQquarterlo"], nums["rOblQquarterhi"] = pct(lo), pct(hi)
for q, w in (("q0.25", "Qquarter"), ("q0.50", "Qhalf")):
    assert ro[q]["accuracy_ci"][1] < R[f"{q}|primary|RF"]["accuracy_ci"][0], q     # "hurt the oblivious attacker much more"
    b = ro[q]["room_level"]["bedroom (bed)"]
    assert b["precision_ci"][0] > b["prevalence"], (q, b)
    assert 2 * b["n_true_positive"] > b["n_predicted"], (q, b)                 # "Most of its bedroom flags were still correct"
    nums[f"rOblBedTP{w}"], nums[f"rOblBedFlags{w}"] = str(b["n_true_positive"]), str(b["n_predicted"])
SWM = os.path.join(PRELIM, "sweep_motion_shallow.json")
if os.path.exists(SWM):
    swm = J(SWM)
    for kind in ("vs_pilot", "distortion_vs_pilot"):                     # levels the pilot ran must reproduce it
        assert all(abs(x) < 1e-12 for d in swm["checks"][kind].values()
                   for x in (d.values() if not isinstance(next(iter(d.values())), dict)
                             else [y for z in d.values() for y in z.values()])), kind
    for clf, C in (("rf", "RF"), ("lr", "LR")):
        nums[f"swLpHalfSes{C}"] = pct(swm["results"]["lp05"][clf]["majority_vote_acc"])
        nums[f"swStaticSes{C}"] = pct(swm["results"]["static"][clf]["majority_vote_acc"])
        if "paired_vs_raw" in swm:
            st = swm["paired_vs_raw"]["static"][clf]["session"]
            nums[f"swStaticVsRaw{C}"] = f"{100 * st['value']:+.1f}"
            nums[f"swStaticVsRaw{C}lo"], nums[f"swStaticVsRaw{C}hi"] = f"{100 * st['ci95'][0]:.1f}", f"{100 * st['ci95'][1]:.1f}"
            if clf == "lr":
                assert st["ci95"][1] < 0          # the text says window means clearly lowered LR's identification
            e = swm["paired_vs_raw"]["lp05"][clf]["session"]
            nums[f"swLpHalfVsRaw{C}"] = f"{100 * e['value']:+.1f}" if abs(e["value"]) >= 0.0005 else "0.0"
            nums[f"swLpHalfVsRaw{C}lo"], nums[f"swLpHalfVsRaw{C}hi"] = f"{100 * e['ci95'][0]:.1f}", f"{100 * e['ci95'][1]:.1f}"
    nums["swHandLpHalf"] = f"{swm['distortion']['lp05']['hand_rms_change_cm']:.1f}"
    nums["swVelLpHalf"] = f"{100 * swm['distortion']['lp05']['vel_var_retained']:.0f}"
    nums["swHandStatic"] = f"{swm['distortion']['static']['hand_rms_change_cm']:.1f}"
    for lev in ("m4i", "m4ii"):                                  # "No BN step lowered session-level identification"
        for clf in ("rf", "lr"):
            assert swm["paired_vs_raw"][lev][clf]["session"]["ci95"][1] >= 0, (lev, clf)
    for lev in ("lp12", "lp8", "lp4", "lp2", "lp1", "lp05"):     # Sec. I "no detectable drop under ... low-pass filtering down to 0.5 Hz"
        for clf in ("rf", "lr"):
            assert swm["paired_vs_raw"][lev][clf]["session"]["ci95"][1] >= 0, (lev, clf)
    # Sec. VIII, "Low-pass filtering and body normalization left most users identifiable from one session": the RF and LR
    # each identify more than half of the users per session at every cutoff and BN step of the sweep
    assert all(2 * swm["results"][lev][c]["majority_vote_acc"] > 1 for c in ("rf", "lr")
               for lev in ("lp12", "lp8", "lp4", "lp2", "lp1", "lp05", "m4i", "m4ii")), "most users"
    # Sec. VI Minimizer strength, "so even window means did not protect users against any of the three": the RF
    # and LR stay above chance per session at window means and at every milder motion setting (the CNN: neural_numbers())
    assert all(swm["results"]["static"][c]["majority_vote_acc_ci95"][0] > motion["meta"]["chance"] for c in ("rf", "lr"))
    assert all(min(v[c]["majority_vote_acc_ci95"][0] for c in ("rf", "lr")) > motion["meta"]["chance"] for v in swm["results"].values())
    # Fig. 2a and the block votes in Section IV: the sweep's exact refit (the first post hoc refit missed one vote)
    agg = swm["aggregation"]
    for c, d in swm["checks"]["aggregation_endpoints"].items():
        assert all(abs(x) < 1e-12 for e in d.values() for x in e.values()), (c, d)
    for c, C in (("raw", "Raw"), ("m4ii", "BN")):
        for b, B in (("6", "One"), ("30", "Five"), ("90", "Fifteen")):
            nums[f"mAgg{C}{B}LR"] = pct(agg[c]["lr"][b]["acc"])
    # "LR's window-level loss also fades as it votes over more test motion": BN's deficit for LR shrinks from one
    # window (10 s) through 1, 5, and 15 min of test motion
    d = [agg["raw"]["lr"][b]["acc"] - agg["m4ii"]["lr"][b]["acc"] for b in ("1", "6", "30", "90")]
    assert all(x > y for x, y in zip(d, d[1:])), d
SWR = os.path.join(PRELIM, "sweep_rooms_shallow.json")
if os.path.exists(SWR):
    swr = J(SWR)
    assert all(abs(x) < 1e-12 for x in swr["checks"].values()), swr["checks"]
    nums["swRFGridOne"] = pct(swr["results"]["q1.00"]["RF"]["accuracy"])
    # "the RF's top-1 interval reached the majority-class rate, so by our definition the grid protects box labels"
    assert swr["results"]["q1.00"]["RF"]["accuracy_ci"][0] <= R["majority|all|none"]["accuracy"]
    b = swr["results"]["q1.00"]["RF"]["room_level"]["bedroom (bed)"]
    assert b["precision_ci"][0] > b["prevalence"], b                 # "Nevertheless, ... of its ... bedroom flags were correct"
    nums["swRFBedTPGridOne"], nums["swRFBedFlagsGridOne"] = str(b["n_true_positive"]), str(b["n_predicted"])
    # "at 0.75 m it flagged ... scenes as bathrooms, ... of them correctly, and none at 0.50 or 1.00 m"
    bath = "bathroom (toilet or bathtub)"
    b75 = swr["results"]["q0.75"]["RF"]["room_level"][bath]
    assert b75["precision_ci"][0] > b75["prevalence"], b75
    assert all(swr["results"][q]["RF"]["room_level"][bath]["n_predicted"] == 0 for q in ("q0.50", "q1.00"))
    nums["swRFBathFlagsGridThreeQ"], nums["swRFBathTPGridThreeQ"] = str(b75["n_predicted"]), str(b75["n_true_positive"])
    # "each grid coarser than 0.10 m lowered the top-1 accuracy of the per-box attackers further": each step from 0.10 m on, for
    # the RF, the GBT, and the per-box network (three-seed mean), has a paired interval below 0. Two earlier steps do not
    # (the RF from 0.05 to 0.10 m, the GBT from raw to 0.05 m), so the text does not claim them.
    if npd and "grid_steps" in npd["rooms"]["seed_mean"]:
        st = npd["rooms"]["seed_mean"]["grid_steps"]
        for k in ("q0.25_minus_q0.10", "q0.50_minus_q0.25", "q0.75_minus_q0.50", "q1.00_minus_q0.75"):
            assert all(st[k][a]["ci95"][1] < 0 for a in ("RF", "GBT", "per_box")), (k, st[k])
    nums["swZeroFootGridOne"] = f"{swr['distortion']['q1.00']['boxes_with_zero_footprint']:,}"
    nums["swTopGridOne"] = f"{swr['distortion']['q1.00']['top_height_mae_cm']:.0f}"
    nums["swTopGridFive"] = f"{swr['distortion']['q0.05']['top_height_mae_cm']:.1f}"
    nums["swRFGridFive"] = pct(swr["results"]["q0.05"]["RF"]["accuracy"])
    nums["swAreaGridHalf"] = f"{100 * swr['distortion']['q0.50']['footprint_area_rel_err']:.0f}"
if ph2:
    for fs, v in ph2["checks"]["refit_raw_vs_pilot_max_abs"].items():      # refits must equal the pilot exactly
        assert all(x == 0.0 for d in v.values() for x in d.values()), ("refit vs pilot", fs, v)
    assert all(x == 0.0 for d in ph2["checks"]["naive_oblivious_vs_motion_posthoc"].values() for x in d.values())
    L2, L2x, PP = ph2["levels"]["primary"], ph2["levels"]["extended"], ph2["paired"]
    for clf, C in (("rf", "RF"), ("lr", "LR")):
        e = PP["restd_minus_naive_m4ii"]["primary"][clf]["session"]
        nums[f"mRestdGainSes{C}"] = f"{100 * e['value']:+.1f}"
        nums[f"mRestdGainSes{C}lo"], nums[f"mRestdGainSes{C}hi"] = f"{100 * e['ci95'][0]:.1f}", f"{100 * e['ci95'][1]:.1f}"
    assert PP["restd_minus_naive_m4ii"]["primary"]["lr"]["session"]["excludes_0"]      # the text calls LR's a rise
    assert not PP["restd_minus_naive_m4ii"]["primary"]["rf"]["session"]["excludes_0"]  # "whereas the RF's change to ... was not detectable"
    for clf in ("rf", "lr"):        # "BN protected only against oblivious attackers that did not re-standardize their input": by the protection definition (Sec. III)
        assert obl["m4ii"][clf]["majority_vote_acc_ci95"][0] <= motion["meta"]["chance"], clf          # naive: protected
        assert L2["oblivious_restd_m4ii"][clf]["majority_vote_acc_ci95"][0] > motion["meta"]["chance"], clf  # not
    if L2x["head_centred"]["lr"]["majority_vote_acc"] == 1.0:
        nums["mExtHcSesLRlo"] = f"{100 * CP_LO_ALL:.1f}"
    ses = lambda e: pct(e["majority_vote_acc"])
    for clf, C in (("rf", "RF"), ("lr", "LR")):
        nums[f"mOblRestdBNSes{C}"] = ses(L2["oblivious_restd_m4ii"][clf])
        nums[f"mHcSes{C}"], nums[f"mHcWin{C}"] = ses(L2["head_centred"][clf]), pct(L2["head_centred"][clf]["window_acc"])
        nums[f"mExtHcSes{C}"] = ses(L2x["head_centred"][clf])
        # Sec. VI Minimizer strength, "so even window means did not protect users against any of the three": the first
        # BN step of Fig. 2c (head height centered), which the motion sweep above does not include
        assert L2["head_centred"][clf]["majority_vote_acc_ci95"][0] > motion["meta"]["chance"], clf
        for name, key in ((f"mHcGainSes{C}", "head_centred_minus_raw"), (f"mHcOverBNSes{C}", "head_centred_minus_bn")):
            e = PP[key]["primary"][clf]["session"]
            assert e["value"] > 0 and e["excludes_0"], (name, e)        # "gains of" and "BN's other steps then lowered it by"
            nums[name] = f"{100 * e['value']:.1f}"
            nums[name + "lo"], nums[name + "hi"] = f"{100 * e['ci95'][0]:.1f}", f"{100 * e['ci95'][1]:.1f}"
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% Generated by scripts/make_tables.py from the JSON results. Do not edit.\n")
    for k, v in nums.items():
        v = r"\ensuremath{-}" + v[1:] if re.match(r"-\d", v) else v     # a minus sign, not a hyphen
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("wrote", ", ".join(sorted(os.listdir(OUT))))

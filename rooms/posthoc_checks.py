#!/usr/bin/env python3
"""Post-hoc checks, added AFTER the pre-specified results had been seen. They change no pre-specified number.

1. Jitter added after 0.25 m quantization is removable: rounding each released value to the 0.25 m grid returns the
   q0.25 features exactly. An RF refit on the rounded data reproduces the q0.25 row.
2. Exact (Clopper-Pearson) 95% intervals for proportions whose percentile bootstrap interval is degenerate
   (point estimate 0% or 100%, so every resample gives the same value). Boxes are treated as independent; the number
   of test scenes involved is given alongside.
3. Optional reproducibility comparison with an earlier run's JSON (--compare PREV_JSON).

Usage: python3 -I posthoc_checks.py DATA_DIR SPLIT_CSV RESULTS_JSON [--compare PREV_JSON]
Adds a "posthoc" block to RESULTS_JSON.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this folder holds only our own scripts

import numpy as np  # noqa: E402
from scipy.stats import beta  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import analysis as A  # noqa: E402


def clopper_pearson(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def numeric_leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from numeric_leaves(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix, float(o)


def main():
    args = sys.argv[1:]
    prev = None
    if "--compare" in args:
        i = args.index("--compare")
        prev = args[i + 1]
        args = args[:i] + args[i + 2:]
    data_dir, split_csv, res_json = args
    with open(res_json) as f:
        res = json.load(f)
    post = {"note": "Added after the pre-specified results were seen; no pre-specified number is changed."}

    # 1. jitter removability
    sp = A.build(data_dir, split_csv)
    Xtr, Xte, ytr, yte = sp["Xtr"], sp["Xte"], sp["ytr"], sp["yte"]
    assert len(ytr) == res["diagnostics"]["train"]["boxes"] and len(yte) == res["diagnostics"]["test"]["boxes"]
    conds = A.make_conditions(Xtr, Xte)
    q_tr, q_te = conds["q0.25"]
    j_tr, j_te = conds["q0.25+jitter"]
    r_tr, r_te = 0.25 * np.round(j_tr / 0.25), 0.25 * np.round(j_te / 0.25)
    m = A.make_attacker("RF").fit(r_tr, ytr)
    p = m.predict(r_te).astype(int)
    acc = float(np.mean(p == yte))
    mf1 = float(f1_score(yte, p, average="macro", labels=sorted(set(yte) | set(p)), zero_division=0))
    stored = res["results"]["q0.25|primary|RF"]
    post["jitter_rounding_attacker"] = {
        "definition": "attacker rounds every released value to the nearest multiple of 0.25 m, then trains and "
                      "tests the primary RF on the rounded values",
        "rounded_train_equals_q0.25_exactly": bool(np.array_equal(r_tr, q_tr)),
        "rounded_test_equals_q0.25_exactly": bool(np.array_equal(r_te, q_te)),
        "max_abs_diff_m": float(max(np.abs(r_tr - q_tr).max(), np.abs(r_te - q_te).max())),
        "accuracy": acc, "macro_f1": mf1,
        "q0.25_primary_RF_accuracy": stored["accuracy"], "q0.25_primary_RF_macro_f1": stored["macro_f1"],
        "same_predictions_as_q0.25_row": bool(abs(acc - stored["accuracy"]) < 1e-12
                                              and abs(mf1 - stored["macro_f1"]) < 1e-12)}
    print(json.dumps(post["jitter_rounding_attacker"], indent=1))

    # 2. exact intervals where the bootstrap interval is degenerate at 0% or 100%
    scenes_with = res["diagnostics"]["test_scenes_with_class"]
    exact = []
    for key, r in res["results"].items():
        for c, pc in r["per_class"].items():
            for metric, n in (("recall", pc["support"]), ("precision", pc["n_predicted"])):
                val, ci = pc[metric], pc[f"{metric}_ci"]
                if val is None or n == 0 or ci[0] is None:
                    continue
                if ci[0] == ci[1] and val in (0.0, 1.0):
                    k = int(round(val * n))
                    exact.append({"result": key, "class": c, "metric": metric, "k": k, "n": n,
                                  "test_scenes_with_class": scenes_with[c],
                                  "clopper_pearson_95": clopper_pearson(k, n)})
        for ind, x in r["room_level"].items():
            for metric, n in (("precision", x["n_predicted"]), ("recall", x["n_true"])):
                val, ci = x[metric], x[f"{metric}_ci"]
                if val is None or n == 0 or ci[0] is None:
                    continue
                if ci[0] == ci[1] and val in (0.0, 1.0):
                    k = int(round(val * n))
                    exact.append({"result": key, "room_indicator": ind, "metric": metric, "k": k, "n": n,
                                  "unit": "test scene", "clopper_pearson_95": clopper_pearson(k, n)})
    post["exact_intervals_for_degenerate_bootstrap"] = exact
    print(f"{len(exact)} degenerate bootstrap intervals given exact Clopper-Pearson intervals")

    # 3. reproducibility vs an earlier run
    if prev:
        with open(prev) as f:
            old = json.load(f)
        a = dict(numeric_leaves({"results": res["results"], "paired_differences": res["paired_differences"]}))
        b = dict(numeric_leaves({"results": old["results"], "paired_differences": old["paired_differences"]}))
        common = set(a) & set(b)
        maxdiff = max(abs(a[k] - b[k]) for k in common)
        post["reproducibility"] = {"compared_with": os.path.basename(prev), "numeric_values_compared": len(common),
                                   "only_in_one_run": len(set(a) ^ set(b)), "max_abs_difference": maxdiff,
                                   "bit_identical": maxdiff == 0.0 and not (set(a) ^ set(b))}
        print(json.dumps(post["reproducibility"], indent=1))

    res["posthoc"] = post
    with open(res_json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"added 'posthoc' to {res_json}")


if __name__ == "__main__":
    main()

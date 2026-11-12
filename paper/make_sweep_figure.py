"""Fig. 2: exposure against observation time and against minimizer strength (neural/SWEEP_PLAN.md), with distortion.

Usage:  python -I paper/make_sweep_figure.py
Reads   results/sweep_motion_shallow.json, results/sweep_rooms_shallow.json, results/motion_posthoc2.json,
        results/neural/motion_cnn.json, motion_posthoc_cnn.json, sweep_motion_cnn_bl.json, sweep_motion_cnn_bn.json,
        rooms_transformer.json, sweep_rooms_q0.05.json, sweep_rooms_q0.75.json, sweep_rooms_q1.00.json,
        results/rooms.json
Writes  paper/figures/sweep.pdf

Panels: (a) users identified against minutes of test motion, RF and LR on raw and BN motion (majority vote over blocks
of consecutive 10-s windows, from the sweep's exact refit of the pilot); (b) low-pass cutoff and (c) body-normalization
steps, users identified per session (RF, LR, and the CNN on the 18 channels; BN's steps are cumulative, and the last
level, the means of raw windows, is drawn apart); (d) grid step, hidden labels recovered (RF, per-box network, set
transformer). Networks are plotted as the mean of three seeds. Colors are blue, orange, aqua, and yellow,
and every series also has its own marker, so the figure reads in grayscale.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = HERE
ROOT = os.path.dirname(PAPER)
G = os.path.join(ROOT, "results", "neural")
J = lambda *p: json.load(open(os.path.join(*p)))
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#0b0b0b", "#6b6a66"

sm, sr, ph2 = J(ROOT, "results", "sweep_motion_shallow.json"), J(ROOT, "results", "sweep_rooms_shallow.json"), \
    J(ROOT, "results", "motion_posthoc2.json")
agg = sm["aggregation"]
md, mph = J(G, "motion_cnn.json"), J(G, "motion_posthoc_cnn.json")
bl, bn = J(G, "sweep_motion_cnn_bl.json"), J(G, "sweep_motion_cnn_bn.json")
rd = J(G, "rooms_transformer.json")
rsw = {k: J(G, f"sweep_rooms_{k}.json") for k in ("q0.05", "q0.75", "q1.00")}
pilot_rooms = J(ROOT, "results", "rooms.json")["results"]
seed_mean = lambda r, key: 100 * sum(s[key] for s in r["per_seed"]) / len(r["per_seed"])

# ------------------------------------------------------------------------------------------------ data
BL = ["raw", "lp12", "lp8", "lp4", "lp2", "lp1", "lp05"]
BL_LABELS = ["Raw", "12", "8", "4", "2", "1", "0.5"]
BN = ["raw", "head_centred", "m4i", "m4ii", "static"]
BN_LABELS = ["Raw", "Head\ncentered", "+Reach", "BN", "Raw\nmeans"]   # the last level averages raw windows, not BN's
GRID = ["raw", "q0.05", "q0.10", "q0.25", "q0.50", "q0.75", "q1.00"]
GRID_LABELS = ["Raw", "0.05", "0.10", "0.25", "0.50", "0.75", "1.00"]

ses = lambda r: 100 * r["majority_vote_acc"]
shallow_motion = lambda lev, clf: ses(ph2["levels"]["primary"]["head_centred"][clf]) if lev == "head_centred" \
    else ses(sm["results"][lev][clf])


def cnn(lev):
    if lev == "raw":
        return seed_mean(md["raw"], "majority_vote_acc")
    if lev in ("lp4", "m4ii"):
        return seed_mean(md[lev], "majority_vote_acc")
    if lev == "head_centred":
        return seed_mean(mph["head_centred"], "majority_vote_acc")
    return seed_mean((bl if lev in bl else bn)[lev], "majority_vote_acc")


def rooms_net(model, lev):
    if lev in rsw:
        return seed_mean(rsw[lev][model][lev], "accuracy")
    return seed_mean(rd[model][lev], "accuracy")


rf_rooms = lambda lev: 100 * (pilot_rooms["raw|primary|RF"]["accuracy"] if lev == "raw"
                              else sr["results"][lev]["RF"]["accuracy"])
def cm(v):
    return "0" if v == 0 else ("<0.1" if v < 0.05 else f"{v:.1f}")


D = sm["distortion"]
# head-height centring alone changes the head exactly as BN's centring step does (same operation on the head channel,
# hands untouched), so its head distortion is BN's
head = lambda l: D["m4ii" if l == "head_centred" else l]["head_height_rms_change_cm"]
hand = lambda l: 0.0 if l == "head_centred" else D[l]["hand_rms_change_cm"]
panels = [
    ("(b) Low-pass cutoff (Hz)", None, BL, BL_LABELS,
     [("RF", BLUE, "o", [shallow_motion(l, "rf") for l in BL]), ("LR", ORANGE, "s", [shallow_motion(l, "lr") for l in BL]),
      ("CNN", AQUA, "^", [cnn(l) for l in BL])],
     100 / 34, "chance", [("hand", [cm(hand(l)) for l in BL]), ("head", [cm(head(l)) for l in BL])]),
    ("(c) Normalization steps", None, BN, BN_LABELS,
     [("RF", BLUE, "o", [shallow_motion(l, "rf") for l in BN]), ("LR", ORANGE, "s", [shallow_motion(l, "lr") for l in BN]),
      ("CNN", AQUA, "^", [cnn(l) for l in BN])],
     100 / 34, "chance", [("hand", [cm(hand(l)) for l in BN]), ("head", [cm(head(l)) for l in BN])]),
    ("(d) Grid step (m)", "Labels recovered (%)", GRID, GRID_LABELS,
     [("RF", BLUE, "o", [rf_rooms(l) for l in GRID]),
      ("Per-box network", YELLOW, "D", [rooms_net("per_box", l) for l in GRID]),
      ("Set transformer", AQUA, "^", [rooms_net("context", l) for l in GRID])],
     100 * pilot_rooms["majority|all|none"]["accuracy"], "majority class",
     [("top", ["0"] + [f"{sr['distortion'][l]['top_height_mae_cm']:.0f}" for l in GRID[1:]])]),
]

# ------------------------------------------------------------------------------------------------ figure
# Type at print size: 7.5-8 pt, legible in print; distortion rows sit right under the tick labels at
# fixed point offsets; panel (b)'s legend also serves (c), which has the same three series.
for path in ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
             "/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf"):
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
        break
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2,
                     "ytick.major.pad": 1.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
TICK, LEG, NOTE = 7.5, 7, 7
fig, axes_all = plt.subplots(1, 4, figsize=(7.16, 2.05), gridspec_kw={"width_ratios": [0.74, 0.98, 1.1, 1.14]})
fig.subplots_adjust(left=0.052, right=0.997, top=0.90, bottom=0.255, wspace=0.27)
ax0, axes = axes_all[0], axes_all[1:]


def frame(ax, n, title, ylab=None):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=TICK)
    ax.grid(axis="y", color="#e8e7e3", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(-0.4, n - 0.6)
    ax.set_title(title, fontsize=8, color=INK, loc="left", pad=3)
    if ylab:
        ax.set_ylabel(ylab, color=INK, fontsize=8, labelpad=1.5)


# (a) observation time
BLOCKS, BLOCK_LABELS = ["1", "6", "12", "30", "90", "0"], ["10 s", "1", "2", "5", "15", "All"]
xa = list(range(len(BLOCKS)))
frame(ax0, len(BLOCKS), "(a) Test motion (min)", "Users identified (%)")
for clf, name, color, marker in (("rf", "RF", BLUE, "o"), ("lr", "LR", ORANGE, "s")):
    for cond, cname, ls, face in (("raw", "raw", "-", color), ("m4ii", "BN", (0, (3, 1.5)), "white")):
        ax0.plot(xa, [100 * agg[cond][clf][b]["acc"] for b in BLOCKS], color=color, linestyle=ls, linewidth=1.4,
                 marker=marker, markersize=4, markerfacecolor=face, markeredgecolor=color, markeredgewidth=0.9,
                 label=f"{name} {cname}", zorder=3)
ax0.set_xticks(xa)
ax0.set_xticklabels(BLOCK_LABELS, fontsize=TICK, color=INK)
ax0.legend(loc="lower right", fontsize=LEG, frameon=False, handlelength=2.2, borderaxespad=0.1, labelspacing=0.3,
           labelcolor=INK)

# (b) to (d) minimizer strength, with distortion rows
for k, (ax, (title, ylab, levels, labels, series, ref, ref_label, rows)) in enumerate(zip(axes, panels)):
    x = list(range(len(levels)))
    frame(ax, len(levels), title, ylab)
    ax.axhline(ref, color="#9a9994", linewidth=0.8, zorder=1)
    if k == 0:  # (b) chance: label at the right end, where the curves are high
        ax.text(len(levels) - 0.65, ref + 2, ref_label, ha="right", va="bottom", fontsize=NOTE, color=MUTED)
    else:       # (c) chance and (d) majority class: label at the left end, above the rule and below the curves
        ax.text(-0.35, ref + 2, ref_label, ha="left", va="bottom", fontsize=NOTE, color=MUTED)
    apart = 1 if k == 1 else 0                  # (c): the means of raw windows are not a step on top of BN
    if apart:
        ax.axvline(len(levels) - 1.5, color="#d6d5d0", linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)
    for j, (name, color, marker, ys) in enumerate(series):
        on_top = k == 2 and name == "RF"           # in (d) the RF and the per-box network nearly coincide
        style = dict(color=color, marker=marker, markersize=3.4 if on_top else 4, markeredgecolor="white",
                     markeredgewidth=0.6, zorder=5 if on_top else 3)
        n_line = len(x) - apart
        ax.plot(x[:n_line], ys[:n_line], linewidth=1.1 if on_top else 1.5, label=name, **style)
        if apart:       # dodged sideways so that close values (the RF and the CNN) stay visible
            ax.plot([xi + 0.16 * (j - 1) for xi in x[n_line:]], ys[n_line:], linestyle="none", **style)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICK, color=INK, linespacing=0.9)
    for r, (row_label, vals) in enumerate(rows):     # how far each level moves the data, in cm (caption)
        dy = -24 - 9 * r
        for xi, d in zip(x, vals):
            ax.annotate(d, (xi, 0), xycoords=("data", "axes fraction"), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="top", fontsize=NOTE, color=MUTED)
        ax.annotate(row_label, (-0.4, 0), xycoords=("data", "axes fraction"), xytext=(-3, dy),
                    textcoords="offset points", ha="right", va="top", fontsize=NOTE, color=MUTED, style="italic")
    if k != 1:      # (c) shares (b)'s legend
        handles, names = ax.get_legend_handles_labels()
        if k == 2:  # legend order RF, per-box, transformer, whatever the drawing order
            order = [names.index(n) for n in ("RF", "Per-box network", "Set transformer")]
            handles, names = [handles[i] for i in order], [names[i] for i in order]
        ax.legend(handles, names, loc="lower left", bbox_to_anchor=(0.0, 0.0 if k == 2 else 0.05), fontsize=LEG,
                  frameon=False, handlelength=1.8, borderaxespad=0.1, labelspacing=0.3, labelcolor=INK)
out = os.path.join(PAPER, "figures", "sweep.pdf")
fig.savefig(out)
print("wrote", out)

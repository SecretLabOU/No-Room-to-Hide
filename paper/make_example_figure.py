"""Fig. 1: the label-recovery attack on one held-out ARKitScenes scene, drawn in 3D.

Usage:  python -I paper/make_example_figure.py
Reads   data/arkitscenes (annotation JSONs) and data/3dod_train_val_splits.csv
Writes  paper/figures/example_a.pdf to example_c.pdf, paper/figures/example_legend.pdf (each cropped with pdfcrop to one shared
        bounding box), and paper/generated/example_numbers.tex

The attacker is the pilot's primary RF (rooms/analysis.py, same settings, seed, split, and features),
trained on the 0.25 m quantized training features. The script asserts that it reproduces the pilot's overall 0.25 m
test accuracy before drawing anything.

Example selection (fixed rule, no cherry-picking): among test scans that contain a bed and at least 8 boxes, take the
scan whose per-scan 0.25 m accuracy is closest to the median of those scans; ties go to the lowest video id.

Panels: (a) the scan's boxes with their true labels (not in the paper); (b) what a minimizing API would release, no labels and every
size, base height, and horizontal position rounded down to a 0.25 m grid (boxes whose rounded size is 0 are drawn as
points); (c) the labels the RF recovers from sizes and heights alone, errors outlined in red. The RF does not use
positions; they are drawn so that the room is recognizable. The paper's Fig. 1 shows (b) and (c), so the legend lists
the recovered labels; colors stay keyed to every class in the scan.
"""
import importlib.util
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = HERE
ROOT = os.path.dirname(PAPER)
spec = importlib.util.spec_from_file_location("spilot", os.path.join(ROOT, "rooms", "analysis.py"))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
DATA = os.path.join(ROOT, "data", "arkitscenes")
SPLIT = os.path.join(ROOT, "data", "3dod_train_val_splits.csv")
STEP = 0.25

# ------------------------------------------------------------------------------------------------ attack (pilot)
videos, C, S, R, lab, vix, *_ = sp.load(DATA, SPLIT)
X4, floor, _ = sp.features(C, S, R, vix, len(videos), 2, 1.0)
split = sp.split_by_scene(videos, X4, lab, vix)
sp.N_JOBS = os.cpu_count() or 4
rf = sp.make_attacker("RF")
rf.fit(sp.q(split["Xtr"], STEP), split["ytr"])
pred = rf.predict(sp.q(split["Xte"], STEP)).astype(int)
acc = float((pred == split["yte"]).mean())
pilot = json.load(open(os.path.join(ROOT, "results", "rooms.json")))["results"]["q0.25|primary|RF"]
assert abs(acc - pilot["accuracy"]) < 1e-12, (acc, pilot["accuracy"])
print(f"RF at 0.25 m reproduces the pilot: {acc:.4f}")

# ------------------------------------------------------------------------------------------------ example selection
te_idx = split["te_idx"]
bed = sp.CIDX["bed"]
cands = []
for v in np.unique(vix[te_idx]):
    m = vix[te_idx] == v
    if m.sum() >= 8 and (split["yte"][m] == bed).any():
        cands.append((v, float((pred[m] == split["yte"][m]).mean()), int(m.sum())))
med = float(np.median([c[1] for c in cands]))
v_ex = sorted(cands, key=lambda c: (abs(c[1] - med), int(videos[c[0]]["video_id"])))[0][0]
m = vix[te_idx] == v_ex
ib, yt, yp = te_idx[m], split["yte"][m], pred[m]
print(f"{len(cands)} candidate scans, median accuracy {med:.3f}; example video {videos[v_ex]['video_id']}: "
      f"{int((yt == yp).sum())}/{len(yt)} correct, bed recovered: {bool(((yt == bed) & (yp == bed)).any())}")


# ------------------------------------------------------------------------------------------------ geometry (3D)
vfloor = floor[v_ex]          # the scan's floor, the lowest box bottom (the pilot's definition)
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]


def corners(i, quant=False):
    """The 8 corners of box i in metres with the floor at z = 0 (rows of R are the box axes; +z up).
    quant=True gives the released box: horizontal position, all three sizes, and base height rounded down to STEP."""
    c, s, Rm = C[i].copy(), S[i].copy(), R[i]
    c[2] -= vfloor
    if quant:
        base = sp.q(c[2] - 0.5 * (s * np.abs(Rm[:, 2])).sum(), STEP)
        s = sp.q(s, STEP)
        c[:2] = sp.q(c[:2], STEP)
        c[2] = base + 0.5 * (s * np.abs(Rm[:, 2])).sum()
    return c + (SIGNS * s / 2) @ Rm, s, c


for path in ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
             "/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf"):
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
        break
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.5})

present = sorted(set(yt.tolist()) | set(yp.tolist()))
cmap = plt.get_cmap("tab20")
order = [i for i in list(range(0, 20, 2)) + list(range(1, 20, 2)) if i not in (6, 7)]   # no reds: red marks errors only
color = {k: cmap(order[j % len(order)]) for j, k in enumerate(present)}
name = {k: sp.CLASSES[k].replace("tv_monitor", "TV") for k in present}

from mpl_toolkits.mplot3d import proj3d  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


class Boxes3D(Poly3DCollection):
    """Faces whose line widths stay with them when matplotlib depth-sorts the faces for drawing. Matplotlib reorders
    face and edge colors but keeps line widths in input order, which put thick error outlines on correct boxes."""

    def __init__(self, faces, linewidths, **kw):
        super().__init__(faces, linewidths=linewidths, **kw)
        self._lw_in = np.asarray(linewidths, float)

    def do_3d_projection(self):
        z = super().do_3d_projection()
        with np.errstate(invalid="ignore", divide="ignore"):       # the depth matplotlib sorts by, in its order
            pz = proj3d._scale_proj_transform_vectors(self._faces, self.axes)[..., 2]
        order = np.argsort(self._zsortfunc(pz, axis=-1), axis=-1)[::-1]
        assert np.array_equal(np.asarray(self._facecolor3d)[order], np.asarray(self._facecolors2d))
        assert np.array_equal(np.asarray(self._edgecolor3d)[order], np.asarray(self._edgecolors2d))
        self.set_linewidth(self._lw_in[order])
        return z

allP = np.concatenate([corners(i)[0] for i in ib] + [corners(i, True)[0] for i in ib])
pad = 0.3
lo, hi = allP.min(0) - pad, allP.max(0) + pad
lo[2], hi[2] = 0.0, allP[:, 2].max() + 0.05
ELEV, AZIM = 24, 52          # a view in which every box is visible (at 28, -52 a stool hid behind other boxes)
# One figure per panel, identical canvas and view, so that a shared crop keeps the three panels at one scale.
# computed_zorder=False: floor, then grid, then boxes (faces within the box collection are still depth-sorted)
figs, axs = [], []
for k in range(3):
    f = plt.figure(figsize=(3.2, 3.2))
    figs.append(f)
    axs.append(f.add_axes([0, 0, 1, 1], projection="3d", computed_zorder=False))
floor_quad = [[(lo[0], lo[1], 0), (hi[0], lo[1], 0), (hi[0], hi[1], 0), (lo[0], hi[1], 0)]]
for k, ax in enumerate(axs):
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), zoom=1.0)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.add_collection3d(Poly3DCollection(floor_quad, facecolors="#f3f3f3", edgecolors="#bbbbbb", linewidths=0.4,
                                         zorder=0))
# the 0.25 m grid on the released view's floor
for x in np.arange(np.ceil(lo[0] / STEP) * STEP, hi[0], STEP):
    axs[1].plot([x, x], [lo[1], hi[1]], [0, 0], color="#c8c8c8", lw=0.3, zorder=1)
for y in np.arange(np.ceil(lo[1] / STEP) * STEP, hi[1], STEP):
    axs[1].plot([lo[0], hi[0]], [y, y], [0, 0], color="#c8c8c8", lw=0.3, zorder=1)
panels = {0: ([], [], [], []), 1: ([], [], [], []), 2: ([], [], [], [])}   # faces, facecolors, edgecolors, widths
for i, t, p in zip(ib, yt, yp):
    P, _, _ = corners(i)
    Q, qs, qc = corners(i, True)
    for k, (Pk, fc, ec, lw) in enumerate([(P, color[t], "black", 0.35), (Q, "#cfcfcf", "#555555", 0.35),
                                          (Q, color[p], "red" if p != t else "black", 1.0 if p != t else 0.35)]):
        if k > 0 and not (qs > 0).all():          # rounded down to zero size: drawn as a point
            axs[k].scatter(*qc, marker="s", s=6 if k == 1 else 10, color=fc, edgecolors=ec, linewidths=lw / 2,
                           depthshade=False, zorder=3)
            continue
        f, fcs, ecs, lws = panels[k]
        f += [Pk[idx] for idx in FACES]
        fcs += [fc] * 6
        ecs += [ec] * 6
        lws += [lw] * 6
for k, (f, fcs, ecs, lws) in panels.items():
    axs[k].add_collection3d(Boxes3D(f, facecolors=fcs, edgecolors=ecs, linewidths=lws, alpha=0.92, zorder=2))
import re  # noqa: E402
import subprocess  # noqa: E402

paths = [os.path.join(PAPER, "figures", f"example_{c}.pdf") for c in "abc"]
boxes = []
for f, path in zip(figs, paths):
    f.savefig(path)
    gs = subprocess.run(["gs", "-dSAFER", "-dQUIET", "-dNOPAUSE", "-dBATCH", "-sDEVICE=bbox", path],
                        capture_output=True, text=True)
    boxes.append([float(v) for v in re.search(r"%%HiResBoundingBox: ([\d.\s]+)", gs.stderr).group(1).split()])
union = [min(b[0] for b in boxes) - 1, min(b[1] for b in boxes) - 1, max(b[2] for b in boxes) + 1,
         max(b[3] for b in boxes) + 1]
for path in paths:   # the same crop for all three panels keeps them at one scale
    # bare file names, run in the figures folder: pdfcrop records its input's path in the output PDF
    subprocess.run(["pdfcrop", "--bbox", " ".join(f"{v:.2f}" for v in union), os.path.basename(path),
                    os.path.basename(path)], cwd=os.path.dirname(path), check=True, capture_output=True)
shown = sorted(set(yp.tolist()))            # the labels drawn in the recovered panel
handles = [plt.Rectangle((0, 0), 1, 1, fc=color[k], ec="black", lw=0.4) for k in shown]
handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec="red", lw=1.0))
lf = plt.figure(figsize=(7.0, 0.4))
lf.legend(handles, [name[k] for k in shown] + ["wrong label"], loc="center", ncol=len(shown) + 1,
          frameon=False, fontsize=8, handlelength=1.0, handletextpad=0.5, columnspacing=1.0)
legend = os.path.join(PAPER, "figures", "example_legend.pdf")
lf.savefig(legend)
subprocess.run(["pdfcrop", "--margins", "1", os.path.basename(legend), os.path.basename(legend)],
               cwd=os.path.dirname(legend), check=True, capture_output=True)
print("wrote", ", ".join(os.path.basename(p) for p in paths + [legend]))

n_ok = int((yt == yp).sum())
bed_ok = bool(((yt == bed) & (yp == bed)).any())
with open(os.path.join(PAPER, "generated", "example_numbers.tex"), "w") as f:
    f.write("% Generated by scripts/make_example_figure.py. Do not edit.\n")
    f.write(f"\\newcommand{{\\exBoxes}}{{{len(yt)}}}\n\\newcommand{{\\exCorrect}}{{{n_ok}}}\n")
    f.write(f"\\newcommand{{\\exCandidates}}{{{len(cands)}}}\n")
    f.write(f"\\newcommand{{\\exBedFound}}{{{'yes' if bed_ok else 'no'}}}\n")
print(f"example: {n_ok} of {len(yt)} labels recovered; bed recovered: {bed_ok}")

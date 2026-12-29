"""Graphical abstract, drawn from the saved results. Usage: python3 graphical_abstract.py [output folder]"""

import json
import numpy as np, pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from paths import DATA, RESULTS, FIGURES as F

B = json.loads((RESULTS / "rank_bounds.json").read_text())["external"]
x = pd.read_csv(DATA / "external_cace_contributions_by_biopsy.csv")
x = x[x.model == "CACE primary"]
y = x.donor.str.contains("AA_").values
auc = lambda v: (v[y][:, None] > v[~y]).mean()
C, S = x.composition.values, x.state_total.values
INK, MUT, CO, ST, CB = "#1F2933", "#5B6670", "#B0388A", "#1B9E77", "#3E4C59"
mpl.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
W, H = 170, 85
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def t(x, y, s, fs=9, c=INK, w="normal", ha="center"):
    ax.text(x, y, s, fontsize=fs, color=c, fontweight=w, ha=ha, va="center", zorder=9)


def arrow(a, b, c):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>,head_width=3,head_length=5",
            lw=2,
            color=c,
            shrinkA=0,
            shrinkB=0,
            connectionstyle="arc3,rad=0",
        )
    )


def head(x, s):
    t(x, 78, s, 10.5, w="bold")


# evidence
t(21, 70, "Composition", 10, CO, "bold")
t(21, 41, "State", 10, ST, "bold")
for i, (n, c) in enumerate(((9, "#D9A679"), (6, "#3E4C59"), (3, "#B5505A"))):
    for j in range(n):
        ax.add_patch(Circle((8 + 3.2 * j, 64.5 - 4.2 * i), 1.35, fc=c, ec="white", lw=0.5))
sh = [
    [0.25, 0.6, 0.35, 0.8, 0.5, 0.3, 0.65],
    [0.7, 0.95, 0.8, 0.6, 0.9, 0.75, 0.5],
    [0.2, 0.35, 0.5, 0.25, 0.4, 0.6, 0.3],
]
for i, row in enumerate(sh):
    for j, a in enumerate(row):
        ax.add_patch(Rectangle((8 + 3.8 * j, 32.5 - 4 * i), 3.4, 3.6, fc=ST, alpha=a, lw=0))
arrow((37.5, 60), (46, 51), CO)
arrow((37.5, 33), (46, 44), ST)
ax.add_patch(Circle((49.5, 47.5), 4.2, fc="white", ec=INK, lw=1.6))
ax.plot([47.4, 51.6], [47.5] * 2, color=INK, lw=1.8)
ax.plot([49.5] * 2, [45.4, 49.6], color=INK, lw=1.8)
# influence
ax.plot([59.5] * 2, [22, 80], color="#D5DADE", lw=0.9)
head(86, "Influence on ranking")
k = 21 / B["composition_added"]["upper"]
for yy, key, c in ((60, "composition_added", CO), (33, "state_added", ST)):
    w = B[key]["upper"] * k
    ax.add_patch(Rectangle((86 - w, yy - 5), 2 * w, 10, fc=c, lw=0))
    t(86, yy - 9, f"±{B[key]['upper']:.3f}", 10.5, w="bold")
for yy in (60, 33):
    ax.plot([86] * 2, [yy - 6.5, yy + 6.5], color=INK, lw=0.9)
# information
ax.plot([112.5] * 2, [22, 80], color="#D5DADE", lw=0.9)
head(141, "External AUROC")
base, top = 30, 70
f = lambda v: base + (v - 0.5) / 0.3 * (top - base)
for xx, v, c, n in ((124, auc(C), CO, "Composition"), (142, auc(S), ST, "State"), (159, auc(C + S), CB, "Combined")):
    ax.add_patch(Rectangle((xx - 5, base), 10, f(v) - base, fc=c, lw=0))
    t(xx, f(v) + 3, f"{v:.2f}", 10.5, w="bold")
    t(xx, 26, n, 8.5)
ax.plot([117.5, 166], [base] * 2, color=INK, lw=0.9)
t(116.8, base, "0.5", 8, MUT, ha="right")
ax.add_patch(Rectangle((0, 0), W, 14, fc="#EEF1F3", lw=0))
t(W / 2, 7, "The dominant evidence need not be the evidence that transfers", 12, w="bold")
for e, d in (("pdf", None), ("svg", None), ("png", 600), ("tif", 600)):
    fig.savefig(
        F / f"graphical_abstract.{e}",
        dpi=d or 300,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if e == "tif" else {}),
    )

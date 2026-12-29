"""Figure 1: conceptual overview. Panel a is a schematic; panel b uses the true study design; no result is plotted.
Usage: python3 figure1.py [output folder]"""

import numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle, FancyBboxPatch
from matplotlib.path import Path as P
from paths import FIGURES as F

INK, MUT, LINE = "#1F2933", "#5B6670", "#C6CED5"
CO, ST, AA, HC = "#B0388A", "#1B9E77", "#D55E00", "#0072B2"
COT, STT = "#98276F", "#12795A"  # darker steps of the same hues, for text
TC, KC, EC, FB = "#3E4C59", "#D9A679", "#B5505A", "#9DB0BF"  # T cell, keratinocyte, endothelial, fibroblast
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
    }
)
W, H = 166, 112  # millimetres, drawn 1:1
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def t(x, y, s, fs=7, w="normal", c=INK, ha="left", va="center", **k):
    return ax.text(x, y, s, fontsize=fs, fontweight=w, color=c, ha=ha, va=va, zorder=20, **k)


def curve(pts, c, lw=1, z=3, fc="none", closed=False, **k):
    pts = np.array(pts, float)
    v, cd = [pts[0]], [P.MOVETO]
    n = len(pts)
    q = np.vstack([pts[-1] if closed else pts[0], pts, pts[:2] if closed else pts[-1:]])
    m = n if closed else n - 1
    for i in range(m):
        p0, p1, p2, p3 = q[i], q[i + 1], q[i + 2], q[min(i + 3, len(q) - 1)]
        v += [p1 + (p2 - p0) / 6, p2 - (p3 - p1) / 6, p2]
        cd += [P.CURVE4] * 3
    a = PathPatch(P(v, cd), fc=fc, ec=c, lw=lw, zorder=z, capstyle="round", joinstyle="round", **k)
    ax.add_patch(a)
    return a


def flow(x0, y0, x1, y1, c, lw=1.5, head=True):
    m = (x0 + x1) / 2
    path = P([(x0, y0), (m, y0), (m, y1), (x1, y1)], [P.MOVETO, P.CURVE4, P.CURVE4, P.CURVE4])
    ax.add_patch(
        FancyArrowPatch(
            path=path,
            arrowstyle="-|>,head_width=2.1,head_length=3.4" if head else "-",
            lw=lw,
            color=c,
            zorder=6,
            mutation_scale=1,
            joinstyle="miter",
            capstyle="butt",
        )
    )


def cell(x, y, c, r=0.95, z=8):
    ax.add_patch(Circle((x, y), r, fc=c, ec="white", lw=0.45, zorder=z))
    ax.add_patch(Circle((x + 0.12 * r, y - 0.05 * r), 0.4 * r, fc="white", alpha=0.45, ec="none", zorder=z + 0.1))


def panel(x, y, s, title):
    t(x, y, s, 9, "bold")
    t(x + 4.6, y, title, 7.8, "bold")


# ------------------------------------------------------------------ a, biopsy -> two kinds of evidence -> one logit
panel(1.5, 108.6, "a", "A biopsy carries two kinds of evidence, and CACE keeps them apart")
x0, x1, yt, yb = 4, 36, 99, 58  # tissue block
xs = np.linspace(x0, x1, 60)
top = yt + 0.55 * np.sin(xs * 0.75)
jn = yt - 5.4 + 0.95 * np.sin(xs * 1.35 + 0.6)
derm = Polygon(np.r_[np.c_[xs, jn], [[x1, yb], [x0, yb]]], fc="#FAF1EA", ec="none", zorder=1)
ax.add_patch(derm)
ax.add_patch(Polygon(np.r_[np.c_[xs, jn], [[x1, yb + 5.5], [x0, yb + 5.5]]], fc="#F8E9DE", ec="none", zorder=1.1))
ax.add_patch(Polygon(np.r_[np.c_[xs, top], np.c_[xs, jn][::-1]], fc="#E9C6A6", ec="none", zorder=2))
ax.plot(xs, top, color="#B98B63", lw=1.1, zorder=3)
ax.plot(xs, jn, color="#C99B74", lw=0.7, zorder=3)
rng = np.random.default_rng(7)
for x in np.arange(x0 + 1.3, x1 - 0.6, 2.05):  # keratinocyte nuclei
    if abs(x - 20) > 2.3:
        for d in (1.6, 3.5):
            ax.add_patch(
                Ellipse(
                    (x + 0.5 * (d > 2), np.interp(x, xs, top) - d),
                    1.0,
                    0.62,
                    fc="#B98B63",
                    ec="none",
                    alpha=0.75,
                    zorder=3,
                )
            )
for _ in range(34):  # collagen strokes
    x, y = rng.uniform(x0 + 1, x1 - 3.5), rng.uniform(yb + 1.5, yt - 8.5)
    if abs(x + 1 - 20) > 4.6:
        a = rng.uniform(-0.5, 0.5)
        curve([(x, y), (x + 1.2, y + a), (x + 2.5, y + 0.1)], "#E3CDBD", 0.6, 1.5)
curve(
    [
        (17.4, 96.5),
        (17.2, 86),
        (16.9, 76),
        (15.6, 69.5),
        (16.6, 65),
        (20, 63.6),
        (23.4, 65),
        (24.4, 69.5),
        (23.1, 76),
        (22.8, 86),
        (22.6, 96.5),
    ],
    "#C99B74",
    0.9,
    4,
    fc="#EFD3B9",
)  # follicle sheath
curve(
    [
        (18.7, 97),
        (18.5, 86),
        (18.2, 76),
        (17.6, 70),
        (18.6, 67.2),
        (20, 66.6),
        (21.4, 67.2),
        (22.4, 70),
        (21.8, 76),
        (21.5, 86),
        (21.3, 97),
    ],
    "none",
    0,
    5,
    fc="#DDB08A",
)
ax.add_patch(Polygon([(19.35, 70), (20.65, 70), (21.6, 104.4), (20.9, 104.6)], fc="#5A4032", ec="none", zorder=6))
ax.add_patch(Ellipse((20, 66.9), 2.7, 3.3, fc="#F6E2D2", ec="#C99B74", lw=0.6, zorder=6))
curve([(4, 74), (8, 76.4), (11, 74.2), (13.2, 71.6)], "#D98C93", 3.0, 3)
curve([(4, 74), (8, 76.4), (11, 74.2), (13.2, 71.6)], "#F3D4D7", 1.5, 3.1)  # vessel
for x, y in [
    (13.6, 67.4),
    (14.2, 64.6),
    (16.2, 62.3),
    (18.8, 61.3),
    (21.7, 61.5),
    (24.2, 62.8),
    (25.9, 65.2),
    (26.4, 68),
    (12.0, 65.2),
    (27.6, 63.6),
    (25.2, 60.2),
    (14.2, 61.0),
]:
    cell(x, y, TC, 1.05)
for x, y in [(5.6, 76.8), (9.2, 77.6)]:
    cell(x, y, EC, 0.9)
for x, y in [(30, 83.5), (32.5, 73.5), (8, 86)]:
    cell(x, y, FB, 0.9)
ax.plot([x0, x0, x1, x1], [yt - 0.2, yb, yb, yt - 0.2], color=LINE, lw=0.8, zorder=7)
t(20, 54.8, "Scalp biopsy", 7.4, "bold", ha="center")
t(20, 51.8, "dissociated and sequenced", 6.6, c=MUT, ha="center")

flow(37.2, 82, 49, 91, CO)
flow(37.2, 73, 49, 65, ST)
# composition: which cells
t(50.5, 103.4, "Composition", 7.8, "bold", COT)
t(50.5, 100.2, "which cells were recovered", 6.8, c=MUT)
for i, (n, c, l) in enumerate(
    [(9, KC, "Keratinocyte"), (6, TC, "T cell"), (4, FB, "Fibroblast"), (3, EC, "Endothelial")]
):
    y = 95.6 - i * 3.35
    t(66.6, y, l, 6.5, ha="right")
    for j in range(n):
        cell(69 + j * 2.35, y, c, 1.0)
# state: what they express
t(50.5, 77.4, "State", 7.8, "bold", STT)
t(50.5, 74.2, "what each cell type expresses", 6.8, c=MUT)
cm = mpl.colors.LinearSegmentedColormap.from_list("s", ["#EEF5F2", "#8CCBB7", "#00664F"])
val = np.array(
    [
        [0.35, 0.2, 0.55, 0.5, 0.1, 0.15, 0.3],
        [0.95, 0.5, 0.8, 0.75, 0.9, 0.7, 0.6],
        [0.45, 0.3, 0.6, 0.25, 0.1, 0.2, 0.35],
        [0.3, 0.4, 0.5, 0.3, 0.15, 0.1, 0.25],
    ]
)
for i, l in enumerate(["Keratinocyte", "T cell", "Fibroblast", "Endothelial"]):
    y = 69.6 - i * 3.35
    t(66.6, y, l, 6.5, ha="right")
    for j in range(7):
        ax.add_patch(Rectangle((68 + j * 3.05, y - 1.4), 2.8, 2.8, fc=cm(val[i, j]), ec="none", zorder=5))
t(78.6, 55.4, "7 immune gene modules", 6.6, c=MUT, ha="center")
# terms
flow(91.5, 90.5, 101, 90.5, CO)
flow(91.5, 64.6, 101, 64.6, ST)
t(102.5, 94.6, "Composition term $C$", 7.2, "bold", COT)
t(102.5, 91, "weighted log-ratios", 6.8)
t(102.5, 87.8, "of cell-type counts", 6.8)
t(102.5, 68.7, "State term $S$", 7.2, "bold", STT)
t(102.5, 65.1, "weighted module scores,", 6.8)
t(102.5, 61.9, "shrunk when cells are few", 6.8)
flow(129.5, 90, 140.6, 81.2, CO)
flow(133, 65, 140.6, 74.8, ST)
ax.add_patch(Circle((143, 78), 3.1, fc="white", ec=INK, lw=1.1, zorder=8))
t(143, 77.9, "+", 11, "bold", ha="center")
ax.add_patch(
    FancyArrowPatch(
        (146.3, 78),
        (150.2, 78),
        arrowstyle="-|>,head_width=2.1,head_length=3.4",
        mutation_scale=1,
        lw=1.5,
        color=INK,
        zorder=6,
        shrinkA=0,
        shrinkB=0,
    )
)
g = np.linspace(0, 1, 120)[:, None]
ax.imshow(
    g,
    extent=(151.5, 154.5, 65, 91),
    origin="lower",
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list("p", [HC, "#EEF1F3", AA]),
    zorder=4,
)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.plot([150.8, 155.2], [78, 78], color=INK, lw=1, zorder=6)
t(156, 89.6, "AA", 7, "bold", AA)
t(156, 78, "threshold", 6.5, c=MUT)
t(156, 66.6, "healthy", 7, "bold", HC)
t(153, 95.6, "Patient logit", 7.2, "bold", ha="center")
t(153, 60.6, r"$\eta=\beta_0+C+S$", 7.4, ha="center")
ax.plot([1.5, 164.5], [48.2, 48.2], color="#DFE4E8", lw=0.7)

# ------------------------------------------------------------------ b, study design (true numbers)
panel(1.5, 44, "b", "One frozen model, two independent cohorts")


def donors(x, y, n, c, r=1.12, dx=2.95, per=12, hollow=False):
    for i in range(n):
        ax.add_patch(
            Circle((x + (i % per) * dx, y - (i // per) * 3.1), r, fc="white" if hollow else c, ec=c, lw=0.8, zorder=5)
        )


t(4, 37.6, "Development", 7.2, "bold")
t(4, 34.5, "GSE212447, 7 donors", 6.6, c=MUT)
donors(5.4, 29.8, 4, AA)
t(18, 29.8, "4 AA", 6.8)
donors(5.4, 25.4, 3, HC)
t(18, 25.4, "3 healthy", 6.8)
t(4, 19.4, "Leave one donor out", 6.8)
for i in range(7):
    for j in range(7):
        ax.add_patch(
            Rectangle(
                (4 + j * 3.05, 16.2 - i * 1.75),
                2.75,
                1.45,
                fc=(AA if i < 4 else HC) if i == j else "#E1E6EA",
                ec="none",
                zorder=3,
            )
        )
ax.add_patch(Rectangle((27, 13.2), 1.35, 1.45, fc=AA, ec="none"))
ax.add_patch(Rectangle((28.35, 13.2), 1.35, 1.45, fc=HC, ec="none"))
t(30.6, 13.9, "held out", 6.5, c=MUT)
ax.add_patch(Rectangle((27, 9.8), 2.7, 1.45, fc="#E1E6EA", ec="none"))
t(30.6, 10.5, "training", 6.5, c=MUT)
ax.add_patch(
    FancyArrowPatch(
        (36.5, 27.6),
        (54, 27.6),
        arrowstyle="-|>,head_width=2.4,head_length=3.8",
        mutation_scale=1,
        lw=1.6,
        color=INK,
        shrinkA=0,
        shrinkB=0,
    )
)
ax.add_patch(Rectangle((43.9, 25.4), 1.0, 4.4, fc="white", ec="none", zorder=4))
ax.plot([43.9, 43.9], [25.2, 30], color=INK, lw=1.2, zorder=5)
ax.plot([44.9, 44.9], [25.2, 30], color=INK, lw=1.2, zorder=5)
t(44.6, 33.2, "freeze", 7, "bold", ha="center")
t(44.6, 22.4, "weights, modules,", 6.5, c=MUT, ha="center")
t(44.6, 19.5, "threshold", 6.5, c=MUT, ha="center")
t(57, 37.6, "External", 7.2, "bold")
t(57, 34.5, "GSE316832, 23 donors", 6.6, c=MUT)
donors(58.4, 29.8, 12, AA, dx=2.55, r=1.02)
t(57, 26.4, "12 lesional AA", 6.8)
donors(58.4, 22.4, 11, HC, dx=2.55, r=1.02)
t(57, 19, "11 healthy", 6.8)
donors(58.4, 15, 7, AA, dx=2.55, r=1.02, hollow=True)
t(57, 11.6, "7 non-lesional AA (secondary)", 6.8)

# ------------------------------------------------------------------ c, audit plane (schematic regions)
panel(94, 44, "c", "Each case–control pair shows which term decided")
X, Y, s = 101, 6.4, 32
m = s / 2
cx, cy = X + m, Y + m
pc, ps, ag, dis = "#EBC9DF", "#C5E6DA", "#EEF1F3", "#EEF1F3"
ax.add_patch(Rectangle((cx, cy), m, m, fc=ag, ec="none"))
ax.add_patch(Rectangle((X, Y), m, m, fc=dis, ec="none"))
ax.add_patch(Polygon([(cx, cy), (cx, Y), (X + s, Y)], fc=pc, ec="none"))
ax.add_patch(Polygon([(cx, cy), (X + s, cy), (X + s, Y)], fc=ps, ec="none"))
ax.add_patch(Polygon([(cx, cy), (cx, Y + s), (X, Y + s)], fc=pc, ec="none"))
ax.add_patch(Polygon([(cx, cy), (X, cy), (X, Y + s)], fc=ps, ec="none"))
ax.plot([X, X + s], [cy, cy], color="white", lw=1.4)
ax.plot([cx, cx], [Y, Y + s], color="white", lw=1.4)
ax.plot([X, X + s], [Y + s, Y], color=INK, lw=1.2)
t(cx + m / 2, cy + m / 2, "terms agree,\ncorrect", 6.6, ha="center")
t(X + m / 2, Y + m / 2, "terms agree,\nwrong", 6.6, ha="center")
ax.add_patch(
    FancyArrowPatch(
        (X, Y - 1.1),
        (X + s, Y - 1.1),
        arrowstyle="-|>,head_width=1.5,head_length=2.4",
        mutation_scale=1,
        lw=0.8,
        color=ST,
        shrinkA=0,
        shrinkB=0,
    )
)
ax.add_patch(
    FancyArrowPatch(
        (X - 1.1, Y),
        (X - 1.1, Y + s),
        arrowstyle="-|>,head_width=1.5,head_length=2.4",
        mutation_scale=1,
        lw=0.8,
        color=CO,
        shrinkA=0,
        shrinkB=0,
    )
)
t(cx, Y - 4, r"state margin $\Delta S$", 6.8, c=STT, ha="center")
t(X - 3.6, cy, r"composition margin $\Delta C$", 6.8, c=COT, ha="center", rotation=90)
for y, c, h, d in [
    (35, ag, "Agreement", "same order from both terms"),
    (26.8, pc, "Conflict, composition decides", "larger margin is $\\Delta C$"),
    (18.6, ps, "Conflict, state decides", "larger margin is $\\Delta S$"),
]:
    ax.add_patch(Rectangle((136, y - 1.25), 2.5, 2.5, fc=c, ec=LINE if c == ag else "none", lw=0.6))
    t(139.6, y, h.split(", ")[0], 6.9, "bold")
    if ", " in h:
        t(139.6, y - 3.1, h.split(", ")[1], 6.7)
    else:
        t(139.6, y - 3.1, "sizes do not matter", 6.7)
ax.plot([135.6, 138.9], [11, 8.6], color=INK, lw=1.2)
t(139.6, 9.8, "pair order changes here", 6.7)
for e in ("pdf", "svg", "png"):
    fig.savefig(F / f"fig1_overview.{e}", dpi=400)

"""Draw the README overview: AUROC of composition, state and their combination under transfer and under retraining.
Run derive_experiments.py first. Usage: python3 overview_figure.py [output folder]"""

import json

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from paths import DATA, FIGURES, RESULTS

COMPOSITION, STATE, INK, MUTED, GRID = "#B0388A", "#1B9E77", "#1F2933", "#5B6670", "#E3E7EA"
ROWS = [
    ("Composition only", "A1_composition", COMPOSITION),
    ("State only", "A2_state", STATE),
    ("CACE (both terms)", "CACE", INK),
]
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
)

frozen = pd.read_csv(DATA / "consolidated_metrics.csv").query("protocol == 'frozen_external'").set_index("model")
within = json.loads((RESULTS / "experiments.json").read_text())["within_GSE316832"]
panels = [
    (
        "Trained on GSE212447, applied to GSE316832",
        [frozen.loc[m, ["AUROC", "AUROC_CI_lo", "AUROC_CI_hi"]].tolist() for _, m, _ in ROWS],
    ),
    (
        "Retrained within GSE316832, leave-pair-out",
        [[within[k]["AUROC"], *within[k]["CI95"]] for k in ("Composition only", "State only", "CACE")],
    ),
]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.35), sharey=True, layout="constrained")
for ax, (title, values) in zip(axes, panels):
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for y, ((_, _, color), (auc, low, high)) in enumerate(zip(ROWS, values)):
        ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(auc, y, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(auc, y - 0.24, f"{auc:.3f}", ha="center", va="bottom", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    ax.set(
        xlim=(0.1, 1),
        ylim=(2.5, -0.65),
        yticks=range(3),
        yticklabels=[r[0] for r in ROWS],
        xlabel="AUROC (95% donor-bootstrap interval)",
    )
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
for extension in ("pdf", "svg", "png"):
    metadata = {"Software": None} if extension == "png" else {}
    fig.savefig(FIGURES / f"overview.{extension}", dpi=200, facecolor="white", metadata=metadata)

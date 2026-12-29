"""Generate Figures 2-6 and S1-S10 from data/ and <output>/results/ (Figure 1: figure1.py).
Run the derive_*.py scripts first. Figures are drawn at the printed text width (6.54 in) and are not rescaled.
Usage: python3 make_figures.py [output folder]   ->  <output>/figures/*.pdf, *.svg (vector), *.png (400 dpi)"""

import json
import numpy as np, pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from paths import DATA as E, RESULTS as R, FIGURES as F

J, K = json.loads((R / "derived_statistics.json").read_text()), json.loads((R / "transfer_controls.json").read_text())
RB = json.loads((R / "rank_bounds.json").read_text())
AA, HC, CO, ST = "#D55E00", "#0072B2", "#B0388A", "#1B9E77"  # validated for colour-vision deficiency, all pairs
INK, MUT, GRD, GREY = "#1F2933", "#5B6670", "#E3E7EA", "#A9B4BD"
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 7,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 7,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUT,
        "ytick.color": MUT,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.titlepad": 7,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "axes.unicode_minus": True,
    }
)
W, S = 6.54, 6.7  # text width (in), smallest text (pt)
SHORT = {
    "CACE primary": "CACE",
    "A1 composition only (interpretation)": "A1",
    "A2 state only (interpretation)": "A2",
    "A3 no reliability weighting": "A3",
    "B1 cell-level XGBoost": "B1",
    "B4 cell-type pseudobulk + LR": "B4",
    "F2 concatenation + nested C": "F2",
    "B6 Deep Sets (mean of 5 seeds)": "B6",
}
CONS = {
    "CACE": "CACE",
    "A1_composition": "A1",
    "A2_state": "A2",
    "A3_no_reliability": "A3",
    "B1_XGBoost": "B1",
    "B4_pseudobulk": "B4",
    "F2_concat": "F2",
    "B6_DeepSets": "B6",
}
NAME = {
    "CACE": "CACE",
    "A3": "CACE, hard gate",
    "A1": "Composition only",
    "A2": "State only",
    "B1": "Cell-level XGBoost",
    "B4": "Pseudobulk logistic",
    "F2": "Composition + pseudobulk",
    "B6": "Deep Sets",
}
ORDER = list(NAME)
YM = np.array([7.5, 6.5, 5.5, 4.5, 3, 2, 1, 0])
TYPE = {
    "T_cell": "T cell",
    "Keratinocyte": "Keratinocyte",
    "Endothelial": "Endothelial",
    "Fibroblast": "Fibroblast",
    "Smooth_muscle_Pericyte": "SMC / pericyte",
    "Melanocyte": "Melanocyte",
    "Macrophage_Monocyte": "Macrophage / mono.",
    "Dendritic_Langerhans": "Dendritic / LC",
    "B_Plasma": "B / plasma",
    "NK_cell": "NK cell",
}
MOD = {
    "IFNG_response": "IFN-γ",
    "IFNA_response": "IFN-α",
    "MHC_I": "MHC I",
    "MHC_II": "MHC II",
    "Cytotoxic": "Cytotoxic",
    "T_activation": "T activation",
    "JAK_STAT": "JAK/STAT",
}
col = lambda m: {"A1": CO, "A2": ST}.get(m, INK)
mn = lambda s: s.replace("-", "−")


def new(h, **k):
    return plt.figure(
        figsize=(W, h),
        layout=mpl.layout_engine.ConstrainedLayoutEngine(
            w_pad=0.04, h_pad=0.05, wspace=k.get("ws", 0.05), hspace=k.get("hs", 0.06)
        ),
    )


def ttl(ax, l, s):
    ax.set_title(f"$\\bf{{{l}}}$   {s}")


def save(fig, n):
    for e in ("pdf", "svg", "png"):
        fig.savefig(F / f"{n}.{e}", dpi=400)
    plt.close(fig)


def dot(ax, x, y, c, hollow=False, s=24, z=4, m="o"):
    ax.scatter(
        x,
        y,
        s=s,
        marker=m,
        facecolor="white" if hollow else c,
        edgecolor=c if hollow else "white",
        linewidth=1.1 if hollow else 0.6,
        zorder=z,
    )


def ref(ax, v, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(v, color=MUT, lw=0.8, ls=(0, (4, 3)), zorder=1)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRD, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def rows(ax, y, names):
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)


def mk(c=INK, hollow=False, m="o", line=False, **k):
    return Line2D(
        [],
        [],
        marker=m,
        ls="-" if line else "",
        color=c,
        mfc="white" if hollow else c,
        mec=c if hollow else "white",
        ms=k.get("ms", 5),
        lw=k.get("lw", 1.3),
    )


def bar(c):
    return Rectangle((0, 0), 1, 1, fc=c)


def under(ax, h, l, **k):
    ax.legend(
        h,
        l,
        loc="upper left",
        bbox_to_anchor=k.pop("at", (0, -0.2)),
        handletextpad=0.4,
        columnspacing=1.1,
        borderaxespad=0,
        borderpad=0,
        **k,
    )


cons = pd.read_csv(E / "consolidated_metrics.csv")
cons["m"] = cons.model.map(CONS)


def met(prot, m):
    return cons[(cons.protocol == prot) & (cons.m == m)].iloc[0]


DS = {
    a: g.pivot(index="setting", columns="metric", values="value").astype(float)
    for a, g in pd.read_csv(E / "development_summary.csv").groupby("analysis")
}
DEVABL = {m: tuple(DS["ablation"].loc[m, ["AUROC", "Brier"]]) for m in ("A1", "A2", "A3")}
con = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
con["m"] = con.model.map(SHORT)
con["y"] = con.donor.str.contains("AA_").astype(int)
ex = con[con.m == "CACE"].reset_index(drop=True)
dec = pd.read_csv(E / "cace_decomposition_saved.csv")
dv = dec[dec.cohort == "dev"].reset_index(drop=True)
dv["donor"] = pd.read_csv(
    E / "development_heldout_probabilities.csv"
).donor  # same row order; tests/ checks that the probabilities agree
ce = pd.read_csv(E / "composition_effects.csv")
P5 = {k: g.set_index("cell_type") for k, g in ce.groupby("contrast")}
KD, KE = "disease effect in development (AA - CTRL)", "disease effect in GSE316832 (AA - CTRL)"
KA, KC = "cohort effect in AA (ext - dev)", "cohort effect in controls (ext - dev)"
mo = pd.read_csv(E / "module_effects.csv").dropna(subset=["g_dev", "g_ext"])
T6 = ["T_cell", "Melanocyte", "Fibroblast", "Endothelial", "Smooth_muscle_Pericyte", "Keratinocyte"]


def fig2():
    fig = new(4.75, hs=0.1)
    g = fig.add_gridspec(2, 1, height_ratios=[1.12, 1])
    a, b = g[0].subgridspec(1, 2, width_ratios=[1.15, 1]), g[1].subgridspec(1, 3, width_ratios=[1.35, 0.8, 0.8])
    ax = fig.add_subplot(a[0])
    d = dv.iloc[[3, 0, 1, 2, 4, 6, 5]].reset_index(drop=True)
    y = np.arange(7)[::-1].astype(float)
    y[4:] -= 0.45
    ax.barh(y + 0.17, d.composition, 0.3, color=CO, zorder=3)
    ax.barh(y - 0.17, d.state_total, 0.3, color=ST, zorder=3)
    ax.axvline(0, color=MUT, lw=0.7)
    for i, r in d.iterrows():
        dot(ax, r.logit, y[i], INK, m="D", s=17)
        ax.text(5.6, y[i], f"{1/(1+np.exp(-r.logit)):.2f}", ha="center", va="center", fontsize=S)
    ax.text(5.6, 6.62, "$p$(AA)", ha="center", va="bottom", fontsize=S, color=MUT)
    rows(ax, y, [f"{'AA' if i < 4 else 'HC'} {j}" for i, j in zip(range(7), [1, 2, 3, 4, 1, 2, 3])])
    ax.set_xlim(-4.3, 6.3)
    ax.set_ylim(-0.95, 7.1)
    ax.set_xticks([-4, -2, 0, 2, 4])
    grid(ax)
    ax.set_xlabel("Contribution to held-out logit")
    ttl(ax, "a", "Evidence in held-out donors")
    under(ax, [bar(CO), bar(ST), mk(m="D", ms=4.5)], ["Composition", "State", "Full logit"], ncol=3, handlelength=1.1)
    ax = fig.add_subplot(a[1])
    ab = pd.concat([DS["main_comparison"], DS["ablation"]])
    V = [
        (n, *ab.loc[k, ["AUROC", "Brier"]], c)
        for n, k, c in [
            ("CACE", "CACE", INK),
            ("Composition only", "A1", CO),
            ("State only", "A2", ST),
            ("Hard gate", "A3", INK),
            ("Single penalty", "A4", INK),
            ("Hard gate, single penalty", "A5", INK),
            ("Unassigned as a type", "A6", INK),
        ]
    ]
    yy = np.arange(7)[::-1]
    for (n, u, v, c), q in zip(V, yy):
        ax.plot([0, v], [q, q], color=c, lw=1.6, zorder=2)
        dot(ax, v, q, c, s=30)
        ax.text(0.232, q, f"{round(u*12)}/12", ha="center", va="center", fontsize=S)
    ax.text(0.232, 6.55, "ordered pairs", ha="center", va="bottom", fontsize=S, color=MUT)
    rows(ax, yy, [v[0] for v in V])
    ax.set_xlim(0, 0.265)
    ax.set_xticks([0, 0.1, 0.2])
    ax.set_ylim(-0.6, 7)
    grid(ax)
    ax.set_xlabel("Brier score")
    ttl(ax, "b", "Component ablations")
    ax = fig.add_subplot(b[0])
    iv = DS["composition_intervention"]
    V = [
        (n, *iv.loc[k, ["direct_delta_logit", "resampled_net_delta_logit"]])
        for n, k in [
            ("T cells halved", "T_cells_x0.5"),
            ("T cells doubled", "T_cells_x2"),
            ("Healthy, given AA\ncomposition", "controls_given_AA_composition"),
            ("AA, given healthy\ncomposition", "AA_given_control_composition"),
        ]
    ]
    for i, (n, u, v) in enumerate(V):
        q = 3 - i
        ax.barh(q + 0.17, u, 0.3, color=CO, zorder=3)
        ax.barh(q - 0.17, v, 0.3, color="#E3B5D2", zorder=3)
        ax.text(max(u, 0) + 0.15, q, mn(f"{u:+.2f}"), va="center", fontsize=S)
    ax.axvline(0, color=MUT, lw=0.7)
    rows(ax, [3, 2, 1, 0], [s[0] for s in V])
    ax.set_xlim(-3.1, 5)
    grid(ax)
    ax.set_xlabel("Mean change in held-out logit")
    ttl(ax, "c", "Composition interventions")
    under(ax, [bar(CO), bar("#E3B5D2")], ["Direct", "Cells resampled"], ncol=2, handlelength=1.1, at=(0, -0.24))
    X, T = [0, 1, 2, 3], ["500", "1,000", "1,500", "all"]
    ax = fig.add_subplot(b[1])
    cp = DS["cells_per_biopsy"].loc[["500", "1000", "1500", "all"]]
    m, sd = list(cp.AUROC_mean), list(cp.AUROC_sd)
    ax.errorbar(X, m, sd, color=INK, lw=1.4, elinewidth=0.9, zorder=3)
    dot(ax, X, m, INK, s=28)
    ax.set_xticks(X, T)
    ax.set_ylim(0.5, 1.03)
    ax.set_xlim(-0.3, 3.3)
    grid(ax, "y")
    ax.set_ylabel("AUROC (mean ± SD, 5 seeds)")
    ax.set_xlabel("Cells per biopsy, at most")
    ttl(ax, "d", "Sampling depth")
    ax = fig.add_subplot(b[2])
    m = list(cp.mean_donor_sd_p)
    ax.plot(X, m, color=INK, lw=1.4, zorder=2)
    dot(ax, X, m, INK, s=28)
    for u, v, n in zip(X[:3], m, cp.donors_with_class_flip.astype(int)):
        ax.text(u + 0.2, v + 0.003, f"{n} flip" + ("s" if n != 1 else ""), fontsize=S)
    ax.set_xticks(X, T)
    ax.set_ylim(-0.005, 0.122)
    ax.set_xlim(-0.3, 3.3)
    grid(ax, "y")
    ax.set_ylabel("SD of $p$(AA) between seeds")
    ax.set_xlabel("Cells per biopsy, at most")
    ttl(ax, "e", "Score stability")
    save(fig, "fig2_development")


def fig3():
    fig = new(2.85)
    axs = fig.subplots(1, 3, width_ratios=[1.12, 1, 1])
    pr = pd.read_csv(R / "probability_location_analysis.csv").set_index("model")
    for ax, k, j, rv, xt, name in [
        (axs[0], "AUROC", 0, 0.5, 1.13, "Ranking"),
        (axs[1], "Brier", 1, 0.25, 0.62, "Probability error"),
    ]:
        for m, q in zip(ORDER, YM):
            r = met("frozen_external", m)
            d = DEVABL[m][j] if m in DEVABL else met("development_LODO", m)[k]
            c = col(m)
            ax.plot([r[k + "_CI_lo"], r[k + "_CI_hi"]], [q, q], color=c, lw=1.5, zorder=2, solid_capstyle="round")
            dot(ax, r[k], q, c, s=30)
            dot(ax, d, q, c, True, s=22)
            ax.text(xt, q, f"{r.AUROC if not j else pr.E_over_O[m]:.2f}", ha="center", va="center", fontsize=S)
        ref(ax, rv)
        ax.text(xt, 8.15, "external" if not j else "E/O", ha="center", fontsize=S, color=MUT)
        ttl(ax, "ab"[j], name)
    rows(axs[0], YM, [NAME[m] for m in ORDER])
    axs[0].set_xlim(0.22, 1.24)
    axs[0].set_xticks([0.25, 0.5, 0.75, 1], ["0.25", "0.5", "0.75", "1"])
    axs[0].set_xlabel("AUROC")
    axs[1].set_xlim(0, 0.67)
    axs[1].set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
    axs[1].set_xlabel("Brier score")
    ax = axs[2]
    for m, q in zip(ORDER, YM):
        a, b, c = pr.brier[m], pr.brier_shifted_loo[m], col(m)
        ax.plot([a, b], [q, q], color=c, lw=1.3, zorder=2)
        dot(ax, a, q, c, s=30)
        dot(ax, b, q, c, True, m="s", s=22)
    ref(ax, 0.25)
    ax.set_xlim(0.19, 0.53)
    ax.set_xticks([0.25, 0.35, 0.45], ["0.25", "0.35", "0.45"])
    ax.set_xlabel("External Brier score")
    ttl(ax, "c", "Location error removed")
    for a in axs:
        a.set_ylim(-0.6, 8.75)
        grid(a)
        a.tick_params(axis="y", length=0)
    for a in axs[1:]:
        a.set_yticks(YM, [])
    fig.legend(
        [
            mk(hollow=True),
            mk(line=True, ms=6),
            mk(hollow=True, m="s"),
            Line2D([], [], color=MUT, lw=0.8, ls=(0, (4, 3))),
        ],
        ["Development, held-out donors", "External, 95% CI", "External after logit shift", "Uninformative reference"],
        loc="outside lower center",
        ncol=4,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    save(fig, "fig3_transfer")


def fig4():
    fig = new(7.0, hs=0.09)
    g = fig.add_gridspec(3, 1, height_ratios=[0.52, 1.25, 1])
    a, b, c3 = (
        g[1].subgridspec(1, 3, width_ratios=[1.02, 1, 1]),
        g[2].subgridspec(1, 2, width_ratios=[1.1, 1]),
        g[0].subgridspec(1, 1),
    )
    ax = fig.add_subplot(a[0])
    d = ex.sort_values(["y", "logit"]).reset_index(drop=True)
    q = np.arange(23) + d.y.values * 1.0
    for i, r in d.iterrows():
        c = AA if r.y else HC
        u = r.intercept + r.state_total
        ax.plot([u, r.logit], [q[i]] * 2, color="#E3B5D2", lw=1.6, zorder=2)
        dot(ax, u, q[i], c, True, s=13)
        dot(ax, r.logit, q[i], c, s=17)
    ref(ax, 0)
    ax.set_yticks([5, 17.5], ["Healthy", "AA"], rotation=90, va="center")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-1, 24.5)
    ax.set_xlim(-9.2, 1.6)
    ax.set_xticks([-8, -4, 0])
    grid(ax)
    ax.set_xlabel("External logit")
    ttl(ax, "b", "Every donor is displaced")
    under(ax, [mk(hollow=True, ms=4), mk()], ["Without composition", "Full logit"], ncol=1, at=(0, -0.17))
    ax.text(0, -0.36, " ", transform=ax.transAxes)
    for j, (d, n, s) in enumerate([(dv, "Development, 12 pairs", 24), (ex, "External, 132 pairs", 13)]):
        ax = fig.add_subplot(a[1 + j])
        f = lambda v: (v[d.y == 1].values[:, None] - v[d.y == 0].values[None]).ravel()
        u, v = f(d.state_total), f(d.composition)
        ok = u + v > 0
        ag = (u > 0) == (v > 0)
        cd = ~ag & (abs(v) > abs(u))
        sd = ~ag & ~cd
        ax.axhline(0, color=MUT, lw=0.6, zorder=1)
        ax.axvline(0, color=MUT, lw=0.6, zorder=1)
        ax.plot([-9, 9], [9, -9], color=INK, lw=0.9, zorder=2)
        for k, c, z in ((ag, "#8D9AA5", 3), (cd, CO, 4), (sd, ST, 5)):
            ax.scatter(u[k & ok], v[k & ok], s=s, c=c, ec="white", lw=0.4, zorder=z)
            ax.scatter(u[k & ~ok], v[k & ~ok], s=s * 0.8, facecolor="white", ec=c, lw=0.9, zorder=z)
        ax.set_xlim(-1.1, 2.7)
        ax.set_ylim(-8.6, 8.6)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_xlabel("State margin $\\Delta S$")
        ttl(ax, "cd"[j], n)
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Composition margin $\\Delta C$")
            under(
                ax,
                [bar("#8D9AA5"), bar(CO), bar(ST), mk(ms=4.6), mk(hollow=True, ms=4.2)],
                [
                    "Terms agree",
                    "Conflict, composition decides",
                    "Conflict, state decides",
                    "Pair ordered correctly",
                    "Pair ordered wrongly",
                ],
                ncol=2,
                handlelength=1,
                at=(0, -0.17),
            )
            ax.get_legend().set_in_layout(False)
    ax = fig.add_subplot(b[0])
    V = [
        ("conflict_share", "Pairs in conflict"),
        ("comp_share", "Conflicts decided\nby composition"),
        ("state", "Correct by state"),
        ("full", "Correct by full model"),
    ]
    for i, (k, n) in enumerate(V):
        for nl, dy, c in (("null_composition", 0.15, "#B9C3CB"), ("null_label", -0.15, "#DCE2E6")):
            r = K[nl][k]
            if r["hi"] > r["lo"]:
                ax.barh(3 - i + dy, 100 * (r["hi"] - r["lo"]), 0.24, left=100 * r["lo"], color=c, zorder=2)
                ax.plot([100 * r["median"]] * 2, [3 - i + dy - 0.12, 3 - i + dy + 0.12], color=MUT, lw=1.2, zorder=3)
        o = 100 * K["null_label"][k]["observed"]
        ax.scatter(o, 3 - i, s=34, c=INK, ec="white", lw=0.7, zorder=5)
        ax.text(107, 3 - i, f"{o:.0f}%", fontsize=S, va="center", ha="center")
    rows(ax, [3, 2, 1, 0], [v[1] for v in V])
    ax.set_xlim(20, 113)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_ylim(-0.5, 3.5)
    grid(ax)
    ax.set_xlabel("Share of pairs, or of conflicts (%)")
    ttl(ax, "e", "External audit and reference distributions")
    under(
        ax,
        [mk(ms=6), bar("#B9C3CB"), bar("#DCE2E6")],
        ["Observed", "Composition reassigned", "Diagnosis permuted"],
        ncol=3,
        handlelength=1,
        at=(-0.3, -0.23),
    )
    ax = fig.add_subplot(b[1])
    p = pd.read_csv(R / "amplitude_path.csv")
    ax.fill_between(p.ratio, p.lo, p.hi, color=CO, alpha=0.13, lw=0)
    ax.plot(p.ratio, p.auroc, color=CO, lw=1.7)
    ax.set_xscale("log")
    ref(ax, 0.5, "y")
    ax.axhline(98 / 132, color=ST, lw=1.1)
    ax.text(11.6, 0.757, "state term alone", ha="right", fontsize=S)
    for k, n, dy, ha in (
        ("equal", "equal\n0.69", -0.03, "right"),
        ("development", "development\n0.56", -0.055, "center"),
        ("external", "external\n0.55", -0.055, "center"),
    ):
        r = K["amplitude"][k]
        dot(ax, r["ratio"], r["auroc"], INK, s=32, z=6)
        ax.text(
            r["ratio"] * (0.86 if ha == "right" else 1),
            r["auroc"] + dy - (0.03 if ha == "center" else 0),
            n,
            ha=ha,
            va="top",
            fontsize=S,
        )
    ax.set_xlim(0.1, 12)
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_ylim(0.25, 1)
    grid(ax, "y")
    ax.set_xlabel("Amplitude ratio, SD($C$) / SD($S$)")
    ax.set_ylabel("External AUROC")
    ttl(ax, "f", "Retrospective rescaling of state")
    ax = fig.add_subplot(c3[0])
    for q, (k, c, n) in enumerate(
        [("composition_added", CO, "Composition added to state"), ("state_added", ST, "State added to composition")]
    ):
        v = RB["external"][k]
        ax.barh(q, v["upper"] - v["lower"], 0.5, left=v["lower"], color=c, alpha=0.25, lw=0, zorder=2)
        u, w = v["central95"]
        ax.barh(q, w - u, 0.5, left=u, color=c, alpha=0.55, lw=0, zorder=3)
        dot(ax, v["observed"], q, INK, s=32, z=5)
        ax.text(v["upper"] + 0.012, q, mn(f"±{v['upper']:.3f}"), va="center", fontsize=S)
    ax.axvline(0, color=MUT, lw=0.7, zorder=4)
    rows(ax, [0, 1], ["Composition added\nto state", "State added\nto composition"])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(-0.68, 0.74)
    ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    grid(ax)
    ax.set_xlabel("Change in external AUROC")
    ttl(ax, "a", "Rank influence over all allocations of diagnosis")
    ax.legend(
        [bar("#D5DADE"), bar("#8D9AA5"), mk(ms=5.5)],
        ["Attainable range", "Central 95%", "Actual diagnoses"],
        loc="upper right",
        handlelength=1.1,
        handletextpad=0.4,
        borderaxespad=0,
        bbox_to_anchor=(1, 1.02),
    )
    save(fig, "fig4_audit")


def fig5():
    fig = new(5.9, hs=0.1)
    g = fig.add_gridspec(2, 1, height_ratios=[1.12, 1])
    a, b = g[0].subgridspec(1, 3, width_ratios=[1, 1, 1.12]), g[1].subgridspec(1, 3, width_ratios=[1.15, 0.9, 1.05])
    T = list(P5[KA].mean_B.sort_values(ascending=False).index)
    y = np.arange(10)[::-1]
    for j, (k, c, n) in enumerate([(KC, HC, "Healthy donors"), (KA, AA, "Donors with AA")]):
        ax = fig.add_subplot(a[j])
        d = P5[k].loc[T]
        for q, (u, v, qv) in zip(y, d[["mean_B", "mean_A", "q_BH"]].values * [100, 100, 1]):
            ax.plot([u, v], [q, q], color=c, lw=1.4 if qv < 0.05 else 0.8, alpha=1 if qv < 0.05 else 0.5, zorder=2)
            dot(ax, u, q, c, True, s=19)
            dot(ax, v, q, c, s=23)
            if qv < 0.05:
                ax.text(170, q - 0.12, "*", ha="center", va="center", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(0.012, 260)
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.minorticks_off()
        rows(ax, y, [TYPE[t] for t in T] if j == 0 else [])
        grid(ax)
        ax.set_xlabel("Mean share of cells (%)")
        ttl(ax, "ab"[j], n)
        if j == 0:
            under(ax, [mk(hollow=True), mk()], ["Development", "External"], ncol=2, at=(0, -0.17))
    ax = fig.add_subplot(a[2])
    u, v = P5[KD].g_CLR[T], P5[KE].g_CLR[T]
    ax.axhline(0, color=MUT, lw=0.6)
    ax.axvline(0, color=MUT, lw=0.6)
    ax.plot([-3, 3], [-3, 3], color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    dot(ax, u, v, INK, s=26)
    off = {
        "T_cell": (5, 4, "left"),
        "Keratinocyte": (4, -8, "left"),
        "Endothelial": (5, 3, "left"),
        "Fibroblast": (5, 3, "left"),
        "NK_cell": (5, -8, "left"),
        "B_Plasma": (5, 3, "left"),
        "Melanocyte": (-5, -8, "right"),
        "Smooth_muscle_Pericyte": (5, 3, "left"),
        "Macrophage_Monocyte": (5, -1, "left"),
        "Dendritic_Langerhans": (5, 3, "left"),
    }
    off.update(OFF5)
    for t in T:
        dx, dy, ha = off[t]
        ax.annotate(TYPE[t], (u[t], v[t]), xytext=(dx, dy), textcoords="offset points", fontsize=S - 0.2, ha=ha)
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("AA effect in development ($g$, log-ratio)")
    ax.set_ylabel("AA effect in external data", labelpad=1)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-1, 0, 1])
    ttl(ax, "c", "AA effects are attenuated")
    ax = fig.add_subplot(b[0])
    L = 9.5
    for q, t in zip(y, T):
        for k, c, dy, m in ((KC, HC, 0.17, "o"), (KA, AA, -0.17, "D")):
            r = P5[k].loc[t]
            lo, hi = max(r.g_ci_lo, -L), min(r.g_ci_hi, L)
            ax.plot([lo, hi], [q + dy] * 2, color=c, lw=1, alpha=0.55, zorder=2)
            dot(ax, r.hedges_g, q + dy, c, s=17, m=m)
            if r.g_ci_lo < -L:
                ax.scatter(-L, q + dy, marker="<", s=9, c=c, lw=0, zorder=3)
            if r.g_ci_hi > L:
                ax.scatter(L, q + dy, marker=">", s=9, c=c, lw=0, zorder=3)
    ax.axvline(0, color=MUT, lw=0.7)
    rows(ax, y, [TYPE[t] for t in T])
    ax.set_xlim(-L - 0.4, L + 0.4)
    ax.set_xticks([-8, -4, 0, 4, 8])
    grid(ax)
    ax.set_xlabel("External − development ($g$, share of cells)")
    ttl(ax, "d", "Cohort effects")
    under(
        ax, [mk(HC, line=True, lw=1), mk(AA, m="D", ms=4.4, line=True, lw=1)], ["Healthy", "AA"], ncol=2, at=(0, -0.2)
    )
    ad = pd.read_csv(E / "aitchison_distance_to_dev_controls.csv")
    ax = fig.add_subplot(b[1])
    rng = np.random.default_rng(2)
    for i, (c_, y_) in enumerate([("dev", 0), ("dev", 1), ("ext", 0), ("ext", 1)]):
        v = ad[(ad.cohort == c_) & (ad.y == y_)].aitchison_from_dev_controls.values
        c = AA if y_ else HC
        dot(ax, i + rng.uniform(-0.13, 0.13, len(v)), v, c, c_ == "dev", s=20, z=3)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=1.5, zorder=4)
    ax.set_xticks(range(4), ["HC\ndev.", "AA\ndev.", "HC\next.", "AA\next."])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 7)
    grid(ax, "y")
    ax.set_ylabel("Distance to development controls")
    ttl(ax, "e", "Displacement")
    ax = fig.add_subplot(b[2])
    d = pd.read_csv(R / "displacement_vs_evidence.csv")
    for y_, c in [(0, HC), (1, AA)]:
        s = d[d.y == y_]
        dot(ax, s.aitchison_from_dev_controls, s.composition, c, s=24, z=3)
        dot(ax, s.aitchison_from_dev_controls, s.state_total, c, True, m="s", s=16, z=3)
    ax.axhline(0, color=MUT, lw=0.7)
    u, v = J["aitchison_vs_comp"][0], J["aitchison_vs_state"][0]
    ax.text(6.5, -2.4, mn(f"composition\n$\\rho$ = {u:.2f}"), ha="right", va="top", fontsize=S)
    ax.text(6.5, 0.75, f"state, $\\rho$ = {v:.2f}", ha="right", fontsize=S)
    ax.set_ylim(-9.5, 1.7)
    ax.set_xlim(2, 6.6)
    grid(ax, "y")
    ax.set_xlabel("Distance to development controls")
    ax.set_ylabel("Contribution to external logit")
    ttl(ax, "f", "Displacement and evidence")
    under(ax, [mk(HC), mk(AA)], ["Healthy", "AA"], ncol=2, at=(0, -0.2))
    save(fig, "fig5_composition")


OFF5 = {
    "Keratinocyte": (-3, 6, "left"),
    "Melanocyte": (0, -10, "center"),
    "Smooth_muscle_Pericyte": (0, 6, "center"),
    "Dendritic_Langerhans": (0, 6, "center"),
    "T_cell": (0, 6, "center"),
    "B_Plasma": (0, -10, "center"),
}


def fig6():
    fig = new(5.2, hs=0.1)
    g = fig.add_gridspec(2, 1, height_ratios=[1, 1.05])
    a, b = g[0].subgridspec(1, 3, width_ratios=[1, 1, 1.05]), g[1].subgridspec(1, 2, width_ratios=[1.25, 1])
    cm = LinearSegmentedColormap.from_list("d", ["#0B4F82", "#7FB0D3", "#F2F2F2", "#EBA277", "#B34700"])
    nm = TwoSlopeNorm(0, -2.6, 2.6)
    keep = mo.pivot(index="cell_type", columns="module", values="retained_g_ge_0.5_both").astype(bool)
    axs = []
    for j, (k, n) in enumerate([("g_dev", "Development"), ("g_ext", "External")]):
        ax = fig.add_subplot(a[j])
        axs.append(ax)
        M = mo.pivot(index="cell_type", columns="module", values=k).loc[T6, list(MOD)]
        im = ax.pcolormesh(
            np.arange(8) - 0.5, np.arange(7) - 0.5, M.values, cmap=cm, norm=nm, edgecolor="white", lw=1.2
        )
        ax.set_ylim(5.5, -0.5)
        for u in range(6):
            for v in range(7):
                if keep.loc[T6[u], list(MOD)[v]]:
                    ax.scatter(v, u, s=9, c="white" if abs(M.values[u, v]) > 1.6 else INK, lw=0)
        ax.set_xticks(range(7), MOD.values(), rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(6), [TYPE[t] for t in T6] if j == 0 else [])
        ax.tick_params(length=0)
        [s.set_visible(False) for s in ax.spines.values()]
        ttl(ax, "ab"[j], n)
    cb = fig.colorbar(im, ax=axs[1], fraction=0.06, pad=0.03, aspect=22)
    cb.outline.set_visible(False)
    cb.ax.set_title("$g$", fontsize=7, loc="center", pad=4, fontweight="normal")
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(length=2)
    ax = fig.add_subplot(a[2])
    d = mo[mo.cell_type == "T_cell"].set_index("module")
    L = 5
    for q, m in zip(range(6, -1, -1), MOD):
        for k, dy, h, c in (("dev", 0.17, True, MUT), ("ext", -0.17, False, ST)):
            lo, hi = d.loc[m, f"g_{k}_ci_lo"], d.loc[m, f"g_{k}_ci_hi"]
            ax.plot([max(lo, -1.5), min(hi, L)], [q + dy] * 2, color=c, lw=1.2, alpha=0.7, zorder=2)
            dot(ax, d.loc[m, f"g_{k}"], q + dy, c, h, s=20)
            if hi > L:
                ax.scatter(L, q + dy, marker=">", s=10, c=c, lw=0, zorder=3)
            if lo < -1.5:
                ax.scatter(-1.5, q + dy, marker="<", s=10, c=c, lw=0, zorder=3)
    ax.axvline(0, color=MUT, lw=0.7)
    rows(ax, range(6, -1, -1), MOD.values())
    ax.set_xlim(-1.7, L + 0.2)
    ax.set_xticks([0, 2, 4])
    grid(ax)
    ax.set_xlabel("AA effect in T cells ($g$, 95% CI)")
    ttl(ax, "c", "T-cell modules")
    under(ax, [mk(MUT, True, line=True), mk(ST, line=True)], ["Development", "External"], ncol=2, at=(-0.1, -0.24))
    st = pd.read_csv(R / "state_evidence_by_cell_type.csv")
    ax = fig.add_subplot(b[0])
    o = list(st[st.model == "CACE"].sort_values("auroc", ascending=False).cell_type)
    for i, t in enumerate(o):
        for m, dy, c, h in [("CACE", 0.17, INK, False), ("A2", -0.17, ST, True)]:
            r = st[(st.model == m) & (st.cell_type == t)].iloc[0]
            q = len(o) - 1 - i + dy
            ax.plot([r.lo, r.hi], [q, q], color=c, lw=1.1, alpha=0.6, zorder=2)
            dot(ax, r.auroc, q, c, h, s=18)
            if t == "T_cell":
                ax.text(1.02, q + (0.1 if m == "CACE" else -0.1), f"$p$ = {r.p_maxT:.3f}", fontsize=S, va="center")
    ref(ax, 0.5)
    rows(ax, range(len(o))[::-1], [TYPE[t] for t in o])
    ax.set_xlim(0.1, 1.24)
    ax.set_xticks([0.25, 0.5, 0.75, 1], ["0.25", "0.5", "0.75", "1"])
    grid(ax)
    ax.set_xlabel("External AUROC of the state contribution")
    ttl(ax, "d", "State evidence by cell type")
    under(ax, [mk(line=True), mk(ST, True, line=True)], ["CACE", "State-only model"], ncol=2)
    ax = fig.add_subplot(b[1])
    v = pd.read_csv(E / "pseudobulk_variance_cohort_vs_disease.csv").set_index("cell_type")
    for q, t in zip(range(5, -1, -1), T6):
        r = v.loc[t]
        dot(ax, r.median_R2_cohort, q, INK, s=22, m="D")
        dot(ax, r.permutation_null_mean_R2_class, q, MUT, True, s=36, z=3)
        dot(ax, r.median_R2_class_given_cohort, q, AA, s=14)
    ax.set_xscale("log")
    ax.set_xlim(0.006, 0.7)
    ax.set_xticks([0.01, 0.1, 0.5], ["1", "10", "50"])
    ax.minorticks_off()
    rows(ax, range(5, -1, -1), [TYPE[t] for t in T6])
    grid(ax)
    ax.set_xlabel("Median variance explained per gene (%)")
    ttl(ax, "e", "Gene-level variance")
    under(
        ax,
        [mk(m="D"), mk(AA, ms=4.4), mk(MUT, True, ms=6)],
        ["Cohort", "Diagnosis", "Diagnosis, permuted"],
        ncol=3,
        at=(-0.25, -0.2),
    )
    save(fig, "fig6_state")


def fig7():
    fig = new(4.9, hs=0.1)
    g = fig.add_gridspec(2, 1, height_ratios=[0.92, 1])
    a, b = g[0].subgridspec(1, 2, width_ratios=[12, 11]), g[1].subgridspec(1, 3, width_ratios=[1.5, 0.8, 0.8])
    pr = pd.read_csv(E / "external_predictions.csv")
    pr["m"] = pr.model.map(SHORT)
    P = pr.pivot(index="m", columns="donor", values="p_AA").loc[ORDER]
    ds = ex[["donor", "y"]].copy()
    ds["s"] = P.loc["A2"][ds.donor].values
    ds = ds.sort_values(["y", "s"], ascending=[False, False])
    M = P[ds.donor]
    cm = LinearSegmentedColormap.from_list("p", ["#F1F4F6", "#B9C7D1", "#5E7F97", "#143A54"])
    for j, (u, v, n) in enumerate([(0, 12, "Lesional AA, 12 donors"), (12, 23, "Healthy, 11 donors")]):
        ax = fig.add_subplot(a[j])
        X = M.iloc[:, u:v].values
        im = ax.pcolormesh(
            np.arange(v - u + 1) - 0.5, np.arange(9) - 0.5, X, cmap=cm, vmin=0, vmax=0.75, edgecolor="white", lw=1
        )
        ax.set_ylim(7.5, -0.5)
        r, c = np.where(X >= 0.5)
        ax.scatter(c, r, s=11, c="white", lw=0)
        ax.set_xticks([])
        ax.set_yticks(range(8), [NAME[m] for m in ORDER] if j == 0 else [])
        ax.tick_params(length=0)
        [s.set_visible(False) for s in ax.spines.values()]
        ax.set_xlabel("Donors, ordered by state-only score")
        ttl(ax, "a", n) if j == 0 else ax.set_title(n)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=22)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.25, 0.5, 0.75])
    cb.ax.set_title("$p$(AA)", fontsize=S, fontweight="normal", loc="center", pad=4)
    cb.ax.tick_params(length=2)
    ax = fig.add_subplot(b[0])
    for m, q in zip(ORDER, YM):
        for p, dy, c, h, s in (
            ("frozen_external", 0.18, AA, False, 20),
            ("secondary_nonlesional", -0.18, AA, True, 16),
        ):
            r = met(p, m)
            ax.plot([r.AUROC_CI_lo, r.AUROC_CI_hi], [q + dy] * 2, color=c, lw=1.1, alpha=0.45, zorder=1)
            dot(ax, r.AUROC, q + dy, c, h, s=s)
    ref(ax, 0.5)
    rows(ax, YM, [NAME[m] for m in ORDER])
    ax.set_xlim(-0.02, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    grid(ax)
    ax.set_xlabel("AUROC against healthy donors")
    ttl(ax, "b", "Lesion status")
    under(
        ax,
        [mk(AA, line=True), mk(AA, True, line=True)],
        ["Lesional, 12 donors", "Non-lesional, 7 donors"],
        ncol=2,
        at=(-0.2, -0.2),
    )
    pp = pd.read_csv(E / "paired_model_probabilities_per_patient.csv")
    pp["m"] = pp.model.map(SHORT)
    for j, m in enumerate(["CACE", "A2"]):
        ax = fig.add_subplot(b[1 + j])
        d = pp[pp.m == m]
        c0 = col(m)
        for _, r in d.iterrows():
            up = r.lesional > r.nonlesional
            c = c0 if up else GREY
            ax.plot([0, 1], [r.nonlesional, r.lesional], color=c, lw=1.2, ls="-" if up else (0, (3, 2)), zorder=2)
            dot(ax, 0, r.nonlesional, c, True, s=16)
            dot(ax, 1, r.lesional, c, s=20)
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(-0.02, 0.6)
        ax.set_xticks([0, 1], ["Non-\nlesional", "Lesional"])
        grid(ax, "y")
        ttl(ax, "cd"[j], ["CACE, six pairs", "State only, six pairs"][j])
        if j == 0:
            ax.set_ylabel("$p$(AA)")
            mx = d.loc[(d.lesional - d.nonlesional).idxmax()]
            ax.text(-0.18, 0.47, "one patient drives\nthe mean difference", fontsize=S, va="center")
    save(fig, "figS10_donors")


def supp():
    fig = new(2.8)
    axs = fig.subplots(1, 2)
    for ax, k, rv in zip(axs, ["AUROC", "Brier"], [0.5, 0.25]):
        for m, q in zip(ORDER, YM):
            for p, dy, h in [("frozen_external", 0.17, False), ("sensitivity_QC", -0.17, True)]:
                r = met(p, m)
                ax.plot([r[k + "_CI_lo"], r[k + "_CI_hi"]], [q + dy] * 2, color=col(m), lw=1.2, alpha=0.6)
                dot(ax, r[k], q + dy, col(m), h, s=20)
        ref(ax, rv)
        rows(ax, YM, [NAME[m] for m in ORDER] if k == "AUROC" else [])
        grid(ax)
        ax.set_xlabel("External " + ("AUROC" if k == "AUROC" else "Brier score"))
        ttl(ax, "a" if k == "AUROC" else "b", "Ranking" if k == "AUROC" else "Probability error")
    fig.legend(
        [mk(line=True), mk(hollow=True, line=True)],
        ["With 500-UMI floor (primary)", "Gene-count filter only"],
        loc="outside lower center",
        ncol=2,
    )
    save(fig, "figS1_qc")
    jk = pd.read_csv(R / "leave_one_donor_influence.csv")
    fig = new(2.8)
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    for m, q in zip(ORDER, YM):
        v = jk[jk.model == m]
        a = v.left_out.str.contains("AA").values
        ax.scatter(
            v.auroc, q + rng.uniform(-0.2, 0.2, len(v)), s=12, c=np.where(a, AA, HC), ec="white", lw=0.3, zorder=3
        )
        ax.plot([met("frozen_external", m).AUROC] * 2, [q - 0.38, q + 0.38], color=INK, lw=1.5, zorder=4)
    ref(ax, 0.5)
    rows(ax, YM, [NAME[m] for m in ORDER])
    grid(ax)
    ax.set_xlabel("External AUROC with one donor left out")
    fig.legend(
        [mk(AA), mk(HC), Line2D([], [], color=INK, lw=1.5)],
        ["AA donor omitted", "Healthy donor omitted", "All 23 donors"],
        loc="outside lower center",
        ncol=3,
    )
    save(fig, "figS2_influence")
    r = pd.read_csv(R / "model_rank_agreement.csv", index_col=0).loc[ORDER, ORDER]
    fig = plt.figure(figsize=(4.7, 4), layout="constrained")
    ax = fig.subplots()
    cm = LinearSegmentedColormap.from_list("d", ["#0B4F82", "#F2F2F2", "#B34700"])
    ax.pcolormesh(np.arange(9) - 0.5, np.arange(9) - 0.5, r.values, cmap=cm, vmin=-1, vmax=1, edgecolor="white", lw=1)
    ax.set_ylim(7.5, -0.5)
    for i in range(8):
        for j in range(8):
            v = r.values[i, j]
            ax.text(j, i, mn(f"{v:.2f}"), ha="center", va="center", fontsize=S, color="white" if v > 0.7 else INK)
    ax.set_xticks(range(8), [NAME[m] for m in ORDER], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(8), [NAME[m] for m in ORDER])
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    save(fig, "figS3_rank_agreement")
    lp = pd.read_csv(E / "lineage_proxy_effects.csv")
    N = {
        "frac_T_cell": "T-cell markers",
        "frac_Immune_PTPRC": "PTPRC (immune)",
        "frac_Myeloid": "Myeloid",
        "frac_Fibroblast": "Fibroblast",
        "frac_Keratinocyte": "Keratinocyte",
        "frac_Endothelial": "Endothelial",
    }
    fig = new(2.3)
    axs = fig.subplots(1, 2)
    for j, (k, c, n) in enumerate([(KC, HC, "Healthy donors"), (KA, AA, "Donors with AA")]):
        ax = axs[j]
        d = lp[lp.contrast == k].set_index("lineage_proxy").loc[list(N)]
        for q, (b, a, qv) in zip(range(5, -1, -1), d[["mean_B", "mean_A", "q_BH"]].values * [100, 100, 1]):
            ax.plot([b, a], [q, q], color=c, lw=1.3)
            dot(ax, b, q, c, True)
            dot(ax, a, q, c)
            if qv < 0.05:
                ax.text(72, q - 0.1, "*", fontsize=9, ha="center", va="center")
        rows(ax, range(5, -1, -1), N.values() if j == 0 else [])
        ax.set_xlim(-2, 76)
        grid(ax)
        ax.set_xlabel("Marker-positive cells (%)")
        ttl(ax, "ab"[j], n)
    fig.legend([mk(hollow=True), mk()], ["Development", "External"], loc="outside lower center", ncol=2)
    save(fig, "figS4_marker_fractions")
    c = pd.read_csv(E / "consolidated_paired_comparisons.csv")
    c = c[
        (c.protocol == "frozen_external") & c.metric.isin(["AUROC", "Brier"]) & c.A.isin(CONS) & c.B.isin(CONS)
    ].copy()
    c["n"] = c.A.map(CONS).map(NAME) + " − " + c.B.map(CONS).map(NAME)
    names = list(dict.fromkeys(c.n))
    fig = new(3.6)
    axs = fig.subplots(1, 2)
    for j, k in enumerate(["AUROC", "Brier"]):
        ax = axs[j]
        d = c[c.metric == k].set_index("n").loc[names]
        for q, (_, r) in zip(range(len(names))[::-1], d.iterrows()):
            s = r.p_holm < 0.05
            ax.plot([r.ci_lo, r.ci_hi], [q, q], color=INK if s else "#8D9AA5", lw=1.3)
            dot(ax, r.diff_A_minus_B, q, INK if s else "#8D9AA5", not s, s=20)
        ax.axvline(0, color=MUT, lw=0.7)
        rows(ax, range(len(names))[::-1], names if j == 0 else [])
        grid(ax)
        ax.set_xlabel("Difference in " + ["AUROC", "Brier score"][j])
        ttl(ax, "ab"[j], ["Ranking", "Probability error"][j])
    fig.legend(
        [mk(line=True), mk("#8D9AA5", True, line=True)],
        ["Holm-adjusted $p$ < 0.05", "Holm-adjusted $p$ ≥ 0.05"],
        loc="outside lower center",
        ncol=2,
    )
    save(fig, "figS5_contrasts")
    fig = new(2.75)
    axs = fig.subplots(1, 2, width_ratios=[1.2, 1])
    ax = axs[0]
    rng = np.random.default_rng(3)
    for i, (k, d_) in enumerate([("dev", dv), ("ext", ex)]):
        for j, (v, c) in enumerate([("composition", CO), ("state_total", ST)]):
            q = 3 - 2 * j - i
            x = d_[v].values
            mu, s_ = x.mean(), x.std(ddof=1)
            ax.plot([mu - s_, mu + s_], [q] * 2, color=c, lw=5, alpha=0.22, solid_capstyle="butt", zorder=2)
            ax.plot([mu] * 2, [q - 0.24, q + 0.24], color=c, lw=1.6, zorder=3)
            dot(ax, x, q + rng.uniform(-0.16, 0.16, len(x)), c, k == "dev", s=13)
            ax.text(3.9, q, f"{s_:.2f}", ha="center", va="center", fontsize=S)
    ax.text(3.9, 3.42, "SD", ha="center", fontsize=S, color=MUT)
    rows(
        ax, [3, 2, 1, 0], ["Composition, development", "Composition, external", "State, development", "State, external"]
    )
    ax.axvline(0, color=MUT, lw=0.7)
    ax.set_xlim(-9.3, 4.7)
    ax.set_ylim(-0.5, 3.75)
    grid(ax)
    ax.set_xlabel("Contribution to logit")
    ttl(ax, "a", "Spread of each term")
    ax = axs[1]
    p = pd.read_csv(R / "composition_attenuation_path.csv")
    ax.fill_between(p.weight, p.lo, p.hi, color=CO, alpha=0.13, lw=0)
    ax.plot(p.weight, p.auroc, color=CO, lw=1.7)
    ref(ax, 0.5, "y")
    dot(ax, 0, p.auroc[0], ST, s=36)
    dot(ax, 1, 0.5530, INK, s=36)
    ax.text(0.06, 0.765, "state term alone, 0.74", fontsize=S)
    ax.text(1, 0.585, "CACE, 0.55", ha="center", fontsize=S)
    ax.set_xlim(-0.03, 1.5)
    ax.set_ylim(0.25, 1)
    grid(ax, "y")
    ax.set_xlabel("Weight $\\omega$ on the fitted composition term")
    ax.set_ylabel("External AUROC")
    ttl(ax, "b", "Attenuation path")
    save(fig, "figS6_spread_path")
    fig = new(2.75)
    axs = fig.subplots(1, 2, width_ratios=[1, 1.1])
    ax = axs[0]
    for t in T6[::-1]:
        s = mo[mo.cell_type == t]
        h = t == "T_cell"
        dot(ax, s.g_dev, s.g_ext, ST if h else GREY, s=26 if h else 18, z=4 if h else 3)
    ax.axhline(0, color=MUT, lw=0.6)
    ax.axvline(0, color=MUT, lw=0.6)
    ax.set_xlabel("AA effect in development ($g$)")
    ax.set_ylabel("AA effect in external data ($g$)")
    ttl(ax, "a", "42 module effects")
    ax.text(
        0.97, 0.04, f"$\\rho$ = {J['module_agreement']['spearman']:.2f}", transform=ax.transAxes, ha="right", fontsize=S
    )
    under(ax, [mk(ST), mk(GREY)], ["T cell", "Other types"], ncol=2)
    ax = axs[1]
    y = np.arange(7)[::-1]
    for q, k in zip(y, ["all"] + T6):
        r = J["module_agreement"] if k == "all" else J["module_by_type"][k]
        ax.plot([r["expected"] * 100] * 2, [q - 0.3, q + 0.3], color=INK, lw=1.7, zorder=4)
        ax.barh(q, r["observed"] * 100, 0.5, color="#8D9AA5" if k == "all" else "#C3CCD3", zorder=2)
    rows(ax, y, ["All 42"] + [TYPE[t] for t in T6])
    ax.set_xlim(0, 105)
    grid(ax)
    ax.set_xlabel("Effects with the same direction (%)")
    ttl(ax, "b", "Observed (bars) and expected (lines)")
    save(fig, "figS7_module_direction")
    lo = pd.read_csv(R / "audit_leave_one_donor_out.csv")
    fig = new(2.0)
    axs = fig.subplots(1, 3)
    a = lo.left_out.str.startswith("AA").values
    rng = np.random.default_rng(1)
    o = K["observed"]
    for j, (k, n, v, rv, x) in enumerate(
        [
            ("conflict_share", "Pairs in conflict (%)", 67 / 132, None, (40, 60)),
            ("comp_share", "Conflicts decided\nby composition (%)", 63 / 67, None, (85, 100)),
            ("net", "Net change in correct pairs when\ncomposition is added (% of pairs)", -25 / 132, 0, (-32, 4)),
        ]
    ):
        ax = axs[j]
        for g_, c, q in ((a, AA, 1), (~a, HC, 0)):
            dot(ax, 100 * lo[k][g_], q + rng.uniform(-0.17, 0.17, g_.sum()), c, s=20)
        ax.axvline(100 * v, color=INK, lw=1.3, zorder=2)
        if rv is not None:
            ref(ax, rv)
        rows(ax, [1, 0], ["AA omitted", "Healthy\nomitted"] if j == 0 else [])
        ax.set_ylim(-0.5, 1.5)
        ax.set_xlim(*x)
        grid(ax)
        ax.set_xlabel(n)
        ax.set_title(f"$\\bf{{{'abc'[j]}}}$")
    save(fig, "figS8_audit_influence")
    fig = new(2.3)
    axs = fig.subplots(1, 3)
    for ax, k, c, l, n in (
        (axs[0], "state_added", ST, "a", "State added"),
        (axs[1], "composition_added", CO, "b", "Composition added"),
    ):
        v = RB["external"][k]
        x = np.array([int(z) for z in v["distribution"]]) / 132
        h = np.array(list(v["distribution"].values())) / v["allocations"] * 100
        ax.bar(x, h, 1 / 132 * (0.85 if k == "state_added" else 1), color=c, alpha=0.6, lw=0, snap=False, zorder=2)
        ax.axvline(v["observed"], color=INK, lw=1.3, zorder=3)
        ax.scatter([v["lower"], v["upper"]], [0, 0], marker="^", s=22, c=INK, zorder=5, clip_on=False)
        ax.set_ylim(0)
        grid(ax, "y")
        ax.set_xlabel("Change in AUROC")
        ttl(ax, l, n)
    axs[0].set_ylabel("Allocations (%)")
    ax = axs[2]
    z = RB["bounds_by_case_number"]
    x = [int(q) for q in z]
    ax.plot(x, [q[1] for q in z.values()], color=CO, marker="o", ms=3.5, lw=1.4)
    ax.plot(x, [q[0] for q in z.values()], color=ST, marker="o", ms=3.5, lw=1.4)
    ax.text(11.5, 0.54, "composition added", ha="center", fontsize=S)
    ax.text(11.5, 0.11, "state added", ha="center", fontsize=S)
    ax.set_ylim(0, 0.75)
    ax.set_xticks([5, 8, 12, 15, 18])
    grid(ax, "y")
    ax.set_xlabel("Number of affected donors")
    ax.set_ylabel("Largest change in AUROC")
    ttl(ax, "c", "Class split")
    save(fig, "figS9_rank_bounds")


if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6, fig7, supp):
        f()

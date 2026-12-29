"""Build the LaTeX tables from data/ and <output>/results/. Run the derive_*.py scripts first. Usage: python3 make_tables.py [output folder]"""

from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from paths import DATA as E, RESULTS as D, TABLES as T

SHORT = {
    "A1_composition": "A1",
    "A2_state": "A2",
    "A3_no_reliability": "A3",
    "B1_XGBoost": "B1",
    "B4_pseudobulk": "B4",
    "B6_DeepSets": "B6",
    "F2_concat": "F2",
    "CACE": "CACE",
    "CONST_0.5": "Constant 0.5",
    "CONST_dev_prevalence": "Constant 4/7",
}
ORDER = ["CACE", "A3", "A1", "A2", "B1", "B4", "F2", "B6"]
NM = {
    "CACE": "CACE",
    "A1": "Composition only",
    "A2": "State only",
    "A3": "CACE, hard gate",
    "B1": "Cell-level XGBoost",
    "B4": "Pseudobulk logistic",
    "F2": "Composition + pseudobulk",
    "B6": "Deep Sets",
    "A4": "CACE, single penalty",
    "A5": "CACE, hard gate and single penalty",
    "A6": "CACE, unassigned cells as a type",
    "Constant 0.5": "Constant 0.5",
    "Constant 4/7": "Constant 4/7",
}
MOD = {
    "IFNG_response": r"\ifng{}",
    "IFNA_response": r"IFN-$\alpha$",
    "MHC_I": "MHC I",
    "MHC_II": "MHC II",
    "Cytotoxic": "Cytotoxicity",
    "T_activation": "T activation",
    "JAK_STAT": "JAK/STAT",
}


def n(x, d=3, sign=False):
    if pd.isna(x):
        return "n/a"
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)  # half-up, as in the text
    s = f"{q:+f}" if sign else f"{q:f}"
    return s.replace("-", r"$-$").replace("+", r"$+$")


def p(x):
    return "n/a" if pd.isna(x) else (r"$<$0.001" if x < 0.001 else f"{x:.3f}")


def ci(a, b, d=2, sign=False):
    return f"{n(a,d,sign)} to {n(b,d,sign)}" if (sign or min(a, b) < 0) else f"{a:.{d}f}--{b:.{d}f}"


def ct(s):
    return (
        s.replace("_", "/")
        if s in ("B_Plasma", "Dendritic_Langerhans", "Macrophage_Monocyte", "Smooth_muscle_Pericyte")
        else s.replace("_", " ")
    )


def ct2(s):
    return ct(s).replace("Smooth/muscle/Pericyte", "Smooth muscle/Pericyte")


def write(name, cap, cols, head, rows, long=False, size="small", sep=None):
    b = " \\\\\n".join(" & ".join(r) if isinstance(r, list) else r for r in rows) + " \\\\\n"
    s = f"\\setlength{{\\tabcolsep}}{{{sep}pt}}" if sep else ""
    if long:
        t = (
            f"\\begingroup\\{size}{s}\n\\begin{{longtable}}{{@{{}}{cols}@{{}}}}\n\\caption{{{cap}}}\\label{{tab:{name}}}\\\\\n\\toprule\n{head}\\\\\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{head}\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{b}\\end{{longtable}}\n\\endgroup\n"
        )
    else:
        t = f"\\begin{{table}}[H]\\centering\\{size}{s}\n\\caption{{{cap}}}\\label{{tab:{name}}}\n\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{head}\\\\\n\\midrule\n{b}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    (T / f"{name}.tex").write_text(t)


m = pd.read_csv(E / "consolidated_metrics.csv")
m["id"] = m.model.map(SHORT)
ex = m[m.protocol == "frozen_external"].set_index("id")
qc = m[m.protocol == "sensitivity_QC"].set_index("id")
nl = m[m.protocol == "secondary_nonlesional"].set_index("id")
loc = pd.read_csv(D / "probability_location_analysis.csv").set_index("model")
ds = pd.read_csv(E / "development_summary.csv")
ds = (
    ds[ds.analysis.isin(["main_comparison", "ablation"])]
    .pivot(index="setting", columns="metric", values="value")
    .astype(float)
)
DEV = {
    k: tuple(ds.loc[k, ["AUROC", "balanced_accuracy", "Brier"]])
    for k in ("CACE", "A1", "A2", "A3", "A4", "A5", "A6", "B1", "B4", "F2", "B6")
}
(T / "perf.tex").write_text(
    " \\\\\n".join(
        " & ".join(
            [
                NM[k],
                n(DEV[k][0]),
                n(DEV[k][2]),
                f"{r.AUROC:.3f} ({r.AUROC_CI_lo:.2f}--{r.AUROC_CI_hi:.2f})",
                p(r.AUROC_perm_p_holm),
                n(r.Brier),
                n(r.log_loss),
                n(loc.E_over_O[k], 2),
                n(r.sensitivity, 2),
                n(r.specificity, 2),
            ]
        )
        for k in ORDER
        for r in [ex.loc[k]]
    )
    + " \\\\\n"
)

rows = [
    [
        NM[k],
        f"{r.AUROC:.3f} ({ci(r.AUROC_CI_lo,r.AUROC_CI_hi)})",
        p(r.AUROC_perm_p),
        p(r.AUROC_perm_p_holm),
        f"{r.balanced_accuracy:.3f}",
        f"{n(r.Brier)} ({ci(r.Brier_CI_lo,r.Brier_CI_hi)})",
        f"{n(r.log_loss)} ({ci(r.log_loss_CI_lo,r.log_loss_CI_hi)})",
        f"{r.mean_p_in_AA:.3f}",
        f"{r.mean_p_in_CTRL:.3f}",
    ]
    for k in ORDER + ["Constant 0.5", "Constant 4/7"]
    for r in [ex.loc[k]]
]
write(
    "S_ext",
    "External performance with 95\\% donor-bootstrap intervals (12 AA, 11 healthy). BAcc, balanced accuracy; $\\bar p$, mean predicted probability of AA by diagnosis.",
    "lccccccrr",
    "Model & AUROC (95\\% CI) & $p$ & Holm $p$ & BAcc & Brier (95\\% CI) & Log loss (95\\% CI) & $\\bar p_{AA}$ & $\\bar p_{HC}$",
    rows,
    size="scriptsize",
    sep=3.5,
)
write(
    "S_dev",
    "Development performance under leave-one-donor-out evaluation (four AA, three healthy).",
    "lccc",
    "Model & AUROC & Balanced accuracy & Brier",
    [[NM[k]] + [n(v) for v in DEV[k]] for k in DEV],
)
write(
    "S_qc",
    "Sensitivity of external results to the 500-UMI floor. The same donors are scored under both filters.",
    "lccccccc",
    " & \\multicolumn{3}{c}{With floor (primary)} & \\multicolumn{4}{c}{Without floor} \\\\ Model & AUROC & Brier & Log loss & AUROC (95\\% CI) & Holm $p$ & Brier & Log loss",
    [
        [
            NM[k],
            n(ex.AUROC[k]),
            n(ex.Brier[k]),
            n(ex.log_loss[k]),
            f"{q.AUROC:.3f} ({ci(q.AUROC_CI_lo,q.AUROC_CI_hi)})",
            p(q.AUROC_perm_p_holm),
            n(q.Brier),
            n(q.log_loss),
        ]
        for k in ORDER
        for q in [qc.loc[k]]
    ],
)
c = pd.read_csv(E / "consolidated_paired_comparisons.csv")
c = c[(c.protocol == "frozen_external") & c.metric.isin(["AUROC", "Brier"])].copy()
c["a"] = c.A.map(SHORT)
c["b"] = c.B.map(SHORT)
rows = []
seen = {frozenset((r.a, r.b)) for r in c.itertuples()}
for x in ("A2", "CACE"):
    for y in ORDER + ["Constant 0.5"]:
        if y == x or (x == "CACE" and y == "A2") or frozenset((x, y)) not in seen:
            continue
        row = [f"{NM[x]} $-$ {NM[y]}"]
        for met in ("AUROC", "Brier"):
            q = c[(c.metric == met) & (((c.a == x) & (c.b == y)) | ((c.a == y) & (c.b == x)))]
            if q.empty:
                row += ["n/a", "n/a"]
                continue
            q = q.iloc[0]
            s = 1 if q.a == x else -1
            lo, hi = sorted((s * q.ci_lo, s * q.ci_hi))
            row += [f"{n(s*q.diff_A_minus_B,3,True)} ({ci(lo,hi,2,True)})", p(q.p_holm)]
        rows.append(row)
write(
    "S_pairs",
    "Paired external contrasts for the state-only model and for CACE. Positive AUROC and negative Brier differences favour the first model. Tail areas are Holm-adjusted within metric and are exploratory.",
    "lcccc",
    "Contrast & $\\Delta$AUROC (95\\% CI) & Holm $p$ & $\\Delta$Brier (95\\% CI) & Holm $p$",
    rows,
)
e = pd.read_csv(E / "composition_effects.csv")
LAB = {
    "cohort effect in controls (ext - dev)": "co0",
    "cohort effect in AA (ext - dev)": "co1",
    "disease effect in development (AA - CTRL)": "d0",
    "disease effect in GSE316832 (AA - CTRL)": "d1",
}
e["k"] = e.contrast.map(LAB)
P = e.set_index(["k", "cell_type"])
rows = []
for t in e.cell_type.unique():
    a, b, d0, d1 = [P.loc[(k, t)] for k in ("co0", "co1", "d0", "d1")]
    rows.append(
        [
            ct2(t),
            n(100 * a.mean_B, 2),
            n(100 * a.mean_A, 2),
            n(100 * b.mean_B, 2),
            n(100 * b.mean_A, 2),
            n(d0.g_CLR, 2),
            n(d1.g_CLR, 2),
            n(a.g_CLR, 2),
            n(b.g_CLR, 2),
            p(a.q_BH),
            p(b.q_BH),
        ]
    )
write(
    "S_comp",
    "Composition by cell type. Mean fractions are percentages of assigned cells. $g$, Hedges' $g$ on centred log-ratios; $q$ values are for cohort differences in fractions.",
    "lrrrrrrrrrr",
    " & \\multicolumn{2}{c}{Healthy, \\%} & \\multicolumn{2}{c}{AA, \\%} & \\multicolumn{2}{c}{$g$ AA vs healthy} & \\multicolumn{2}{c}{$g$ ext.\\ vs dev.} & \\multicolumn{2}{c}{$q$ cohort} \\\\ Cell type & Dev. & Ext. & Dev. & Ext. & Dev. & Ext. & Healthy & AA & Healthy & AA",
    rows,
    size="footnotesize",
    sep=4,
)
o = pd.read_csv(E / "module_effects.csv")
o = o.dropna(subset=["g_dev", "g_ext"])
write(
    "S_mod",
    "Within-type module effects (AA versus healthy) evaluable in both cohorts. $n$, biopsies with at least 20 cells of the type.",
    "llrcrrcr",
    "Cell type & Module & $g$ dev. & 95\\% CI & $n$ & $g$ ext. & 95\\% CI & $n$",
    [
        [
            ct2(r.cell_type),
            MOD[r.module],
            n(r.g_dev, 2),
            ci(r.g_dev_ci_lo, r.g_dev_ci_hi, 2, True),
            str(int(r.n_dev)),
            n(r.g_ext, 2),
            ci(r.g_ext_ci_lo, r.g_ext_ci_hi, 2, True),
            str(int(r.n_ext)),
        ]
        for r in o.itertuples()
    ],
    long=True,
    size="footnotesize",
)
s = pd.read_csv(D / "state_evidence_by_cell_type.csv")
write(
    "S_state",
    "External ordering by the state contribution of each cell type (post hoc). $p$ max-T is adjusted over cell types within model. Nonzero, donors in whom the contribution is nonzero.",
    "llcrrr",
    "Model & Cell type & AUROC (95\\% CI) & Nonzero & $p$ & $p$ max-T",
    [
        [
            NM[r.model],
            ct2(r.cell_type),
            f"{r.auroc:.3f} ({ci(r.lo,r.hi)})",
            str(int(r.n_nonzero)),
            p(r.p_perm),
            p(r.p_maxT),
        ]
        for r in s.itertuples()
    ],
    long=True,
    size="footnotesize",
)
write(
    "S_loc",
    "External probability loss partitioned by a constant logit shift. The shift is estimated from external outcomes and is a diagnostic. In-sample, shift from all 23 donors; leave-one-out, shift from the other 22.",
    "lrrrrrrrr",
    "Model & E/O & Shift & Brier & In-sample & Leave-one-out & Brier AA & Brier healthy & SD logit",
    [
        [
            NM[k],
            n(r.E_over_O, 2),
            n(r.shift_logit, 2, True),
            n(r.brier),
            n(r.brier_shifted),
            n(r.brier_shifted_loo),
            n(r.brier_AA),
            n(r.brier_HC),
            n(r.logit_sd, 2),
        ]
        for k in ORDER
        for r in [loc.loc[k]]
    ],
    size="footnotesize",
)
q = pd.read_csv(E / "paired_model_probabilities.csv")
q["id"] = q.model.str.split().str[0].replace({"CACE": "CACE"})
q = q.set_index("id")
write(
    "S_nl",
    "Non-lesional tissue (seven AA versus 11 healthy) and paired biopsies (six patients). Mean predicted probabilities are for paired biopsies; Higher, patients scoring higher in lesional tissue; Holm $p$, Holm-adjusted Wilcoxon test.",
    "lcrrcrrr",
    "Model & Non-lesional AUROC (95\\% CI) & Lesional & Non-les. & Difference (95\\% CI) & Higher & Sign $p$ & Holm $p$",
    [
        [
            NM[k],
            f"{nl.AUROC[k]:.3f} ({ci(nl.AUROC_CI_lo[k],nl.AUROC_CI_hi[k])})",
            n(r.mean_P_lesional),
            n(r.mean_P_nonlesional),
            f"{n(r.mean_paired_diff,3,True)} ({ci(r.ci_lo,r.ci_hi,3,True)})",
            f"{int(r.n_lesional_higher)}/6",
            p(r.exact_sign_p),
            p(r.p_holm_wilcoxon),
        ]
        for k in ORDER
        for r in [q.loc[k]]
    ],
    size="scriptsize",
    sep=2.8,
)
v = pd.read_csv(E / "pseudobulk_variance_cohort_vs_disease.csv").merge(
    pd.read_csv(E / "pseudobulk_disease_signature_comparison.csv"), on="cell_type"
)
write(
    "S_gene",
    "Gene-level structure by cell type. $R^2$ values are medians over 5,000 genes; FDR columns count genes with $q<0.05$ for AA versus healthy.",
    "lrrrrrrrr",
    "Cell type & $R^2$ cohort & $R^2$ disease$\\mid$cohort & Null & $p$ & Spearman & FDR dev. & FDR ext. & Both",
    [
        [
            ct2(r.cell_type),
            n(r.median_R2_cohort),
            n(r.median_R2_class_given_cohort, 4),
            n(r.permutation_null_mean_R2_class, 4),
            p(r.p_class_R2_vs_null),
            n(r.disease_effect_spearman, 2),
            str(r.n_FDR05_dev),
            str(r.n_FDR05_ext),
            str(r.n_FDR05_both_same_direction),
        ]
        for r in v.itertuples()
    ],
    size="footnotesize",
)
import json

K = json.loads((D / "transfer_controls.json").read_text())
lo = pd.read_csv(D / "audit_leave_one_donor_out.csv")
q = lambda x: n(100 * x, 1)
rows = []
for k, lab in (
    ("conflict_share", "Pairs in conflict, \\%"),
    ("comp_share", "Conflicts decided by composition, \\%"),
    ("state", "Pairs correct by state, \\%"),
    ("full", "Pairs correct by the full model, \\%"),
    ("net", "Net change from adding composition, \\% of pairs"),
):
    a, b = K["null_composition"][k], K["null_label"][k]
    v = lo[k] if k in lo and k not in ("state", "full") else lo[k] / lo.n
    rows.append(
        [
            lab,
            q(a["observed"]),
            f"{q(v.min())} to {q(v.max())}",
            "fixed" if k == "state" else f"{q(a['median'])} ({q(a['lo'])} to {q(a['hi'])})",
            "n/a" if k == "state" else p(a["p_two"]),
            f"{q(b['median'])} ({q(b['lo'])} to {q(b['hi'])})",
            p(b["p_two"]),
        ]
    )
write(
    "S_audit",
    "Robustness of the external pairwise audit of CACE. Omission gives the range over the 23 leave-one-donor-out recalculations. Reference distributions use 100,000 draws and are given as median (2.5th to 97.5th percentile) with two-sided $p$. No model was refitted.",
    "lrcrrrr",
    " & & & \\multicolumn{2}{c}{Composition reassigned} & \\multicolumn{2}{c}{Diagnosis permuted} \\\\ Quantity & Observed & Omission range & Reference & $p$ & Reference & $p$",
    rows,
    size="scriptsize",
    sep=3.5,
)
Q = json.loads((D / "rank_bounds.json").read_text())
rows = []
for k, lab in (
    ("external", "CACE, external"),
    ("external_ratio_development", "\\quad rescaled to ratio 2.3"),
    ("external_ratio_equal", "\\quad rescaled to ratio 1"),
    ("external_hard_gate", "CACE, hard gate, external"),
    ("development", "CACE, development"),
):
    for t, tl in (("state_added", "State to composition"), ("composition_added", "Composition to state")):
        v = Q[k][t]
        rows.append(
            [
                lab if t == "state_added" else "",
                tl,
                f"{v['order_unchanged']}/{v['donor_pairs']}",
                ci(v["lower"], v["upper"], 3, True),
                ci(*v["central95"], 3, True),
                n(v["observed"], 3, True),
                f"{v['allocations']:,}",
            ]
        )
write(
    "S_bounds",
    "Rank influence of each evidence term. Order kept, donor pairs whose order is unchanged when the term is added. Attainable range and central 95\\% refer to the change in AUROC over all allocations of the affected labels with the observed class counts; Actual, change for the true diagnoses. Development scores exclude fold-specific intercepts.",
    "llrrrrr",
    "Scores & Term added & Order kept & Attainable range & Central 95\\% & Actual & Allocations",
    rows,
    size="scriptsize",
    sep=3.5,
)
print("ok")

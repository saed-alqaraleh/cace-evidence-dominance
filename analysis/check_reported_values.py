"""Compare reference values from the manuscript analyses and supplementary experiments with the regenerated results. Usage: python3 check_reported_values.py [output folder]"""

import sys, json
import pandas as pd, numpy as np
from paths import DATA as E, RESULTS as D

J = json.loads((D / "derived_statistics.json").read_text())
bad = 0
k = 0


def ck(text, value, d):
    global bad, k
    k += 1
    ok = abs(float(text.rstrip("\\%")) - value) <= 0.5 * 10**-d + 1e-9
    if not ok:
        bad += 1
        print("FAIL", text, value)


P = J["pairs_ext"]
Q = J["pairs_ext_A3"]
X = J["dispersion"]
for s, v, d in [
    ("98", P["state"], 0),
    ("69", P["comp"], 0),
    ("73", P["full"], 0),
    ("67", P["conflict"], 0),
    ("63", P["conflict_follow_comp"], 0),
    ("44", P["lost"], 0),
    ("19", P["gained"], 0),
    ("50", P["both_right"], 0),
    ("15", P["both_wrong"], 0),
    ("97", Q["state"], 0),
    ("74", Q["full"], 0),
    ("74", Q["conflict"], 0),
    ("67", Q["conflict_follow_comp"], 0),
    ("45", Q["lost"], 0),
    ("22", Q["gained"], 0),
    ("46", Q["both_right"], 0),
    ("12", Q["both_wrong"], 0),
    ("6.6", P["median_abs_ratio"], 1),
    ("4.8", Q["median_abs_ratio"], 1),
    ("2.7", J["pairs_dev"]["median_abs_ratio"], 1),
    ("0.94", X["dev"]["sd_state"], 2),
    ("0.28", X["ext"]["sd_state"], 2),
    ("2.17", X["dev"]["sd_comp"], 2),
    ("2.19", X["ext"]["sd_comp"], 2),
    ("7.8", X["ext"]["sd_ratio"], 1),
    ("2.3", X["dev"]["sd_ratio"], 1),
    ("-0.54", X["dev"]["mean_comp"], 2),
    ("-4.73", X["ext"]["mean_comp"], 2),
    ("0.06", J["ext_state_comp_spearman"][0], 2),
    ("0.189", J["state_term_minus_full"]["est"], 3),
    ("-8.84", J["threshold"]["comp_range"][0], 2),
    ("-0.75", J["threshold"]["comp_range"][1], 2),
    ("-0.48", J["threshold"]["max_logit"], 2),
    ("3.92", J["aitchison_medians"]["ext_0"], 2),
    ("3.84", J["aitchison_medians"]["ext_1"], 2),
    ("3.28", J["aitchison_medians"]["dev_1"], 2),
    ("-0.64", J["aitchison_vs_comp"][0], 2),
    ("0.09", J["aitchison_vs_state"][0], 2),
    ("-0.12", J["module_agreement"]["kappa"], 2),
    ("0.23", J["module_agreement"]["spearman"], 2),
]:
    ck(s, v, d)
a = pd.read_csv(D / "composition_attenuation_path.csv").set_index("weight").auroc
for s, w in (("0.561", 0.3), ("0.553", 1.0)):
    ck(s, a.iloc[np.abs(a.index - w).argmin()], 3)
o = pd.read_csv(D / "state_leave_one_type_out.csv")
c = o[o.model == "CACE"].set_index("omitted").auroc_without
ck("0.583", c["T_cell"], 3)
ck("0.720", c.drop("T_cell").min(), 3)
c = o[o.model == "A3"].set_index("omitted")
ck("0.652", c.auroc_without["T_cell"], 3)
ck("0.735", c.auroc_state.iloc[0], 3)
s = pd.read_csv(D / "state_evidence_by_cell_type.csv").set_index(["model", "cell_type"])
for m, ct, x, p in (
    ("CACE", "T_cell", "0.848", "0.013"),
    ("A2", "T_cell", "0.841", "0.016"),
    ("A3", "T_cell", "0.758", "0.086"),
    ("A3", "Melanocyte", "0.792", "0.039"),
):
    ck(x, s.auroc[m, ct], 3)
    ck(p, s.p_maxT[m, ct], 3)
e = pd.read_csv(E / "composition_effects.csv")
e["c"] = e.contrast
g = lambda c, ct, col: 100 * e[(e.c == c) & (e.cell_type == ct)][col].iloc[0]
A = "cohort effect in AA (ext - dev)"
H = "cohort effect in controls (ext - dev)"
for s_, c_, ct, col in (
    ("32.2", A, "T_cell", "mean_B"),
    ("3.4", A, "T_cell", "mean_A"),
    ("20.9", A, "Keratinocyte", "mean_B"),
    ("54.3", A, "Keratinocyte", "mean_A"),
    ("7.5", A, "Endothelial", "mean_B"),
    ("26.7", A, "Endothelial", "mean_A"),
    ("7.0", H, "T_cell", "mean_B"),
    ("2.2", H, "T_cell", "mean_A"),
    ("6.4", H, "Endothelial", "mean_B"),
    ("29.6", H, "Endothelial", "mean_A"),
):
    ck(s_, g(c_, ct, col), 1)
for c_, v in ((A, 8), (H, 2)):
    k += 1
    q = (e[e.c == c_].q_BH < 0.05).sum()
    bad += q != v
d = [
    e[e.c == x].set_index("cell_type")
    for x in ("disease effect in development (AA - CTRL)", "disease effect in GSE316832 (AA - CTRL)")
]
ck("1.27", d[0].g_CLR.abs().median(), 2)
ck("0.18", d[1].g_CLR.abs().median(), 2)
m = pd.read_csv(E / "module_effects.csv").set_index(["cell_type", "module"])
for s_, mod, col in (
    ("1.56", "IFNG_response", "g_dev"),
    ("1.43", "IFNG_response", "g_ext"),
    ("1.44", "Cytotoxic", "g_dev"),
    ("1.46", "Cytotoxic", "g_ext"),
    ("1.50", "MHC_II", "g_dev"),
    ("1.27", "MHC_II", "g_ext"),
    ("1.12", "MHC_I", "g_dev"),
    ("1.66", "MHC_I", "g_ext"),
):
    ck(s_, m[col]["T_cell", mod], 2)
l = pd.read_csv(D / "probability_location_analysis.csv").set_index("model")
for s_, mm, col in (
    ("0.352", "CACE", "brier_shifted_loo"),
    ("0.250", "B4", "brier_shifted_loo"),
    ("0.256", "F2", "brier_shifted_loo"),
    ("0.880", "CACE", "brier_AA"),
    ("0.012", "CACE", "brier_HC"),
    ("0.392", "B4", "brier"),
    ("0.477", "F2", "brier"),
):
    ck(s_, l[col][mm], 3)
K = json.loads((D / "transfer_controls.json").read_text())
T = K["null_composition"]
L = K["loo"]
from scipy.stats import mannwhitneyu, spearmanr

for s_, v, d_ in [
    ("50\\%", 100 * T["conflict_share"]["median"], 0),
    ("93\\%", 100 * T["comp_share"]["median"], 0),
    ("51\\%", 100 * T["conflict_share"]["observed"], 0),
    ("94\\%", 100 * T["comp_share"]["observed"], 0),
    ("47\\%", 100 * L["conflict_share"][0], 0),
    ("55\\%", 100 * L["conflict_share"][1], 0),
    ("93\\%", 100 * L["comp_share"][0], 0),
    ("97\\%", 100 * L["comp_share"][1], 0),
    ("0.689", K["amplitude"]["equal"]["auroc"], 3),
    ("0.561", K["amplitude"]["development"]["auroc"], 3),
    ("0.523", K["composition_auc"][0], 3),
    ("0.063", K["paired_cace"]["mean"], 3),
    ("0.002", K["paired_cace"]["mean_without"], 3),
    ("-0.05", K["rank_F2"]["CACE"], 2),
    ("1.00", K["rank_F2"]["B4"], 2),
    ("0.69", K["null_label"]["full"]["p_two"], 2),
    ("0.03", spearmanr(d[0].g_CLR, d[1].g_CLR.reindex(d[0].index))[0], 2),
    ("-2.41", d[0].g_CLR["Keratinocyte"], 2),
]:
    ck(s_, v, d_)
z = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
z = z[z.model == "CACE primary"]
y_ = z.donor.str.contains("AA_")
ck("0.051", mannwhitneyu(z.state_total[y_], z.state_total[~y_], method="exact").pvalue, 3)
w = pd.read_csv(E / "cace_decomposition_saved.csv")
w = w[w.cohort == "dev"]
M_ = w.state_total[w.y == 1].values[:, None] - w.state_total[w.y == 0].values
ck("0.002", M_[M_ > 0].min(), 3)
sg = (d[0].g_CLR > 0) == (d[1].g_CLR.reindex(d[0].index) > 0)
for v, u in (
    (sg.sum(), 8),
    ((sg & (d[1].g_CLR.reindex(d[0].index).abs() < 0.1)).sum(), 3),
    (L["net_negative"], 23),
    (K["amplitude"]["development"]["by_comp"], 50),
    ((d[0].g_CLR.abs()).idxmax() == "Keratinocyte", True),
):
    k += 1
    bad += v != u
    (v != u) and print("FAIL count", v, u)
B = json.loads((D / "rank_bounds.json").read_text())
X_ = B["external"]
Y_ = B["external_hard_gate"]
V_ = B["external_ratio_development"]
W_ = B["external_ratio_equal"]
N_ = B["bounds_by_case_number"]
for s_, v, d_ in [
    ("245", X_["state_added"]["order_unchanged"], 0),
    ("136", X_["composition_added"]["order_unchanged"], 0),
    ("253", X_["state_added"]["donor_pairs"], 0),
    ("0.061", X_["state_added"]["upper"], 3),
    ("0.606", X_["composition_added"]["upper"], 3),
    ("0.030", X_["state_added"]["observed"], 3),
    ("0.076", Y_["state_added"]["upper"], 3),
    ("0.652", -Y_["composition_added"]["lower"], 3),
    ("0.189", V_["state_added"]["upper"], 3),
    ("0.508", V_["composition_added"]["upper"], 3),
    ("0.379", -W_["state_added"]["lower"], 3),
    ("0.333", W_["composition_added"]["upper"], 3),
    ("0.078", max(q[0] for q in N_.values()), 3),
    ("0.667", max(q[1] for q in N_.values()), 3),
    ("0.28", 0.67449 * (1 / 12 + 1 / 11) ** 0.5, 2),
]:
    ck(s_, v, d_)
from scipy.stats import fisher_exact

q_ = [b / a for a, b in N_.values()]
k += 1
bad += not (7.745 < min(q_) < 7.755 and 9.995 < max(q_) < 10.005)
u_ = d[0].g_CLR > 0
w_ = d[1].g_CLR.reindex(d[0].index) > 0
ck("0.21", fisher_exact(pd.crosstab(u_, w_))[1], 2)
for v, u in ((X_["state_added"]["allocations"], 1352078), (u_.sum(), 5), (w_.sum(), 5)):
    k += 1
    bad += v != u
R = json.loads((D / "experiments.json").read_text())  # post hoc refitting experiments


def eq(name, value, printed):
    global bad, k
    k += 1
    if value != printed:
        bad += 1
        print("FAIL", name, value, printed)


for run, rows in (
    (
        "within_GSE316832",
        (
            ("Composition only", 53, "0.402", "0.18--0.64"),
            ("State only", 96, "0.727", "0.50--0.91"),
            ("CACE", 63, "0.477", "0.24--0.70"),
        ),
    ),
    (
        "within_GSE316832_called_only",
        (
            ("Composition only", 32, "0.533", "0.22--0.85"),
            ("State only", 53, "0.883", "0.68--1.00"),
            ("CACE", 33, "0.550", "0.23--0.87"),
        ),
    ),
):
    for m_, n_, a_, i_ in rows:
        h = R[run][m_]
        eq(m_, h["correct"], n_)
        ck(a_, h["AUROC"], 3)
        eq(m_, "%.2f--%.2f" % tuple(h["CI95"]), i_)
for m_, s_ in (("Composition only", "0.711"), ("State only", "0.080"), ("CACE", "0.557")):
    ck(s_, R["within_GSE316832"][m_]["perm_p_saved"], 3)
h = R["within_GSE316832"]["State minus composition"]
ck("0.326", h["diff"], 3)
eq("difference", "%.2f to %.2f" % tuple(h["CI95"]), "0.00 to 0.62")
h = R["within_GSE316832"]["CACE"]["audit"]
for key, v in (
    ("comp_correct", 49),
    ("state_correct", 99),
    ("conflicts", 70),
    ("composition_controls", 40),
    ("lost_by_composition", 38),
    ("gained_by_composition", 2),
):
    eq(key, h[key], v)
ck("57\\%", 100 * h["composition_controls"] / h["conflicts"], 0)
h = R["within_GSE316832_called_only"]["CACE"]["audit"]
eq("conflicts", h["conflicts"], 33)
eq("decided", h["composition_controls"], 27)
for m_, v in (("CACE", 12), ("Composition only", 12), ("State only", 11)):
    eq(m_, R["within_GSE212447"][m_]["correct"], v)
for run, rows in (
    (
        "reversed_transfer",
        (
            ("Composition only", "0.500", "0.571", "0.305"),
            ("State only", "0.750", "0.200", "0.188"),
            ("CACE", "0.500", "0.571", "0.253"),
            ("Hard gate", "0.500", "0.571", "0.287"),
        ),
    ),
    (
        "reversed_transfer_called_only",
        (
            ("Composition only", "0.750", "0.200", "0.222"),
            ("State only", "0.583", "0.429", "0.421"),
            ("CACE", "0.833", "0.114", "0.253"),
            ("Hard gate", "0.750", "0.200", "0.255"),
        ),
    ),
):
    for m_, a_, p_, b_ in rows:
        h = R[run][m_]
        ck(a_, h["AUROC"], 3)
        ck(p_, h["exact_p"], 3)
        ck(b_, h["Brier"], 3)
h = R["development_LODO_10_types"]
ck("0.917", h["AUROC"], 3)
ck("0.117", h["Brier"], 3)
print(f"{k-bad} of {k} reported values match")
sys.exit(bool(bad))

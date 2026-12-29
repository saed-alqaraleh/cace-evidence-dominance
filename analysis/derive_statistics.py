"""Recompute reported metrics from the saved donor-level predictions and derive the
evidence-audit statistics. Reads data/, writes <output>/results/. No model is refitted.

Usage: python derive_statistics.py [output folder]
"""

import json
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq

from paths import DATA as E, RESULTS as R

NB, NP = 5000, 20000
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
ORDER = ["CACE", "A1", "A2", "A3", "B1", "B4", "F2", "B6"]


def auc(y, s):
    a, b = s[y == 1][:, None], s[y == 0][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def auc_rows(P, N):
    """AUROC for bootstrap arrays P (B x n1) and N (B x n0)."""
    d = P[:, :, None] - N[:, None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean((1, 2))


def boot_idx(y, seed=0):
    r = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    return r.choice(i1, (NB, len(i1))), r.choice(i0, (NB, len(i0)))


def ci(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def logit(p):
    return np.log(p) - np.log1p(-p)


def expit(x):
    return 1 / (1 + np.exp(-x))


out = {}

# ------------------------------------------------ 1. metrics recomputed from donor-level predictions
cons = pd.read_csv(E / "consolidated_metrics.csv")
rows = []
worst = 0
for prot, f in [
    ("frozen_external", "external_predictions.csv"),
    ("sensitivity_QC", "external_legacyQC_predictions.csv"),
]:
    p = pd.read_csv(E / f)
    for m, g in p.groupby("model"):
        y, s = g.true.values, g.p_AA.values
        k = SHORT[m]
        ref = cons[(cons.protocol == prot) & (cons.model.map(CONS) == k)].iloc[0]
        new = dict(
            AUROC=auc(y, s),
            Brier=np.mean((s - y) ** 2),
            log_loss=-np.mean(y * np.log(s) + (1 - y) * np.log1p(-s)),
            sensitivity=(s[y == 1] >= 0.5).mean(),
            specificity=(s[y == 0] < 0.5).mean(),
        )
        for q, v in new.items():
            tol = max(abs(v - ref[q]), 0)
            worst = max(worst, tol)
            rows.append(dict(protocol=prot, model=k, metric=q, recomputed=v, recorded=ref[q], abs_diff=tol))
pd.DataFrame(rows).to_csv(R / "metric_recomputation.csv", index=False)
out["max_metric_discrepancy"] = worst

# ------------------------------------------------ 2. evidence concordance: development versus external
dec = pd.read_csv(E / "cace_decomposition_saved.csv")
dv = dec[dec.cohort == "dev"].reset_index(drop=True)
con = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
con["m"] = con.model.map(SHORT)
con["y"] = con.donor.str.contains("AA_").astype(int)
ex = con[con.m == "CACE"].reset_index(drop=True)


def pairs(y, S, C, eta):
    f = lambda v: (v[y == 1][:, None] - v[y == 0][None]).ravel()
    s, c, e = f(S), f(C), f(eta)
    conf = (s > 0) != (c > 0)
    return dict(
        n=len(s),
        state=int((s > 0).sum()),
        comp=int((c > 0).sum()),
        full=int((e > 0).sum()),
        both_right=int(((s > 0) & (c > 0)).sum()),
        both_wrong=int(((s < 0) & (c < 0)).sum()),
        conflict=int(conf.sum()),
        conflict_follow_comp=int((conf & (np.sign(s + c) == np.sign(c))).sum()),
        lost=int(((s > 0) & (e < 0)).sum()),
        gained=int(((s < 0) & (e > 0)).sum()),
        median_abs_ratio=float(np.median(abs(c) / abs(s))),
    )


yd = dv.y.values
ye = ex.y.values
S, C = ex.state_total.values, ex.composition.values
out["pairs_dev"] = pairs(yd, dv.state_total.values, dv.composition.values, dv.logit.values)
out["pairs_dev"]["sum_without_fold_intercept"] = round(12 * auc(yd, (dv.state_total + dv.composition).values))
out["pairs_ext"] = pairs(ye, S, C, ex.logit.values)
a3 = con[con.m == "A3"].reset_index(drop=True)
out["pairs_ext_A3"] = pairs(a3.y.values, a3.state_total.values, a3.composition.values, a3.logit.values)
out["dispersion"] = {
    k: dict(
        mean_comp=float(d.composition.mean()),
        sd_comp=float(d.composition.std(ddof=1)),
        mean_state=float(d.state_total.mean()),
        sd_state=float(d.state_total.std(ddof=1)),
        sd_ratio=float(d.composition.std(ddof=1) / d.state_total.std(ddof=1)),
    )
    for k, d in [("dev", dv), ("ext", ex)]
}
sc = stats.spearmanr(S, C)
out["ext_state_comp_spearman"] = [float(sc[0]), float(sc[1])]
I1, I0 = boot_idx(ye)
fa = lambda v: auc_rows(v[I1], v[I0])
out["state_term_minus_full"] = dict(
    est=auc(ye, S) - auc(ye, S + C), ci=ci(fa(S) - fa(S + C)), state=auc(ye, S), state_ci=ci(fa(S))
)

# ------------------------------------------------ 3. composition attenuation path  eta(w) = b0 + S + w C
w = np.round(np.concatenate([np.arange(0, 0.3, 0.005), np.arange(0.3, 1.5001, 0.02)]), 4)
path = [
    dict(
        weight=x,
        auroc=auc(ye, S + x * C),
        lo=ci(fa(S + x * C))[0],
        hi=ci(fa(S + x * C))[1],
        brier=float(np.mean((expit(ex.intercept.values + S + x * C) - ye) ** 2)),
        called_AA=int((ex.intercept.values + S + x * C >= 0).sum()),
    )
    for x in w
]
pd.DataFrame(path).to_csv(R / "composition_attenuation_path.csv", index=False)
off = ex.logit.values
b0 = ex.intercept.values
out["threshold"] = dict(
    n_nonneg_without_comp_AA=int(((b0 + S)[ye == 1] >= 0).sum()),
    n_nonneg_without_comp_HC=int(((b0 + S)[ye == 0] >= 0).sum()),
    comp_range=[float(C.min()), float(C.max())],
    state_range=[float(S.min()), float(S.max())],
    max_logit=float(off.max()),
    intercept=float(b0[0]),
)

# ------------------------------------------------ 4. probability quality: location error versus everything else
pr = pd.read_csv(E / "external_predictions.csv")
rows = []
for m, g in pr.groupby("model"):
    y = g.true.values
    e = logit(g.p_AA.values)
    p = g.p_AA.values
    d = brentq(
        lambda d: expit(e + d).sum() - y.sum(), -40, 40
    )  # outcome-informed diagnostic, not a deployable correction
    lo = []
    for i in range(len(y)):  # leave-one-donor-out version of the same location shift
        k = np.arange(len(y)) != i
        di = brentq(lambda d: expit(e[k] + d).sum() - y[k].sum(), -40, 40)
        lo.append(expit(e[i] + di))
    b = lambda q: float(np.mean((q - y) ** 2))
    rows.append(
        dict(
            model=SHORT[m],
            expected_AA=p.sum(),
            observed_AA=int(y.sum()),
            E_over_O=p.sum() / y.sum(),
            shift_logit=d,
            brier=b(p),
            brier_shifted=b(expit(e + d)),
            brier_shifted_loo=b(np.array(lo)),
            brier_AA=float(np.mean((p[y == 1] - 1) ** 2)),
            brier_HC=float(np.mean(p[y == 0] ** 2)),
            logit_sd=float(e.std(ddof=1)),
        )
    )
pd.DataFrame(rows).set_index("model").loc[ORDER].to_csv(R / "probability_location_analysis.csv")

# ------------------------------------------------ 5. donor influence
rows = []
for m, g in pr.groupby("model"):
    y, s, d = g.true.values, g.p_AA.values, g.donor.values
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        rows.append(dict(model=SHORT[m], left_out=d[i].split(":")[1], auroc=auc(y[k], s[k])))
jk = pd.DataFrame(rows)
jk.to_csv(R / "leave_one_donor_influence.csv", index=False)
out["jackknife_range"] = {k: [float(v.min()), float(v.max())] for k, v in jk.groupby("model").auroc}

# ------------------------------------------------ 6. cell-type-resolved state evidence, max-statistic permutation over types
rng = np.random.default_rng(1)
rows = []
for m in ["CACE", "A2", "A3"]:
    g = con[con.m == m]
    y = g.y.values
    cols = [c for c in g if c.startswith("state[") and g[c].notna().all() and np.ptp(g[c].values) > 0]
    X = g[cols].values
    Rk = np.apply_along_axis(stats.rankdata, 0, X)
    n1 = y.sum()
    n0 = len(y) - n1
    A = lambda yy: (Rk[yy == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    obs = A(y)
    null = np.array([A(rng.permutation(y)) for _ in range(NP)])
    mx = null.max(1)
    P, N = boot_idx(y)
    for j, c in enumerate(cols):
        v = X[:, j]
        b = auc_rows(v[P], v[N])
        rows.append(
            dict(
                model=m,
                cell_type=c[6:-1],
                auroc=obs[j],
                lo=ci(b)[0],
                hi=ci(b)[1],
                n_nonzero=int((v != 0).sum()),
                mean_AA=v[y == 1].mean(),
                mean_HC=v[y == 0].mean(),
                sd=v.std(ddof=1),
                p_perm=(1 + (null[:, j] >= obs[j] - 1e-12).sum()) / (NP + 1),
                p_maxT=(1 + (mx >= obs[j] - 1e-12).sum()) / (NP + 1),
            )
        )
pd.DataFrame(rows).to_csv(R / "state_evidence_by_cell_type.csv", index=False)


# ------------------------------------------------ 7. effect-direction agreement with marginal-expected agreement
def agree(a, b):
    n = len(a)
    o = np.mean((a > 0) == (b > 0))
    p, q = np.mean(a > 0), np.mean(b > 0)
    ex_ = p * q + (1 - p) * (1 - q)
    return dict(
        n=n,
        same=int(round(o * n)),
        observed=o,
        positive_dev=int((a > 0).sum()),
        positive_ext=int((b > 0).sum()),
        expected=ex_,
        kappa=(o - ex_) / (1 - ex_),
        spearman=float(stats.spearmanr(a, b)[0]),
    )


mo = pd.read_csv(E / "module_effects.csv").dropna(subset=["g_dev", "g_ext"])
out["module_agreement"] = agree(mo.g_dev.values, mo.g_ext.values)
out["module_agreement"]["both_ge_0.5"] = int(mo["retained_g_ge_0.5_both"].astype(bool).sum())
out["module_by_type"] = {t: agree(g.g_dev.values, g.g_ext.values) for t, g in mo.groupby("cell_type")}
out["module_min_q"] = [float(mo.q_BH_dev.min()), float(mo.q_BH_ext.min())]
ce = pd.read_csv(E / "composition_effects.csv")
pv = ce.pivot(index="cell_type", columns="contrast", values="hedges_g")
d1 = pv["disease effect in development (AA - CTRL)"]
d2 = pv["disease effect in GSE316832 (AA - CTRL)"]
out["composition_agreement"] = agree(d1.values, d2.values)
pc = ce.pivot(index="cell_type", columns="contrast", values="g_CLR")
out["composition_agreement_CLR"] = agree(
    pc["disease effect in development (AA - CTRL)"].values, pc["disease effect in GSE316832 (AA - CTRL)"].values
)

# ------------------------------------------------ 8. composition displacement and composition evidence
ad = pd.read_csv(E / "aitchison_distance_to_dev_controls.csv")
x = ex.merge(ad[["biopsy", "aitchison_from_dev_controls"]], on="biopsy")
r = stats.spearmanr(x.aitchison_from_dev_controls, x.composition)
out["aitchison_vs_comp"] = [float(r[0]), float(r[1])]
r = stats.spearmanr(x.aitchison_from_dev_controls, x.state_total)
out["aitchison_vs_state"] = [float(r[0]), float(r[1])]
x[["biopsy", "donor", "y", "aitchison_from_dev_controls", "composition", "state_total", "logit"]].to_csv(
    R / "displacement_vs_evidence.csv", index=False
)
out["aitchison_medians"] = {
    f"{a}_{b}": float(v) for (a, b), v in ad.groupby(["cohort", "y"]).aitchison_from_dev_controls.median().items()
}
pr["m"] = pr.model.map(SHORT)
pr.pivot(index="donor", columns="m", values="p_AA")[ORDER].corr("spearman").to_csv(R / "model_rank_agreement.csv")


# ------------------------------------------------ 9. sampling precision of an AUROC (Hanley-McNeil) for design of a follow-up study
def se(A, n1, n0):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return np.sqrt((A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0))


z = stats.norm.ppf


def n_width(A, h):
    return next(n for n in range(5, 2000) if 1.96 * se(A, n, n) <= h)


def n_power(A, a=0.05, b=0.8):
    return next(n for n in range(5, 2000) if (A - 0.5) >= z(1 - a / 2) * se(0.5, n, n) + z(b) * se(A, n, n))


out["planning"] = {
    str(A): dict(n_per_group_halfwidth_0_10=n_width(A, 0.10), n_per_group_power80=n_power(A))
    for A in (0.65, 0.70, 0.75, 0.80)
}
out["planning"]["min_detectable_AUROC_12v11_power80"] = float(
    brentq(lambda A: (A - 0.5) - z(0.975) * se(0.5, 12, 11) - z(0.8) * se(A, 12, 11), 0.55, 0.99)
)
(R / "derived_statistics.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- external ordering of the state term when one cell type's contribution is omitted (coefficients unchanged)
_d = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
_y = pd.read_csv(E / "external_predictions.csv").drop_duplicates("donor").set_index("donor").true
_rows = []
for _m, _g in _d.groupby("model"):
    if _m.startswith("A1"):
        continue
    _g = _g.set_index("donor")
    _lab = _y.loc[_g.index].values
    _c = [k for k in _g if k.startswith("state[")]
    _S = _g[_c].fillna(0)

    def _auc(s):
        D = s[_lab == 1][:, None] - s[_lab == 0]
        return ((D > 0) + 0.5 * (D == 0)).mean()

    _full = _S.sum(axis=1).values
    for k in _c:
        _rows.append(
            dict(
                model=_m.split()[0], omitted=k[6:-1], auroc_state=_auc(_full), auroc_without=_auc(_full - _S[k].values)
            )
        )
pd.DataFrame(_rows).to_csv(R / "state_leave_one_type_out.csv", index=False)

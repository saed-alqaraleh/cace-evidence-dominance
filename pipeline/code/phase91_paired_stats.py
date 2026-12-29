"""Phase 91 — POST-HOC paired donor-level comparisons from saved predictions (no model is re-run).
Models: composition-only (A1), state-only (A2), CACE, A3, XGBoost (B1) [+ B4, F2, B6 optional]. Metrics: AUROC, Brier, log-loss.
Per pair (A, B) and metric: observed difference A-B, stratified donor-bootstrap 95% CI (5,000 resamples, same resamples for both models),
and share_A_better = share of resamples in which A is better than B, i.e. diff > 0 for AUROC and diff < 0 for Brier / log-loss (ties count 1/2).
In external_paired_comparisons.csv (phase81) the column `share_A_better` counts diff > 0 for every metric, including the loss metrics.
Usage: python src/phase91_paired_stats.py [results_dir]   (default outputs/results)"""
import os, sys, itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/alopecia-sc/outputs/results")
NB, SEED = 5000, 0
def auc(y, p):
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def brier(y, p): return float(np.mean((p - y) ** 2))
def ll(y, p): q = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
F = dict(AUROC=(auc, +1), Brier=(brier, -1), log_loss=(ll, -1))            # (function, +1 = higher is better, -1 = lower is better)
SHORT = {"CACE primary": "CACE", "A3 no reliability weighting": "A3", "A1 composition only (interpretation)": "A1_composition", "A2 state only (interpretation)": "A2_state",
         "B4 cell-type pseudobulk + LR": "B4", "F2 concatenation + nested C": "F2", "B1 cell-level XGBoost": "B1_XGBoost", "B6 Deep Sets (mean of 5 seeds)": "B6"}
PAIRS = [("A1_composition", "A2_state"), ("CACE", "A2_state"), ("A1_composition", "CACE"), ("CACE", "B1_XGBoost"), ("A1_composition", "B1_XGBoost"), ("A2_state", "B1_XGBoost"), ("CACE", "A3")]
def run(tag):
    P = pd.read_csv(f"{RES}/{tag}_predictions.csv"); P["m"] = P.model.map(SHORT)
    W = P.pivot(index="donor", columns="m", values="p_AA"); y = P.drop_duplicates("donor").set_index("donor").loc[W.index, "true"].values.astype(int)
    rng = np.random.default_rng(SEED); i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    idx = [np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]) for _ in range(NB)]
    rows = []
    for a, b in PAIRS:
        for met, (f, sgn) in F.items():
            pa, pb = W[a].values, W[b].values
            d = np.array([f(y[i], pa[i]) - f(y[i], pb[i]) for i in idx]); obs = f(y, pa) - f(y, pb)
            better = sgn * d; share = float((better > 0).mean() + 0.5 * (better == 0).mean())
            rows.append(dict(dataset=tag, A=a, B=b, metric=met, A_value=f(y, pa), B_value=f(y, pb), diff_A_minus_B=obs, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                             A_better_means=("higher" if sgn > 0 else "lower"), share_A_better=share, ci_excludes_0=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)))
    return pd.DataFrame(rows)
out = pd.concat([run(t) for t in ["external", "external_legacyQC"] if os.path.exists(f"{RES}/{t}_predictions.csv")])
out.round(4).to_csv(f"{RES}/posthoc_paired_comparisons.csv", index=False)
print(out.round(3).drop(columns=["A_better_means"]).to_string(index=False)); print(f"\n[✓] {RES}/posthoc_paired_comparisons.csv")

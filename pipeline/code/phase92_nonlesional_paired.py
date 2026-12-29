"""Phase 92 — SECONDARY analysis of non-lesional AA, after the primary results were saved. Inputs: external_predictions.csv (lesional vs control)
and external_nonles_predictions.csv (non-lesional vs control), both from the same frozen models trained on the same development donors.
Outputs: outputs/results/posthoc/E_nonlesional_paired.csv (per model: mean P(AA) by class, paired lesional-minus-non-lesional difference in patients with both biopsies,
exact two-sided Wilcoxon signed-rank p, sign counts). Descriptive. Usage: python src/phase92_nonlesional_paired.py"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lodo_utils import RES
L = pd.read_csv(f"{RES}/external_predictions.csv"); Nn = pd.read_csv(f"{RES}/external_nonles_predictions.csv")
strip = lambda d: d.assign(pid=d.donor.astype(str).str.replace(r"^GSE316832(_nonles)?:", "", regex=True))        # donor ids carry the dataset prefix
C0 = strip(L); C0 = C0[C0.true == 0]; L = strip(L[L.true == 1]); Nn = strip(Nn[Nn.true == 1])
rows = []
for m in sorted(L.model.unique()):
    l = L[L.model == m].set_index("pid").p_AA; n = Nn[Nn.model == m].set_index("pid").p_AA; c = C0[C0.model == m].p_AA; both = sorted(set(l.index) & set(n.index))
    d = (l[both] - n[both]).values; p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
    rows.append(dict(model=m, mean_p_CTRL=c.mean(), mean_p_nonlesional=n.mean(), mean_p_lesional=l.mean(), n_pairs=len(both), mean_paired_diff_lesional_minus_nonles=float(d.mean()), n_lesional_higher=int((d > 0).sum()),
                     wilcoxon_exact_p=p, ordering_CTRL_lt_NL_lt_LS=bool(c.mean() < n.mean() < l.mean())))
R = pd.DataFrame(rows); os.makedirs(f"{RES}/posthoc", exist_ok=True); R.round(4).to_csv(f"{RES}/posthoc/E_nonlesional_paired.csv", index=False); print(R.round(3).to_string(index=False))
M = pd.read_csv(f"{RES}/external_nonles_metrics.csv"); print("\nnon-lesional vs control (frozen models):\n", M[["model", "n_AA", "n_CTRL", "AUROC", "AUROC_CI95", "Brier", "log_loss"]].round(3).to_string(index=False))

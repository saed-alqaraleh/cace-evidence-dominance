"""
Phase 72 — CACE experiment E6: controlled composition perturbation, DIRECT vs FULL effect.
For every held-out donor/biopsy (model trained on the other donors, primary configuration, plus A1, A2, A5 as comparators):
  scenarios  S1 T cells x0.5 | S2 T cells x2 | S3 composition swapped to the mean of the opposite-class training donors
  DIRECT : only the composition input is replaced; reliability weights and cell-state profiles are held fixed
  FULL   : cells are resampled (with replacement, N assigned cells) to the target composition and everything is recomputed (20 repetitions)
  d_comp / d_state = change of the composition term / state term of the logit.  Infeasible (needs a type the biopsy lacks) = recorded, never forced.
Usage: python src/phase72_cace_perturbation.py [--synthetic] [--reps 20]
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cace_lib import *
SYN = "--synthetic" in sys.argv; tag = "cace_synthetic" if SYN else "cace"
NREP = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 20
os.makedirs(RES, exist_ok=True); cd = load_cells(SYN); rep = cd.represent(cd.subsample(None, 0))
SCEN = ["S0_null_resample", "S1_Tx0.5", "S2_Tx2", "S3_swap_to_opposite_class"]
VAR = [("CACE primary", {}), ("A1 composition only", dict(use_state=False)), ("A2 state only", dict(use_comp=False)),
       ("A5 simple fusion (single penalty + hard rule)", dict(lam_c=10.0, reliability="hard"))]
rows, t0 = [], time.time()
for name, cfg in VAR:
    _, models, _ = lodo(cd, rep, cfg)
    for d, mo in models.items():
        rows += [dict(variant=name, **r) for r in perturb_donor(cd, rep, mo, d, SCEN, NREP, seed=0)]
    print(f"  {name} done ({time.time() - t0:.0f}s)")
R = pd.DataFrame(rows); R["d_p"] = R.p_after - R.p_before; R["y"] = R.donor.map(dict(zip(cd.donor, cd.y)))
# NULL CONTROL (added on 14 Nov 2026, after the first run): S0 resamples cells to the OBSERVED composition,
# so any change is a pure resampling artefact. Net full effect = full effect of the scenario minus the S0 full effect of the same biopsy.
nul = R[(R.scenario == "S0_null_resample") & (R.effect == "full")].set_index(["variant", "biopsy"])[["d_logit", "d_comp", "d_state", "p_after"]]
for c in ["d_logit", "d_comp", "d_state"]:
    R[c + "_net"] = R[c] - R.set_index(["variant", "biopsy"]).index.map(lambda k: nul[c].get(k, np.nan)).values * (R.effect == "full").values
R["d_p_net"] = R.p_after - R.p_before - (R.set_index(["variant", "biopsy"]).index.map(lambda k: nul["p_after"].get(k, np.nan)).values - R.p_before) * (R.effect == "full").values
R.to_csv(f"{RES}/{tag}_perturbation_biopsy.csv", index=False)
def agg(g):
    f = g[g.feasible]
    return pd.Series(dict(n_biopsies=len(g), n_infeasible=int((~g.feasible).sum()), mean_dP=f.d_p.mean(), mean_dLogit=f.d_logit.mean(),
                          mean_d_comp=f.d_comp.mean(), mean_d_state=f.d_state.mean(), mean_dP_net=f.d_p_net.mean(), mean_dLogit_net=f.d_logit_net.mean(), mean_d_comp_net=f.d_comp_net.mean(), mean_d_state_net=f.d_state_net.mean(),
                          share_via_composition=(f.d_comp.sum() / f.d_logit.sum()) if abs(f.d_logit.sum()) > 1e-9 else np.nan,
                          mean_SD_of_P_after_resampling=f.sd_p_after.mean()))
S = R.groupby(["variant", "scenario", "effect"], sort=False).apply(agg).reset_index().round(4)
S.to_csv(f"{RES}/{tag}_perturbation_summary.csv", index=False)
open(f"{RES}/{tag}_perturbation.md", "w").write("# CACE — controlled composition perturbation (E6)\n\n" + S.to_markdown(index=False) + "\n\n"
    "* direct = composition input changed, reliability weights and state profiles fixed (model-structure effect); full = cells resampled and every representation recomputed.\n"
    "* share_via_composition = total change of the composition term / total change of the logit. Values < 1 in the full effect show how much of the change leaks through the state term.\n"
    "* S0 = null control (resample to the observed composition): its full-effect change is pure resampling artefact; the *_net columns subtract it.\n"
    "* S3 uses the held-out donor's true label only to choose the direction of the scenario; it never enters a prediction. The intervention applies to the CACE family.\n")
print(S.to_string(index=False)); print(f"\n[✓] {RES}/{tag}_perturbation.md")

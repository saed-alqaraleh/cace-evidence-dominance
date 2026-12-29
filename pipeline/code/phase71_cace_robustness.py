"""
Phase 71 — CACE experiments E4 (cell-sampling sensitivity) and E5 (multi-seed reproducibility).
Every biopsy is sub-sampled to at most CAP cells (uniformly, without replacement; CAP in {500, 1000, 1500, all}); 5 seeds (0-4) for each CAP
(all cells is deterministic: one run). The whole pipeline (counts, module scores, standardisation, fit) is recomputed in every run.
Variants: CACE primary, A1 composition only, A3 hard rule, A5 simple fusion (same compact features).
Reported: AUROC / Brier per run, mean and SD over seeds, and PREDICTION STABILITY = mean over donors of the SD of P(AA) across seeds,
plus the number of donors whose predicted class (threshold 0.5) changes between seeds.
Usage: python src/phase71_cace_robustness.py [--synthetic]
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cace_lib import *
SYN = "--synthetic" in sys.argv; tag = "cace_synthetic" if SYN else "cace"
os.makedirs(RES, exist_ok=True); cd = load_cells(SYN)
VAR = [("CACE primary", {}), ("A1 composition only", dict(use_state=False)), ("A3 hard minimum-cell rule", dict(reliability="hard")),
       ("A5 simple fusion (single penalty + hard rule)", dict(lam_c=10.0, reliability="hard"))]
runs, t0 = [], time.time()
for cap in CAPS:
    for seed in (SEEDS if cap else SEEDS[:1]):
        rep = cd.represent(cd.subsample(cap, seed))
        for name, cfg in VAR:
            res, _, _ = lodo(cd, rep, cfg); m = summarize(res, cd, name, n_boot=0)
            runs.append(dict(variant=name, cap=cap or "all", seed=seed, AUROC=m["AUROC"], Brier=m["Brier"], balanced_accuracy=m["balanced_accuracy"],
                             **{f"p[{d}]": r["p"] for d, r in res.items()}))
    print(f"  cap={cap or 'all'} done ({time.time() - t0:.0f}s)")
R = pd.DataFrame(runs); R.to_csv(f"{RES}/{tag}_robustness_runs.csv", index=False)
pc = [c for c in R.columns if c.startswith("p[")]; rows = []
for (v, cap), g in R.groupby(["variant", "cap"], sort=False):
    P = g[pc].values; flips = int(((P >= .5).any(0) & ~(P >= .5).all(0)).sum()) if len(g) > 1 else 0
    rows.append(dict(variant=v, cap=cap, n_runs=len(g), AUROC_mean=g.AUROC.mean().round(3), AUROC_sd=g.AUROC.std(ddof=0).round(3), Brier_mean=g.Brier.mean().round(3),
                     Brier_sd=g.Brier.std(ddof=0).round(3), stability_mean_donor_SD_of_p=round(float(P.std(0).mean()), 4) if len(g) > 1 else 0.0,
                     max_donor_SD_of_p=round(float(P.std(0).max()), 4) if len(g) > 1 else 0.0, donors_with_class_flip=flips))
S = pd.DataFrame(rows); S.to_csv(f"{RES}/{tag}_robustness_summary.csv", index=False)
open(f"{RES}/{tag}_robustness.md", "w").write("# CACE — cell-sampling sensitivity (E4) and seed reproducibility (E5)\n\n" + S.to_markdown(index=False) +
    "\n\n* 'all' = no sub-sampling (deterministic). Lower SD of P(AA) across seeds = more stable donor scores. With 7 donors, class flips matter more than small AUROC differences.\n")
print(S.to_string(index=False)); print(f"\n[✓] {RES}/{tag}_robustness.md")

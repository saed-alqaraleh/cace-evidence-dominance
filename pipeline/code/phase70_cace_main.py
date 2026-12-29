"""
Phase 70 — CACE development experiments E1, E2, E3, E7, E8
  E1 primary CACE (fixed configuration)    E2 sensitivity set (7 configs, one factor at a time, all reported)
  E3 ablations A1-A6                       E7 probability quality     E8 time
Development cohort GSE212447 only (punch controls, leave-one-donor-out). GSE316832 is NOT read by this script.
Usage: python src/phase70_cace_main.py [--synthetic]     (--synthetic = code test on simulated data, writes to $AA_ROOT/outputs/results)
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cace_lib import *

SYN = "--synthetic" in sys.argv
os.makedirs(RES, exist_ok=True)
tag = "cace_synthetic" if SYN else "cace"
t0 = time.time(); cd = load_cells(SYN)
print(f"[data] biopsies={cd.B} donors={len(set(cd.donor))} (AA={len(set(cd.donor[cd.y==1]))}, CTRL={len(set(cd.donor[cd.y==0]))}) cells={len(cd.b)} types={cd.types}")
print("[modules] genes present:", {m: len(g) for m, g in cd.modgenes.items()}, " load %.0fs" % (time.time() - t0))
rep = cd.represent(cd.subsample(None, 0))
unas = pd.DataFrame(dict(biopsy=cd.meta.index, donor=cd.donor, y=cd.y, assigned_cells=rep["N"].sum(1), unassigned_cells=rep["U"]))
unas["unassigned_fraction"] = (unas.unassigned_cells / (unas.assigned_cells + unas.unassigned_cells)).round(3); unas.to_csv(f"{RES}/{tag}_unassigned_policy_U1.csv", index=False)

variants = [("E1 CACE primary", {})] + [(f"E2 sensitivity: {n}", c) for n, c in SENSITIVITY[1:]] + [(f"E3 {n}", c) for n, c in ABLATIONS]
M, PR, CONTR, W, TIME = [], [], [], [], []
for name, cfg in variants:
    res, models, tm = lodo(cd, rep, cfg)
    m = summarize(res, cd, name); M.append(m); TIME.append(dict(model=name, **tm))
    for d, r in res.items():
        PR.append(dict(model=name, donor=d, true=r["y"], p_AA=r["p"], pred=int(r["p"] >= .5)))
        CONTR.append(dict(model=name, donor=d, true=r["y"], logit=r["eta"], intercept=r["intercept"], composition=r["comp"], state_total=r["state"],
                          **{f"state[{k}]": v for k, v in r["state_by_type"].items()}))
    if name == "E1 CACE primary":
        for d, mo in models.items(): W += [dict(heldout=d, **w) for w in mo.weights(cd)]
    print(f"  {name:<58} AUROC={m['AUROC']:.3f} bAcc={m['balanced_accuracy']:.3f} Brier={m['Brier']:.3f} range={m['score_range']}")
Mt = pd.DataFrame(M); cols = ["model", "AUROC", "AUROC_CI95_bootstrap", "balanced_accuracy", "macro_F1", "sensitivity", "specificity", "Brier", "log_loss",
                              "mean_p_AA_in_AA", "mean_p_AA_in_CTRL", "score_range", "TN", "FP", "FN", "TP"]
Mt[cols].to_csv(f"{RES}/{tag}_metrics.csv", index=False); pd.DataFrame(PR).to_csv(f"{RES}/{tag}_predictions.csv", index=False)
pd.DataFrame(CONTR).to_csv(f"{RES}/{tag}_contributions.csv", index=False); pd.DataFrame(W).to_csv(f"{RES}/{tag}_weights_primary.csv", index=False)
pd.DataFrame(TIME).to_csv(f"{RES}/{tag}_timing.csv", index=False)
json.dump(dict(spec="CACE_Technical_Specification_v2.md", primary=PRIMARY, sensitivity=[n for n, _ in SENSITIVITY], ablations=[n for n, _ in ABLATIONS],
               modules=MODULES, modules_present={m: g for m, g in cd.modgenes.items()}, types=cd.types, env=env_info(), synthetic=SYN),
          open(f"{RES}/{tag}_config.json", "w"), indent=1)
pv = pd.DataFrame(PR).pivot(index="donor", columns="model", values="p_AA").round(3)
open(f"{RES}/{tag}_main.md", "w").write("\n".join([
    f"# CACE — development results ({'SYNTHETIC CODE TEST — not real data' if SYN else 'GSE212447, leave-one-donor-out'})\n", Mt[cols].to_markdown(index=False),
    "\n## Per-donor held-out P(AA)\n", pv.to_markdown(),
    "\n## Notes\n", "* donors are the independent observations (4 AA vs 3 CTRL); AUROC moves in steps of 1/12, and AUROC = 1.0 has probability 1/35 under label permutation.",
    f"* primary configuration fixed in advance: {PRIMARY}; sensitivity configurations are all reported, none selected.", ""]))
print(f"\n[✓] {RES}/{tag}_main.md   ({time.time() - t0:.0f}s)")

"""
Phase 73 — CACE development report: merges phase70/71/72 outputs and compares CACE (primary) with the reference comparators
B1, B4, F2, B6 READ from stage2_final_predictions.csv (nothing recomputed).
Outputs: outputs/results/cace_dev_report.md, cace_vs_comparators.csv, cace_vs_comparators.png
Usage: python src/phase73_cace_report.py [--synthetic]
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cace_lib import *
SYN = "--synthetic" in sys.argv; tag = "cace_synthetic" if SYN else "cace"
need = [f"{RES}/{tag}_{k}" for k in ("metrics.csv", "predictions.csv", "robustness_summary.csv", "perturbation_summary.csv", "contributions.csv")]
for p in need:
    if not os.path.exists(p): raise SystemExit(f"[!] missing {p} — run phase70, phase71, phase72 first")
M = pd.read_csv(need[0]); PR = pd.read_csv(need[1]); RB = pd.read_csv(need[2]); PT = pd.read_csv(need[3]); CT = pd.read_csv(need[4])
rows = []
prim = PR[PR.model == "E1 CACE primary"].sort_values("donor")
rows.append(dict(model="CACE primary", **donor_metrics(prim.true.values, prim.p_AA.values)))
ref = f"{RES}/stage2_final_predictions.csv"; names = {"B1": "B1", "B4": "B4", "F2": "F2", "B6": "B6"}
if os.path.exists(ref) and not SYN:
    A = pd.read_csv(ref)
    for k in names:
        g = A[A.model.str.startswith(k + " ") | (A.model.str.split().str[0] == k)].sort_values("donor")
        if len(g): rows.append(dict(model=g.model.iloc[0], **donor_metrics(g.true.values, g.p_AA.values)))
else: print("[i] comparators not merged (synthetic run or stage2_final_predictions.csv missing)")
C = pd.DataFrame(rows)[["model", "AUROC", "AUROC_CI95_bootstrap", "balanced_accuracy", "macro_F1", "sensitivity", "specificity", "Brier", "log_loss",
                        "mean_p_AA_in_AA", "mean_p_AA_in_CTRL", "score_range", "TN", "FP", "FN", "TP"]]
C.to_csv(f"{RES}/{tag}_vs_comparators.csv", index=False)
pv = pd.concat([PR[PR.model == "E1 CACE primary"].set_index("donor").p_AA.rename("CACE primary")] +
               ([A[A.model.isin(C.model[1:])].pivot(index="donor", columns="model", values="p_AA")] if (os.path.exists(ref) and not SYN) else []), axis=1)
pv.insert(0, "true", PR[PR.model == "E1 CACE primary"].set_index("donor").true); pv = pv.round(3)
ctr = CT[CT.model == "E1 CACE primary"].set_index("donor").drop(columns="model").round(3)
abl = M[M.model.str.contains("E3|E2")][["model", "AUROC", "balanced_accuracy", "Brier", "log_loss", "score_range"]]
md = [f"# CACE — development report ({'SYNTHETIC CODE TEST' if SYN else 'GSE212447, LODO, 7 donors'})\n",
      "Development cohort only; GSE316832 is not read.\n",
      "## 1. CACE vs reference comparators (donor-level, leave-one-donor-out)\n", C.to_markdown(index=False),
      "\n### Per-donor held-out P(AA)\n", pv.to_markdown(),
      "\n## 2. Where each prediction comes from (logit contributions, primary CACE)\n", ctr.to_markdown(),
      "\n## 3. Sensitivity (E2) and ablations (E3)\n", abl.to_markdown(index=False),
      "\n## 4. Cell-sampling sensitivity and seeds (E4/E5)\n", RB.to_markdown(index=False),
      "\n## 5. Composition perturbation: direct vs full effect (E6)\n", PT.to_markdown(index=False),
      "\n## 6. Notes\n",
      "* 7 donors (4 AA, 3 CTRL): AUROC moves in steps of 1/12; perfect ranking has probability 1/35 under label permutation. Comparisons are descriptive.",
      "* H1, H2 and H3 correspond to CACE vs A4/A5, CACE vs A3, and A1 vs CACE with E6.",
      "* No hyper-parameter was chosen on outer results.", ""]
open(f"{RES}/{tag}_dev_report.md", "w").write("\n".join(md))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = [c for c in pv.columns if c != "true"]; fig, ax = plt.subplots(figsize=(1.8 * len(cols) + 2, 4.2))
    for i, c in enumerate(cols):
        for j, (d, r) in enumerate(pv.iterrows()):
            ax.scatter(i + (j - len(pv) / 2) * .05, r[c], c="#c0392b" if r["true"] else "#2471a3", s=40)
    ax.axhline(.5, ls="--", c="grey", lw=.8); ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[:22] for c in cols], fontsize=8)
    ax.set_ylabel("held-out donor P(AA)"); ax.set_title("red = AA, blue = CTRL"); plt.tight_layout(); plt.savefig(f"{RES}/{tag}_vs_comparators.png", dpi=160)
except Exception as e: print("[i] figure skipped:", e)
print(C.to_string(index=False)); print(f"\n[✓] {RES}/{tag}_dev_report.md")

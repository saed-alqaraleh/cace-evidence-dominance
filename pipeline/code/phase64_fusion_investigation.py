"""
Phase 64 — effect of regularisation and of the weighting between composition (B3 features) and cell-type expression
(B4 features) on the fusion model B5.

Predefined candidates (small set, fixed BEFORE running; GSE212447 punch, leave-one-donor-out, donors independent):
  F0  B5 reference         block-equalised fusion, C = 0.1                       (result of phase63, recomputed)
  F1  plain concatenation  standardised [composition | expression], C = 0.1
  F2  concat + tuned C     plain concatenation, C in {0.01, 0.1, 1, 10}            (nested)
  F3a equalised + tuned C  original weighting, C in {0.1, 1, 10, 100}             (isolates the REGULARISATION hypothesis)
  F3  weighted fusion      equalised, composition block x alpha in {1, 2, 4}, C in {0.1, 1, 10}   (WEIGHTING + regularisation, nested)
  F4  late fusion          mean of the probabilities of separately trained B3 and B4 models (C = 0.1), no tuning
Nested validation: for every outer held-out donor, hyper-parameters are chosen by an INNER leave-one-donor-out over the
remaining training donors (features rebuilt inside each inner fold), criterion = log-loss (ties -> smaller C / alpha = 1).
Nothing about the outer held-out donor is used for any choice.
Outputs: outputs/results/stage2_fusion_{metrics,predictions,selected_hyperparameters}.csv, stage2_fusion.md
Usage: python src/phase64_fusion_investigation.py
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_lib import *
from sklearn.metrics import log_loss

ctx = Stage2()
meta, y, donors, yd = ctx.meta, ctx.y, ctx.donors, ctx.yd
GRID = {"F2": [dict(mode="concat", alpha=1.0, C=C) for C in (0.01, 0.1, 1, 10)],
        "F3a": [dict(mode="equalized", alpha=1.0, C=C) for C in (0.1, 1, 10, 100)],
        "F3": [dict(mode="weighted", alpha=a, C=C) for a in (1, 2, 4) for C in (0.1, 1, 10)]}


def fold_blocks(tr, te):
    a3, b3, _ = ctx.feat_B3(tr, te); a4, b4, _ = ctx.feat_B4(tr, te)
    return std_blocks(a3, b3, a4, b4)


def inner_select(tr_biopsies, grid):
    """inner LODO over the training donors; returns the grid point with the lowest pooled log-loss"""
    tdon = sorted(meta.loc[tr_biopsies, "donor"].unique())
    losses = np.zeros(len(grid)); probs = {i: {} for i in range(len(grid))}
    for e in tdon:
        te2 = [b for b in tr_biopsies if meta.loc[b, "donor"] == e]; tr2 = [b for b in tr_biopsies if meta.loc[b, "donor"] != e]
        y2 = y.loc[tr2].values
        if len(set(y2)) < 2: continue
        Z = fold_blocks(tr2, te2)
        for i, g in enumerate(grid):
            Xa, Xb = fuse(*Z, mode=g["mode"], alpha=g["alpha"])
            probs[i][e] = lr(Xa, y2, Xb, g["C"]).mean()
    for i in range(len(grid)):
        pe = np.array([probs[i][e] for e in tdon if e in probs[i]]); ye = np.array([y.loc[[b for b in tr_biopsies if meta.loc[b, "donor"] == e]].iloc[0] for e in tdon if e in probs[i]])
        losses[i] = log_loss(ye, np.clip(pe, 1e-6, 1 - 1e-6), labels=[0, 1])
    return int(np.argmin(losses)), losses          # argmin returns the first minimum = smallest C / alpha because grids are ordered


preds = {k: {} for k in ["F0", "F1", "F2", "F3a", "F3", "F4"]}
chosen = []
for d in donors:
    te = list(meta.index[meta.donor == d]); tr = list(meta.index[meta.donor != d])
    assert not set(tr) & set(te) and d not in set(meta.loc[tr, "donor"])
    ytr = y.loc[tr].values
    Z = fold_blocks(tr, te)
    for name, mode, alpha, C in [("F0", "equalized", 1.0, 0.1), ("F1", "concat", 1.0, 0.1)]:
        Xa, Xb = fuse(*Z, mode=mode, alpha=alpha); preds[name][d] = lr(Xa, ytr, Xb, C).mean()
    for name in ["F2", "F3a", "F3"]:
        i, losses = inner_select(tr, GRID[name]); g = GRID[name][i]
        Xa, Xb = fuse(*Z, mode=g["mode"], alpha=g["alpha"]); preds[name][d] = lr(Xa, ytr, Xb, g["C"]).mean()
        chosen.append(dict(heldout_donor=d, model=name, **g, inner_logloss=round(float(losses[i]), 4)))
    # late fusion: separate B3 and B4 models
    p3 = lr(Z[0], ytr, Z[1], 0.1).mean(); p4 = lr(Z[2], ytr, Z[3], 0.1).mean(); preds["F4"][d] = (p3 + p4) / 2
    print(f"  held-out {d:<18} true={'AA ' if yd[d] else 'CTRL'} " + " ".join(f"{k}={preds[k][d]:.2f}" for k in preds))

names = {"F0": "F0 B5 reference (equalised blocks, C=0.1)", "F1": "F1 plain concatenation (C=0.1)",
         "F2": "F2 concatenation + nested C", "F3a": "F3a equalised blocks + nested C",
         "F3": "F3 weighted fusion + nested (alpha, C)", "F4": "F4 late fusion (mean of B3 and B4 probabilities)"}
mrows, prows = [], []
for k, pr in preds.items():
    s = pd.Series(pr).reindex(donors)
    m = patient_metrics(yd.values, s.values); m.update(model=names[k], score_min=round(float(s.min()), 3), score_max=round(float(s.max()), 3),
                                                      score_sd=round(float(s.std()), 3)); mrows.append(m)
    prows += [dict(model=names[k], donor=d, true=int(yd[d]), p_AA=s[d], pred=int(s[d] >= 0.5)) for d in donors]
cols = ["model", "n_patients", "AUROC", "AUROC_CI95_bootstrap", "balanced_accuracy", "macro_F1", "sensitivity", "specificity", "Brier",
        "score_min", "score_max", "score_sd", "TN", "FP", "FN", "TP"]
M = pd.DataFrame(mrows)[cols]; Pr = pd.DataFrame(prows); Ch = pd.DataFrame(chosen)
M.to_csv(f"{RES}/stage2_fusion_metrics.csv", index=False); Pr.to_csv(f"{RES}/stage2_fusion_predictions.csv", index=False)
Ch.to_csv(f"{RES}/stage2_fusion_selected_hyperparameters.csv", index=False)
orig = M.set_index("model").loc[names["F0"]]
lines = ["# Stage 2 — fusion investigation (B5)\n", M.to_markdown(index=False),
         "\n## Hyper-parameters selected inside the training donors (nested)\n",
         Ch.groupby(["model", "mode", "alpha", "C"]).size().rename("n_outer_folds_chosen").reset_index().to_markdown(index=False),
         "\n## Per-donor held-out predictions\n", Pr.pivot(index="donor", columns="model", values="p_AA").round(3).to_markdown(),
         "\n## Reading guide\n",
         f"* F0 reproduces the original B5 (AUROC {orig.AUROC}, Brier {orig.Brier}, score range {orig.score_min}-{orig.score_max}).",
         "* Compare score_sd / score_range: a narrow range with a high Brier score indicates over-shrinkage.",
         "* F3a differs from F0 only by C (regularisation); F3 additionally changes the composition/expression weight; F1 and F2 remove the block weighting.",
         "* With 7 donors, one case-control pair corresponds to an AUROC step of 1/12.",
         f"* grids and criterion fixed in advance: {json.dumps(GRID)}; inner criterion = log-loss over inner held-out donors.", ""]
open(f"{RES}/stage2_fusion.md", "w").write("\n".join(lines))
json.dump(dict(grids=GRID, criterion="inner LODO log-loss", min_profile_cells=ctx.minp, top_per_type=ctx.topt), open(f"{RES}/stage2_fusion_config.json", "w"), indent=1)
print("\n", M.to_string(index=False)); print(f"\n[✓] {RES}/stage2_fusion.md")

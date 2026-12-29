"""
Phase 43 (--config dev|archived): cell-level XGBoost classifier, evaluated
with donor-separated folds (leave-one-donor-out) and reported at PATIENT level.

For each held-out donor d:
    train XGBoost on the cells of all OTHER donors,
    using the top-2000 variance genes of the training biopsies (dev) or a fixed list of 1,921 genes (archived),
    predict every cell of donor d, patient score = mean cell probability (also reports
    the fraction of cells called AA).
Patient-level AUROC / balanced accuracy / macro-F1 / confusion matrix are computed on
the pooled held-out patient scores.

Cells are capped per donor (default 1500, random seed 0) for training so that no donor
dominates and runtime stays reasonable; ALL cells of the held-out donor are scored.
Normalisation = total-count 1e4 + log1p (same as the original pipeline).
All QC-passing cells are used. Sex-linked genes inside the fixed list of 1,921 are reported and kept.

Runs: GSE212447 --controls punch only (GSE233906 is excluded; GSE316832 is not read).
Usage: python src/phase43_lodo_xgboost.py [--config dev|archived] [--max-cells 1500] [--fresh-only] [--also-all-controls]
Outputs: outputs/results/exp4_lodo_xgboost_{metrics,predictions}.csv + .md
"""
import sys, os
import numpy as np, pandas as pd, scipy.sparse as sp, joblib
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *

if "--gse233906-labels-geo" in sys.argv:
    raise SystemExit("[!] GSE233906 is excluded from supervised analyses.")
CONFIG = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "dev"
assert CONFIG in ("dev", "archived")
# default of 1500 cells/donor, written to the output
maxc = int(sys.argv[sys.argv.index("--max-cells") + 1]) if "--max-cells" in sys.argv else 1500
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0   # training-cell sampling seed
XSEED = int(sys.argv[sys.argv.index("--xgb-seed") + 1]) if "--xgb-seed" in sys.argv else 42
FRESH = "--fresh-only" in sys.argv
SUF = {"dev": "_dev_evalall", "archived": "_repro"}[CONFIG] + ("_freshonly" if FRESH else "")
if CONFIG == "archived":
    set_archived(True)
    feats_all = [g.upper() for g in joblib.load(f"{ROOT}/models/xgb_human_clean.joblib")["genes"]]
    print(f"[archived] original model features: {len(feats_all)}")
T212 = "GSE212447_punch_freshonly" if FRESH else "GSE212447_punchCTRL_vs_AA"
configs = [(T212, "GSE212447", "punch")]
if "--also-all-controls" in sys.argv:
    configs.append(("GSE212447_allCTRL_vs_AA", "GSE212447", "all"))
LAB = "file"
FOLDFEATS = []


mrows, prows, cmtxt = [], [], []
for tag, ds, ctl in configs:
    print(f"\n=== {tag}")
    obs, allgenes = dev_obs(ds, controls=ctl, labels=LAB, fresh_only=FRESH)
    # archived: cap applies to training AND scoring (as recorded). dev: the cap applies to TRAINING ONLY,
    # every eligible cell of the held-out donor is scored.
    if CONFIG == "archived":
        rng0 = np.random.RandomState(0)
        keep = []
        for d, g in obs.groupby("donor"):
            ix = g.rowidx.values
            keep.append(rng0.choice(ix, maxc, replace=False) if len(ix) > maxc else ix)
        keep = np.sort(np.concatenate(keep))
    else:
        keep = np.sort(obs.rowidx.values)
    sel = obs.set_index("rowidx").loc[keep]
    if CONFIG == "archived":
        genes_av = [g for g in feats_all if g in set(allgenes)]
        fold_cols = None
    else:
        # DEV: per-fold features from TRAINING biopsies' pseudobulk (development cohort only); load their union once
        Pb, metab, yb = pseudobulk_biopsy(ds, controls=ctl, fresh_only=FRESH)
        fold_cols = {}
        for dd in sorted(set(sel["donor"])):
            trb = metab.index[metab.donor != dd]
            fold_cols[dd] = fold_features(Pb, trb, 2000)
            FOLDFEATS += [dict(dataset=tag, fold_heldout_donor=dd, rank=i + 1, gene=g) for i, g in enumerate(fold_cols[dd])]
        genes_av = sorted(set().union(*fold_cols.values()))
    print(f"   features loaded: {len(genes_av)} | cells used={len(keep)} of {len(obs)} | donors={obs.donor.nunique()} | cap={maxc}/donor")
    X, genes, _ = load_cells_subset(ds, genes_av, keep)
    gix = {g: i for i, g in enumerate(genes)}
    y = sel["label"].values; don = sel["donor"].values
    donors = sorted(set(don)); rng = np.random.RandomState(SEED if CONFIG == 'dev' else 0)
    plab = {d: int(y[don == d][0]) for d in donors}
    score, frac = {}, {}
    for d in donors:
        tr_idx = []
        for o in donors:
            if o == d: continue
            ix = np.where(don == o)[0]
            tr_idx.append(rng.choice(ix, maxc, replace=False) if len(ix) > maxc else ix)
        tr_idx = np.concatenate(tr_idx); te = np.where(don == d)[0]
        # leakage guards: no held-out cell and no held-out donor in the training set
        assert d not in set(don[tr_idx]) and len(set(tr_idx) & set(te)) == 0
        ytr = y[tr_idx]
        if len(set(ytr)) < 2:
            score[d] = np.nan; continue
        spw = (ytr == 0).sum() / (ytr == 1).sum()
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=spw,
                                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                n_jobs=4, random_state=XSEED if CONFIG == 'dev' else 42)
        cidx = slice(None) if fold_cols is None else [gix[g] for g in fold_cols[d]]
        clf.fit(X[tr_idx][:, cidx], ytr)
        pr = clf.predict_proba(X[te][:, cidx])[:, 1]
        score[d] = float(pr.mean()); frac[d] = float((pr >= 0.5).mean())
        print(f"   held-out {d:<28} true={'AA  ' if plab[d] else 'CTRL'} mean_p={score[d]:.3f} cells_called_AA={frac[d]:.2f} (n={len(te)})")
    s = pd.Series(score); ok = s.notna()
    yt = pd.Series(plab)[s.index]
    m = patient_metrics(yt[ok].values, s[ok].values)
    m.update(dataset=tag, n_features=len(genes) if fold_cols is None else 2000)
    mrows.append(m)
    for d in donors:
        prows.append(dict(dataset=tag, donor=d, true=plab[d], mean_cell_p_AA=score[d],
                          frac_cells_called_AA=frac.get(d, np.nan), n_cells_scored=int((don == d).sum()),
                          pred=int(score[d] >= 0.5) if pd.notna(score[d]) else None))
    print(f"\n[{tag}] patient-level: AUROC={m['AUROC']} {m['AUROC_CI95_bootstrap']} bAcc={m['balanced_accuracy']} "
          f"macroF1={m['macro_F1']}\n{cm_text(m)}")
    cmtxt += [f"### {tag}\n```\n{cm_text(m)}\n```\n"]

M = pd.DataFrame(mrows)[["dataset", "n_features", "n_patients", "n_AA", "n_CTRL", "AUROC", "AUROC_CI95_bootstrap",
                         "balanced_accuracy", "macro_F1", "sensitivity", "specificity", "Brier", "TN", "FP", "FN", "TP"]]
Pr = pd.DataFrame(prows)
M.to_csv(f"{RES}/exp4_lodo_xgboost{SUF}_metrics.csv", index=False)
Pr.to_csv(f"{RES}/exp4_lodo_xgboost{SUF}_predictions.csv", index=False)
md = ["# XGBoost with donor-separated folds\n",
      "## Summary (patient level)\n", M.to_markdown(index=False), "\n",
      "## Confusion matrices\n"] + cmtxt + ["\n## Per-patient predictions\n", Pr.round(3).to_markdown(index=False),
      "\n## Notes\n", f"* training cells capped at {maxc}/donor (seed {SEED}, xgb seed {XSEED}); " + ("archived config: scoring cells capped too (as recorded).\n" if CONFIG == "archived" else "dev config: ALL eligible cells of the held-out donor are scored.\n"),
      "* patient score = mean cell probability; threshold 0.5.\n",
      "* GSE316832 is not read; GSE233906 is excluded.\n",
      f"* config={CONFIG}: " + ("fixed list of 1,921 genes." if CONFIG == "archived" else "features = top-2000 variance genes chosen INSIDE each training fold from development biopsies (donor-grouped); no shared panel.") + "\n"]
open(f"{RES}/exp4_lodo_xgboost{SUF}.md", "w").write("\n".join(md))
if FOLDFEATS:
    pd.DataFrame(FOLDFEATS).to_csv(f"{RES}/exp4_lodo_xgboost{SUF}_features_by_fold.csv", index=False)
print("\n", M.to_string(index=False))
print(f"\n[✓] saved in {RES}/exp4_lodo_xgboost{SUF}_*.csv / .md")

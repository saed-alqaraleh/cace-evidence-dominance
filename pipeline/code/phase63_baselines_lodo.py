"""
Phase 63 — donor-level baseline comparison on GSE212447 (punch controls),
leave-one-donor-out; every supervised step (feature choice, imputation, scaling, classifier) uses TRAINING donors only.

  B1  cell-level XGBoost + donor aggregation   -> read from phase43 --config dev (all held-out cells scored)
  B2  whole-biopsy pseudobulk + L2 logistic regression (top-2000 variance genes chosen inside the fold)
  B3  cell-type proportions + L2 logistic regression
  B4  cell-type-specific pseudobulk + L2 logistic regression (per-type feature reduction, see below)
  B5  B3 + B4 fused (each block standardised, then divided by sqrt(#features in block) so neither block dominates)
  B6  Deep Sets                                -> phase65

Fixed, predeclared policy (no tuning):
  classifier  : StandardScaler (fit on training biopsies) + LogisticRegression(L2, C=0.1, class_weight="balanced")
  B4 profiles : a (biopsy, cell type) profile is ESTIMATED only if the biopsy has >= MIN_PROFILE_CELLS (20) cells of that type;
                otherwise it is MISSING. A cell type enters the model only if >= 50% of the training biopsies have a profile.
                Missing profiles (training or held-out) are imputed with the training mean of each feature (-> 0 after scaling).
  B4 features : per eligible type, genes that are not technical/sex-linked and are detected (log1p CPM>0) in >=20% of the
                available training profiles; top-200 by variance among the training profiles.
  B3 features : proportions of ASSIGNED cells per type (Unassigned cells excluded), types with mean training proportion >= 0.5%.
Needs: phase54 (annotation).  Outputs: outputs/results/stage2_baselines_{metrics,predictions}.csv/.md, features_by_fold, figure.
Usage: python src/phase63_baselines_lodo.py [--min-profile-cells 20] [--top-per-type 200]
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
from lodo_utils import _chunks

DS = "GSE212447"
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
MINP = arg("--min-profile-cells", 20); TOPT = arg("--top-per-type", 200); C = 0.1
MIN_TYPE_FRAC, MIN_DET, MIN_PROP = 0.5, 0.2, 0.005
CT_CSV = f"{PREP}/{DS}_celltypes.csv"
if not os.path.exists(CT_CSV):
    raise SystemExit("[!] run phase54_annotate_celltypes.py first")
label_guard(DS)


# ---------------------------------------------------------------- per (biopsy, cell type) pseudobulk cache
def build_pb_celltype():
    npz = f"{PREP}/{DS}_pb_celltype.npz"
    ct_sig = f"{os.path.getsize(CT_CSV)}:{os.stat(CT_CSV).st_mtime_ns}"
    sig = f"{signature(DS)}|{ct_sig}"
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        if str(z["sig"]) == sig: return z["S"], z["gsms"].astype(str), z["types"].astype(str), z["genes"].astype(str)
        print("   input or annotation changed -> rebuilding cell-type pseudobulk cache")
    ct = pd.read_csv(CT_CSV, usecols=["obs_name", "gsm", "celltype"])
    A = sc.read_h5ad(h5path(DS), backed="r"); genes = np.array(A.var_names)
    if not (np.array(A.obs_names) == ct.obs_name.values).all():
        raise SystemExit("[!] annotation file does not match the current h5ad (rerun phase54)")
    A.file.close()
    gsms = np.array(sorted(ct.gsm.unique())); types = np.array(sorted(t for t in ct.celltype.unique() if t != "Unassigned"))
    gi = {g: i for i, g in enumerate(gsms)}; ti = {t: i for i, t in enumerate(types)}
    b = ct.gsm.map(gi).values; t = ct.celltype.map(ti).fillna(-1).astype(int).values
    S = np.zeros((len(gsms), len(types), len(genes)))
    for s_, e_, X in _chunks(DS):
        for k in np.unique(t[s_:e_]):
            if k < 0: continue
            for bb in np.unique(b[s_:e_][t[s_:e_] == k]):
                m = (t[s_:e_] == k) & (b[s_:e_] == bb)
                S[bb, k] += np.asarray(X[np.where(m)[0]].sum(0)).ravel()
    np.savez_compressed(npz, S=S, gsms=gsms, types=types, genes=genes, sig=np.array(sig))
    return S, gsms, types, genes


S, gsms_all, types, genes = build_pb_celltype()
ct = pd.read_csv(CT_CSV, usecols=["gsm", "celltype"])
cnt = ct.groupby(["gsm", "celltype"]).size().unstack(fill_value=0)
P, meta, y = pseudobulk_biopsy(DS, controls="punch")          # whole-biopsy pseudobulk + eligible biopsies + labels
rows = list(P.index)
cnt = cnt.reindex(rows).fillna(0)
for t in types:
    if t not in cnt: cnt[t] = 0
N = cnt[list(types)]                                          # biopsies x types: cell counts
gi = {g: i for i, g in enumerate(gsms_all)}
nonbad = np.array([not is_tech(g) and not is_sex(g) for g in genes])
prop = N.div(N.sum(1), axis=0)
lib_ct = {}
LOGCPM = np.full((len(rows), len(types), len(genes)), np.nan, dtype=np.float32)
for i, g in enumerate(rows):
    for k, t in enumerate(types):
        if N.loc[g, t] >= MINP:
            v = S[gi[g], k]; LOGCPM[i, k] = np.log1p(v / v.sum() * 1e6)
print(f"biopsies={len(rows)} donors={meta.donor.nunique()} types={list(types)}")
print("profiles available (>= %d cells):\n%s" % (MINP, (N >= MINP).sum().to_string()))


# ---------------------------------------------------------------- feature builders (all fit on TRAIN rows only)
def feat_B3(tr, te):
    keep = [t for t in types if prop.loc[tr, t].mean() >= MIN_PROP]
    return prop.loc[tr, keep].values, prop.loc[te, keep].values, [f"prop:{t}" for t in keep]


def feat_B4(tr, te, log=None, fold=None):
    itr = [rows.index(g) for g in tr]; ite = [rows.index(g) for g in te]
    cols, Xtr, Xte, names = [], [], [], []
    for k, t in enumerate(types):
        avail = [i for i in itr if not np.isnan(LOGCPM[i, k, 0])]
        if len(avail) < MIN_TYPE_FRAC * len(itr): continue            # type too often missing -> not used
        M = LOGCPM[avail, k, :]
        det = (M > 0).mean(0)
        cand = np.where(nonbad & (det >= MIN_DET))[0]
        top = cand[np.argsort(-M[:, cand].var(0))[:TOPT]]
        mu = M[:, top].mean(0)                                         # TRAIN mean for imputation
        def block(ii):
            B = LOGCPM[ii][:, k, :][:, top].copy()
            miss = np.isnan(B[:, 0]); B[miss] = mu
            return B
        Xtr.append(block(itr)); Xte.append(block(ite)); names += [f"{t}:{genes[j]}" for j in top]
        if log is not None: log += [dict(fold_heldout_donor=fold, cell_type=t, rank=r + 1, gene=genes[j]) for r, j in enumerate(top)]
    return np.hstack(Xtr), np.hstack(Xte), names


def feat_B2(tr, te):
    cols = fold_features(P, tr, 2000)
    return P.loc[tr, cols].values, P.loc[te, cols].values, cols


def lr_fit_predict(Xtr, ytr, Xte, blocks=None):
    if blocks is None:
        sc_ = StandardScaler().fit(Xtr); A_, B_ = sc_.transform(Xtr), sc_.transform(Xte)
    else:                                                              # fusion: standardise each block, equalise block weight
        A_, B_ = [], []
        for a, b in blocks:
            s_ = StandardScaler().fit(a); w = 1 / np.sqrt(a.shape[1])
            A_.append(s_.transform(a) * w); B_.append(s_.transform(b) * w)
        A_, B_ = np.hstack(A_), np.hstack(B_)
    clf = LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=5000).fit(A_, ytr)
    return clf.predict_proba(B_)[:, 1]


donors = sorted(meta.donor.unique())
yd = y.groupby(meta.donor).first()
preds, feat_log = {m: {} for m in ["B2", "B3", "B4", "B5"]}, []
for d in donors:
    te = list(meta.index[meta.donor == d]); tr = list(meta.index[meta.donor != d])
    assert not set(tr) & set(te) and d not in set(meta.loc[tr, "donor"])
    ytr = y.loc[tr].values
    if len(set(ytr)) < 2:
        for m in preds: preds[m][d] = np.nan
        continue
    a2, b2, _ = feat_B2(tr, te); preds["B2"][d] = lr_fit_predict(a2, ytr, b2).mean()
    a3, b3, _ = feat_B3(tr, te); preds["B3"][d] = lr_fit_predict(a3, ytr, b3).mean()
    a4, b4, n4 = feat_B4(tr, te, feat_log, d); preds["B4"][d] = lr_fit_predict(a4, ytr, b4).mean()
    preds["B5"][d] = lr_fit_predict(None, ytr, None, blocks=[(a3, b3), (a4, b4)]).mean()
    print(f"  held-out {d:<26} true={'AA ' if yd[d] else 'CTRL'}  " + "  ".join(f"{m}={preds[m][d]:.2f}" for m in preds) + f"  (B4 features={len(n4)})")

# B1 from phase43 (dev, all held-out cells scored)
b1p = f"{RES}/exp4_lodo_xgboost_dev_evalall_predictions.csv"
names = {"B1": "B1 cell-level XGBoost (mean over cells)", "B2": "B2 whole-biopsy pseudobulk + LR",
         "B3": "B3 cell-type proportions + LR", "B4": "B4 cell-type pseudobulk + LR", "B5": "B5 composition + cell-type expression + LR"}
if os.path.exists(b1p):
    b1 = pd.read_csv(b1p); b1 = b1[b1.dataset == "GSE212447_punchCTRL_vs_AA"].set_index("donor")
    preds = {"B1": b1.mean_cell_p_AA.to_dict(), **preds}
else:
    print("[i] B1 predictions not found — run: python src/phase43_lodo_xgboost.py   (dev config) and re-run this script")
mrows, prows = [], []
for m, pr in preds.items():
    s = pd.Series(pr).reindex(donors); ok = s.notna()
    mm = patient_metrics(yd[ok].values, s[ok].values); mm.update(model=names[m])
    mrows.append(mm)
    for d in donors:
        prows.append(dict(model=names[m], donor=d, true=int(yd[d]), p_AA=s[d], pred=int(s[d] >= 0.5) if pd.notna(s[d]) else None))
cols = ["model", "n_patients", "n_AA", "n_CTRL", "AUROC", "AUROC_CI95_bootstrap", "balanced_accuracy", "macro_F1",
        "sensitivity", "specificity", "Brier", "TN", "FP", "FN", "TP"]
Mt = pd.DataFrame(mrows)[cols]; Pr = pd.DataFrame(prows)
Mt.to_csv(f"{RES}/stage2_baselines_metrics.csv", index=False); Pr.to_csv(f"{RES}/stage2_baselines_predictions.csv", index=False)
pd.DataFrame(feat_log).to_csv(f"{RES}/stage2_B4_features_by_fold.csv", index=False)
json.dump(dict(C=C, min_profile_cells=MINP, top_per_type=TOPT, min_type_frac=MIN_TYPE_FRAC, min_detect=MIN_DET, min_prop=MIN_PROP,
               annotation_config=json.load(open(f"{PREP}/{DS}_annotation_config.json"))),
          open(f"{RES}/stage2_baselines_config.json", "w"), indent=1)
rank = Mt.sort_values(["AUROC", "Brier"], ascending=[False, True])
open(f"{RES}/stage2_baselines.md", "w").write("\n".join([
    "# Stage 2 — baseline comparison, GSE212447 (punch controls), leave-one-donor-out\n", Mt.to_markdown(index=False),
    "\n## Per-donor held-out predictions\n", Pr.pivot(index="donor", columns="model", values="p_AA").round(3).to_markdown(),
    "\n## Notes\n",
    f"* donors are the independent observations (n={len(donors)}: {int(yd.sum())} AA, {int((1 - yd).sum())} CTRL); CI = bootstrap over donors.",
    f"* ranking by AUROC then Brier: {', '.join(rank.model.tolist())}",
    f"* policy: C={C}; profile needs >= {MINP} cells; type used if >= {int(MIN_TYPE_FRAC * 100)}% of training biopsies have a profile; "
    f"top-{TOPT} genes per type; missing profile -> training-mean imputation.",
    "* B6 (Deep Sets) is evaluated in phase65.", ""]))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.9 * len(preds) + 2, 4.2))
    for i, (m, pr) in enumerate(preds.items()):
        for j, d in enumerate(donors):
            v = pr.get(d, np.nan); ax.scatter(i + (j - len(donors) / 2) * 0.05, v, c="#c0392b" if yd[d] else "#2471a3", s=40)
    ax.axhline(0.5, ls="--", c="grey", lw=0.8); ax.set_xticks(range(len(preds)))
    ax.set_xticklabels([f"{m}\nAUROC {Mt.set_index('model').loc[names[m], 'AUROC']}" for m in preds], fontsize=8)
    ax.set_ylabel("held-out donor score P(AA)"); ax.set_title("red = AA, blue = CTRL (each dot = one held-out donor)")
    plt.tight_layout(); plt.savefig(f"{RES}/stage2_baselines.png", dpi=160)
except Exception as e:
    print("[i] figure skipped:", e)
print("\n", Mt.to_string(index=False)); print(f"\n[✓] {RES}/stage2_baselines.md")

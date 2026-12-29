"""Phase 90 — POST-HOC cross-cohort analysis. External labels are used descriptively, after the frozen evaluation. No model is fitted and
no hyper-parameter is tuned.
 A. composition shift      : per cell type, disease effect (AA vs CTRL) within each cohort, cohort effect among CTRL (and among AA), concordance of effects
 B. annotation check       : annotation-INDEPENDENT lineage proxies (fraction of cells with >=1 UMI of lineage marker genes) per biopsy vs our annotation
 C. within-type signatures : whole-transcriptome pseudobulk per cell type: genes most shifted between cohorts (controls only), disease-effect concordance, variance explained by cohort vs class
 D. module effects         : 7 modules x cell type: disease effect per cohort, cohort effect among controls, concordance; summary of CACE contributions
Output: outputs/results/posthoc/*.csv and *.png.   Usage: python src/phase90_crosscohort_posthoc.py"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
import cace_lib as C, external_data as D, external_lib as E
from lodo_utils import PREP, RES, _chunks, h5path
import scanpy as sc
DEV, EXT = E.DEV, "GSE316832"; OUT = f"{RES}/posthoc"; os.makedirs(OUT, exist_ok=True)
DROP = D.disabled_types(EXT)

def d_eff(a, b):                                    # Cohen's d (a - b), pooled SD; nan if n < 2
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    sp_ = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp_) if sp_ > 0 else np.nan
def conc(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); 
    if m.sum() < 4: return dict(n=int(m.sum()), spearman=np.nan, sign_agree=np.nan)
    return dict(n=int(m.sum()), spearman=float(spearmanr(x[m], y[m])[0]), sign_agree=float((np.sign(x[m]) == np.sign(y[m])).mean()))

print("[i] loading development + external contexts (a few minutes) ...")
ctx = D.Ctx(EXT); types = list(ctx.types)
dev_rows, ext_rows = ctx.dev_rows, ctx.ext_rows
coh = pd.Series(np.where(np.isin(ctx.rows, dev_rows), "dev", "ext"), index=ctx.rows); yv = ctx.y.reindex(ctx.rows).astype(int)
grp = {("dev", 1): [r for r in dev_rows if yv[r] == 1], ("dev", 0): [r for r in dev_rows if yv[r] == 0],
       ("ext", 1): [r for r in ext_rows if yv[r] == 1], ("ext", 0): [r for r in ext_rows if yv[r] == 0]}
print({k: len(v) for k, v in grp.items()})

# ------------------------------------------------------------------ A. composition
N = ctx.N.loc[ctx.rows, types].copy(); prop = N.div(N.sum(1), axis=0)
rows = []
for t in types:
    g = {k: prop.loc[v, t].values for k, v in grp.items()}
    rows.append(dict(cell_type=t, **{f"mean_{c}_{'AA' if y else 'CTRL'}": float(g[(c, y)].mean()) for c in ("dev", "ext") for y in (1, 0)},
                     d_disease_dev=d_eff(g[("dev", 1)], g[("dev", 0)]), d_disease_ext=d_eff(g[("ext", 1)], g[("ext", 0)]),
                     d_cohort_among_CTRL=d_eff(g[("ext", 0)], g[("dev", 0)]), d_cohort_among_AA=d_eff(g[("ext", 1)], g[("dev", 1)])))
A = pd.DataFrame(rows); A.round(4).to_csv(f"{OUT}/A_composition_shift.csv", index=False)
cA = conc(A.d_disease_dev.values, A.d_disease_ext.values); print("A. composition disease-effect concordance (types):", cA)

# ------------------------------------------------------------------ B. annotation-independent lineage proxies
LIN = dict(T_cell=["CD3E", "CD3D", "CD2"], Immune_PTPRC=["PTPRC"], Keratinocyte=["KRT5", "KRT14"], Endothelial=["PECAM1", "VWF"], Fibroblast=["COL1A1", "DCN"], Myeloid=["LYZ", "CD68", "AIF1"])
def lineage_fractions(name):
    ct = pd.read_csv(f"{PREP}/{name}_celltypes.csv", usecols=["obs_name", "gsm", "celltype"])
    A_ = sc.read_h5ad(h5path(name), backed="r"); genes = list(A_.var_names); A_.file.close(); gi = {g: i for i, g in enumerate(genes)}
    sets = {k: [gi[g] for g in v if g in gi] for k, v in LIN.items()}; pos = {k: np.zeros(len(ct), bool) for k in LIN}
    for s_, e_, X in _chunks(name):
        X = X.tocsc() if hasattr(X, "tocsc") else X
        for k, c in sets.items():
            if c: pos[k][s_:e_] = np.asarray((X[:, c] > 0).sum(1)).ravel() > 0
    df = pd.DataFrame({f"frac_{k}": v for k, v in pos.items()}); df["gsm"] = ct.gsm.values; df["is_T"] = (ct.celltype == "T_cell").values
    g = df.groupby("gsm").mean(numeric_only=True); g["n_cells"] = df.groupby("gsm").size(); g["annotated_T_prop"] = g.pop("is_T"); return g
LF = pd.concat([lineage_fractions(DEV).assign(cohort="dev"), lineage_fractions(EXT).assign(cohort="ext")])
LF = LF.loc[[r for r in LF.index if r in set(ctx.rows)]]; LF["y"] = yv.reindex(LF.index).values; LF.round(4).to_csv(f"{OUT}/B_lineage_proxies_per_biopsy.csv")
B = []
for c in ("dev", "ext"):
    s = LF[LF.cohort == c]
    for k in LIN:
        col = f"frac_{k}"; B.append(dict(cohort=c, proxy=k, mean_AA=s[s.y == 1][col].mean(), mean_CTRL=s[s.y == 0][col].mean(), d_AA_vs_CTRL=d_eff(s[s.y == 1][col], s[s.y == 0][col])))
    B.append(dict(cohort=c, proxy="CORR annotated_T_prop vs frac_T_cell (across biopsies)", mean_AA=float(spearmanr(s.annotated_T_prop, s.frac_T_cell)[0]), mean_CTRL=np.nan, d_AA_vs_CTRL=np.nan))
B = pd.DataFrame(B); B.round(4).to_csv(f"{OUT}/B_annotation_check.csv", index=False); print(B.round(3).to_string(index=False))

# ------------------------------------------------------------------ C. within-type signatures (whole transcriptome pseudobulk)
genes = np.array(ctx.genes); L = ctx.LOGCPM; ix = {r: i for i, r in enumerate(ctx.rows)}; Crows, Vrows = [], []
def welch(a, b):
    ma, mb = np.nanmean(a, 0), np.nanmean(b, 0); va, vb = np.nanvar(a, 0, ddof=1), np.nanvar(b, 0, ddof=1); na, nb = (~np.isnan(a)).sum(0), (~np.isnan(b)).sum(0)
    with np.errstate(all="ignore"): return ma - mb, (ma - mb) / np.sqrt(va / na + vb / nb)
for k, t in enumerate(types):
    if t in DROP: continue
    G = {key: L[[ix[r] for r in v], k, :] for key, v in grp.items()}
    ok = {key: (~np.isnan(a[:, 0])).sum() if a.size else 0 for key, a in G.items()}
    if ok[("dev", 0)] < 2 or ok[("ext", 0)] < 3 or ok[("dev", 1)] < 2 or ok[("ext", 1)] < 3: continue
    dis_dev, _ = welch(G[("dev", 1)], G[("dev", 0)]); dis_ext, _ = welch(G[("ext", 1)], G[("ext", 0)]); coh_c, tc = welch(G[("ext", 0)], G[("dev", 0)])
    use = np.isfinite(dis_dev) & np.isfinite(dis_ext) & (np.nanmean(np.vstack(list(G.values())), 0) > 0.5)
    cc = conc(dis_dev[use], dis_ext[use]); Crows.append(dict(cell_type=t, n_biopsies={f"{a}_{b}": int(v) for (a, b), v in ok.items()}.__str__(), genes_used=int(use.sum()), **{f"disease_effect_{kk}": vv for kk, vv in cc.items()},
                                                          n_genes_cohort_gap_gt_1logCPM_among_CTRL=int((np.abs(coh_c[use]) > 1).sum()), sd_cohort_gap=float(np.nanstd(coh_c[use])), sd_disease_dev=float(np.nanstd(dis_dev[use])), sd_disease_ext=float(np.nanstd(dis_ext[use]))))
    top = pd.DataFrame(dict(cell_type=t, gene=genes[use], cohort_gap_CTRL=coh_c[use], t_cohort_CTRL=tc[use], disease_dev=dis_dev[use], disease_ext=dis_ext[use])); top = top.reindex(top.t_cohort_CTRL.abs().sort_values(ascending=False).index).head(50); Vrows.append(top)
    allr = [r for v in grp.values() for r in v]; M = L[[ix[r] for r in allr], k, :]; keep = ~np.isnan(M[:, 0])
    if keep.sum() >= 8:
        M = M[keep]; sel = np.isfinite(M).all(0); M = M[:, sel]; sel2 = np.argsort(-M.var(0))[:2000]; M = M[:, sel2]; M = M - M.mean(0)
        U, S_, _ = np.linalg.svd(M, full_matrices=False); lab_c = np.array([coh[r] for r in np.array(allr)[keep]]); lab_y = np.array([yv[r] for r in np.array(allr)[keep]])
        def r2(pc, lab): return 1 - sum(((pc[lab == u] - pc[lab == u].mean()) ** 2).sum() for u in np.unique(lab)) / ((pc - pc.mean()) ** 2).sum()
        Crows[-1].update({f"PC{i+1}_R2_cohort": float(r2(U[:, i] * S_[i], lab_c)) for i in range(3)}); Crows[-1].update({f"PC{i+1}_R2_class": float(r2(U[:, i] * S_[i], lab_y)) for i in range(3)})
pd.DataFrame(Crows).round(4).to_csv(f"{OUT}/C_within_type_signatures.csv", index=False)
if Vrows: pd.concat(Vrows).round(3).to_csv(f"{OUT}/C_top_cohort_shifted_genes_per_type.csv", index=False)
print(pd.DataFrame(Crows)[["cell_type", "genes_used", "disease_effect_spearman", "disease_effect_sign_agree", "n_genes_cohort_gap_gt_1logCPM_among_CTRL"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ D. module effects per cell type (+ CACE contribution summary)
cd_d = C.load_real(DEV, controls="punch", drop_types=DROP); cd_e = C.load_real(EXT, controls="all", types=cd_d.types, drop_types=DROP)
Sd, Se = cd_d.represent(np.arange(len(cd_d.b))), cd_e.represent(np.arange(len(cd_e.b)))
def mod_cells(cd, S):
    out = {}
    for k, t in enumerate(cd.types):
        for j, m in enumerate(cd.mod_names): out[(t, m)] = np.where(S["N"][:, k] >= 20, S["S"][:, k, j], np.nan)
    return out
Md, Me = mod_cells(cd_d, Sd), mod_cells(cd_e, Se); yd, ye = cd_d.y, cd_e.y; Drows = []
for (t, m) in Md:
    a, b = Md[(t, m)], Me[(t, m)]
    Drows.append(dict(cell_type=t, module=m, n_dev=int((~np.isnan(a)).sum()), n_ext=int((~np.isnan(b)).sum()), d_disease_dev=d_eff(a[yd == 1], a[yd == 0]), d_disease_ext=d_eff(b[ye == 1], b[ye == 0]),
                      d_cohort_among_CTRL=d_eff(b[ye == 0], a[yd == 0]), mean_dev_CTRL=np.nanmean(a[yd == 0]) if (~np.isnan(a[yd == 0])).any() else np.nan, mean_ext_CTRL=np.nanmean(b[ye == 0]) if (~np.isnan(b[ye == 0])).any() else np.nan))
Dm = pd.DataFrame(Drows); Dm["same_sign"] = np.sign(Dm.d_disease_dev) == np.sign(Dm.d_disease_ext); Dm["retained"] = Dm.same_sign & (Dm.d_disease_dev.abs() >= .5) & (Dm.d_disease_ext.abs() >= .5)
Dm.round(3).to_csv(f"{OUT}/D_module_effects_by_cohort.csv", index=False); cD = conc(Dm.d_disease_dev.values, Dm.d_disease_ext.values)
print("D. module x type disease-effect concordance:", cD); print("   retained (same sign, |d|>=0.5 in both):\n", Dm[Dm.retained][["cell_type", "module", "d_disease_dev", "d_disease_ext"]].round(2).to_string(index=False))
try:
    cb = pd.read_csv(f"{RES}/external_cace_contributions_by_biopsy.csv"); cb["true"] = cb.biopsy.map(yv).values
    cb[cb.model == "CACE primary"].groupby("true")[["composition", "state_total", "logit"]].mean().round(2).to_csv(f"{OUT}/D_cace_logit_composition_vs_state_by_class.csv")
except Exception as e: print("[i] contribution summary skipped:", e)
json.dump(dict(composition_concordance=cA, module_concordance=cD, disabled=DROP, note="post-hoc, descriptive; external labels used after the frozen evaluation"), open(f"{OUT}/summary.json", "w"), indent=1)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].scatter(A.d_disease_dev, A.d_disease_ext, c="k"); [ax[0].annotate(t, (x, y_), fontsize=7) for t, x, y_ in zip(A.cell_type, A.d_disease_dev, A.d_disease_ext)]
    ax[0].axhline(0, c="g", lw=.5); ax[0].axvline(0, c="g", lw=.5); ax[0].set_xlabel("disease effect d (development)"); ax[0].set_ylabel("disease effect d (GSE316832)"); ax[0].set_title("A. composition: AA vs CTRL")
    ax[1].scatter(Dm.d_disease_dev, Dm.d_disease_ext, s=12); ax[1].axhline(0, c="g", lw=.5); ax[1].axvline(0, c="g", lw=.5); ax[1].set_xlabel("d development"); ax[1].set_ylabel("d GSE316832"); ax[1].set_title("D. module score per cell type: AA vs CTRL")
    x = np.arange(len(types)); ax[2].bar(x - .2, A.mean_dev_AA, .2, label="dev AA"); ax[2].bar(x, A.mean_dev_CTRL, .2, label="dev CTRL"); ax[2].bar(x + .2, A.mean_ext_AA, .2, label="ext AA"); ax[2].bar(x + .4, A.mean_ext_CTRL, .2, label="ext CTRL")
    ax[2].set_xticks(x); ax[2].set_xticklabels(types, rotation=60, ha="right", fontsize=7); ax[2].legend(fontsize=7); ax[2].set_title("mean composition"); plt.tight_layout(); plt.savefig(f"{OUT}/posthoc_crosscohort.png", dpi=150)
except Exception as e: print("[i] figure skipped:", e)
print(f"\n[✓] {OUT}")

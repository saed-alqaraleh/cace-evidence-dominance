"""
Phase 54 — label-free, per-cell cell-type annotation of GSE212447.

Procedure (fixed in advance; parameters written to GSE212447_annotation_config.json):
  * predefined marker-gene sets (MARKERS below), one set per population
  * AUCell-style score computed INDEPENDENTLY FOR EACH CELL:
        rank the genes of the cell by raw count (ties broken by gene index), keep the top K genes;
        score_c = (1/|M_c|) * sum_{g in M_c, g in top-K at 0-based position p} (K - p)/K
  * assignment: best score >= MIN_SCORE and (best - second best) >= MARGIN, else "Unassigned"
  Nothing is fitted across cells or donors: no clustering, no scaling, no use of AA/CTRL labels, so training and
  held-out donors are annotated identically and no information crosses the donor split.

Outputs
  outputs/prep/GSE212447_celltypes.csv                 per cell: obs_name, gsm, donor, celltype, best/second score, all scores
  outputs/prep/GSE212447_annotation_config.json        markers + parameters + h5ad signature
  outputs/audit/GSE212447_celltype_composition.csv     per biopsy: n cells and proportions per type
  outputs/audit/GSE212447_annotation_QC.md/.csv        cells per type, biopsies with >= MIN_CELLS, marker x type mean expression
  outputs/audit/GSE212447_celltype_composition.png     stacked bars per biopsy
Usage: python src/phase54_annotate_celltypes.py
"""
import os, sys, json
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
from lodo_utils import _chunks

DS = next((a for a in sys.argv[1:] if a.startswith("GSE")), "GSE212447")      # default: development cohort; pass GSE316832 for the independent cohort (annotation only)
K, MIN_SCORE, MARGIN, MIN_CELLS = 500, 0.10, 0.05, 20
MARKERS = {
    "Keratinocyte": ["KRT5", "KRT14", "KRT15", "KRT1", "KRT10", "KRT17", "KRT19", "DSP", "PERP", "SFN"],
    "Fibroblast": ["DCN", "LUM", "COL1A1", "COL1A2", "COL3A1", "FBLN1", "PDGFRA", "MGP"],
    "T_cell": ["CD3D", "CD3E", "CD3G", "CD2", "TRAC", "TRBC1", "TRBC2", "IL7R", "CD8A"],
    "NK_cell": ["GNLY", "KLRD1", "KLRF1", "PRF1", "NCAM1", "KLRC1", "GZMB"],
    "Dendritic_Langerhans": ["CD1C", "CLEC10A", "FCER1A", "CD207", "CLEC9A", "LAMP3", "CD1A"],
    "Macrophage_Monocyte": ["CD14", "CD68", "C1QA", "C1QB", "C1QC", "AIF1", "CSF1R", "LYZ", "CD163"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "PLVAP", "ACKR1", "AQP1", "EMCN"],
    "Smooth_muscle_Pericyte": ["ACTA2", "TAGLN", "MYH11", "RGS5", "PDGFRB", "NOTCH3", "CNN1"],
    "Melanocyte": ["PMEL", "MLANA", "TYR", "DCT", "MITF", "TYRP1"],
    "B_Plasma": ["MS4A1", "CD79A", "CD79B", "JCHAIN", "MZB1", "IGKC"],
    "Mast_cell": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"],
}
label_guard(DS)
A = sc.read_h5ad(h5path(DS), backed="r")
obs = A.obs[["gsm", "donor", "condition"]].copy(); obs["gsm"] = obs.gsm.astype(str); obs["donor"] = obs.donor.astype(str)
names = np.array(A.obs_names); genes = np.array(A.var_names); A.file.close()
gidx = {g: i for i, g in enumerate(genes)}
types = list(MARKERS)
M = {t: np.array([gidx[g] for g in MARKERS[t] if g in gidx]) for t in types}
miss = {t: [g for g in MARKERS[t] if g not in gidx] for t in types}
print({t: f"{len(M[t])}/{len(MARKERS[t])} markers present" for t in types})
inactive = [t for t in types if len(M[t]) < 3]
if inactive:   # the marker list is fixed; a population with <3 detectable markers cannot be scored reliably in this dataset -> never assigned (rule of 17 Nov 2026)
    print(f"[!] populations DISABLED in {DS} (<3 markers present, cannot be scored): {inactive}")
inact_idx = np.array([types.index(t) for t in inactive], dtype=int)
memb = np.zeros((len(types), len(genes)), dtype=bool)
for i, t in enumerate(types): memb[i, M[t]] = True
allm = sorted(set(np.concatenate(list(M.values()))))
mpos = {g: j for j, g in enumerate(allm)}

n = len(obs); S = np.zeros((n, len(types)), dtype=np.float32)
expr_sum = {t: np.zeros(len(allm)) for t in types}; expr_n = {t: 0 for t in types + ["Unassigned"]}
w_full = (K - np.arange(K)) / K
for s_, e_, X in _chunks(DS):
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    chunk_lab = np.empty(e_ - s_, dtype=object)
    for r in range(e_ - s_):
        a, b = X.indptr[r], X.indptr[r + 1]
        idx, val = X.indices[a:b], X.data[a:b]
        top = idx[np.lexsort((idx, -val))][:K]
        w = w_full[:len(top)]
        hit = memb[:, top]                                   # types x K
        S[s_ + r] = (hit * w).sum(1) / np.maximum(np.array([len(M[t]) for t in types]), 1)
        if len(inact_idx): S[s_ + r, inact_idx] = 0.0
    sub = S[s_:e_]
    order = np.argsort(-sub, axis=1)
    best = sub[np.arange(len(sub)), order[:, 0]]; second = sub[np.arange(len(sub)), order[:, 1]]
    lab = np.where((best >= MIN_SCORE) & (best - second >= MARGIN), np.array(types, dtype=object)[order[:, 0]], "Unassigned")
    # marker expression table (log1p CP10k) per assigned type
    sub_expr = X[:, allm].toarray().astype(np.float32)
    sub_expr = np.log1p(sub_expr / lib[:, None] * 1e4)
    for t in types + ["Unassigned"]:
        m = lab == t; expr_n[t] += int(m.sum())
        if t != "Unassigned" and m.any(): expr_sum[t] += sub_expr[m].sum(0)
    obs.loc[obs.index[s_:e_], "celltype"] = lab
    print(f"   annotated {e_}/{n} cells", end="\r")
print()
sc_df = pd.DataFrame(S, columns=[f"score_{t}" for t in types])
srt = np.sort(S, axis=1)
out = pd.DataFrame({"obs_name": names, "gsm": obs.gsm.values, "donor": obs.donor.values, "celltype": obs.celltype.values,
                    "best_score": srt[:, -1], "second_score": srt[:, -2]}).join(sc_df)
out.to_csv(f"{PREP}/{DS}_celltypes.csv", index=False)
json.dump(dict(dataset=DS, K=K, MIN_SCORE=MIN_SCORE, MARGIN=MARGIN, MIN_CELLS_for_profile=MIN_CELLS, markers=MARKERS,
               markers_missing_in_dataset=miss, populations_disabled_in_dataset=inactive, h5ad_signature=signature(DS),
               note="per-cell AUCell-style scoring; nothing fitted across cells/donors; disease labels never used"),
          open(f"{PREP}/{DS}_annotation_config.json", "w"), indent=1)

# ---- composition + QC
AUD = f"{ROOT}/outputs/audit"; os.makedirs(AUD, exist_ok=True)
cnt = out.groupby(["gsm", "celltype"]).size().unstack(fill_value=0)
for t in types + ["Unassigned"]:
    if t not in cnt: cnt[t] = 0
cnt = cnt[types + ["Unassigned"]]
meta = obs.drop_duplicates("gsm").set_index("gsm")[["donor", "condition"]]
comp = cnt.copy(); comp.columns = [f"n_{c}" for c in comp.columns]
comp["n_total"] = cnt.sum(1)
assigned = cnt[types].sum(1)
for t in types: comp[f"prop_assigned_{t}"] = (cnt[t] / assigned).round(4)
comp["prop_unassigned"] = (cnt["Unassigned"] / cnt.sum(1)).round(4)
comp = meta.join(comp)
comp.to_csv(f"{AUD}/{DS}_celltype_composition.csv")
qc = pd.DataFrame({"n_cells": [expr_n[t] for t in types + ["Unassigned"]],
                   "n_biopsies_ge_min_cells": [int((cnt[t] >= MIN_CELLS).sum()) for t in types + ["Unassigned"]],
                   "pct_of_all_cells": [round(100 * expr_n[t] / n, 2) for t in types + ["Unassigned"]]}, index=types + ["Unassigned"])
mk = pd.DataFrame({t: expr_sum[t] / max(expr_n[t], 1) for t in types}, index=allm)
mk.index = genes[allm]
# marker x type mean expression, rows = markers of the type (diagonal check)
diag = []
for t in types:
    for g in MARKERS[t]:
        if g in mk.index:
            diag.append(dict(marker_of=t, gene=g, **{c: round(float(mk.loc[g, c]), 3) for c in types}))
D = pd.DataFrame(diag); D.to_csv(f"{AUD}/{DS}_annotation_QC.csv", index=False)
open(f"{AUD}/{DS}_annotation_QC.md", "w").write(
    f"# {DS} annotation QC\n\nParameters: K={K}, MIN_SCORE={MIN_SCORE}, MARGIN={MARGIN}; profile minimum = {MIN_CELLS} cells.\n\n"
    "## Cells per type\n" + qc.to_markdown() + "\n\n## Mean log1p(CP10k) of each marker (rows) in each assigned type (columns)\n"
    "A marker should be highest in its own population.\n\n" + D.to_markdown(index=False) +
    "\n\nMarkers missing in the dataset: " + json.dumps({k: v for k, v in miss.items() if v}) + "\n")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P = comp[[f"n_{t}" for t in types + ["Unassigned"]]]; P = P.div(P.sum(1), axis=0)
    lbl = [f"{meta.loc[g, 'donor'].split(':')[1]}\n{meta.loc[g, 'condition']}" for g in P.index]
    fig, ax = plt.subplots(figsize=(1.0 * len(P) + 4, 5)); bot = np.zeros(len(P))
    for t, c in zip(types + ["Unassigned"], plt.cm.tab20(np.linspace(0, 1, len(types) + 1))):
        ax.bar(range(len(P)), P[f"n_{t}"].values, bottom=bot, label=t, color=c); bot += P[f"n_{t}"].values
    ax.set_xticks(range(len(P))); ax.set_xticklabels(lbl, fontsize=8); ax.set_ylabel("fraction of cells")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8); plt.tight_layout()
    plt.savefig(f"{AUD}/{DS}_celltype_composition.png", dpi=160)
except Exception as e:
    print("[i] figure skipped:", e)
print(qc.to_string()); print(f"\n[✓] annotation written: {PREP}/{DS}_celltypes.csv ; QC in {AUD}")

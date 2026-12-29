"""external_data — data contexts for the independent-cohort evaluation (needs scanpy, i.e. the real environment).
Ctx            : the development Stage2 context (phase 63/64 definitions, unchanged) plus the external biopsies appended on a SHARED gene axis,
                 so that the SAME feature builders (feat_B3, feat_B4) are used for train (development) and test (external) biopsies.
ext_pb_celltype: per (biopsy, cell type) summed raw counts of the external cohort (same definition as phase 63).
cell_arrays    : cell-level matrices for B1 and B6.
Library-size normalisation is always computed on the ALL genes of each dataset BEFORE restricting to the shared genes.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
from lodo_utils import _chunks
from stage2_lib import Stage2
import external_lib as E

DEV = E.DEV


def ext_pb_celltype(name):
    ct_csv = f"{PREP}/{name}_celltypes.csv"
    if not os.path.exists(ct_csv): raise SystemExit(f"[!] run phase54_annotate_celltypes.py {name} first")
    npz = f"{PREP}/{name}_pb_celltype.npz"; sig = f"{signature(name)}|{os.path.getsize(ct_csv)}:{os.stat(ct_csv).st_mtime_ns}"
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        if str(z["sig"]) == sig: return z["S"], z["gsms"].astype(str), z["types"].astype(str), z["genes"].astype(str)
    ct = pd.read_csv(ct_csv, usecols=["obs_name", "gsm", "celltype"])
    A = sc.read_h5ad(h5path(name), backed="r"); genes = np.array(A.var_names)
    if not (np.array(A.obs_names) == ct.obs_name.values).all(): raise SystemExit("[!] annotation does not match the h5ad (rerun phase54)")
    A.file.close()
    gsms = np.array(sorted(ct.gsm.unique())); types = np.array(sorted(t for t in ct.celltype.unique() if t != "Unassigned"))
    gi = {g: i for i, g in enumerate(gsms)}; ti = {t: i for i, t in enumerate(types)}
    b = ct.gsm.map(gi).values; t = ct.celltype.map(ti).fillna(-1).astype(int).values
    S = np.zeros((len(gsms), len(types), len(genes)))
    for s_, e_, X in _chunks(name):
        for k in np.unique(t[s_:e_]):
            if k < 0: continue
            for bb in np.unique(b[s_:e_][t[s_:e_] == k]):
                m = (t[s_:e_] == k) & (b[s_:e_] == bb)
                S[bb, k] += np.asarray(X[np.where(m)[0]].sum(0)).ravel()
    np.savez_compressed(npz, S=S, gsms=gsms, types=types, genes=genes, sig=np.array(sig))
    return S, gsms, types, genes


def check_annotation_identical(ext):
    """the annotation protocol is frozen: parameters and marker lists of the two datasets must be identical
    (dataset-specific entries such as the h5ad signature or the list of markers missing in a dataset are not compared)"""
    a = json.load(open(f"{PREP}/{DEV}_annotation_config.json")); b = json.load(open(f"{PREP}/{ext}_annotation_config.json"))
    keys = ["K", "MIN_SCORE", "MARGIN", "MIN_CELLS_for_profile", "markers"]
    diff = [k for k in keys if a.get(k) != b.get(k)]
    if diff: raise SystemExit(f"[!] annotation configs of {DEV} and {ext} differ in {diff} — the frozen protocol must be identical")


def disabled_types(ext):
    """populations that cannot be scored in `ext` (<3 frozen markers detectable) — POLICY: such a population is removed from the type axis of BOTH
    cohorts for every model (its cells count as Unassigned/excluded in training and test, its pseudobulk profile is dropped), so that no model sees
    a type that exists in training but is structurally absent in testing"""
    return list(json.load(open(f"{PREP}/{ext}_annotation_config.json")).get("populations_disabled_in_dataset", []))


class Ctx(Stage2):
    """development context; ext=None -> development only (rehearsal), ext=name -> external biopsies appended"""

    def _neutralise_dev(self, drop):
        """policy of `disabled_types`, development rows: the type's counts are zeroed and its profiles set missing"""
        for t in drop:
            if t in self.types:
                k = list(self.types).index(t); self.N[t] = 0; self.LOGCPM[:, k, :] = np.nan
                self.prop = self.N.div(self.N.sum(1), axis=0)

    def __init__(self, ext=None, minp=20, topt=200, drop=()):
        super().__init__(minp, topt)
        if drop and not ext: self._neutralise_dev(drop)         # rehearsal of the disabled-population path on development data
        self.dev_rows = list(self.rows); self.ext_rows = []; self.ext_name = ext
        self.meta = self.meta.assign(dataset=DEV)
        if ext: self._append(ext)

    def _append(self, ext):
        label_guard(ext); check_annotation_identical(ext)
        S_e, gsms_e, types_e, genes_e = ext_pb_celltype(ext)
        ct = pd.read_csv(f"{PREP}/{ext}_celltypes.csv", usecols=["gsm", "celltype"])
        cnt = ct.groupby(["gsm", "celltype"]).size().unstack(fill_value=0)
        Pe, meta_e, y_e = pseudobulk_biopsy(ext, controls="all")                  # lesional AA vs healthy controls, verified samples only
        rows_e = list(Pe.index)
        extra = [t for t in cnt.columns if t not in self.types and t != "Unassigned"]
        if extra: raise SystemExit(f"[!] {ext}: cell types {extra} are not in the development type list")
        cnt = cnt.reindex(rows_e).fillna(0)
        for t in self.types:
            if t not in cnt: cnt[t] = 0
        N_e = cnt[self.types]
        shared = [g for g in self.genes if g in set(genes_e)]
        di = {g: i for i, g in enumerate(self.genes)}; ei = {g: i for i, g in enumerate(genes_e)}
        d_idx = np.array([di[g] for g in shared]); e_idx = np.array([ei[g] for g in shared])
        gi = {g: i for i, g in enumerate(gsms_e)}; tix = {t: k for k, t in enumerate(types_e)}
        L_e = np.full((len(rows_e), len(self.types), len(shared)), np.nan, dtype=np.float32)
        for i, g in enumerate(rows_e):
            for k, t in enumerate(self.types):
                if N_e.loc[g, t] >= self.minp and t in tix:
                    v = S_e[gi[g], tix[t]]; L_e[i, k] = np.log1p(v / v.sum() * 1e6)[e_idx]   # library size over ALL genes of the external data
        self.shared_report = dict(dev_genes=len(self.genes), ext_genes=len(genes_e), shared=len(shared))
        self.disabled = disabled_types(ext)
        self._neutralise_dev(self.disabled)                                        # policy above, development rows
        for t in self.disabled:
            if t in self.types:
                k = list(self.types).index(t); N_e[t] = 0; L_e[:, k, :] = np.nan
        self.LOGCPM = np.concatenate([self.LOGCPM[:, :, d_idx], L_e], axis=0)
        self.genes = np.array(shared); self.shared_idx_dev = d_idx
        self.nonbad = np.array([not is_tech(g) and not is_sex(g) for g in self.genes])
        self.rows = self.dev_rows + rows_e; self.ext_rows = rows_e
        self.N = pd.concat([self.N, N_e]); self.prop = self.N.div(self.N.sum(1), axis=0)
        self.meta = pd.concat([self.meta, meta_e.assign(dataset=ext)])
        self.y = pd.concat([self.y, y_e]); self.yd = self.y.groupby(self.meta.donor).first()
        self.P_shared_cols = shared


def ordered_unique(seq):
    return list(dict.fromkeys(seq))


def top_features(ctx, train_rows, n=2000):
    """B1/B6 feature rule: top-n variance genes (eligible, detected in >=20% of TRAINING biopsies) among the SHARED genes"""
    cols = [g for g in ctx.P.columns if g in set(ctx.genes)] if ctx.ext_name else list(ctx.P.columns)
    return fold_features(ctx.P[cols], train_rows, n)


def cell_arrays(name, controls, genes):
    """cell-level log1p(CP10k) matrix of the verified, eligible cells of a dataset + donor + label"""
    obs, _ = dev_obs(name, controls=controls)
    keep = np.sort(obs.rowidx.values)
    X, gnames, _ = load_cells_subset(name, genes, keep)
    sel = obs.set_index("rowidx").loc[keep]
    return X, gnames, sel["donor"].values, sel["label"].values, sel["gsm"].values

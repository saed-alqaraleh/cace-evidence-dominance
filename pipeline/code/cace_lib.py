"""cace_lib — CACE (Composition-Aware Cell-type Evidence) model, data container and experiment helpers.
No import of scanpy at module level, so the model can be unit-tested on synthetic data.

Data container  CellData : per cell -> biopsy index, cell-type index (-1 = Unassigned), total raw counts, raw counts of the module genes.
Representation  (training-free, fixed): per biopsy x type  n_bt (cells) and s_btm (mean log1p-CPM of the module genes of the pooled cells).
Model           CACE    : everything learned (type sets, CLR mean/SD, module mean/SD, weights) is fitted on TRAINING biopsies only.
"""
import os, json, time, hashlib
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, balanced_accuracy_score, f1_score, brier_score_loss, log_loss

ROOT = os.path.expanduser(os.environ.get("AA_ROOT", "~/alopecia-sc"))
PREP, RES = f"{ROOT}/outputs/prep", f"{ROOT}/outputs/results"
DS = "GSE212447"

# ----------------------------------------------------------------------------------------------- fixed gene modules
MODULES = {
    "IFNG_response": "STAT1 IRF1 GBP1 GBP2 GBP4 GBP5 CXCL9 CXCL10 CXCL11 IDO1 SOCS1 ICAM1 CIITA WARS1 FGL2",
    "IFNA_response": "ISG15 IFI6 IFI27 IFIT1 IFIT2 IFIT3 IFI44 IFI44L MX1 MX2 OAS1 OAS2 OAS3 OASL RSAD2 XAF1",
    "MHC_I": "HLA-A HLA-B HLA-C HLA-E HLA-F B2M TAP1 TAP2 TAPBP PSMB8 PSMB9 ERAP1 NLRC5",
    "MHC_II": "HLA-DRA HLA-DRB1 HLA-DRB5 HLA-DPA1 HLA-DPB1 HLA-DQA1 HLA-DQB1 HLA-DMA HLA-DMB CD74",
    "Cytotoxic": "GZMA GZMB GZMH GZMK PRF1 GNLY NKG7 CST7 CCL5 KLRD1 KLRK1",
    "T_activation": "CD69 ICOS CTLA4 PDCD1 TIGIT LAG3 IL2RA TNFRSF9 TNFRSF4 CD28 CD27 CXCR6",
    "JAK_STAT": "JAK1 JAK2 JAK3 TYK2 STAT2 STAT3 STAT5A STAT5B IL2RG IL15 IL15RA SOCS3 PIAS1",
}
MODULES = {k: v.split() for k, v in MODULES.items()}
ALIAS = {"WARS1": ["WARS"], "WARS": ["WARS1"]}           # renamed HGNC symbols
MODULE_HASH = hashlib.sha256(json.dumps(MODULES, sort_keys=True).encode()).hexdigest()[:12]
_all = [g for m in MODULES.values() for g in m]
assert len(_all) == len(set(_all)), "modules must be disjoint"

# ----------------------------------------------------------------------------------------------- fixed primary configuration
PRIMARY = dict(lam_c=1.0, lam_s=10.0, kappa=50.0)
SENSITIVITY = ([("primary", {})] +
               [(f"lam_c={v}", dict(lam_c=v)) for v in (0.1, 10.0)] +
               [(f"lam_s={v}", dict(lam_s=v)) for v in (1.0, 100.0)] +
               [(f"kappa={v}", dict(kappa=v)) for v in (20.0, 100.0)])
ABLATIONS = [
    ("A1 composition only", dict(use_state=False)),
    ("A2 state only", dict(use_comp=False)),
    ("A3 hard minimum-cell rule (no reliability weighting)", dict(reliability="hard")),
    ("A4 single penalty (lam_c = lam_s = 10)", dict(lam_c=10.0)),
    ("A5 simple fusion (single penalty + hard rule)", dict(lam_c=10.0, reliability="hard")),
    ("A6 Unassigned as a category (U2)", dict(unassigned="category")),
]
CAPS = [500, 1000, 1500, None]
SEEDS = [0, 1, 2, 3, 4]


# ===================================================================================================== data container
class CellData:
    def __init__(self, b, t, total, X, meta, types, genes):
        self.b, self.t, self.total, self.X = np.asarray(b), np.asarray(t), np.asarray(total, float), sp.csr_matrix(X)
        self.meta, self.types, self.genes = meta, list(types), list(genes)       # meta index = biopsy ids (GSM), columns donor, y
        self.B, self.T, self.G = len(meta), len(types), len(genes)
        self.mod_names = list(MODULES)
        pos = {g: i for i, g in enumerate(self.genes)}
        self.Mmat = np.zeros((self.G, len(MODULES)))                              # gene -> module averaging matrix
        self.modgenes = {}
        for j, (m, gl) in enumerate(MODULES.items()):
            cols = [pos[g] for g in gl if g in pos]
            self.modgenes[m] = [self.genes[c] for c in cols]
            self.Mmat[cols, j] = 1.0 / max(len(cols), 1)
        self.by_b = [np.where(self.b == i)[0] for i in range(self.B)]
        self.donor = meta["donor"].values; self.y = meta["y"].values.astype(int)

    # --- cell subset -> representation
    def subsample(self, cap, seed):
        if cap is None: return np.arange(len(self.b))
        rng = np.random.default_rng(seed)
        return np.sort(np.concatenate([i if len(i) <= cap else rng.choice(i, cap, replace=False) for i in self.by_b]))

    def represent(self, ids):
        ids = np.asarray(ids)
        b, t = self.b[ids], self.t[ids]
        a = t >= 0
        N = np.zeros((self.B, self.T)); np.add.at(N, (b[a], t[a]), 1)
        U = np.bincount(b[~a], minlength=self.B).astype(float)
        key = b[a] * self.T + t[a]
        K = sp.csr_matrix((np.ones(a.sum()), (key, np.arange(a.sum()))), shape=(self.B * self.T, a.sum()))
        Gs = np.asarray((K @ self.X[ids[a]]).todense()).reshape(self.B, self.T, self.G)
        Ts = np.asarray(K @ self.total[ids[a]]).reshape(self.B, self.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            cpm = np.where(Ts[..., None] > 0, Gs / Ts[..., None] * 1e6, 0.0)
        S = np.log1p(cpm) @ self.Mmat                                              # B x T x M
        S[Ts == 0] = 0.0
        return dict(N=N, U=U, S=S)


# ===================================================================================================== model
class CACE:
    def __init__(self, lam_c=PRIMARY["lam_c"], lam_s=PRIMARY["lam_s"], kappa=PRIMARY["kappa"], alpha=0.5,
                 use_comp=True, use_state=True, reliability="weight", unassigned="exclude",
                 min_cells=20, min_prop=0.005, min_type_frac=0.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    # ---- composition (smoothed CLR)
    def _counts_comp(self, N, U):
        C = N[:, self.Tc]
        if self.unassigned == "category": C = np.hstack([C, U[:, None]])
        return C

    def _clr(self, C):
        p = (C + self.alpha) / (C.sum(1, keepdims=True) + C.shape[1] * self.alpha)
        L = np.log(p); return L - L.mean(1, keepdims=True)

    def comp_features(self, N, U):
        return (self._clr(self._counts_comp(N, U)) - self.mu_c) / self.sd_c

    # ---- state
    def rel(self, N):
        n = N[:, self.Ts]
        return n / (n + self.kappa) if self.reliability == "weight" else (n >= self.min_cells).astype(float)

    def state_features(self, N, S):
        n = N[:, self.Ts]
        Z = np.where((n >= 1)[..., None], (S[:, self.Ts, :] - self.mu_s) / self.sd_s, 0.0)
        return Z * self.rel(N)[..., None]                                          # B x |Ts| x M

    def _design(self, rep, comp_override=None):
        parts = []
        if self.use_comp:
            N, U = (rep["N"], rep["U"]) if comp_override is None else comp_override
            parts.append(self.comp_features(N, U) / np.sqrt(self.lam_c))
        if self.use_state and len(self.Ts):
            Z = self.state_features(rep["N"], rep["S"]); parts.append(Z.reshape(len(Z), -1) / np.sqrt(self.lam_s))
        return np.hstack(parts)

    def fit(self, rep, idx, y):
        N, U, S = rep["N"][idx], rep["U"][idx], rep["S"][idx]
        prop = N / np.maximum(N.sum(1, keepdims=True), 1)
        self.Tc = [t for t in range(N.shape[1]) if prop[:, t].mean() >= self.min_prop]
        C = self._counts_comp(N, U); Lc = self._clr(C)
        self.mu_c, self.sd_c = Lc.mean(0), Lc.std(0); self.sd_c[self.sd_c < 1e-8] = 1.0
        self.Ts = [t for t in range(N.shape[1]) if (N[:, t] >= self.min_cells).mean() >= self.min_type_frac]
        M = S.shape[2]
        self.mu_s, self.sd_s = np.zeros((len(self.Ts), M)), np.ones((len(self.Ts), M))
        for k, t in enumerate(self.Ts):
            ok = N[:, t] >= self.min_cells
            self.mu_s[k] = S[ok, t, :].mean(0); sd = S[ok, t, :].std(0); self.sd_s[k] = np.where(sd < 1e-8, 1.0, sd)
        self._ncols = (len(self.Tc) + (self.unassigned == "category")) * self.use_comp
        X = self._design(dict(N=N, U=U, S=S))
        if X.shape[1] == 0: raise ValueError("empty model")
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, tol=1e-8).fit(X, y)
        return self

    def predict(self, rep, idx, comp_override=None, parts=False):
        sub = dict(N=rep["N"][idx], U=rep["U"][idx], S=rep["S"][idx])
        co = None if comp_override is None else (comp_override[0][idx], comp_override[1][idx])
        X = self._design(sub, co); th = self.clf.coef_[0]; b0 = self.clf.intercept_[0]
        eta = X @ th + b0; p = 1 / (1 + np.exp(-eta))
        if not parts: return p
        nc = self._ncols
        d = dict(p=p, eta=eta, intercept=np.full(len(eta), b0), comp=X[:, :nc] @ th[:nc] if nc else np.zeros(len(eta)))
        st = X[:, nc:].reshape(len(X), len(self.Ts), -1) * th[nc:].reshape(1, len(self.Ts), -1) if X.shape[1] > nc else np.zeros((len(X), 0, 1))
        d["state_by_type"] = st.sum(2); d["state"] = st.sum((1, 2)) if st.size else np.zeros(len(eta))
        return d

    def weights(self, cd):
        th = self.clf.coef_[0]; nc = self._ncols; rows = []
        if self.use_comp:
            names = [cd.types[t] for t in self.Tc] + (["Unassigned"] if self.unassigned == "category" else [])
            a = th[:nc] / np.sqrt(self.lam_c); rows += [dict(block="composition", type=n, module="CLR", weight=w) for n, w in zip(names, a)]
        if self.use_state and len(self.Ts):
            w = (th[nc:] / np.sqrt(self.lam_s)).reshape(len(self.Ts), -1)
            rows += [dict(block="state", type=cd.types[t], module=cd.mod_names[m], weight=w[k, m]) for k, t in enumerate(self.Ts) for m in range(w.shape[1])]
        return rows


# ===================================================================================================== LODO
def lodo(cd, rep, cfg=None, collect=True):
    """leave-one-donor-out; returns per-donor dict(p, comp, state, by-type, ...), fitted models, timing"""
    cfg = cfg or {}; donors = sorted(set(cd.donor)); out, models = {}, {}; t_fit = t_pred = 0.0
    for d in donors:
        te = np.where(cd.donor == d)[0]; tr = np.where(cd.donor != d)[0]
        assert not set(cd.donor[tr]) & {d}
        t0 = time.time(); m = CACE(**cfg).fit(rep, tr, cd.y[tr]); t_fit += time.time() - t0
        t0 = time.time(); r = m.predict(rep, te, parts=True); t_pred += time.time() - t0
        out[d] = dict(p=float(r["p"].mean()), eta=float(r["eta"].mean()), comp=float(r["comp"].mean()), state=float(r["state"].mean()),
                      intercept=float(r["intercept"].mean()), state_by_type={cd.types[t]: float(r["state_by_type"][:, k].mean()) for k, t in enumerate(m.Ts)} if r["state_by_type"].size else {},
                      n_Tc=len(m.Tc), n_Ts=len(m.Ts), y=int(cd.y[te][0]))
        models[d] = m
    return out, models, dict(fit_s_per_model=t_fit / len(donors), predict_s_per_donor=t_pred / len(donors))


def donor_metrics(y, p, thr=0.5, n_boot=2000, seed=0):
    y = np.asarray(y).astype(int); p = np.asarray(p, float); pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    rng = np.random.default_rng(seed); bs = []; i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]); bs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(n_patients=len(y), n_AA=int(y.sum()), n_CTRL=int((1 - y).sum()), AUROC=round(auc, 3), AUROC_CI95_bootstrap=f"[{lo:.2f}, {hi:.2f}]",
                balanced_accuracy=round(balanced_accuracy_score(y, pred), 3), macro_F1=round(f1_score(y, pred, average="macro"), 3),
                sensitivity=round(tp / max(tp + fn, 1), 3), specificity=round(tn / max(tn + fp, 1), 3),
                Brier=round(float(brier_score_loss(y, p)), 3), log_loss=round(float(log_loss(y, pc, labels=[0, 1])), 3),
                mean_p_AA_in_AA=round(float(p[y == 1].mean()), 3), mean_p_AA_in_CTRL=round(float(p[y == 0].mean()), 3),
                score_range=f"{p.min():.2f}-{p.max():.2f}", TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def summarize(res, cd, name, n_boot=2000):
    donors = sorted(res); y = np.array([res[d]["y"] for d in donors]); p = np.array([res[d]["p"] for d in donors])
    m = donor_metrics(y, p, n_boot=n_boot); m["model"] = name; return m


# ===================================================================================================== perturbation (E6)
def target_composition(pi, types, scenario, ref_pi=None):
    q = pi.copy()
    if scenario in ("S1_Tx0.5", "S2_Tx2"):
        k = types.index("T_cell"); q[k] *= 0.5 if scenario == "S1_Tx0.5" else 2.0
    elif scenario == "S3_swap_to_opposite_class": q = ref_pi * (pi > 0)      # opposite-class mean composition, restricted to types the biopsy has
    return q / q.sum()


def resample_ids(cd, b, q, rng, N_total):
    """draw cells of biopsy b with replacement to realise composition q (assigned cells); None if a needed type has no cells"""
    ids = cd.by_b[b]; tb = cd.t[ids]; n_t = np.floor(q * N_total).astype(int)
    n_t[np.argmax(q)] += N_total - n_t.sum()
    out = []
    for t in range(cd.T):
        if n_t[t] <= 0: continue
        pool = ids[tb == t]
        if len(pool) == 0: return None
        out.append(rng.choice(pool, n_t[t], replace=True))
    return np.concatenate(out) if out else None


def perturb_donor(cd, rep, model, d, scenarios, n_rep=20, seed=0):
    rows = []; te = np.where(cd.donor == d)[0]; tr = np.where(cd.donor != d)[0]
    opp = tr[cd.y[tr] != cd.y[te][0]]
    Nall = rep["N"]; P_all = Nall / np.maximum(Nall.sum(1, keepdims=True), 1); ref = P_all[opp].mean(0)
    base = model.predict(rep, te, parts=True)
    for sc_i, sc_name in enumerate(scenarios):
        for j, b in enumerate(te):
            pi = P_all[b]; Nb = int(Nall[b].sum()); q = target_composition(pi, cd.types, sc_name, ref)
            # ---- direct effect: composition input replaced, reliability weights and state profiles untouched
            Nd = Nall.copy(); Nd[b] = q * Nb
            dr = model.predict(rep, np.array([b]), comp_override=(Nd, rep["U"]), parts=True)
            rows.append(dict(donor=d, biopsy=cd.meta.index[b], scenario=sc_name, effect="direct", n_rep=1, feasible=True, p_before=base["p"][j],
                             p_after=dr["p"][0], d_logit=dr["eta"][0] - base["eta"][j], d_comp=dr["comp"][0] - base["comp"][j],
                             d_state=dr["state"][0] - base["state"][j], sd_p_after=0.0))
            # ---- full effect: resample cells to the target composition, recompute counts, reliability, module scores, features
            rng = np.random.default_rng([seed, sc_i, b]); dl, dc, ds, pp = [], [], [], []; feas = True
            for _ in range(n_rep):
                ids = resample_ids(cd, b, q, rng, Nb)
                if ids is None: feas = False; break
                rp = cd.represent(ids); fr = model.predict(rp, np.array([b]), parts=True)
                dl.append(fr["eta"][0] - base["eta"][j]); dc.append(fr["comp"][0] - base["comp"][j]); ds.append(fr["state"][0] - base["state"][j]); pp.append(fr["p"][0])
            rows.append(dict(donor=d, biopsy=cd.meta.index[b], scenario=sc_name, effect="full", n_rep=len(pp), feasible=feas, p_before=base["p"][j],
                             p_after=np.mean(pp) if pp else np.nan, d_logit=np.mean(dl) if dl else np.nan, d_comp=np.mean(dc) if dc else np.nan,
                             d_state=np.mean(ds) if ds else np.nan, sd_p_after=np.std(pp) if pp else np.nan))
    return rows


# ===================================================================================================== data: synthetic (tests) and real
def make_synthetic(seed=0, cells_per_biopsy=1500):
    """7 donors (4 AA, 3 CTRL), 1-2 biopsies each. AA: more T cells + stronger IFNG/cytotoxic state in T cells.  Used only to test the code."""
    rng = np.random.default_rng(seed)
    types = ["Keratinocyte", "Fibroblast", "T_cell", "NK_cell", "Dendritic_Langerhans", "Macrophage_Monocyte", "Endothelial"]
    genes = [g for m in MODULES.values() for g in m] + [f"BG{i}" for i in range(300)]
    G = len(genes); mod_idx = {m: [genes.index(g) for g in gl] for m, gl in MODULES.items()}
    base = rng.gamma(2.0, 0.5, size=(len(types), G)) + 0.05
    rows, b_, t_, tot_, X_ = [], [], [], [], []
    donors = [("AA1", 1), ("AA2", 1), ("AA3", 1), ("AA7", 1), ("CTRL1", 0), ("CTRL2", 0), ("CTRL3", 0)]
    bi = 0
    for d, y in donors:
        for rep_ in range(rng.integers(1, 3)):
            pi = np.array([.35, .30, .10, .03, .05, .10, .07]) + rng.normal(0, .01, len(types)) * 0
            if y == 1 and d != "AA7": pi[2] += .20; pi[0] -= .12; pi[1] -= .08
            pi = np.clip(pi * rng.gamma(40, 1 / 40, len(types)), 1e-3, None); pi /= pi.sum()
            n = cells_per_biopsy; tt = rng.choice(len(types), n, p=pi); tt[rng.random(n) < 0.08] = -1       # 8 % unassigned
            for t in tt:
                lam = base[t if t >= 0 else 0].copy()
                if y == 1 and t == 2:
                    lam[mod_idx["IFNG_response"]] *= 2.2; lam[mod_idx["Cytotoxic"]] *= 2.0
                lam = lam / lam.sum() * rng.integers(1500, 3500)
                X_.append(rng.poisson(lam)); b_.append(bi); t_.append(t)
            rows.append(dict(gsm=f"GSM{bi:04d}", donor=d, y=y)); bi += 1
    Xf = np.array(X_); total = Xf.sum(1).astype(float)
    return CellData(b_, t_, total, Xf, pd.DataFrame(rows).set_index("gsm"), types, genes)


def build_cell_cache(name=DS):
    """REAL DATA, one-off (streams the h5ad): per-cell biopsy, type, total counts and raw counts of the module genes. Any dataset name."""
    from lodo_utils import label_guard, h5path, _chunks, signature
    import scanpy as sc
    label_guard(name)
    ct_csv = f"{PREP}/{name}_celltypes.csv"
    if not os.path.exists(ct_csv): raise SystemExit(f"[!] run phase54_annotate_celltypes.py {name} first")
    npz = f"{PREP}/{name}_cace_cells.npz"; sig = f"{signature(name)}|{os.path.getsize(ct_csv)}:{MODULE_HASH}"
    if os.path.exists(npz) and str(np.load(npz, allow_pickle=True)["sig"]) == sig: return npz
    ct = pd.read_csv(ct_csv, usecols=["obs_name", "gsm", "celltype"])
    A = sc.read_h5ad(h5path(name), backed="r"); genes = np.array(A.var_names); on = np.array(A.obs_names); A.file.close()
    if not (on == ct.obs_name.values).all(): raise SystemExit("[!] annotation does not match the h5ad (rerun phase54)")
    pos = {g: i for i, g in enumerate(genes)}; cols, names = [], []
    for m, gl in MODULES.items():
        got, miss = [], []
        for g in gl:
            c = next((c for c in [g] + ALIAS.get(g, []) if c in pos), None)
            if c is None: miss.append(g)
            else: got.append(g); cols.append(pos[c]); names.append(g)          # canonical (module) name is stored
        print(f"   [{name}] module {m:<14} {len(got)}/{len(gl)} genes present" + (f"  (absent: {', '.join(miss)})" if miss else ""))
        if len(got) < 3: raise SystemExit(f"[!] module {m} has < 3 genes in {name}")
    tot = np.zeros(len(on)); parts = []
    for s_, e_, X in _chunks(name):
        tot[s_:e_] = np.asarray(X.sum(1)).ravel(); parts.append(X[:, cols])
    np.savez_compressed(npz, total=tot, obs=on, gsm=ct.gsm.values.astype(str), celltype=ct.celltype.values.astype(str), genes=np.array(names), sig=np.array(sig))
    sp.save_npz(f"{PREP}/{name}_cace_cells_X.npz", sp.vstack(parts).tocsr())
    return npz


def load_real(name=DS, controls="punch", types=None, drop_types=()):
    """CellData of a real dataset. `types` forces the cell-type list (use the development list for external data so that the
    model's type axis is identical); cells of a type outside the list would be an error."""
    from lodo_utils import label_guard, pseudobulk_biopsy
    label_guard(name); npz = build_cell_cache(name); z = np.load(npz, allow_pickle=True)
    X = sp.load_npz(f"{PREP}/{name}_cace_cells_X.npz").tocsr()
    P, meta, y = pseudobulk_biopsy(name, controls=controls); rows = list(P.index)
    gsm = z["gsm"]; ctype = z["celltype"]
    found = sorted(t for t in set(ctype) if t != "Unassigned")
    types = list(types) if types is not None else found
    found = [t for t in found if t not in drop_types]          # populations disabled by the frozen policy are treated as Unassigned (excluded under U1)
    extra = [t for t in found if t not in types]
    if extra: raise SystemExit(f"[!] {name}: cell types {extra} are not in the reference type list {types}")
    ti = {t: i for i, t in enumerate(types)}; bi = {g: i for i, g in enumerate(rows)}
    keep = np.array([g in bi for g in gsm])
    b = np.array([bi[g] for g in gsm[keep]]); t = np.array([-1 if c in drop_types else ti.get(c, -1) for c in ctype[keep]])
    m = pd.DataFrame(dict(donor=meta.loc[rows, "donor"].values, y=y.loc[rows].values.astype(int)), index=rows)
    return CellData(b, t, z["total"][keep], X[keep], m, types, list(z["genes"]))


def load_cells(synthetic=False):
    return make_synthetic() if synthetic else load_real()


def module_contributions(model, cd, rep, idx):
    """per-biopsy logit contribution of every (cell type, module): r_bt * z_btm * w_tm  -> array (len(idx), |Ts|, M); plus the type names"""
    sub = dict(N=rep["N"][idx], U=rep["U"][idx], S=rep["S"][idx])
    if not (model.use_state and len(model.Ts)): return np.zeros((len(idx), 0, len(cd.mod_names))), []
    Z = model.state_features(sub["N"], sub["S"]); nc = model._ncols
    w = (model.clf.coef_[0][nc:] / np.sqrt(model.lam_s)).reshape(len(model.Ts), -1)
    return Z * w[None], [cd.types[t] for t in model.Ts]


def env_info():
    import sklearn, scipy, platform
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, module_hash=MODULE_HASH, primary=PRIMARY)

"""Shared helpers for the leave-one-donor-out (LODO) experiments.
Label guard (GSE233906 is excluded from supervised use), verified samples only,
per-BIOPSY pseudobulk with grouping by DONOR and fingerprinted cache, no dependence on the shared-gene panel
(config "dev"); config "archived" reproduces the earlier GSE212447 configuration."""
import os, re, json, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
import scanpy as sc
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, confusion_matrix, brier_score_loss

warnings.filterwarnings("ignore")
ROOT = os.path.expanduser(os.environ.get("AA_ROOT", "~/alopecia-sc"))
PREP = f"{ROOT}/outputs/prep"
RES = f"{ROOT}/outputs/results"
os.makedirs(RES, exist_ok=True)

# ---------------------------------------------------------------- label safeguards
DISPUTED = {"GSM7438945", "GSM7438947"}          # GSE233906: GEO title and file name carry different labels
SUPERVISED_BLOCKED = {"GSE233906"}               # excluded from supervised analysis


def label_guard(name, labels="file"):
    if labels == "geo":
        raise SystemExit("[!] labels are not taken from GEO titles. "
                         "GSE233906 has samples whose title and file name disagree.")
    if name in SUPERVISED_BLOCKED:
        raise SystemExit(f"[!] {name} is excluded from supervised analyses (title and file-name labels differ for "
                         f"{sorted(DISPUTED)}). Nothing was run.")


def label_table():
    p = f"{PREP}/sample_labels.csv"
    if not os.path.exists(p):
        raise SystemExit("[!] sample_labels.csv missing (phase31)")
    return pd.read_csv(p).fillna("")


def verified_gsms(name):
    L = label_table(); L = L[L.dataset == name]
    return set(L[L.verified.str.lower() == "yes"].gsm), set(L[L.verified.str.lower() == "unresolved"].gsm)


# ---------------------------------------------------------------- file locations (archived vs current)
ARCH = False                                        # set_archived() -> read the files of the earlier configuration


def set_archived(flag=True):
    global ARCH
    ARCH = bool(flag)


def h5path(name):
    cur = f"{PREP}/{name}_clean.h5ad"
    old = f"{PREP}/{name}_clean.archived_v4.h5ad"
    if ARCH:
        return old if os.path.exists(old) else cur      # without a separate archived file, cur is the archived file
    return cur


def pbpaths(name):
    old = f"{PREP}/{name}_pb_sums_archived_v4.npz"
    if ARCH and os.path.exists(old):
        return old, f"{PREP}/{name}_pb_meta_archived_v4.csv"
    return f"{PREP}/{name}_pb_sums.npz", f"{PREP}/{name}_pb_meta.csv"

TECH = re.compile(r"^(RP[LS]|MT-|MTRNR|MRPL|MRPS|HSP|LINC)")
TECH_SET = {"MALAT1", "NEAT1", "XIST", "GAS5", "UBC", "FTH1", "FTL"}
SEX = re.compile(r"^(RPS4Y|DDX3Y|UTY|KDM5D|EIF1AY|ZFY|USP9Y|TXLNGY|NLGN4Y|TTTY|XIST$)")


def is_tech(g):
    g = g.upper()
    return bool(TECH.match(g)) or g in TECH_SET


def is_sex(g):
    return bool(SEX.match(g.upper()))


def fresh_gsms():
    """GSE212447 samples whose GEO characteristics say 'preservation: fresh'."""
    m = pd.read_csv(f"{PREP}/GSE212447_samples_metadata.csv").fillna("")
    return set(m[m.characteristics.str.contains(r"preservation:\s*fresh", case=False, regex=True)].gsm)


def _select(obs, name, controls, labels, fresh_only=False):
    """boolean mask of rows to keep + 0/1 label (1=AA). obs needs: gsm, condition."""
    label_guard(name, labels)
    m = obs.condition.isin(["CTRL", "AA_lesional"]).values.copy()
    ok, unres = verified_gsms(name)
    if unres & set(obs.gsm):
        print(f"   [{name}] unresolved samples excluded: {sorted(unres & set(obs.gsm))}")
    m &= obs.gsm.isin(ok).values
    lab = (obs.condition == "AA_lesional").astype(int).values
    if name == "GSE212447" and controls == "punch":
        p = f"{PREP}/gse212447_control_types.csv"
        if not os.path.exists(p):
            raise SystemExit("[!] run phase41 first (control types table)")
        ct = pd.read_csv(p).fillna("")
        bad = ct[(ct.condition == "CTRL") & ((ct.verified.str.lower() != "yes") | (ct.control_type == "UNKNOWN"))]
        if len(bad):
            raise SystemExit(f"[!] GSE212447 control types not verified/UNKNOWN:\n{bad[['gsm', 'control_type', 'verified']]}")
        keep = set(ct[(ct.condition == "CTRL") & (ct.control_type == "punch")].gsm)
        drop = set(ct[(ct.condition == "CTRL") & (ct.control_type == "surgical")].gsm)
        print(f"   [GSE212447] punch-only: kept {len(keep)} punch controls, dropped {len(drop)} surgical controls")
        m &= ((obs.condition == "AA_lesional") | obs.gsm.isin(keep)).values
    if fresh_only and name == "GSE212447":
        fr = fresh_gsms()
        print(f"   [GSE212447] fresh-only: keeping {len(fr)} fresh samples (frozen samples excluded)")
        m &= obs.gsm.isin(fr).values
    return m, lab


def dev_obs(name, controls="all", labels="file", fresh_only=False):
    """cell metadata only (no expression loaded): filtered obs with label + global row index."""
    label_guard(name, labels)
    A = sc.read_h5ad(h5path(name), backed="r")
    obs = A.obs[["donor", "gsm", "condition"]].copy()
    obs["donor"] = obs.donor.astype(str); obs["gsm"] = obs.gsm.astype(str)
    obs["rowidx"] = np.arange(len(obs))
    genes = list(A.var_names)
    A.file.close()
    m, lab = _select(obs, name, controls, labels, fresh_only)
    obs["label"] = lab
    return obs[m].copy(), genes


def _chunks(name, chunk=4000):
    """stream the raw-count matrix from disk in row chunks (low memory)."""
    A = sc.read_h5ad(h5path(name), backed="r")
    n = A.n_obs
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        X = A.X[s:e]
        yield s, e, (X.tocsr() if sp.issparse(X) else sp.csr_matrix(X))
    A.file.close()


def build_pb_cache(name):
    """ARCHIVED config only: donor x gene SUM of raw counts (all genes) -> cached on disk. Low memory."""
    npz, mpath = pbpaths(name)
    if os.path.exists(npz):
        return
    print(f"   building pseudobulk cache for {name} (streaming from disk, one-time) ...")
    A = sc.read_h5ad(h5path(name), backed="r")
    obs = A.obs[["donor", "gsm", "condition"]].copy(); genes = np.array(A.var_names)
    A.file.close()
    don = obs.donor.astype(str).values
    donors = np.array(sorted(set(don))); idx = {d: i for i, d in enumerate(donors)}
    di = np.array([idx[d] for d in don])
    S = np.zeros((len(donors), len(genes)), dtype=np.float64)
    for s_, e_, X in _chunks(name):
        M = sp.csr_matrix((np.ones(e_ - s_), (di[s_:e_], np.arange(e_ - s_))), shape=(len(donors), e_ - s_))
        S += np.asarray((M @ X).todense())
    meta = obs.assign(donor=don).groupby("donor", sort=True).agg(gsm=("gsm", "first"), condition=("condition", "first"),
                                                                 n_cells=("gsm", "size"),
                                                                 n_conditions=("condition", "nunique"))
    assert (meta.n_conditions == 1).all(), "a donor has >1 condition — fix labels"
    meta.reset_index().to_csv(mpath, index=False)
    np.savez_compressed(npz, S=S, donors=donors, genes=genes)


def pseudobulk_dev_archived(name, genes_wanted, controls="all", labels="file", fresh_only=False):
    """patient-level matrix: log1p(CPM) of donor-summed counts, + labels. Memory-light."""
    build_pb_cache(name)
    npz, mpath = pbpaths(name)
    z = np.load(npz, allow_pickle=True)
    S, donors, genes = z["S"], z["donors"].astype(str), list(z["genes"].astype(str))
    meta = pd.read_csv(mpath).set_index("donor").loc[donors]
    m, lab = _select(meta.reset_index(), name, controls, labels, fresh_only)
    cols = [i for i, g in enumerate(genes) if g in set(genes_wanted)]
    lib = S.sum(1)
    P = np.log1p(S[:, cols] / lib[:, None] * 1e6)
    P = pd.DataFrame(P, index=donors, columns=[genes[i] for i in cols]).loc[m]
    y = pd.Series(lab[m], index=donors[m])
    return P, y


def load_cells_subset(name, genes_wanted, rows, chunk=4000):
    """dense log1p(1e4-normalised) matrix of the selected global rows x selected genes.
    Library size uses ALL genes of each cell (same as the original pipeline)."""
    A = sc.read_h5ad(h5path(name), backed="r")
    var = list(A.var_names); A.file.close()
    cols = [var.index(g) for g in genes_wanted if g in set(var)]
    gnames = [var[i] for i in cols]
    rows = np.sort(np.asarray(rows)); out = []; pos = 0
    for s, e, X in _chunks(name, chunk):
        lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
        sel = rows[(rows >= s) & (rows < e)] - s
        if len(sel):
            sub = X[sel][:, cols].toarray().astype(np.float32)
            out.append(np.log1p(sub / lib[sel][:, None] * 1e4))
    return np.vstack(out), gnames, rows


def shared_gene_list():
    p = f"{PREP}/shared_genes_3_scalp.csv"
    if not os.path.exists(p):
        raise SystemExit("[!] run phase33 first (shared genes)")
    return list(pd.read_csv(p).gene.astype(str))


def orig1921_shared():
    p = f"{PREP}/orig1921_in_shared.csv"
    return list(pd.read_csv(p).gene.astype(str))


def patient_metrics(y, p, thr=0.5, n_boot=2000, seed=0):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    rng = np.random.default_rng(seed); bs = []
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(i0) and len(i1):
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
            bs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return dict(n_patients=len(y), n_AA=int(y.sum()), n_CTRL=int((1 - y).sum()),
                AUROC=round(auc, 3), AUROC_CI95_bootstrap=f"[{lo:.2f}, {hi:.2f}]",
                balanced_accuracy=round(balanced_accuracy_score(y, pred), 3),
                sensitivity=round(tp / max(tp + fn, 1), 3), specificity=round(tn / max(tn + fp, 1), 3),
                Brier=round(float(brier_score_loss(y, np.clip(np.nan_to_num(p, nan=0.5), 0, 1))), 3),
                macro_F1=round(f1_score(y, pred, average="macro"), 3),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def cm_text(m):
    return (f"                pred CTRL  pred AA\n"
            f"  true CTRL     {m['TN']:>8}  {m['FP']:>7}\n"
            f"  true AA       {m['FN']:>8}  {m['TP']:>7}")


# ====================================================================== per-BIOPSY pseudobulk (config "dev")
def _signature(name):
    p = h5path(name); st = os.stat(p)
    prov = p + ".provenance.json"
    pid = json.load(open(prov)).get("id", "noid") if os.path.exists(prov) else "noprov"
    return f"{st.st_size}:{st.st_mtime_ns}:{pid}"


def signature(name):
    return _signature(name)


def build_pb_biopsy(name):
    label_guard(name)
    """biopsy (= GSM) x gene SUM of raw counts, ALL genes of the dataset. Cache is keyed on a fingerprint of the
    clean h5ad (size, mtime, provenance id): it is rebuilt automatically when inputs/metadata change."""
    npz = f"{PREP}/{name}_pb_biopsy.npz"
    sig = _signature(name)
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        if str(z["sig"]) == sig:
            return
        print(f"   [{name}] input changed -> rebuilding biopsy pseudobulk cache")
    else:
        print(f"   building per-biopsy pseudobulk cache for {name} (streaming, one-time) ...")
    A = sc.read_h5ad(h5path(name), backed="r")
    obs = A.obs[["donor", "gsm", "condition"]].copy(); genes = np.array(A.var_names)
    A.file.close()
    gsm = obs.gsm.astype(str).values
    gsms = np.array(sorted(set(gsm))); idx = {g: i for i, g in enumerate(gsms)}
    bi = np.array([idx[g] for g in gsm])
    S = np.zeros((len(gsms), len(genes)), dtype=np.float64)
    for s_, e_, X in _chunks(name):
        M = sp.csr_matrix((np.ones(e_ - s_), (bi[s_:e_], np.arange(e_ - s_))), shape=(len(gsms), e_ - s_))
        S += np.asarray((M @ X).todense())
    meta = obs.assign(gsm=gsm, donor=obs.donor.astype(str).values).groupby("gsm", sort=True).agg(
        donor=("donor", "first"), condition=("condition", "first"), n_cells=("gsm", "size"),
        n_donors=("donor", "nunique"), n_conditions=("condition", "nunique"))
    assert (meta.n_donors == 1).all() and (meta.n_conditions == 1).all(), "a biopsy has >1 donor/condition"
    # identity consistency: h5ad metadata must match the verified label table
    L = label_table(); L = L[(L.dataset == name) & (L.verified.str.lower() == "yes")].set_index("gsm")
    for g_, r_ in meta.iterrows():
        if g_ in L.index and (L.loc[g_, "condition"] != r_.condition or f"{name}:{L.loc[g_, 'donor']}" != r_.donor):
            raise SystemExit(f"[!] {g_}: h5ad metadata ({r_.donor}, {r_.condition}) != sample_labels.csv — rebuild with phase32")
    np.savez_compressed(npz, S=S, gsms=gsms, genes=genes, sig=np.array(sig))
    meta.reset_index().to_csv(f"{PREP}/{name}_pb_biopsy_meta.csv", index=False)


def pseudobulk_biopsy(name, controls="all", fresh_only=False):
    """returns P (biopsies x ALL genes, log1p CPM), meta (index gsm: donor, condition, n_cells), y (Series by gsm; 1=AA)"""
    build_pb_biopsy(name)
    z = np.load(f"{PREP}/{name}_pb_biopsy.npz", allow_pickle=True)
    S, gsms, genes = z["S"], z["gsms"].astype(str), list(z["genes"].astype(str))
    meta = pd.read_csv(f"{PREP}/{name}_pb_biopsy_meta.csv").set_index("gsm").loc[gsms]
    m, lab = _select(meta.reset_index(), name, controls, "file", fresh_only)
    P = np.log1p(S / S.sum(1, keepdims=True) * 1e6)
    P = pd.DataFrame(P, index=gsms, columns=genes).loc[m]
    meta = meta.loc[m]
    y = pd.Series(lab[m], index=gsms[m])
    # primary-endpoint integrity: a donor must carry ONE condition in this analysis
    bad = meta.assign(y=y).groupby("donor").y.nunique()
    if (bad > 1).any():
        raise SystemExit(f"[!] donors with both AA and CTRL biopsies in one analysis: {list(bad[bad > 1].index)}")
    return P, meta, y


def eligible_genes(P, train_rows, min_frac=0.2):
    """dev feature universe computed on TRAINING rows only: not technical, not sex-linked, detected (logCPM>0)
    in >= min_frac of the training biopsies"""
    keep = [g for g in P.columns if not is_tech(g) and not is_sex(g)]
    det = (P.loc[train_rows, keep] > 0).mean(0)
    return [g for g in keep if det[g] >= min_frac]


def fold_features(P, train_rows, topn=2000, min_frac=0.2):
    """data-driven features chosen inside ONE training fold: top-`topn` variance genes (log1p CPM) among eligible genes"""
    el = eligible_genes(P, train_rows, min_frac)
    return list(P.loc[train_rows, el].var(0).sort_values(ascending=False).index[:topn])

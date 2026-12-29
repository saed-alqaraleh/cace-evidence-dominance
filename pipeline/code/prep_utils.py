"""prep_utils — shared preprocessing helpers (phase32).
Duplicate gene symbols are collapsed (summed) before any make-unique step;
raw-vs-filtered / normalised detection; input fingerprints for cache invalidation."""
import os, re, gzip, hashlib, json
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad

ROOT = os.path.expanduser(os.environ.get("AA_ROOT", "~/alopecia-sc"))


def clean_symbols(names):
    out = []
    for g in names:
        g = str(g).strip()
        g = re.sub(r"\.\d+$", "", g) if g.startswith("ENSG") else g
        out.append(g.upper())
    return out


def collapse_duplicates(a):
    """sum the counts of columns sharing the same symbol. Returns (adata, n_duplicated_symbols, n_cols_before)."""
    vn = pd.Index(a.var_names)
    n0 = len(vn)
    if vn.is_unique:
        return a, 0, n0
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    codes, uniq = pd.factorize(vn)
    M = sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)), shape=(len(codes), len(uniq)))
    ndup = int(vn.duplicated(keep=False).sum() - vn[vn.duplicated()].nunique())  # extra columns removed
    b = ad.AnnData(X @ M, obs=a.obs.copy(), var=pd.DataFrame(index=pd.Index(uniq).astype(str)))
    return b, int(n0 - len(uniq)), n0


def input_kind(a, min_genes=200):
    """Heuristic report on one sample matrix BEFORE any filtering.
    returns dict(integer_counts, n_barcodes, frac_lt_min_genes, median_umi, median_genes, kind)
      kind = 'normalised/non-integer'  -> must NOT be used as raw counts
           = 'raw_unfiltered'          -> many empty droplets (barcodes with < min_genes genes dominate / >100k barcodes)
           = 'filtered'                -> looks like a cell-called matrix"""
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    d = X.data[:200000]
    integer = bool(len(d) == 0 or np.allclose(d, np.round(d)))
    ng = np.diff(X.indptr)
    umi = np.asarray(X.sum(1)).ravel()
    frac = float((ng < min_genes).mean())
    if not integer:
        kind = "normalised/non-integer"
    elif a.n_obs > 100_000 or frac > 0.5:
        kind = "raw_unfiltered"
    else:
        kind = "filtered"
    return dict(integer_counts=integer, n_barcodes=int(a.n_obs), frac_barcodes_lt_min_genes=round(frac, 3),
                median_umi=float(np.median(umi)), median_genes=float(np.median(ng)), kind=kind)


def file_fingerprint(paths):
    """size + sha1 of the first 1 MB for each input file (cheap, detects changed inputs)"""
    out = {}
    for p in sorted(paths):
        try:
            with open(p, "rb") as f:
                h = hashlib.sha1(f.read(1 << 20)).hexdigest()[:12]
            out[os.path.basename(p)] = f"{os.path.getsize(p)}:{h}"
        except OSError:
            out[os.path.basename(p)] = "unreadable"
    return out


def sha(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]

"""
Phase 32 — Load + preprocess EACH dataset separately (no merging).

Reads  outputs/prep/sample_labels.csv  (only rows with verified=yes) and, per
dataset, builds one AnnData with:
    obs: sample, gsm, dataset, condition, donor
    var_names: HGNC gene SYMBOLS (standardised: see below)
    layers["counts"]: raw counts;  X: raw counts (normalisation comes later)

Supported input layouts per sample (auto-detected inside data/<GSE>/<GSM>/):
    * 10x MEX     : *matrix.mtx(.gz) + *features/genes.tsv(.gz) + *barcodes.tsv(.gz)
    * 10x HDF5    : *.h5   (filtered_feature_bc_matrix.h5)
    * AnnData     : *.h5ad
    * dense table : *.csv / *.tsv / *.txt (.gz)  genes x cells  (or cells x genes)
For GSE233906 the legacy flat layout in data/ is used (files named
GSMxxxx_Human_AA*_matrix.mtx.gz).
Series-level files that hold all samples in one matrix are not supported.

Gene-ID standardisation (identical for every dataset):
    1. take the gene SYMBOL column of features.tsv (col 2) when present
    2. if IDs look like Ensembl (ENSG...), map to symbols via the features file
       or via mygene (pip install mygene) as fallback
    3. strip Ensembl version suffix (.12), strip whitespace
    4. UPPERCASE all symbols (human) so HLA-A == hla-a
    5. collapse duplicate symbols by SUMMING their counts
QC: min_genes=200 per cell, min_cells=3 per gene (per sample).

Input handling and records:
    * only verified=yes rows are loaded; verified=unresolved rows are listed and skipped
    * duplicate gene symbols are summed before any other step
    * every input is classified raw_unfiltered / filtered / normalised (normalised -> sample skipped)
    * barcode and cell/gene counts reported at EVERY QC stage -> outputs/audit/QC_per_sample.csv/.md
    * provenance json (input fingerprints + labels + params); earlier clean h5ad files and pseudobulk caches are
      moved to *_archived_v4* names

Usage:  python src/phase32_preprocess_each.py [GSE...]
Output: outputs/prep/<GSE>_clean.h5ad  (+ .provenance.json),  outputs/audit/QC_per_sample.csv
"""
import os, re, sys, glob, gzip, gc, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
import scanpy as sc, anndata as ad, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_utils import clean_symbols, collapse_duplicates, input_kind, file_fingerprint, sha
warnings.filterwarnings("ignore")

ROOT = os.path.expanduser(os.environ.get("AA_ROOT", "~/alopecia-sc"))
DATA = f"{ROOT}/data"
PREP = f"{ROOT}/outputs/prep"
lab = pd.read_csv(f"{PREP}/sample_labels.csv").fillna("")
lab_all = lab.copy()
unres = lab[lab.verified.str.lower() == "unresolved"]
lab = lab[lab.verified.str.lower() == "yes"]
if len(unres):
    print("[i] UNRESOLVED labels — skipped, not used anywhere:", ", ".join(unres.gsm))
if lab.empty:
    sys.exit("[!] no verified rows in sample_labels.csv — finish the manual check first (phase 31).")
bad = lab[(lab.condition == "UNKNOWN") | (lab.donor == "UNKNOWN")]
if len(bad):
    sys.exit(f"[!] verified rows still contain UNKNOWN condition/donor:\n{bad[['dataset','gsm']]}")

todo = [a for a in sys.argv[1:] if a.startswith("GSE")] or sorted(lab.dataset.unique())


# ------------------------------------------------------------------ helpers
def _read_lines(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return [l.rstrip("\n") for l in f]


def ensembl_to_symbol(a, features_path=None):
    """if var_names are Ensembl IDs, try the features file, then mygene"""
    if not np.mean([str(g).startswith("ENSG") for g in a.var_names[:200]]) > 0.8:
        return a
    print("      Ensembl IDs detected -> mapping to symbols")
    if features_path:
        rows = [l.split("\t") for l in _read_lines(features_path)]
        if len(rows[0]) > 1 and len(rows) == a.n_vars and not rows[0][1].startswith("ENSG"):
            a.var_names = [r[1] for r in rows]
            return a
    try:
        import mygene
        mg = mygene.MyGeneInfo()
        ids = [re.sub(r"\.\d+$", "", g) for g in a.var_names]
        res = mg.querymany(ids, scopes="ensembl.gene", fields="symbol", species="human", verbose=False)
        m = {r["query"]: r.get("symbol") for r in res if "symbol" in r}
        a.var_names = [m.get(i, i) for i in ids]
    except Exception as e:
        print("      [!] mygene mapping failed:", e)
    return a


def read_sample(sdir):
    """auto-detect the layout in a sample directory"""
    mtx = glob.glob(f"{sdir}/*matrix.mtx*")
    if mtx:
        d = os.path.dirname(mtx[0])
        a = sc.read_mtx(mtx[0]).T
        bc = glob.glob(f"{d}/*barcodes*")
        ft = glob.glob(f"{d}/*features*") or glob.glob(f"{d}/*genes*")
        if bc: a.obs_names = [l.split("\t")[0] for l in _read_lines(bc[0])]
        fp = ft[0] if ft else None
        if fp:
            rows = [l.split("\t") for l in _read_lines(fp)]
            col = 1 if len(rows[0]) > 1 else 0
            if len(rows) == a.n_vars:
                a.var_names = [r[col] for r in rows]
        return ensembl_to_symbol(a, fp)
    h5 = glob.glob(f"{sdir}/*.h5")
    if h5:
        a = sc.read_10x_h5(h5[0]); return a
    h5ad = glob.glob(f"{sdir}/*.h5ad")
    if h5ad:
        return ad.read_h5ad(h5ad[0])
    tab = [p for p in glob.glob(f"{sdir}/*") if re.search(r"\.(csv|tsv|txt)(\.gz)?$", p)]
    if tab:
        sep = "," if ".csv" in tab[0] else "\t"
        df = pd.read_csv(tab[0], sep=sep, index_col=0)
        # orientation: detect cell barcodes (ACGT-rich ids); fall back to shape
        bc_re = re.compile(r"[ACGT]{12,}")
        frac = lambda idx: np.mean([bool(bc_re.search(str(x))) for x in list(idx)[:200]])
        if frac(df.columns) > 0.5 and frac(df.index) <= 0.5:   # genes x cells -> transpose
            df = df.T
        elif frac(df.index) > 0.5:                              # already cells x genes
            pass
        else:
            print("      [!] could not detect orientation from barcodes; using shape heuristic")
            if df.shape[0] > df.shape[1]: df = df.T
        a = ad.AnnData(sp.csr_matrix(df.values.astype(np.float32)),
                       obs=pd.DataFrame(index=df.index.astype(str)),
                       var=pd.DataFrame(index=df.columns.astype(str)))
        return a
    return None


def sample_dir(dataset, gsm, title):
    if dataset == "GSE233906":     # legacy flat layout: file prefix = title
        f = glob.glob(f"{DATA}/**/*{title}_matrix.mtx.gz", recursive=True)
        return os.path.dirname(f[0]) if f else None
    for cand in (f"{DATA}/{dataset}/{gsm}", f"{DATA}/{dataset}"):
        if glob.glob(f"{cand}/*{gsm}*") or (cand.endswith(gsm) and os.listdir(cand)):
            return cand
    return None


# ------------------------------------------------------------------ main
os.makedirs(f"{ROOT}/outputs/audit", exist_ok=True)
# predefined QC policy (set on 17 Nov 2026, supported by the label-free distributions of phase84): GSE316832 uses a total-UMI floor of 500 on ALL
# samples (a no-op for the 24 cell-called samples whose minimum is 500, it removes empty-droplet-like barcodes from the 6 raw matrices). The legacy
# preprocessing (min_genes 200 only) is preserved as the sensitivity dataset GSE316832_legacyQC. Every other dataset: no UMI floor (unchanged).
MIN_COUNTS = {"GSE316832": 500}
PARAMS = dict(min_genes=200, min_cells=3, script="phase32_v2")
qc_rows = []


def input_files(sd, r, g):
    if g == "GSE233906":
        return [p for p in glob.glob(f"{sd}/*") if r.title in os.path.basename(p)]
    return [p for p in glob.glob(f"{sd}/**/*", recursive=True) if os.path.isfile(p)]


def archive_old(g):
    """move an earlier clean h5ad (+ its pseudobulk caches) aside, once"""
    out = f"{PREP}/{g}_clean.h5ad"
    arch = f"{PREP}/{g}_clean.archived_v4.h5ad"
    if os.path.exists(out) and not os.path.exists(out + ".provenance.json") and not os.path.exists(arch):
        os.rename(out, arch); print(f"  [i] old file kept as {os.path.basename(arch)}")
        for a_, b_ in [(f"{g}_pb_sums.npz", f"{g}_pb_sums_archived_v4.npz"), (f"{g}_pb_meta.csv", f"{g}_pb_meta_archived_v4.csv")]:
            if os.path.exists(f"{PREP}/{a_}"): os.rename(f"{PREP}/{a_}", f"{PREP}/{b_}")


for g in todo:
    sub = lab[lab.dataset == g]
    print(f"\n=== {g}: {len(sub)} verified samples ===")
    parts, fps = [], {}
    for _, r in sub.iterrows():
        row = dict(dataset=g, gsm=r.gsm, title=r.title, condition=r.condition, donor=r.donor, status="")
        sd = sample_dir(g, r.gsm, r.title)
        if sd is None:
            print(f"  [!] {r.gsm}: directory not found — skipped"); row["status"] = "SKIPPED: not found"; qc_rows.append(row); continue
        try:
            if g == "GSE233906":
                tmp = [p for p in glob.glob(f"{sd}/*") if r.title in os.path.basename(p)]
                mtx = [p for p in tmp if p.endswith("matrix.mtx.gz")][0]
                a = sc.read_mtx(mtx).T
                bc = [p for p in tmp if "barcodes" in p][0]
                ft = [p for p in tmp if "features" in p or "genes" in p][0]
                a.obs_names = [l.strip() for l in _read_lines(bc)]
                rows = [l.split("\t") for l in _read_lines(ft)]
                a.var_names = [x[1] if len(x) > 1 else x[0] for x in rows]
            else:
                a = read_sample(sd)
        except Exception as e:
            print(f"  [!] {r.gsm}: read error: {e}"); row["status"] = f"SKIPPED: read error {e}"; qc_rows.append(row); continue
        if a is None:
            print(f"  [!] {r.gsm}: unknown file layout in {sd}"); row["status"] = "SKIPPED: unknown layout"; qc_rows.append(row); continue
        fps[r.gsm] = file_fingerprint(input_files(sd, r, g))

        # ---- stage 0: as delivered
        a.X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
        row.update(stage0_barcodes=a.n_obs, stage0_gene_rows=a.n_vars)
        row.update({"input_" + k: v for k, v in input_kind(a, PARAMS["min_genes"]).items()})
        if row["input_kind"] == "normalised/non-integer":
            print(f"  [!] {r.gsm}: matrix is NOT integer counts — skipped"); row["status"] = "SKIPPED: not raw counts"; qc_rows.append(row); continue
        # ---- stage 1: symbols + duplicates (collapse FIRST)
        a.var_names = clean_symbols(a.var_names)
        a, n_dup, n_before = collapse_duplicates(a)
        row.update(stage1_gene_rows_before_collapse=n_before, stage1_duplicate_columns_summed=n_dup, stage1_genes_unique=a.n_vars)
        # ---- stage 2: cells min_genes ; stage 3: genes min_cells
        sc.pp.filter_cells(a, min_genes=PARAMS["min_genes"])
        row["stage2_cells_after_min_genes"] = a.n_obs
        if MIN_COUNTS.get(g, 0): sc.pp.filter_cells(a, min_counts=MIN_COUNTS[g])
        row["stage2b_min_counts"] = MIN_COUNTS.get(g, 0); row["stage2b_cells_after_min_counts"] = a.n_obs
        sc.pp.filter_genes(a, min_cells=PARAMS["min_cells"])
        row["stage3_genes_after_min_cells"] = a.n_vars
        row["pct_barcodes_kept"] = round(100 * a.n_obs / max(row["stage0_barcodes"], 1), 1)
        a.obs["sample"] = r.title or r.gsm
        a.obs["gsm"] = r.gsm
        a.obs["dataset"] = g
        a.obs["condition"] = r.condition
        a.obs["donor"] = f"{g}:{r.donor}"
        flag = "  <-- RAW/UNFILTERED input: empty droplets not removed by cell calling" if row["input_kind"] == "raw_unfiltered" else ""
        print(f"  {r.gsm:<12}{r.condition:<15}donor={str(r.donor):<14} barcodes={row['stage0_barcodes']:>7} -> cells={a.n_obs:>6}"
              f" | genes {n_before}->{row['stage1_genes_unique']}->{a.n_vars} | {row['input_kind']}{flag}")
        if a.n_obs == 0:
            row["status"] = "SKIPPED: 0 cells after QC"; qc_rows.append(row); continue
        row["status"] = "OK"; qc_rows.append(row)
        parts.append(a); gc.collect()

    if not parts:
        print(f"[!] nothing loaded for {g}"); continue
    A = ad.concat(parts, join="outer", index_unique="-", fill_value=0)
    A.obs_names_make_unique()
    A.layers["counts"] = A.X.copy()
    archive_old(g)
    out = f"{PREP}/{g}_clean.h5ad"
    A.write(out)
    prov = dict(dataset=g, params=dict(PARAMS, min_counts=MIN_COUNTS.get(g, 0)), built=pd.Timestamp.now().isoformat(timespec="seconds"),
                labels_used=sub[["gsm", "condition", "donor"]].to_dict("records"),
                labels_unresolved_excluded=[x for x in unres[unres.dataset == g].gsm],
                input_fingerprints=fps, cells=int(A.n_obs), genes=int(A.n_vars))
    prov["id"] = sha([prov["params"], prov["labels_used"], prov["input_fingerprints"]])
    json.dump(prov, open(out + ".provenance.json", "w"), indent=1)
    print(f"[✓] {g}: {A.n_obs} cells × {A.n_vars} genes  ->  {out}")
    print(A.obs.groupby(["condition"], observed=True).size().to_dict())

# ---- per-sample QC table (also lists unresolved samples explicitly)
Q = pd.DataFrame(qc_rows)
for _, r in unres[unres.dataset.isin(todo)].iterrows():
    Q = pd.concat([Q, pd.DataFrame([dict(dataset=r.dataset, gsm=r.gsm, title=r.title, condition=r.condition,
                                         donor=r.donor, status="EXCLUDED: label unresolved")])], ignore_index=True)
if len(Q):
    Q.to_csv(f"{ROOT}/outputs/audit/QC_per_sample.csv", index=False)
    open(f"{ROOT}/outputs/audit/QC_per_sample.md", "w").write(
        "# Per-sample QC table (phase32)\n\n" + Q.to_markdown(index=False) +
        "\n\nStages: 0 = barcodes as delivered; 1 = gene symbols standardised and duplicates summed; "
        "2 = cells with >=200 genes; 3 = genes in >=3 cells (per sample). "
        "input_kind is a heuristic (>100k barcodes or >50% of barcodes with <200 genes => raw_unfiltered).\n")
    print(f"[✓] QC table -> {ROOT}/outputs/audit/QC_per_sample.csv")

print("""
NOTE: genes in each file = genes detected (>=3 cells) in at least one sample.
The datasets are kept separate.
""")

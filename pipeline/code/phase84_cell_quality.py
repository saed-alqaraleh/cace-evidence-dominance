"""Phase 84 — LABEL-FREE cell-quality distributions of GSE316832, to SUPPORT (not tune) a predefined cell-calling / QC policy.
Groups are the input kind (raw_unfiltered vs cell-called), never the disease label. For every sample (barcodes with >=200 genes, the current policy):
UMI / genes / %mito quantiles and the fraction of those barcodes that a total-UMI floor T would remove, T in a grid.
Outputs outputs/audit/GSE316832_cell_quality.csv, _cell_quality_thresholds.csv, _cell_quality.png"""
import os, sys, glob, numpy as np, pandas as pd, scanpy as sc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import PREP
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AUD = f"{ROOT}/outputs/audit"; D = f"{ROOT}/data/GSE316832"
lab = pd.read_csv(f"{PREP}/sample_labels.csv"); lab = lab[(lab.dataset == "GSE316832") & (lab.verified.astype(str).str.lower() == "yes")]
GRID = [200, 300, 400, 500, 600, 750, 1000]; rows, thr, umis = [], [], {}
for _, r in lab.iterrows():
    mt = glob.glob(f"{D}/{r.gsm}/*matrix.mtx*")[0]; d = os.path.dirname(mt)
    a = sc.read_mtx(mt).T; ft = glob.glob(f"{d}/*features*") or glob.glob(f"{d}/*genes*")
    import gzip
    op = gzip.open if ft[0].endswith("gz") else open
    names = [l.decode().split("\t")[1] if isinstance(l, bytes) else l.split("\t")[1] for l in op(ft[0])]
    X = a.X.tocsr(); umi = np.asarray(X.sum(1)).ravel(); ng = np.diff(X.indptr)
    mtm = np.array([n.upper().startswith("MT-") for n in names]); pm = np.asarray(X[:, mtm].sum(1)).ravel() / np.maximum(umi, 1) * 100
    kind = "raw_unfiltered" if a.n_obs > 100_000 else "cell_called"; k = ng >= 200
    u = umi[k]; umis[r.gsm] = (kind, u)
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else np.nan
    rows.append(dict(gsm=r.gsm, donor=r.donor, kind=kind, barcodes=a.n_obs, cells_ge200genes=int(k.sum()), min_umi=float(u.min()), p1=q(u, 1), p5=q(u, 5), p10=q(u, 10), p25=q(u, 25), median=q(u, 50),
                     median_pct_mt=float(np.median(pm[k]))))
    thr.append(dict(gsm=r.gsm, kind=kind, **{f"removed_at_{T}": round(float((u < T).mean()), 4) for T in GRID}))
    print(f"{r.gsm} {kind:15s} cells>=200 genes: {int(k.sum()):6d}  min UMI {u.min():6.0f}  p5 {q(u,5):6.0f}")
Q = pd.DataFrame(rows); T = pd.DataFrame(thr); Q.to_csv(f"{AUD}/GSE316832_cell_quality.csv", index=False); T.to_csv(f"{AUD}/GSE316832_cell_quality_thresholds.csv", index=False)
print("\nfraction of barcodes (>=200 genes) removed by a total-UMI floor, mean per input kind\n", T.groupby("kind").mean(numeric_only=True).round(3).to_string())
print("\nUMI quantiles per input kind (median across samples)\n", Q.groupby("kind")[["min_umi", "p1", "p5", "p10", "p25", "median", "median_pct_mt"]].median().round(1).to_string())
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); bins = np.linspace(2, 5, 60)
    for kk, c, a_ in [("raw_unfiltered", "tab:red", ax[0]), ("cell_called", "tab:blue", ax[1])]:
        for g, (kind, u) in umis.items():
            if kind == kk: a_.hist(np.log10(u), bins=bins, histtype="step", color=c, alpha=.5, density=True)
        for t_ in (300, 500, 750): a_.axvline(np.log10(t_), color="k", ls=":", lw=.8)
        a_.set_title(kk); a_.set_xlabel("log10 total UMI (barcodes with >=200 genes)")
    plt.tight_layout(); plt.savefig(f"{AUD}/GSE316832_cell_quality.png", dpi=150)
except Exception as e: print("[i] figure skipped:", e)
print(f"\n[✓] {AUD}/GSE316832_cell_quality*.csv/png")

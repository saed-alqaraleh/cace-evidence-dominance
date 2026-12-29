"""
Phase 80 — preparation of GSE316832 without prediction, model, metric or use of disease labels.
Checks: sample/donor inventory from the preprocessed h5ad, gene compatibility with the development gene space, presence of the
CACE module genes and of the annotation markers, cells per sample.  Run order (each step independent of any model):
   1. python src/phase32_preprocess_each.py GSE316832          # QC identical to the development cohort (needs verified labels or the identity policy)
   2. python src/phase54_annotate_celltypes.py GSE316832       # frozen marker protocol (label-free, per-cell)
   3. python src/phase80_gse316832_prepare.py                  # this script
Outputs: outputs/audit/GSE316832_preparation.md , GSE316832_gene_compatibility.csv
The cohort is not used for prediction before the evaluation protocol is frozen.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
from cace_lib import MODULES, ALIAS
DEV, EXT = "GSE212447", "GSE316832"
AUD = f"{ROOT}/outputs/audit"; os.makedirs(AUD, exist_ok=True)
for n in (DEV, EXT):
    if not os.path.exists(h5path(n)): raise SystemExit(f"[!] {h5path(n)} missing — run phase32 for {n} first")
def read(n):
    A = sc.read_h5ad(h5path(n), backed="r"); o = A.obs[["gsm", "donor", "condition"]].astype(str).copy(); g = [str(x) for x in A.var_names]; A.file.close(); return o, set(g)
od, gd = read(DEV); oe, ge = read(EXT)
cfg = json.load(open(f"{PREP}/{DEV}_annotation_config.json")); markers = cfg["markers"]
rows = []
for g in sorted(gd | ge):
    rows.append(dict(gene=g, in_dev=g in gd, in_ext=g in ge))
G = pd.DataFrame(rows); G.to_csv(f"{AUD}/{EXT}_gene_compatibility.csv", index=False)
def have(g, S): return any(c in S for c in [g] + ALIAS.get(g, []))
mod = {m: (sum(have(g, ge) for g in gl), len(gl)) for m, gl in MODULES.items()}
mk = {t: (sum(g in ge for g in gl), len(gl)) for t, gl in markers.items()}
per = oe.groupby(["gsm", "donor", "condition"]).size().rename("n_cells").reset_index()
PAPER = dict(cells=41067, AA_patients=13, controls=11, AT_AU=5, ref="Hu BD, He H, ... Guttman-Yassky E. J Allergy Clin Immunol 2026;157(5):1099-1113, doi:10.1016/j.jaci.2026.02.014")
cond = oe.drop_duplicates("gsm").condition.str.lower()
nles, nnon, nctl = int((cond == 'aa_lesional').sum()), int((cond == 'aa_nonlesional').sum()), int((cond == 'ctrl').sum())
txt = [f"# {EXT} — preparation audit (no predictive use)\n",
       f"* source publication: {PAPER['ref']} — reports {PAPER['AA_patients']} AA patients ({PAPER['AT_AU']} totalis/universalis), {PAPER['controls']} healthy controls, {PAPER['cells']:,} high-quality cells",
       f"* ours after the common QC (min_genes 200, min_cells 3): {len(oe):,} cells ({100 * len(oe) / PAPER['cells']:.1f}% of the published count; the publication uses its own QC)",
       f"* donors in our table: {oe.donor.nunique()} (expected {PAPER['AA_patients'] + PAPER['controls']}); biopsies: lesional {nles}, non-lesional {nnon}, control/healthy {nctl} (primary endpoint = lesional vs control)",
       f"* genes: development {len(gd)}, independent {len(ge)}, shared {len(gd & ge)} ({100 * len(gd & ge) / len(gd):.1f}% of development genes)",
       f"* biopsies: {oe.gsm.nunique()}   donors: {oe.donor.nunique()}   cells: {len(oe)}", "",
       "## CACE module genes present in the independent cohort\n" + "\n".join(f"* {m}: {a}/{b}" for m, (a, b) in mod.items()), "",
       "## Annotation markers present\n" + "\n".join(f"* {t}: {a}/{b}" for t, (a, b) in mk.items()), "",
       "## Cells per biopsy\n", per.to_markdown(index=False), "",
       "## Donors\n* 13 AA patients (8 patchy, 5 totalis/universalis) and 11 controls, as in the publication; the GEO records do not state the subtype of each patient.",
       "* labels in this file are shown only for the audit and are not used by any model.", ""]
bad = [m for m, (a, b) in mod.items() if a < 3] + [t for t, (a, b) in mk.items() if a < 3]
if bad: txt.append(f"**WARNING: < 3 genes present for {bad}**")
open(f"{AUD}/{EXT}_preparation.md", "w").write("\n".join(txt)); print("\n".join(txt[:12])); print(f"\n[✓] {AUD}/{EXT}_preparation.md")

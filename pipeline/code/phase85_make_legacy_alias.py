"""Phase 85 — create the sensitivity dataset GSE316832_legacyQC (legacy preprocessing: min_genes 200 only, no UMI floor).
It is the same raw data under a second name: a symlink data/GSE316832_legacyQC -> data/GSE316832 and duplicated verified rows in sample_labels.csv
(backup kept). Then run, in order:  phase32 GSE316832_legacyQC ; phase54 GSE316832_legacyQC   (phase32 applies NO UMI floor to this name).
Usage: python src/phase85_make_legacy_alias.py"""
import os, sys, shutil, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import PREP
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = "GSE316832_legacyQC"
link = f"{ROOT}/data/{A}"
if not os.path.lexists(link): os.symlink(f"{ROOT}/data/GSE316832", link)
p = f"{PREP}/sample_labels.csv"; lab = pd.read_csv(p)
if (lab.dataset == A).any(): print("[i] alias rows already present")
else:
    shutil.copy(p, p + ".bak_before_legacyQC"); extra = lab[lab.dataset == "GSE316832"].copy(); extra["dataset"] = A
    pd.concat([lab, extra]).to_csv(p, index=False); print(f"[✓] {len(extra)} rows added for {A}")

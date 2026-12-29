"""Compare the pipeline run from GEO with the recorded external logits. Usage: AA_ROOT=... python check_recorded_logits.py SRC_DIR RECORDED_CONTRIBUTIONS_CSV"""

import sys

sys.path.insert(0, sys.argv[1])
import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, cace_lib as C, external_lib as E
from sklearn.metrics import roc_auc_score as auc

cd = C.load_real("GSE212447", controls="punch", drop_types=["Mast_cell"])
ce = C.load_real("GSE316832", controls="all", types=cd.types, drop_types=["Mast_cell"])
rec = pd.read_csv(sys.argv[2])
for n, cfg in [
    ("CACE primary", {}),
    ("A3 no reliability weighting", dict(reliability="hard")),
    ("A1 composition only (interpretation)", dict(use_state=False)),
    ("A2 state only (interpretation)", dict(use_comp=False)),
]:
    m, p, _, _, te = E.cace_predict(cd, ce, cfg)
    r = rec[rec.model == n].set_index("biopsy").reindex([ce.meta.index[i] for i in te])
    print(
        n,
        "AUROC",
        round(auc(ce.y, p["eta"]), 3),
        "max|dlogit|",
        np.abs(p["eta"] - r.logit.values).max(),
        "comp",
        np.abs(p["comp"] - r.composition.values).max(),
        "state",
        np.abs(p["state"] - r.state_total.values).max(),
    )
# development leave-one-donor-out predictions (11 cell types)
c11 = C.load_real("GSE212447", controls="punch")
rep = c11.represent(np.arange(len(c11.b)))
o = []
for i in range(c11.B):
    tr = np.array([j for j in range(c11.B) if j != i])
    o.append(C.CACE().fit(rep, tr, c11.y[tr]).predict(rep, np.array([i]))[0])
print("dev LODO 11 types", dict(zip([d.split(":")[1] for d in c11.donor], np.round(o, 2))))

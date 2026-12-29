"""Verify the GEO-to-model replay against recorded CACE contributions.
Usage: AA_ROOT=... python check_recorded_logits.py SRC_DIR RECORDED_CONTRIBUTIONS_CSV
"""

import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, cace_lib as C, external_lib as E

from sklearn.metrics import roc_auc_score as auc
from validation import check_values

# Allow small floating-point differences between the recorded and replay environments.
LOGIT_ATOL = 1e-5

cd = C.load_real("GSE212447", controls="punch", drop_types=["Mast_cell"])
ce = C.load_real("GSE316832", controls="all", types=cd.types, drop_types=["Mast_cell"])
rec = pd.read_csv(sys.argv[2])
assert cd.B == 7 and ce.B == 23
for n, cfg in [
    ("CACE primary", {}),
    ("A3 no reliability weighting", dict(reliability="hard")),
    ("A1 composition only (interpretation)", dict(use_state=False)),
    ("A2 state only (interpretation)", dict(use_comp=False)),
]:
    _, p, _, _, te = E.cace_predict(cd, ce, cfg)
    r = rec[rec.model == n].set_index("biopsy")
    ids = [ce.meta.index[i] for i in te]
    assert r.index.is_unique and len(r) == len(ids) and set(r.index) == set(ids), n
    r = r.reindex(ids)
    errors = {
        name: check_values(p[key], r[col].values, atol=LOGIT_ATOL, label=f"{n}: {col}")
        for name, key, col in (
            ("logit", "eta", "logit"),
            ("composition", "comp", "composition"),
            ("state", "state", "state_total"),
        )
    }
    check_values([auc(ce.y[te], p["eta"])], [auc(ce.y[te], r.logit.values)], atol=1e-12, label=f"{n}: AUROC")
    print(n, "AUROC", round(auc(ce.y[te], p["eta"]), 3), "maximum absolute deviations", errors)

# Compare development leave-one-donor-out probabilities at their saved precision.
c11 = C.load_real("GSE212447", controls="punch")
rep = c11.represent(np.arange(len(c11.b)))
observed = {}
for i in range(c11.B):
    tr = np.array([j for j in range(c11.B) if j != i])
    observed[c11.donor[i].split(":")[1]] = C.CACE().fit(rep, tr, c11.y[tr]).predict(rep, np.array([i]))[0]
expected = pd.read_csv(Path(sys.argv[2]).parent / "development_heldout_probabilities.csv").set_index("donor").CACE
assert expected.index.is_unique and set(observed) == set(expected.index)
check_values([observed[d] for d in expected.index], expected.values, atol=0.005 + 1e-9, label="Development LODO")
print("PASS: all four external variants and seven rounded development probabilities.")

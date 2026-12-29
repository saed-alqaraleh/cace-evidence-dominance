"""Rank influence of each evidence term: how far AUROC can move when one term is added to the other, over every allocation of the class labels.
Uses saved donor-level contributions; no model is refitted.  Usage: python3 derive_rank_bounds.py [output folder]"""

import json
from itertools import combinations
from math import comb
import numpy as np, pandas as pd
from scipy.stats import rankdata
from paths import DATA as E, RESULTS as D


def influence(base, full, y, enumerate_all=True):
    """change in AUROC = sum of rank changes over cases / (n1 n0); extremes are the n1 smallest and largest rank changes"""
    n, n1 = len(y), int(y.sum())
    m = n1 * (n - n1)
    d = rankdata(full) - rankdata(base)
    u = np.sort(d)
    i, j = np.triu_indices(n, 1)
    out = dict(
        donor_pairs=len(i),
        order_unchanged=int((np.sign(base[i] - base[j]) == np.sign(full[i] - full[j])).sum()),
        lower=float(u[:n1].sum() / m),
        upper=float(u[-n1:].sum() / m),
        observed=float(d[y == 1].sum() / m),
    )
    auc = lambda v: (v[y == 1][:, None] > v[y == 0]).mean()
    assert len(set(base)) == n and len(set(full)) == n and abs(auc(full) - auc(base) - out["observed"]) < 1e-12
    if enumerate_all:
        A = np.fromiter(
            (v for c in combinations(range(n), n1) for v in c), dtype=np.int8, count=n1 * comb(n, n1)
        ).reshape(-1, n1)
        w = d[A].sum(1) / m
        assert abs(w.min() - out["lower"]) < 1e-12 and abs(w.max() - out["upper"]) < 1e-12
        out.update(allocations=len(w), central95=[float(x) for x in np.percentile(w, [2.5, 97.5])])
        k, c = np.unique(np.rint(w * m).astype(int), return_counts=True)
        out["distribution"] = {int(a): int(b) for a, b in zip(k, c)}
    return out


g = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
dv = pd.read_csv(E / "cace_decomposition_saved.csv")
dv = dv[dv.cohort == "dev"]
res = {}
for name, m in (("external", "CACE primary"), ("external_hard_gate", "A3 no reliability weighting")):
    x = g[g.model == m]
    S, C, y = x.state_total.values, x.composition.values, x.donor.str.contains("AA_").astype(int).values
    res[name] = dict(composition_added=influence(S, S + C, y), state_added=influence(C, S + C, y))
    if name == "external":
        r = C.std() / S.std()
        for lab, rho in (("equal", 1.0), ("development", dv.composition.std() / dv.state_total.std())):
            s = S * r / rho
            res["external_ratio_" + lab] = dict(
                ratio=float(rho), composition_added=influence(s, s + C, y), state_added=influence(C, s + C, y)
            )
        res["bounds_by_case_number"] = {
            n1: [influence(b, S + C, np.r_[np.ones(n1), np.zeros(23 - n1)].astype(int), False)["upper"] for b in (C, S)]
            for n1 in range(5, 19)
        }
S, C, y = dv.state_total.values, dv.composition.values, dv.y.values
res["development"] = dict(composition_added=influence(S, S + C, y), state_added=influence(C, S + C, y))
(D / "rank_bounds.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    if k == "bounds_by_case_number":
        print(k, {a: [round(z, 3) for z in b] for a, b in v.items()})
        continue
    for t in ("composition_added", "state_added"):
        q = v[t]
        print(
            f"{k:28s}{t:20s} unchanged {q['order_unchanged']}/{q['donor_pairs']}  bounds {q['lower']:+.3f} {q['upper']:+.3f}  95% {q['central95'][0]:+.3f} {q['central95'][1]:+.3f} obs {q['observed']:+.3f}  n={q['allocations']}"
        )

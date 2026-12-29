"""Second implementation of the leave-pair-out experiment. Usage: AA_ROOT=... python check_second_implementation.py SRC_DIR RECORDED_CONTRIBUTIONS_CSV"""

import sys

sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, cace_lib as C, external_lib as E, warnings

warnings.filterwarnings("ignore")
from scipy.optimize import minimize

dev = C.load_real("GSE212447", controls="punch", drop_types=["Mast_cell"])
ext = C.load_real("GSE316832", controls="all", types=dev.types, drop_types=["Mast_cell"])
r = ext.represent(np.arange(len(ext.b)))
N, S, y = r["N"], r["S"], ext.y
rec = pd.read_csv(sys.argv[2])
rec = rec[rec.model == "CACE primary"].set_index("biopsy").logit
for k in (50.0, 49.0):
    p = E.cace_predict(dev, ext, dict(kappa=k))[1]["eta"]
    print("kappa", k, "max diff to record", abs(p - rec.reindex(ext.meta.index).values).max())


# independent implementation of the model for leave-pair-out
def fit(tr, te, comp, state):
    F = []
    if comp:
        pr = N / N.sum(1, keepdims=True)
        T = np.where(pr[tr].mean(0) >= 0.005)[0]
        L = np.log(N[:, T] + 0.5)
        L -= L.mean(1, keepdims=True)
        F.append(((L - L[tr].mean(0)) / L[tr].std(0), 1.0))
    if state:
        T = [t for t in range(N.shape[1]) if (N[tr, t] >= 20).mean() >= 0.5]
        for t in T:
            ok = [i for i in tr if N[i, t] >= 20]
            Z = (S[:, t] - S[ok, t].mean(0)) / S[ok, t].std(0)
            Z[N[:, t] < 1] = 0
            F.append((Z * (N[:, t] / (N[:, t] + 50))[:, None], 10.0))
    X = np.hstack([f for f, _ in F])
    lam = np.concatenate([[l] * f.shape[1] for f, l in F])
    yt = y[tr]
    w = np.where(yt == 1, len(tr) / (2 * yt.sum()), len(tr) / (2 * (1 - yt).sum()))
    A = X[tr]

    def obj(b):
        e = A @ b[1:] + b[0]
        q = 1 / (1 + np.exp(-e))
        return (w * (np.logaddexp(0, e) - yt * e)).sum() + 0.5 * (lam * b[1:] ** 2).sum(), np.r_[
            (w * (q - yt)).sum(), A.T @ (w * (q - yt)) + lam * b[1:]
        ]

    b = minimize(obj, np.zeros(X.shape[1] + 1), jac=True, method="BFGS", options=dict(gtol=1e-7, maxiter=5000)).x
    return X[te] @ b[1:]


i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
for n, c, s in (("CACE", 1, 1), ("Composition", 1, 0), ("State", 0, 1)):
    k = 0
    for i in i1:
        for j in i0:
            v = fit(np.array([q for q in range(23) if q not in (i, j)]), [i, j], c, s)
            k += v[0] > v[1]
    print(n, k, "/132")

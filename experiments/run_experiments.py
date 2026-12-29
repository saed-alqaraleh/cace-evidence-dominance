"""Retraining within GSE316832 and reversed transfer. Usage: AA_ROOT=... PYTHONWARNINGS=ignore python run_experiments.py SRC_DIR OUT_DIR N_PERMUTATIONS
The article uses 500 permutations."""

import sys, json, itertools, warnings

warnings.filterwarnings("ignore")
SRC, OUT = sys.argv[1:3]
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, cace_lib as C, external_lib as E
from joblib import Parallel, delayed
from scipy.stats import rankdata

DROP = ["Mast_cell"]
CFG = {
    "CACE": {},
    "Hard gate": dict(reliability="hard"),
    "Composition only": dict(use_state=False),
    "State only": dict(use_comp=False),
}
dev = C.load_real("GSE212447", controls="punch", drop_types=DROP)
ext = C.load_real("GSE316832", controls="all", types=dev.types, drop_types=DROP)
R = {"dev": dev.represent(np.arange(len(dev.b))), "ext": ext.represent(np.arange(len(ext.b)))}
CD = {"dev": dev, "ext": ext}
RAW = {f"GSE316832:CTRL_{k}" for k in (586, 618, 637, 672, 674, 679)}
called = np.array([i for i in range(ext.B) if ext.donor[i] not in RAW])
alle = np.arange(ext.B)
alld = np.arange(dev.B)


def audit(dC, dS):
    dC, dS = np.asarray(dC), np.asarray(dS)
    cf = dC * dS < 0
    cc = cf & (abs(dC) > abs(dS))
    ok = dC + dS > 0
    return dict(
        pairs=len(dC),
        correct=int(ok.sum()),
        comp_correct=int((dC > 0).sum()),
        state_correct=int((dS > 0).sum()),
        conflicts=int(cf.sum()),
        composition_controls=int(cc.sum()),
        lost_by_composition=int((cf & (dS > 0) & ~ok).sum()),
        gained_by_composition=int((cf & (dS < 0) & ok).sum()),
    )


def bounds(u, f, n1):
    d = np.sort(rankdata(f) - rankdata(u))
    n0 = len(d) - n1
    return [float(d[:n1].sum() / (n1 * n0)), float(d[-n1:].sum() / (n1 * n0))]


def exact_p(y, s):
    a = E._auc(y, s)
    v = [
        E._auc(np.isin(np.arange(len(y)), c).astype(int), s)
        for c in itertools.combinations(range(len(y)), int(y.sum()))
    ]
    return float(np.mean(np.array(v) >= a - 1e-12)), len(v)


def transfer(tr, name):
    out = {}
    rows = []
    for m, cfg in CFG.items():
        mod = C.CACE(**cfg).fit({k: v for k, v in R["ext"].items()}, tr, ext.y[tr])
        p = mod.predict(R["dev"], alld, parts=True)
        y = dev.y
        r = dict(
            AUROC=E._auc(y, p["eta"]),
            Brier=E._brier(y, p["p"]),
            log_loss=E._ll(y, p["p"]),
            sens=float((p["p"][y == 1] >= 0.5).mean()),
            spec=float((p["p"][y == 0] < 0.5).mean()),
        )
        r["exact_p"], r["allocations"] = exact_p(y, p["eta"])
        r["types_comp"] = [dev.types[t] for t in mod.Tc]
        r["types_state"] = [dev.types[t] for t in mod.Ts]
        if m in ("CACE", "Hard gate"):
            i, j = np.where(y == 1)[0], np.where(y == 0)[0]
            g = lambda v: (v[i][:, None] - v[j][None]).ravel()
            r["audit"] = audit(g(p["comp"]), g(p["state"]))
            r["bound_adding_state"] = bounds(p["comp"], p["eta"], int(y.sum()))
            r["bound_adding_composition"] = bounds(p["state"], p["eta"], int(y.sum()))
            r["sd_ratio_C_S"] = float(p["comp"].std() / p["state"].std())
        out[m] = r
        rows += [
            dict(run=name, model=m, donor=d, y=int(a), logit=b, p=q, composition=c, state=s)
            for d, a, b, q, c, s in zip(dev.donor, y, p["eta"], p["p"], p["comp"], p["state"])
        ]
    return out, rows


def lpo(co, idx, y, cfg):
    i1 = [i for i in idx if y[i] == 1]
    i0 = [i for i in idx if y[i] == 0]
    M = np.zeros((len(i1), len(i0), 3))
    for a, i in enumerate(i1):
        for b, j in enumerate(i0):
            tr = np.array([k for k in idx if k not in (i, j)])
            p = C.CACE(**cfg).fit(R[co], tr, y[tr]).predict(R[co], np.array([i, j]), parts=True)
            M[a, b] = [p[k][0] - p[k][1] for k in ("eta", "comp", "state")]
    return M


share = lambda m: float(((m > 0) + 0.5 * (m == 0)).mean())


def boot(W, W2=None, n=5000, seed=0):
    g = np.random.default_rng(seed)
    W = (W > 0) * 1.0
    W2 = None if W2 is None else (W2 > 0) * 1.0
    v = []
    for _ in range(n):
        a, b = g.integers(0, W.shape[0], W.shape[0]), g.integers(0, W.shape[1], W.shape[1])
        x = W[np.ix_(a, b)].mean()
        v.append(x if W2 is None else x - W2[np.ix_(a, b)].mean())
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def within(co, idx, name, nperm):
    y = CD[co].y
    out = {}
    Ms = {}
    rows = []
    for m in ("CACE", "Composition only", "State only"):
        M = Ms[m] = lpo(co, idx, y, CFG[m])
        r = dict(correct=int((M[..., 0] > 0).sum()), pairs=M[..., 0].size, AUROC=share(M[..., 0]), CI95=boot(M[..., 0]))
        if m == "CACE":
            r["audit"] = audit(M[..., 1].ravel(), M[..., 2].ravel())
        if nperm:

            def one(s):
                yy = y.copy()
                yy[idx] = np.random.default_rng([7, s]).permutation(y[idx])
                return share(lpo(co, idx, yy, CFG[m])[..., 0])

            v = np.array(Parallel(4)(delayed(one)(s) for s in range(nperm)))
            r.update(
                perm_p=float((1 + (v >= r["AUROC"] - 1e-12).sum()) / (nperm + 1)),
                perm_mean=float(v.mean()),
                nperm=nperm,
            )
        out[m] = r
        i1 = [i for i in idx if y[i] == 1]
        i0 = [i for i in idx if y[i] == 0]
        rows += [
            dict(
                run=name,
                model=m,
                case=CD[co].donor[i],
                control=CD[co].donor[j],
                d_logit=M[a, b, 0],
                d_composition=M[a, b, 1],
                d_state=M[a, b, 2],
            )
            for a, i in enumerate(i1)
            for b, j in enumerate(i0)
        ]
    out["State minus composition"] = dict(
        diff=out["State only"]["AUROC"] - out["Composition only"]["AUROC"],
        CI95=boot(Ms["State only"][..., 0], Ms["Composition only"][..., 0]),
    )
    return out, rows


res = {}
T = []
P = []
for n, tr in (("reversed_transfer", alle), ("reversed_transfer_called_only", called)):
    res[n], r = transfer(tr, n)
    T += r
for n, co, ix, k in (
    ("within_GSE316832", "ext", alle, int(sys.argv[3])),
    ("within_GSE316832_called_only", "ext", called, 0),
    ("within_GSE212447", "dev", alld, 0),
):
    res[n], r = within(co, ix, n, k)
    P += r
o = []
for i in alld:
    tr = np.delete(alld, i)
    p = C.CACE().fit(R["dev"], tr, dev.y[tr]).predict(R["dev"], np.array([i]), parts=True)
    o.append((p["p"][0], p["comp"][0], p["state"][0]))
o = np.array(o)
res["development_LODO_10_types"] = dict(
    AUROC=E._auc(dev.y, o[:, 0]),
    Brier=E._brier(dev.y, o[:, 0]),
    p={d: round(float(v), 3) for d, v in zip(dev.donor, o[:, 0])},
)
import os

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
pd.DataFrame(T).to_csv(f"{OUT}/reversed_transfer_scores.csv", index=False)
pd.DataFrame(P).to_csv(f"{OUT}/leave_pair_out_margins.csv", index=False)

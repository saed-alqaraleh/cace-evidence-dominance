"""Post hoc controls for the pairwise audit, computed from saved donor-level contributions. No model is refitted.
  1. leave-one-donor-out pair counts
  2. disease-label permutation (12 AA / 11 healthy preserved)
  3. composition reassignment: composition scores permuted among donors, state scores and labels fixed
  4. amplitude path: external AUROC when the ratio of term standard deviations is set to rho
  5. one-patient influence on the paired lesional contrast
Usage: python3 derive_transfer_controls.py [output folder]"""

import json
import numpy as np, pandas as pd
from paths import DATA as E, RESULTS as D

NP, NB = 100000, 5000
g = pd.read_csv(E / "external_cace_contributions_by_biopsy.csv")
g = g[g.model == "CACE primary"].reset_index(drop=True)
y = g.donor.map(
    pd.read_csv(E / "external_predictions.csv").drop_duplicates("donor").set_index("donor").true
).values.astype(int)
S, C = g.state_total.values, g.composition.values


def counts(y, S, C):
    f = lambda v: (v[y == 1][:, None] - v[y == 0][None]).ravel()
    s, c = f(S), f(C)
    k = (s > 0) != (c > 0)
    return dict(
        n=len(s),
        conflict=int(k.sum()),
        by_comp=int((k & (abs(c) > abs(s))).sum()),
        state=int((s > 0).sum()),
        full=int((s + c > 0).sum()),
    )


obs = counts(y, S, C)
assert (obs["conflict"], obs["by_comp"], obs["state"], obs["full"]) == (67, 63, 98, 73)
out = dict(observed=obs)
rows = []
for i in range(23):
    k = np.arange(23) != i
    rows.append(dict(left_out=g.donor[i].split(":")[1], **counts(y[k], S[k], C[k])))
lo = pd.DataFrame(rows)
lo["conflict_share"] = lo.conflict / lo.n
lo["comp_share"] = lo.by_comp / lo.conflict
lo["net"] = (lo.full - lo.state) / lo.n
lo.to_csv(D / "audit_leave_one_donor_out.csv", index=False)
out["loo"] = {c: [float(lo[c].min()), float(lo[c].max())] for c in ("conflict_share", "comp_share", "net")}
out["loo"]["net_negative"] = int((lo.net < 0).sum())


def summarise(T):
    o = obs
    ob = dict(
        conflict_share=o["conflict"] / 132,
        comp_share=o["by_comp"] / o["conflict"],
        state=o["state"] / 132,
        full=o["full"] / 132,
        net=(o["full"] - o["state"]) / 132,
    )
    r = {}
    for k, v in ob.items():
        a = T[k].values
        u, l = (1 + (a >= v - 1e-12).sum()) / (len(a) + 1), (1 + (a <= v + 1e-12).sum()) / (len(a) + 1)
        r[k] = dict(
            observed=v,
            median=float(np.median(a)),
            lo=float(np.percentile(a, 2.5)),
            hi=float(np.percentile(a, 97.5)),
            p_two=float(min(1, 2 * min(u, l))),
        )
    return r


for name, seed in (("label", 1), ("composition", 2)):
    rng = np.random.default_rng(seed)
    T = []
    for _ in range(NP):
        q = counts(rng.permutation(y), S, C) if name == "label" else counts(y, S, rng.permutation(C))
        T.append(
            (
                q["conflict"] / 132,
                q["by_comp"] / q["conflict"],
                q["state"] / 132,
                q["full"] / 132,
                (q["full"] - q["state"]) / 132,
            )
        )
    T = pd.DataFrame(T, columns=["conflict_share", "comp_share", "state", "full", "net"])
    out["null_" + name] = summarise(T)
# amplitude path
dv = pd.read_csv(E / "cace_decomposition_saved.csv")
dv = dv[dv.cohort == "dev"]
r_dev = dv.composition.std() / dv.state_total.std()
r_ext = C.std(ddof=1) / S.std(ddof=1)
rng = np.random.default_rng(0)
i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
B1, B0 = rng.choice(i1, (NB, 12)), rng.choice(i0, (NB, 11))


def auc(v):
    return float((v[y == 1][:, None] > v[y == 0]).mean())


def bci(v):
    d = v[B1][:, :, None] - v[B0][:, None, :]
    return np.percentile((d > 0).mean((1, 2)) + 0.5 * (d == 0).mean((1, 2)), [2.5, 97.5])


def at(r):
    s = S * r_ext / r
    q = counts(y, s, C)
    return dict(ratio=float(r), auroc=q["full"] / 132, by_comp=q["by_comp"])


path = []
for r in np.unique(np.concatenate([np.round(np.geomspace(0.1, 12, 120), 4), [1, r_dev, r_ext]])):
    b = bci(S * r_ext / r + C)
    path.append(dict(at(r), lo=b[0], hi=b[1]))
pd.DataFrame(path).to_csv(D / "amplitude_path.csv", index=False)
out["amplitude"] = dict(equal=at(1), development=at(r_dev), external=at(r_ext))
out["composition_auc"] = [auc(C), *map(float, bci(C))]
pp = pd.read_csv(E / "paired_model_probabilities_per_patient.csv")
q = pp[pp.model == "CACE primary"].set_index("patient")
d = q.lesional - q.nonlesional
out["paired_cace"] = dict(
    mean=float(d.mean()), max_patient=d.idxmax(), max=float(d.max()), mean_without=float(d.drop(d.idxmax()).mean())
)
m = pd.read_csv(D / "model_rank_agreement.csv", index_col=0)
out["rank_F2"] = {k: float(m.loc["F2", k]) for k in ("CACE", "A1", "B4")}
(D / "transfer_controls.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

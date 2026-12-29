"""Recompute the results of the two post hoc refitting experiments from their saved scores and pair margins; no model is fitted.
The permutation p values of the leave-pair-out runs need refitting (experiments/run_experiments.py) and are copied from data/experiment_results.json.
"""

import itertools, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from paths import DATA, RESULTS

SAVED = json.loads((DATA / "experiment_results.json").read_text())
share = lambda w: float(((w > 0) + 0.5 * (w == 0)).mean())


def audit(c, s):
    """Which term orders each case-control pair when composition (c) and state (s) margins disagree."""
    conflict = c * s < 0
    decides = conflict & (abs(c) > abs(s))
    right = c + s > 0
    return dict(
        pairs=len(c),
        correct=int(right.sum()),
        comp_correct=int((c > 0).sum()),
        state_correct=int((s > 0).sum()),
        conflicts=int(conflict.sum()),
        composition_controls=int(decides.sum()),
        lost_by_composition=int((conflict & (s > 0) & ~right).sum()),
        gained_by_composition=int((conflict & (s < 0) & right).sum()),
    )


def interval(*wins, n=5000):
    """95% interval of the share of ordered pairs, or of the difference of two shares, resampling cases and controls."""
    g = np.random.default_rng(0)
    wins = [(w > 0) * 1.0 for w in wins]
    a, b = wins[0].shape
    v = []
    for _ in range(n):
        ix = np.ix_(g.integers(0, a, a), g.integers(0, b, b))
        x = [w[ix].mean() for w in wins]
        v.append(x[0] - (x[1] if len(x) > 1 else 0))
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def bounds(first, full, n1):
    """Lowest and highest possible AUROC change over all allocations of n1 case labels."""
    d = np.sort(rankdata(full) - rankdata(first))
    k = n1 * (len(d) - n1)
    return [float(d[:n1].sum() / k), float(d[-n1:].sum() / k)]


out = {}
for run, r in pd.read_csv(DATA / "experiment_leave_pair_out_margins.csv").groupby("run", sort=False):
    W = {m: d.d_logit.values.reshape(d.case.nunique(), d.control.nunique()) for m, d in r.groupby("model", sort=False)}
    o = out[run] = {
        m: dict(correct=int((w > 0).sum()), pairs=w.size, AUROC=share(w), CI95=interval(w)) for m, w in W.items()
    }
    c = r[r.model == "CACE"]
    o["CACE"]["audit"] = audit(c.d_composition.values, c.d_state.values)
    o["State minus composition"] = dict(
        diff=o["State only"]["AUROC"] - o["Composition only"]["AUROC"],
        CI95=interval(W["State only"], W["Composition only"]),
    )
    for m in W:
        if "perm_p" in SAVED[run][m]:
            o[m]["perm_p_saved"] = SAVED[run][m]["perm_p"]
for run, r in pd.read_csv(DATA / "experiment_reversed_transfer_scores.csv").groupby("run", sort=False):
    out[run] = {}
    for m, d in r.groupby("model", sort=False):
        y, s, p = d.y.values, d.logit.values, d.p.values
        n1 = int(y.sum())
        pair = lambda v: (v[y == 1][:, None] - v[y == 0]).ravel()
        null = [share(s[list(k)][:, None] - np.delete(s, k)) for k in itertools.combinations(range(len(y)), n1)]
        a = share(pair(s))
        o = out[run][m] = dict(
            AUROC=a,
            Brier=float(((p - y) ** 2).mean()),
            log_loss=float(-np.log(np.where(y == 1, p, 1 - p)).mean()),
            exact_p=float((np.array(null) >= a - 1e-12).mean()),
            allocations=len(null),
        )
        if m in ("CACE", "Hard gate"):
            o.update(
                audit=audit(pair(d.composition.values), pair(d.state.values)),
                bound_adding_state=bounds(d.composition, s, n1),
                bound_adding_composition=bounds(d.state, s, n1),
            )
v = SAVED["development_LODO_10_types"]
p = np.array(list(v["p"].values()))
y = np.array([k.split(":")[1].startswith("AA") for k in v["p"]])
out["development_LODO_10_types"] = dict(
    AUROC=share((p[y][:, None] - p[~y]).ravel()), Brier=float(((p - y) ** 2).mean())
)
(RESULTS / "experiments.json").write_text(json.dumps(out, indent=1))

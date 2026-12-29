"""external_lib — frozen-model training on the development cohort (GSE212447) and application to an independent cohort (GSE316832).
Every model uses the configuration evaluated on the development cohort (B1, B4, F2, B6, CACE, A3), is trained once on ALL
development donors and is applied once to the external donors. Pure-array functions (xgb_fit_predict, deepsets_fit_predict, statistics) have no
I/O so that they can be tested without data.
"""
import os, sys, json, hashlib, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEV = "GSE212447"
SHA = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


# ================================================================================================= statistics (no model decisions)
from scipy.stats import rankdata
def _auc(y, p):
    """AUROC via the Mann-Whitney rank statistic (ties = average ranks); identical to sklearn's roc_auc_score, ~50x faster for resampling"""
    y = np.asarray(y); n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def _brier(y, p): y = np.asarray(y, float); return float(np.mean((np.asarray(p, float) - y) ** 2))
def _ll(y, p):
    y = np.asarray(y, float); q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
METRICS = dict(AUROC=_auc, Brier=_brier, log_loss=_ll)


def strat_boot_idx(y, rng):
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    return np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])


def boot_ci(y, p, metric="AUROC", n=5000, seed=0):
    """percentile 95% interval, donors resampled within class (the donor is the independent unit)"""
    y = np.asarray(y); p = np.asarray(p, float); rng = np.random.default_rng(seed); f = METRICS[metric]
    v = [f(y[i], p[i]) for i in (strat_boot_idx(y, rng) for _ in range(n))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def perm_p_auc(y, p, n=20000, seed=0):
    """one-sided label-permutation p-value for AUROC > 0.5 (add-one correction)"""
    y = np.asarray(y); p = np.asarray(p, float); rng = np.random.default_rng(seed); obs = _auc(y, p)
    ge = sum(_auc(rng.permutation(y), p) >= obs - 1e-12 for _ in range(n))
    return (ge + 1) / (n + 1)


def paired_boot_diff(y, pa, pb, metric="AUROC", n=5000, seed=0):
    """metric(A) - metric(B) on the SAME resampled donors: mean difference, 95% interval, share of resamples with A > B"""
    y = np.asarray(y); pa = np.asarray(pa, float); pb = np.asarray(pb, float); rng = np.random.default_rng(seed); f = METRICS[metric]
    d = np.array([f(y[i], pa[i]) - f(y[i], pb[i]) for i in (strat_boot_idx(y, rng) for _ in range(n))])
    return dict(diff=float(f(y, pa) - f(y, pb)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), share_A_better=float((d > 0).mean() + 0.5 * (d == 0).mean()))


# ================================================================================================= CACE / A3 (cace_lib)
def cace_predict(cd_train, cd_test, cfg, train_idx=None, test_idx=None):
    """fit CACE (configuration cfg) on the training biopsies, predict the test biopsies; returns per-biopsy table + parts"""
    import cace_lib as C
    assert cd_train.types == cd_test.types, "cell-type axes differ"
    rt, re_ = cd_train.represent(np.arange(len(cd_train.b))), cd_test.represent(np.arange(len(cd_test.b)))
    tr = np.arange(cd_train.B) if train_idx is None else np.asarray(train_idx)
    te = np.arange(cd_test.B) if test_idx is None else np.asarray(test_idx)
    m = C.CACE(**cfg).fit(rt, tr, cd_train.y[tr])
    parts = m.predict(re_, te, parts=True)
    mc, tn = C.module_contributions(m, cd_test, re_, te)
    return m, parts, mc, tn, te


# ================================================================================================= pseudobulk-level baselines on the combined context
def lr_std(Xa, ya, Xb, C=0.1):
    s = StandardScaler().fit(Xa)
    return LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=5000).fit(s.transform(Xa), ya).predict_proba(s.transform(Xb))[:, 1]


def pred_B4(ctx, tr, te):
    a4, b4, _ = ctx.feat_B4(tr, te)
    return lr_std(a4, ctx.y.loc[tr].values, b4, 0.1)


F2_GRID = (0.01, 0.1, 1, 10)


def pred_F2(ctx, tr, te):
    """F2 of phase 64: plain concatenation of standardised [B3 | B4] blocks, C chosen by INNER leave-one-donor-out log-loss over the training donors"""
    from stage2_lib import std_blocks, fuse, lr
    def blocks(a, b):
        a3, b3, _ = ctx.feat_B3(a, b); a4, b4, _ = ctx.feat_B4(a, b); return std_blocks(a3, b3, a4, b4)
    tdon = sorted(ctx.meta.loc[tr, "donor"].unique()); probs = {C: {} for C in F2_GRID}
    for e in tdon:
        te2 = [b for b in tr if ctx.meta.loc[b, "donor"] == e]; tr2 = [b for b in tr if ctx.meta.loc[b, "donor"] != e]
        y2 = ctx.y.loc[tr2].values
        if len(set(y2)) < 2: continue
        Z = blocks(tr2, te2)
        for C in F2_GRID:
            Xa, Xb = fuse(*Z, mode="concat"); probs[C][e] = lr(Xa, y2, Xb, C).mean()
    loss = []
    for C in F2_GRID:
        ds = [e for e in tdon if e in probs[C]]
        ye = [ctx.y.loc[[b for b in tr if ctx.meta.loc[b, "donor"] == e]].iloc[0] for e in ds]
        loss.append(log_loss(ye, np.clip([probs[C][e] for e in ds], 1e-6, 1 - 1e-6), labels=[0, 1]))
    Cbest = F2_GRID[int(np.argmin(loss))]                         # ties -> smaller C (grid ordered)
    Z = blocks(tr, te); Xa, Xb = fuse(*Z, mode="concat")
    return lr(Xa, ctx.y.loc[tr].values, Xb, Cbest), dict(C=Cbest, inner_logloss=[round(float(v), 4) for v in loss])


# ================================================================================================= cell-level baselines (pure arrays)
def capped_indices(donors, cap=1500, seed=0):
    """per-donor random cap (training cells only), donors in sorted order, one RandomState -> reproducible"""
    rng = np.random.RandomState(seed); out = []
    for d in sorted(set(donors)):
        ix = np.where(np.asarray(donors) == d)[0]
        out.append(rng.choice(ix, cap, replace=False) if len(ix) > cap else ix)
    return np.sort(np.concatenate(out))


def xgb_fit_predict(Xtr, ytr, Xte, dte, xseed=42):
    """B1 (phase 43 hyper-parameters): cell-level XGBoost; donor score = mean cell probability over ALL cells of the donor"""
    import xgboost as xgb
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", n_jobs=4, random_state=xseed).fit(Xtr, ytr)
    pr = clf.predict_proba(Xte)[:, 1]; dte = np.asarray(dte)
    return {d: float(pr[dte == d].mean()) for d in sorted(set(dte))}


def deepsets_fit_predict(Xtr, ytr, dtr, Xte, dte, seeds=(0, 1, 2, 3, 4), steps=150, bag=500, hid=64, emb=32, drop=0.2, lr_=1e-3, wd=1e-2, ckpt_dir=None):
    """B6 (phase 65): Deep Sets with mean pooling, fixed hyper-parameters; train on the training donors (bags of `bag` cells per donor),
    score ALL cells of every test donor; returns {donor: (mean over seeds, [per-seed])}. Standardisation uses training cells only."""
    import torch, torch.nn as nn
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tdon = sorted(set(dtr)); dtr = np.asarray(dtr); dte = np.asarray(dte)
    pool = {o: torch.tensor((Xtr[dtr == o] - mu) / sd, dtype=torch.float32) for o in tdon}
    yd = np.array([float(ytr[dtr == o][0]) for o in tdon]); ytt = torch.tensor(yd); pw = torch.tensor((yd == 0).sum() / max((yd == 1).sum(), 1))
    xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)

    class DS(nn.Module):
        def __init__(s, g):
            super().__init__(); s.phi = nn.Sequential(nn.Linear(g, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, emb), nn.ReLU()); s.rho = nn.Linear(emb, 1)
        def forward(s, x): return s.rho(s.phi(x).mean(0)).squeeze()
    per = {d: [] for d in sorted(set(dte))}
    for seed in seeds:
        torch.manual_seed(seed); rng = np.random.RandomState(1000 + seed)
        net = DS(xte.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=lr_, weight_decay=wd); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        for _ in range(steps):
            net.train(); opt.zero_grad()
            lg = torch.stack([net(pool[o][rng.choice(len(pool[o]), min(bag, len(pool[o])), replace=False)]) for o in tdon])
            lossf(lg, ytt).backward(); opt.step()
        net.eval()
        if ckpt_dir: os.makedirs(ckpt_dir, exist_ok=True); torch.save(net.state_dict(), f"{ckpt_dir}/final_seed{seed}.pt")
        with torch.no_grad():
            for d in per:
                x = xte[torch.tensor(np.where(dte == d)[0])]
                e = torch.cat([net.phi(c) for c in torch.split(x, 5000)]).mean(0)
                per[d].append(float(torch.sigmoid(net.rho(e)).item()))
    return {d: (float(np.mean(v)), v) for d, v in per.items()}

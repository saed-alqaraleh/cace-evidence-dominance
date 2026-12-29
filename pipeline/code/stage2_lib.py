"""stage2_lib — shared data/feature code for the Stage-2 baselines (phase64 fusion study, phase66 table).
Same definitions as phase63:
  profile minimum 20 cells, type used if >=50% of training biopsies have a profile, top-200 variance genes per type,
  missing profile -> training-mean imputation.  Every method takes explicit TRAIN / TEST biopsy lists."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
from lodo_utils import _chunks
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DS = "GSE212447"
MIN_TYPE_FRAC, MIN_DET, MIN_PROP = 0.5, 0.2, 0.005


class Stage2:
    def __init__(self, minp=20, topt=200):
        self.minp, self.topt = minp, topt
        ct_csv = f"{PREP}/{DS}_celltypes.csv"
        if not os.path.exists(ct_csv):
            raise SystemExit("[!] run phase54_annotate_celltypes.py first")
        label_guard(DS)
        z = np.load(f"{PREP}/{DS}_pb_celltype.npz", allow_pickle=True)          # built by phase63
        S, gsms_all, types, genes = z["S"], z["gsms"].astype(str), [str(t) for t in z["types"]], z["genes"].astype(str)
        self.types, self.genes = types, genes
        ct = pd.read_csv(ct_csv, usecols=["gsm", "celltype"])
        cnt = ct.groupby(["gsm", "celltype"]).size().unstack(fill_value=0)
        self.P, self.meta, self.y = pseudobulk_biopsy(DS, controls="punch")
        self.rows = list(self.P.index)
        cnt = cnt.reindex(self.rows).fillna(0)
        for t in types:
            if t not in cnt: cnt[t] = 0
        self.N = cnt[types]; self.prop = self.N.div(self.N.sum(1), axis=0)
        gi = {g: i for i, g in enumerate(gsms_all)}
        self.nonbad = np.array([not is_tech(g) and not is_sex(g) for g in genes])
        self.LOGCPM = np.full((len(self.rows), len(types), len(genes)), np.nan, dtype=np.float32)
        for i, g in enumerate(self.rows):
            for k, t in enumerate(types):
                if self.N.loc[g, t] >= minp:
                    v = S[gi[g], k]; self.LOGCPM[i, k] = np.log1p(v / v.sum() * 1e6)
        self.donors = sorted(self.meta.donor.unique())
        self.yd = self.y.groupby(self.meta.donor).first()

    # ---------------------------------------------------------------- features (fit on `tr` only)
    def feat_B3(self, tr, te):
        keep = [t for t in self.types if self.prop.loc[tr, t].mean() >= MIN_PROP]
        return self.prop.loc[tr, keep].values, self.prop.loc[te, keep].values, keep

    def feat_B4(self, tr, te, log=None, fold=None):
        itr = [self.rows.index(g) for g in tr]; ite = [self.rows.index(g) for g in te]
        Xtr, Xte, names = [], [], []
        for k, t in enumerate(self.types):
            avail = [i for i in itr if not np.isnan(self.LOGCPM[i, k, 0])]
            if len(avail) < MIN_TYPE_FRAC * len(itr): continue
            M = self.LOGCPM[avail, k, :]
            cand = np.where(self.nonbad & ((M > 0).mean(0) >= MIN_DET))[0]
            top = cand[np.argsort(-M[:, cand].var(0))[:self.topt]]
            mu = M[:, top].mean(0)
            def block(ii):
                B = self.LOGCPM[ii][:, k, :][:, top].copy()
                B[np.isnan(B[:, 0])] = mu
                return B
            Xtr.append(block(itr)); Xte.append(block(ite)); names += [f"{t}:{self.genes[j]}" for j in top]
            if log is not None:
                log += [dict(fold_heldout_donor=fold, cell_type=t, rank=r + 1, gene=self.genes[j]) for r, j in enumerate(top)]
        return np.hstack(Xtr), np.hstack(Xte), names

    def feat_B2(self, tr, te):
        cols = fold_features(self.P, tr, 2000)
        return self.P.loc[tr, cols].values, self.P.loc[te, cols].values, cols


def std_blocks(a3, b3, a4, b4):
    """standardise each block on TRAIN; returns (Z3tr, Z3te, Z4tr, Z4te)"""
    s3 = StandardScaler().fit(a3); s4 = StandardScaler().fit(a4)
    return s3.transform(a3), s3.transform(b3), s4.transform(a4), s4.transform(b4)


def fuse(Z3a, Z3b, Z4a, Z4b, mode="equalized", alpha=1.0):
    """concat: plain [Z3 | Z4];  equalized: each block / sqrt(#features) (the original B5);
       weighted: equalized, composition block multiplied by alpha"""
    if mode == "concat":
        return np.hstack([Z3a, Z4a]), np.hstack([Z3b, Z4b])
    w3 = 1 / np.sqrt(Z3a.shape[1]) * (alpha if mode == "weighted" else 1.0); w4 = 1 / np.sqrt(Z4a.shape[1])
    return np.hstack([Z3a * w3, Z4a * w4]), np.hstack([Z3b * w3, Z4b * w4])


def lr(Xa, ya, Xb, C):
    return LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=5000).fit(Xa, ya).predict_proba(Xb)[:, 1]

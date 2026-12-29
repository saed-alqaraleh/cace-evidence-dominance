"""
Phase 65 — B6: patient-level Deep Sets baseline (Zaheer et al., 2017).

Patient = a SET of cells.   f(S) = rho( mean_{x in S} phi(x) )     (permutation-invariant; mean pooling)
  phi : Linear(G,64) - ReLU - Dropout(0.2) - Linear(64,32) - ReLU        cell encoder (shared)
  rho : Linear(32,1)                                                      patient logit
Input   : log1p(CP10k) of the top-2000 variance genes chosen INSIDE each training fold (same rule as B1/B2), standardised with
          mean/std computed on the TRAINING cells only.
Training: training donors only; cells capped at 1,500 per training donor (same cap as B1); each step draws a random bag of 500
          cells per training donor (bag augmentation), BCE-with-logits with pos_weight = n_CTRL/n_AA donors, AdamW(lr 1e-3,
          wd 1e-2), 150 steps. Hyper-parameters are fixed; 5 seeds (0-4); donor score = mean of
          the 5 seed probabilities (per-seed scores are saved too).
Scoring : ALL eligible cells of the held-out donor (no cap).
Saves   : per-fold/seed checkpoints (outputs/checkpoints/B6), config + versions + timing json, predictions, metrics.
Usage   : python src/phase65_B6_deepsets.py [--seeds 5] [--steps 150] [--bag 500]
"""
import os, sys, json, time, platform
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lodo_utils import *
import torch, torch.nn as nn

arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
NSEED, STEPS, BAG, CAP = arg("--seeds", 5), arg("--steps", 150), arg("--bag", 500), arg("--cap", 1500)
HID, EMB, DROP, LR, WD = 64, 32, 0.2, 1e-3, 1e-2
DS = "GSE212447"; label_guard(DS)
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
CK = f"{ROOT}/outputs/checkpoints/B6"; os.makedirs(CK, exist_ok=True)


class DeepSets(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(g, HID), nn.ReLU(), nn.Dropout(DROP), nn.Linear(HID, EMB), nn.ReLU())
        self.rho = nn.Linear(EMB, 1)

    def forward(self, x):                      # x: cells x genes (one patient)
        return self.rho(self.phi(x).mean(0)).squeeze()


obs, allgenes = dev_obs(DS, controls="punch")
P, meta, yb = pseudobulk_biopsy(DS, controls="punch")
donors = sorted(obs.donor.unique()); yd = yb.groupby(meta.donor).first()
fold_cols = {d: fold_features(P, meta.index[meta.donor != d], 2000) for d in donors}
genes_union = sorted(set().union(*fold_cols.values()))
keep = np.sort(obs.rowidx.values)
X, genes, _ = load_cells_subset(DS, genes_union, keep)
gix = {g: i for i, g in enumerate(genes)}
sel = obs.set_index("rowidx").loc[keep]; don = sel["donor"].values
print(f"cells={len(keep)} donors={len(donors)} union genes={len(genes)} | torch {torch.__version__} threads={torch.get_num_threads()}")

rng_cap = np.random.RandomState(0)
cap_idx = {}
for d in donors:
    ix = np.where(don == d)[0]
    cap_idx[d] = rng_cap.choice(ix, CAP, replace=False) if len(ix) > CAP else ix

rows, timing = [], []
for d in donors:
    cidx = [gix[g] for g in fold_cols[d]]
    trd = [o for o in donors if o != d]; assert d not in trd
    pool = {o: X[cap_idx[o]][:, cidx] for o in trd}                         # capped training cells only
    allc = np.vstack(list(pool.values())); mu, sd = allc.mean(0), allc.std(0) + 1e-6   # TRAIN statistics
    pool = {o: torch.tensor((v - mu) / sd, dtype=torch.float32) for o, v in pool.items()}
    xte = torch.tensor((X[np.where(don == d)[0]][:, cidx] - mu) / sd, dtype=torch.float32)   # ALL cells of the held-out donor
    ytr = torch.tensor([float(yd[o]) for o in trd]); pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    for seed in range(NSEED):
        torch.manual_seed(seed); rng = np.random.RandomState(1000 + seed)
        net = DeepSets(len(cidx)); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw); t0 = time.time()
        for step in range(STEPS):
            net.train(); opt.zero_grad()
            logits = torch.stack([net(pool[o][rng.choice(len(pool[o]), min(BAG, len(pool[o])), replace=False)]) for o in trd])
            lossf(logits, ytr).backward(); opt.step()
        t_train = time.time() - t0; t1 = time.time()
        net.eval()
        with torch.no_grad():
            emb = torch.cat([net.phi(c) for c in torch.split(xte, 5000)]).mean(0)          # mean over ALL cells
            p = torch.sigmoid(net.rho(emb)).item()
        timing.append(dict(heldout=d, seed=seed, train_s=round(t_train, 2), infer_s=round(time.time() - t1, 3), n_cells_scored=len(xte)))
        torch.save(net.state_dict(), f"{CK}/{d.replace(':', '_')}_seed{seed}.pt")
        rows.append(dict(donor=d, seed=seed, true=int(yd[d]), p_AA=p))
    s = [r["p_AA"] for r in rows if r["donor"] == d]
    print(f"  held-out {d:<18} true={'AA ' if yd[d] else 'CTRL'} mean_p={np.mean(s):.3f} (seeds: {', '.join(f'{v:.2f}' for v in s)}) cells scored={len(xte)}")

R = pd.DataFrame(rows); R.to_csv(f"{RES}/stage2_B6_deepsets_predictions_by_seed.csv", index=False)
mean = R.groupby("donor").agg(true=("true", "first"), p_AA=("p_AA", "mean"), p_sd=("p_AA", "std")).reset_index()
mean["pred"] = (mean.p_AA >= 0.5).astype(int); mean.to_csv(f"{RES}/stage2_B6_deepsets_predictions.csv", index=False)
m = patient_metrics(mean.true.values, mean.p_AA.values); m.update(model="B6 Deep Sets (mean of seeds)")
per_seed = []
for s_, g in R.groupby("seed"):
    ms = patient_metrics(g.true.values, g.p_AA.values); ms.update(model=f"B6 Deep Sets seed {s_}"); per_seed.append(ms)
Mt = pd.DataFrame([m] + per_seed)
Mt.to_csv(f"{RES}/stage2_B6_deepsets_metrics.csv", index=False)
T = pd.DataFrame(timing); T.to_csv(f"{RES}/stage2_B6_deepsets_timing.csv", index=False)
json.dump(dict(model="Deep Sets (mean pooling)", phi=[f"Linear(G,{HID})", "ReLU", f"Dropout({DROP})", f"Linear({HID},{EMB})", "ReLU"], rho=f"Linear({EMB},1)",
               steps=STEPS, bag_per_donor=BAG, train_cell_cap_per_donor=CAP, lr=LR, weight_decay=WD, seeds=list(range(NSEED)),
               features="top-2000 variance genes per training fold (same rule as B1/B2), standardised on training cells",
               torch=torch.__version__, python=platform.python_version(), device="cpu", threads=torch.get_num_threads(),
               total_train_s=float(T.train_s.sum()), mean_train_s_per_model=float(T.train_s.mean()), mean_infer_s=float(T.infer_s.mean()),
               checkpoints=CK), open(f"{RES}/stage2_B6_deepsets_config.json", "w"), indent=1)
print("\n", Mt[["model", "AUROC", "AUROC_CI95_bootstrap", "balanced_accuracy", "macro_F1", "Brier"]].to_string(index=False))
print(f"\n[✓] {RES}/stage2_B6_deepsets_*.csv ; checkpoints in {CK}")

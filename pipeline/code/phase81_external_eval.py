"""
Phase 81 — independent evaluation.
Frozen models are trained on ALL development donors of GSE212447 (punch controls) and applied once to GSE316832
(primary endpoint: lesional AA biopsies vs healthy controls; donor = independent unit; threshold 0.5).

Models      : CACE primary (configuration exactly as reported) | A3 (CACE without reliability weighting) | B1 | B4 | F2 | B6
              interpretation-only (prespecified, no selection role): A1 composition-only, A2 state-only
Safeguards  : the run starts only if (1) cace_frozen_protocol.json exists and every frozen file still has its recorded sha256,
              (2) outputs/audit/GSE316832_verification_signoff.json confirms identities, labels and cell-count reconciliation,
              (3) all selected GSE316832 samples are verified=yes (no unresolved), (4) no external result exists yet (one evaluation only).
--rehearsal : runs the identical code path on the DEVELOPMENT cohort only (train on 5 donors, test on 2) to check that everything works;
              never reads GSE316832 and writes outputs with the suffix _rehearsal.
Usage       : python src/phase81_external_eval.py --rehearsal [--skip-B6] [--rehearsal-test AA4,C_PB2]
              python src/phase81_external_eval.py                       (the real evaluation, after the freeze)
"""
import os, sys, json, time, platform, datetime, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from lodo_utils import *
import external_lib as E, external_data as D, cace_lib as C

REH = "--rehearsal" in sys.argv; DEV = E.DEV
SKIP = {"B6"} if "--skip-B6" in sys.argv else set()
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
EXT = arg("--ext", "GSE316832")                      # GSE316832 = primary; GSE316832_legacyQC = prespecified sensitivity (legacy preprocessing)
BASE = "GSE316832"; tag = "external_rehearsal" if REH else ("external" if EXT == BASE else "external_" + EXT.replace(BASE + "_", ""))
SRC = os.path.dirname(os.path.abspath(__file__)); AUD = f"{ROOT}/outputs/audit"; os.makedirs(AUD, exist_ok=True)
FROZEN = f"{RES}/cace_frozen_protocol.json"; SIGNOFF = f"{AUD}/{BASE}_verification_signoff.json"

# ------------------------------------------------------------------------------------------------------------- safeguards
frozen = None
if not REH:
    if not os.path.exists(FROZEN): raise SystemExit("[!] REFUSED: cace_frozen_protocol.json missing — run phase74_freeze_protocol.py first")
    frozen = json.load(open(FROZEN))
    bad = [f for f, h in frozen["code_sha256"].items() if not os.path.exists(f"{SRC}/{f}") or E.SHA(f"{SRC}/{f}") != h]
    if bad: raise SystemExit(f"[!] REFUSED: frozen files changed since the freeze: {bad}")
    if not os.path.exists(SIGNOFF): raise SystemExit(f"[!] REFUSED: {SIGNOFF} missing (identities / labels / cell counts not signed off)")
    so = json.load(open(SIGNOFF))
    need = ["identities_confirmed", "biopsy_relationships_confirmed", "labels_confirmed", "cell_counts_reconciled"]
    if not all(so.get(k) is True for k in need): raise SystemExit(f"[!] REFUSED: sign-off incomplete, all of {need} must be true")
    ok, unres = verified_gsms(EXT)
    if unres: raise SystemExit(f"[!] REFUSED: unresolved {EXT} samples remain: {sorted(unres)}")
    if os.path.exists(f"{RES}/{tag}_predictions.csv"): raise SystemExit("[!] REFUSED: an external evaluation already exists — one independent evaluation only")
    print(f"[guards passed] frozen protocol {frozen['frozen_on']} | sign-off by {so.get('confirmed_by')} on {so.get('date')}")
else:
    print("[REHEARSAL] development cohort only — GSE316832 is not read")
label_guard(DEV)
t_start = time.time(); timing = {}

# ------------------------------------------------------------------------------------------------------------- data
REH_DROP = [x for x in arg("--rehearsal-drop", "").split(",") if x] if REH else []     # rehearsal ONLY: exercises the disabled-population path on development data
ctx = D.Ctx(None if REH else EXT, drop=REH_DROP)
if REH:
    tdon = [f"{DEV}:{d}" for d in arg("--rehearsal-test", "AA4,C_PB2").split(",")]
    te_rows = [r for r in ctx.dev_rows if ctx.meta.loc[r, "donor"] in tdon]; tr_rows = [r for r in ctx.dev_rows if ctx.meta.loc[r, "donor"] not in tdon]
else:
    tr_rows, te_rows = list(ctx.dev_rows), list(ctx.ext_rows)
assert not set(tr_rows) & set(te_rows)
if not REH: assert set(ctx.meta.loc[tr_rows, "dataset"]) == {DEV} and set(ctx.meta.loc[te_rows, "dataset"]) == {EXT}
donors = sorted(ctx.meta.loc[te_rows, "donor"].unique()); yd = ctx.yd.reindex(donors)
print(f"train biopsies={len(tr_rows)} (donors {ctx.meta.loc[tr_rows, 'donor'].nunique()}) | test biopsies={len(te_rows)} donors={len(donors)} (AA={int(yd.sum())}, CTRL={int((1 - yd).sum())})")
if not REH: print("   gene axis:", ctx.shared_report)
preds, extra = {}, {}


def to_donor(p_biopsy):                              # donor score = mean over the donor's biopsies (as in development)
    s = pd.Series(p_biopsy, index=te_rows); return s.groupby(ctx.meta.loc[te_rows, "donor"].values).mean().reindex(donors)


# ------------------------------------------------------------------------------------------------------------- CACE family (cace_lib)
t0 = time.time()
DROP = REH_DROP if REH else D.disabled_types(EXT)
print("   populations disabled by policy (removed from both cohorts):", DROP)
cd_dev = C.load_real(DEV, controls="punch", drop_types=DROP)
assert list(cd_dev.meta.index) == ctx.dev_rows, "CACE and baseline contexts disagree on development biopsies"
if REH:
    cd_te = cd_dev; tr_i = np.array([cd_dev.meta.index.get_loc(r) for r in tr_rows]); te_i = np.array([cd_dev.meta.index.get_loc(r) for r in te_rows])
else:
    cd_te = C.load_real(EXT, controls="all", types=cd_dev.types, drop_types=DROP); tr_i = None; te_i = np.array([cd_te.meta.index.get_loc(r) for r in te_rows])
extra["module_genes_present"] = {m: dict(dev=len(cd_dev.modgenes[m]), test=len(cd_te.modgenes[m]), listed=len(C.MODULES[m])) for m in C.MODULES}
FAM = [("CACE primary", {}), ("A3 no reliability weighting", dict(reliability="hard")),
       ("A1 composition only (interpretation)", dict(use_state=False)), ("A2 state only (interpretation)", dict(use_comp=False))]
contrib, modrows, weights = [], [], []
for name, cfg in FAM:
    m, parts, mc, tn, te_idx = E.cace_predict(cd_dev, cd_te, cfg, tr_i, te_i)
    bio = [cd_te.meta.index[i] for i in te_idx]; assert bio == te_rows
    preds[name] = to_donor(parts["p"])
    dfc = pd.DataFrame(dict(biopsy=bio, donor=ctx.meta.loc[bio, "donor"].values, logit=parts["eta"], intercept=parts["intercept"], composition=parts["comp"], state_total=parts["state"]))
    if m.use_state and parts["state_by_type"].shape[1] == len(m.Ts):
        for k, t in enumerate([cd_dev.types[x] for x in m.Ts]): dfc[f"state[{t}]"] = parts["state_by_type"][:, k]
    dfc.insert(0, "model", name); contrib.append(dfc)
    for i, b in enumerate(bio):
        for k, t in enumerate(tn):
            for j, mod in enumerate(cd_dev.mod_names): modrows.append(dict(model=name, biopsy=b, donor=ctx.meta.loc[b, "donor"], cell_type=t, module=mod, logit_contribution=mc[i, k, j]))
    weights += [dict(model=name, **w) for w in m.weights(cd_dev)]
timing["CACE_family_s"] = round(time.time() - t0, 1)
print(f"CACE family done ({timing['CACE_family_s']}s): " + ", ".join(f"{k.split()[0]}" for k, _ in FAM))

# ------------------------------------------------------------------------------------------------------------- B4 and F2 (pseudobulk level, shared feature builders)
t0 = time.time()
preds["B4 cell-type pseudobulk + LR"] = to_donor(E.pred_B4(ctx, tr_rows, te_rows))
pf2, f2info = E.pred_F2(ctx, tr_rows, te_rows); preds["F2 concatenation + nested C"] = to_donor(pf2); extra["F2_selected"] = f2info
timing["B4_F2_s"] = round(time.time() - t0, 1); print(f"B4, F2 done ({timing['B4_F2_s']}s)  F2 chose C={f2info['C']}")

# ------------------------------------------------------------------------------------------------------------- B1 and B6 (cell level)
t0 = time.time()
genes = D.top_features(ctx, tr_rows, 2000)
Xd, gn_d, don_d, y_d, _ = D.cell_arrays(DEV, "punch", genes)
if REH:
    mtr = ~np.isin(don_d, tdon); mte = np.isin(don_d, tdon)
    Xtr, ytr, dtr, Xte, dte = Xd[mtr], y_d[mtr], don_d[mtr], Xd[mte], don_d[mte]
else:
    Xe, gn_e, don_e, y_e, _ = D.cell_arrays(EXT, "all", genes); assert list(gn_d) == list(gn_e), "gene order differs between datasets"
    Xtr, ytr, dtr, Xte, dte = Xd, y_d, don_d, Xe, don_e
cap = E.capped_indices(dtr, 1500, 0)
print(f"cell level: {len(genes)} features | training cells {len(cap)} (cap 1500/donor) | test cells {len(dte)}")
s1 = E.xgb_fit_predict(Xtr[cap], ytr[cap], Xte, dte)
preds["B1 cell-level XGBoost"] = pd.Series(s1).reindex(donors)
if "B6" not in SKIP:
    s6 = E.deepsets_fit_predict(Xtr[cap], ytr[cap], dtr[cap], Xte, dte, ckpt_dir=f"{ROOT}/outputs/checkpoints/B6_{tag}")
    preds["B6 Deep Sets (mean of 5 seeds)"] = pd.Series({d: v[0] for d, v in s6.items()}).reindex(donors)
    extra["B6_per_seed"] = {d: v[1] for d, v in s6.items()}
timing["cell_level_s"] = round(time.time() - t0, 1); print(f"B1/B6 done ({timing['cell_level_s']}s)")

# ------------------------------------------------------------------------------------------------------------- metrics, uncertainty, paired comparisons
y = yd.values.astype(int); Pdf = pd.DataFrame(preds)[list(preds)]
mrows = []
for name in Pdf.columns:
    p = Pdf[name].values; mm = C.donor_metrics(y, p, n_boot=0)
    lo, hi = E.boot_ci(y, p, "AUROC"); blo, bhi = E.boot_ci(y, p, "Brier"); llo, lhi = E.boot_ci(y, p, "log_loss")
    mm.update(model=name, AUROC_CI95=f"[{lo:.2f}, {hi:.2f}]", Brier_CI95=f"[{blo:.3f}, {bhi:.3f}]", log_loss_CI95=f"[{llo:.3f}, {lhi:.3f}]", AUROC_perm_p=round(E.perm_p_auc(y, p), 4))
    del mm["AUROC_CI95_bootstrap"]; mrows.append(mm)
M = pd.DataFrame(mrows)
cols = ["model", "n_patients", "n_AA", "n_CTRL", "AUROC", "AUROC_CI95", "AUROC_perm_p", "balanced_accuracy", "macro_F1", "sensitivity", "specificity", "Brier", "Brier_CI95",
        "log_loss", "log_loss_CI95", "mean_p_AA_in_AA", "mean_p_AA_in_CTRL", "score_range", "TN", "FP", "FN", "TP"]
M = M[cols]
cmp_rows = []
base = "CACE primary"
for other in [c for c in Pdf.columns if c != base and "interpretation" not in c]:
    for met in ("AUROC", "Brier", "log_loss"):
        r = E.paired_boot_diff(y, Pdf[base].values, Pdf[other].values, met); cmp_rows.append(dict(A=base, B=other, metric=met, **{k: round(v, 4) for k, v in r.items()}))
CMP = pd.DataFrame(cmp_rows)
PR = pd.concat([pd.DataFrame(dict(model=c, donor=donors, true=y, p_AA=Pdf[c].values, pred=(Pdf[c].values >= 0.5).astype(int))) for c in Pdf.columns])

# cohort-level descriptive composition (no model decision): mean proportion of assigned cells by class, development vs test
prop = ctx.prop.loc[tr_rows + te_rows].assign(cohort=["development (train)"] * len(tr_rows) + (["rehearsal test"] if REH else ["external test"]) * len(te_rows),
                                               cls=ctx.y.loc[tr_rows + te_rows].map({1: "AA", 0: "CTRL"}).values)
COMP = prop.groupby(["cohort", "cls"]).mean(numeric_only=True).T.round(4)

# ------------------------------------------------------------------------------------------------------------- save
M.to_csv(f"{RES}/{tag}_metrics.csv", index=False); PR.to_csv(f"{RES}/{tag}_predictions.csv", index=False); CMP.to_csv(f"{RES}/{tag}_paired_comparisons.csv", index=False)
pd.concat(contrib).to_csv(f"{RES}/{tag}_cace_contributions_by_biopsy.csv", index=False); pd.DataFrame(modrows).to_csv(f"{RES}/{tag}_cace_module_contributions.csv", index=False)
pd.DataFrame(weights).to_csv(f"{RES}/{tag}_cace_weights.csv", index=False); COMP.to_csv(f"{RES}/{tag}_composition_by_class.csv")
mod = pd.DataFrame(modrows)
if len(mod):
    modsum = mod.assign(cls=mod.donor.map(yd).map({1: "AA", 0: "CTRL"})).groupby(["model", "cell_type", "module", "cls"]).logit_contribution.mean().unstack("cls").round(3)
    modsum.to_csv(f"{RES}/{tag}_cace_module_contribution_by_class.csv")
cfg_out = dict(disabled_population_policy=dict(populations=([] if REH else DROP), rule='population with <3 detectable frozen markers in the test cohort is removed from the type axis of both cohorts for every model'), rehearsal=REH, created=datetime.datetime.now().isoformat(timespec="seconds"), test_donors=donors, n_train_biopsies=len(tr_rows), n_test_biopsies=len(te_rows),
               threshold=0.5, models=list(Pdf.columns), cace_primary=C.PRIMARY, module_hash=C.MODULE_HASH, timing_s=timing, total_s=round(time.time() - t_start, 1),
               env=dict(C.env_info(), python=platform.python_version()), extra=extra, frozen_protocol_sha256=E.SHA(FROZEN) if frozen else None,
               code_sha256={f: E.SHA(f"{SRC}/{f}") for f in ["cace_lib.py", "external_lib.py", "external_data.py", "phase81_external_eval.py"]})
json.dump(cfg_out, open(f"{RES}/{tag}_config.json", "w"), indent=1, default=str)
head = "REHEARSAL on development donors — NOT an external result" if REH else f"Independent evaluation on {EXT} (frozen models, trained on all {DEV} donors)"
md = [f"# {head}\n", f"Test donors: {len(donors)} (AA {int(yd.sum())}, CTRL {int((1 - yd).sum())}); threshold 0.5; donor = independent unit; probabilities of biopsies averaged per donor.\n",
      "## Metrics\n", M.to_markdown(index=False), "\n## Per-donor predictions (P(AA))\n", Pdf.assign(true=y).round(3)[["true"] + list(Pdf.columns)].to_markdown(),
      "\n## Paired comparisons (CACE primary minus other; stratified donor bootstrap, same resamples)\n", CMP.to_markdown(index=False),
      "\n## Mean composition (proportion of assigned cells) by cohort and class\n", COMP.to_markdown(),
      "\n## Notes\n", "* All prespecified results are reported, and nothing was selected or changed after seeing external outcomes.",
      "* Uncertainty: stratified bootstrap over donors (5,000 resamples) and an AUROC label-permutation p-value (20,000 permutations).",
      "* A1 and A2 are interpretation-only (prespecified) and are not comparators.", ""]
open(f"{RES}/{tag}_report.md", "w").write("\n".join(md))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for i, c in enumerate(Pdf.columns):
        for j, d in enumerate(donors): ax[0].scatter(i + (j - len(donors) / 2) * .035, Pdf[c].iloc[j], c="#c0392b" if y[j] else "#2471a3", s=26)
        fpr, tpr, _ = roc_curve(y, Pdf[c].values); ax[1].plot(fpr, tpr, label=f"{c.split()[0]} ({M.set_index('model').loc[c, 'AUROC']:.2f})")
    ax[0].axhline(.5, ls="--", c="grey", lw=.8); ax[0].set_xticks(range(len(Pdf.columns))); ax[0].set_xticklabels([c.split()[0] for c in Pdf.columns], fontsize=8)
    ax[0].set_ylabel("donor P(AA)"); ax[0].set_title(head[:70] + "\nred = AA, blue = CTRL", fontsize=9)
    ax[1].plot([0, 1], [0, 1], "k:", lw=.8); ax[1].set_xlabel("1 - specificity"); ax[1].set_ylabel("sensitivity"); ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{RES}/{tag}_figure.png", dpi=170)
except Exception as e: print("[i] figure skipped:", e)
print("\n", M[["model", "AUROC", "AUROC_CI95", "balanced_accuracy", "macro_F1", "Brier", "log_loss"]].to_string(index=False)); print(f"\n[✓] {RES}/{tag}_report.md  ({time.time() - t_start:.0f}s)")

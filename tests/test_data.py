"""Consistency of the saved donor-level data."""

import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from scipy.stats import binomtest, wilcoxon

REPO = Path(__file__).resolve().parents[1]
DATA, PIPE = REPO / "data", REPO / "pipeline"
NAMES = {
    "CACE primary": "CACE",
    "A1 composition only (interpretation)": "A1_composition",
    "A2 state only (interpretation)": "A2_state",
    "A3 no reliability weighting": "A3_no_reliability",
    "B1 cell-level XGBoost": "B1_XGBoost",
    "B4 cell-type pseudobulk + LR": "B4_pseudobulk",
    "F2 concatenation + nested C": "F2_concat",
    "B6 Deep Sets (mean of 5 seeds)": "B6_DeepSets",
}
FILES = [("frozen_external", "external_predictions.csv"), ("sensitivity_QC", "external_legacyQC_predictions.csv")]
auc = lambda a, b: ((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def test_frozen_records_are_unaltered():
    """The manifest carries the 17 hashes of the freeze, the published scripts match it, and every run record names the same protocol."""
    protocol = json.loads((PIPE / "cace_frozen_protocol.json").read_text())["code_sha256"]
    assert len(protocol) == 17
    manifest = json.loads((PIPE / "code_manifest.json").read_text())
    assert set(manifest) == {p.name for p in (PIPE / "code").glob("*.py")}
    assert {f: m["original_sha256"] for f, m in manifest.items() if m["frozen"]} == protocol
    for f, m in manifest.items():
        assert sha(PIPE / "code" / f) == m["published_sha256"], f
    for name in ("external_config", "external_legacyQC_config", "external_nonles_config"):
        run = json.loads((PIPE / f"{name}.json").read_text())
        assert run["frozen_protocol_sha256"] == sha(PIPE / "cace_frozen_protocol.json")
        assert all(protocol[f] == h for f, h in run["code_sha256"].items())


@pytest.mark.parametrize("name", ["external", "external_legacyQC"])
def test_original_statistics_code_reproduces_the_external_metrics(name):
    """The study's own functions, with their fixed seeds, return the recorded intervals and p values exactly (about 20 s each)."""
    sys.path.insert(0, str(PIPE / "code"))
    import external_lib as E

    m = pd.read_csv(DATA / f"{name}_metrics.csv").set_index("model")
    for model, g in pd.read_csv(DATA / f"{name}_predictions.csv").groupby("model"):
        y, p, r = g.true.values, g.p_AA.values, m.loc[model]
        assert (
            "[%.2f, %.2f]" % E.boot_ci(y, p, "AUROC") == r.AUROC_CI95 and round(E.perm_p_auc(y, p), 4) == r.AUROC_perm_p
        ), model
        assert (
            "[%.3f, %.3f]" % E.boot_ci(y, p, "Brier") == r.Brier_CI95
            and "[%.3f, %.3f]" % E.boot_ci(y, p, "log_loss") == r.log_loss_CI95
        ), model


def test_cohort_sizes():
    for _, f in FILES:
        d = pd.read_csv(DATA / f)
        g = d.groupby("model")
        assert (
            set(d.model) == set(NAMES)
            and (g.donor.nunique() == 23).all()
            and (g.size() == 23).all()
            and (g.true.sum() == 12).all()
        )


def test_decomposition_is_additive_and_matches_predictions():
    c = pd.read_csv(DATA / "external_cace_contributions_by_biopsy.csv")
    eta = c.intercept + c.composition + c.state_total
    assert np.abs(eta - c.logit).max() < 1e-9
    assert np.abs(c.filter(like="state[").fillna(0).sum(axis=1) - c.state_total).max() < 1e-9
    p = pd.read_csv(DATA / "external_predictions.csv").merge(c, on=["model", "donor"])
    assert len(p) == len(c) == 92
    assert np.abs(1 / (1 + np.exp(-p.logit)) - p.p_AA).max() < 1e-9


def test_development_probabilities_match_saved_logits():
    d = pd.read_csv(DATA / "cace_decomposition_saved.csv").query("cohort == 'dev'").reset_index(drop=True)
    h = pd.read_csv(DATA / "development_heldout_probabilities.csv")
    assert (d.y == h.y).all() and np.abs(1 / (1 + np.exp(-d.logit)) - h.CACE).max() <= 0.005 + 1e-9


@pytest.mark.parametrize("protocol,file", FILES)
def test_saved_intervals_and_p_values(protocol, file):
    """Independent bootstrap and permutation of the external AUROC, compared with the saved values within Monte Carlo error."""
    d = pd.read_csv(DATA / file)
    m = pd.read_csv(DATA / "consolidated_metrics.csv").query("protocol == @protocol").set_index("model")
    rng = np.random.default_rng(11)
    for model, g in d.groupby("model"):
        s, y = g.p_AA.values, g.true.values == 1
        r = m.loc[NAMES[model]]
        a, b = s[y], s[~y]
        A, B = a[rng.integers(12, size=(4000, 12))], b[rng.integers(11, size=(4000, 11))]
        lo, hi = np.percentile(
            ((A[:, :, None] > B[:, None]) + 0.5 * (A[:, :, None] == B[:, None])).mean((1, 2)), [2.5, 97.5]
        )
        assert abs(lo - r.AUROC_CI_lo) < 0.03 and abs(hi - r.AUROC_CI_hi) < 0.03, model
        null = np.array([auc(q[:12], q[12:]) for q in (rng.permutation(s) for _ in range(10000))])
        assert abs((1 + (null >= auc(a, b) - 1e-12).sum()) / 10001 - r.AUROC_perm_p) < 0.02, model


@pytest.mark.parametrize("protocol", [p for p, _ in FILES])
def test_holm_adjustment(protocol):
    m = pd.read_csv(DATA / "consolidated_metrics.csv").query("protocol == @protocol")
    m = m[m.model.isin(NAMES.values())].sort_values("AUROC_perm_p")
    assert (
        np.abs(
            np.minimum(1, np.maximum.accumulate(m.AUROC_perm_p.values * np.arange(8, 0, -1)))
            - m.AUROC_perm_p_holm.values
        ).max()
        < 1e-3
    )


def test_paired_biopsies():
    q = pd.read_csv(DATA / "paired_model_probabilities_per_patient.csv")
    s = pd.read_csv(DATA / "paired_model_probabilities.csv").set_index("model")
    for model, g in q.groupby("model"):
        d = g.lesional - g.nonlesional
        r = s.loc[model]
        k = int((d > 0).sum())
        assert len(d) == 6 and k == r.n_lesional_higher and abs(d.mean() - r.mean_paired_diff) < 2e-4
        assert abs(binomtest(k, 6).pvalue - r.exact_sign_p) < 1e-3
        assert abs(wilcoxon(d, method="exact").pvalue - r.wilcoxon_exact_p) < 1e-3

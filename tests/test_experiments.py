"""Saved scores of the two post hoc refitting experiments and the sample tables."""

import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"


def flat(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{path}/{i}")
    else:
        yield path, x


def test_recomputed_results_match_the_recorded_run(tmp_path):
    subprocess.run([sys.executable, str(REPO / "analysis" / "derive_experiments.py"), str(tmp_path)], check=True)
    new = dict(flat(json.loads((tmp_path / "results" / "experiments.json").read_text())))
    old = dict(flat(json.loads((DATA / "experiment_results.json").read_text())))
    for k, v in new.items():
        tol = 1e-3 if k.startswith("/development_LODO") else 1e-9  # these probabilities were saved to three decimals
        assert abs(v - old[k.replace("perm_p_saved", "perm_p")]) < tol, k


def test_margins_and_scores_are_additive():
    d = pd.read_csv(DATA / "experiment_leave_pair_out_margins.csv")
    assert np.abs(d.d_composition + d.d_state - d.d_logit).max() < 1e-9
    assert d.groupby(["run", "model"]).size().to_dict() == {
        (r, m): n
        for r, n in (("within_GSE316832", 132), ("within_GSE316832_called_only", 60), ("within_GSE212447", 12))
        for m in ("CACE", "Composition only", "State only")
    }
    s = pd.read_csv(DATA / "experiment_reversed_transfer_scores.csv")
    assert np.abs(1 / (1 + np.exp(-s.logit)) - s.p).max() < 1e-9


def test_sample_tables_agree_with_the_scores():
    t = pd.read_csv(DATA / "sample_labels.csv")
    assert t.gsm.is_unique and len(t) == 40
    for file, dataset in (
        ("external_predictions.csv", "GSE316832"),
        ("experiment_reversed_transfer_scores.csv", "GSE212447"),
    ):
        d = pd.read_csv(DATA / file).rename(columns={"true": "y"}).drop_duplicates("donor").set_index("donor").y
        q = t[(t.dataset == dataset) & (t.condition != "AA_nonlesional")]
        if dataset == "GSE212447":
            q = q[
                ~q.gsm.isin(pd.read_csv(DATA / "gse212447_control_types.csv").query("control_type == 'surgical'").gsm)
            ]
        assert set(dataset + ":" + q.donor) == set(d.index) and len(q) == len(d)
        assert all(d[f"{dataset}:{r.donor}"] == int(r.condition == "AA_lesional") for r in q.itertuples())

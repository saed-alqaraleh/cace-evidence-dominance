"""The archived model code runs on its built-in synthetic data, and its logit is the sum of its terms. No real data are used."""

import importlib.util
from pathlib import Path
import numpy as np, pytest

spec = importlib.util.spec_from_file_location(
    "cace_lib", Path(__file__).resolve().parents[1] / "pipeline" / "code" / "cace_lib.py"
)
cace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cace)


@pytest.fixture(scope="module")
def synthetic():
    cd = cace.make_synthetic(seed=0, cells_per_biopsy=400)
    return cd, cd.represent(cd.subsample(None, 0))


@pytest.mark.parametrize("cfg", [{}, {"use_state": False}, {"use_comp": False}, {"reliability": "hard"}])
def test_logit_is_additive(synthetic, cfg):
    cd, rep = synthetic
    idx = np.arange(cd.B)
    m = cace.CACE(**cfg).fit(rep, idx, cd.y)
    r = m.predict(rep, idx, parts=True)
    assert np.allclose(r["intercept"] + r["comp"] + r["state"], r["eta"]) and np.allclose(
        r["state_by_type"].sum(1), r["state"]
    )


def test_leave_one_donor_out(synthetic):
    cd, rep = synthetic
    out, models, _ = cace.lodo(cd, rep)
    assert len(out) == len(models) == 7 and all(0 < v["p"] < 1 for v in out.values())

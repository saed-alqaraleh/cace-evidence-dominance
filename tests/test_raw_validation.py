"""Unit tests for verification helpers; no GEO inputs are needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from validation import check_values


def test_numeric_verification_accepts_rounding():
    assert check_values([0.100001, 0.2], [0.1, 0.2], atol=1e-5, label="test") < 1e-5


@pytest.mark.parametrize("observed, expected", [([0.3], [0.2]), ([np.nan], [np.nan]), ([1, 2], [1]), ([], [])])
def test_numeric_verification_rejects_mismatches(observed, expected):
    with pytest.raises(AssertionError):
        check_values(observed, expected, atol=1e-5, label="test")

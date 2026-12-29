"""Numerical assertions shared by the raw-data verification workflows."""

import numpy as np


def check_values(observed, expected, *, atol, label):
    """Require matching shapes, finite values and an absolute tolerance."""
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if observed.shape != expected.shape or not observed.size:
        raise AssertionError(f"{label}: incompatible or empty arrays")
    if not (np.isfinite(observed).all() and np.isfinite(expected).all()):
        raise AssertionError(f"{label}: nonfinite values")
    np.testing.assert_allclose(observed, expected, rtol=0, atol=atol, err_msg=label)
    return float(np.max(np.abs(observed - expected)))

# coding: utf-8
"""Ensembles pickled by released packages keep loading and predicting the same.

The fixtures are written by ``benchmarks/ensemble_parity/make_fixtures.py``
under the released package named by their directory.
"""

import pickle
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "ensemble_pickles"
RELEASE_FIXTURES = ("compressed", "ensemble_rus", "oblique", "plain", "prob_space", "second_level")


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*/*.pkl")), ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_released_pickle_predicts_the_same(path):
    # Written under NumPy 2: the arrays refer to numpy._core, which NumPy 1.x lacks before 1.26.1.
    pytest.importorskip("numpy._core", reason="the fixtures were pickled with NumPy 2")
    with np.load(path.with_suffix(".npz")) as expected:
        X, pred = expected["X"], expected["pred"]
    model = pickle.loads(path.read_bytes())
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(model.predict(X), pred, rtol=0, atol=1e-10)


def test_fixtures_are_present():
    found = {f"{p.parent.name}/{p.stem}" for p in FIXTURES.glob("*/*.pkl")}
    assert found >= {f"v1.4.0/{name}" for name in RELEASE_FIXTURES}
    assert all(p.with_suffix(".npz").exists() for p in FIXTURES.glob("*/*.pkl"))

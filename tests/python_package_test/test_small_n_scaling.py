# coding: utf-8
"""Tests for native C++ small-N adaptive leaf & regularization scaling (#906)."""

import os

import numpy as np
import pytest

import falcata as flc


def test_native_small_n_catalog_scaling():
    # Large N (fold_n = 8000 >= 5000): no scaling, no gbdt_small_n_fine.
    specs_large = flc.default_diverse_specs(task="regression", preset="fast", n_rows=10000, nfold=5)
    names_large = [s.name for s in specs_large]
    assert "gbdt_small_n_fine" not in names_large
    bal_large = next(s for s in specs_large if s.name == "gbdt_balanced")
    assert bal_large.params["min_data_in_leaf"] == 20
    assert bal_large.num_boost_round is None

    # Small N (n_rows=800 -> fold_n=640, leaf_scale=0.15 -> 20*0.15=3).
    specs_small = flc.default_diverse_specs(
        task="regression",
        preset="fast",
        n_rows=800,
        nfold=5,
        num_boost_round=500,
        early_stopping_rounds=50,
    )
    names_small = [s.name for s in specs_small]
    assert "gbdt_small_n_fine" in names_small
    bal_small = next(s for s in specs_small if s.name == "gbdt_balanced")
    assert bal_small.params["min_data_in_leaf"] == 3
    assert bal_small.params["min_sum_hessian_in_leaf"] == pytest.approx(1e-4)
    assert bal_small.num_boost_round == 1000
    assert bal_small.early_stopping_rounds is None

    fine = next(s for s in specs_small if s.name == "gbdt_small_n_fine")
    assert fine.params["min_data_in_leaf"] == 5
    assert fine.num_boost_round == 1500
    assert fine.early_stopping_rounds == 60

    # Explicit low num_boost_round and early_stopping_rounds are respected rather than overridden.
    specs_short = flc.default_diverse_specs(
        task="regression", preset="fast", n_rows=800, nfold=5, num_boost_round=80, early_stopping_rounds=20
    )
    bal_short = next(s for s in specs_short if s.name == "gbdt_balanced")
    assert bal_short.early_stopping_rounds is None
    fine_short = next(s for s in specs_short if s.name == "gbdt_small_n_fine")
    assert fine_short.num_boost_round == 80
    assert fine_short.early_stopping_rounds == 20

    # Huge min_class_count is safely clamped without overflow; negative min_class_count raises.
    specs_clamped = flc.default_diverse_specs(task="binary", preset="fast", n_rows=800, nfold=5, min_class_count=10**18)
    assert any(s.name == "gbdt_small_n_fine" for s in specs_clamped)
    with pytest.raises(flc.basic.FalcataError, match="min_class_count"):
        flc.default_diverse_specs(task="binary", preset="fast", n_rows=800, nfold=5, min_class_count=-1)

    # Rare minority class caps min_data_in_leaf via min_class_count.
    specs_rare = flc.default_diverse_specs(
        task="binary",
        preset="fast",
        include_imbalanced=True,
        n_rows=1000,
        nfold=5,
        min_class_count=15,
    )
    bal_rare = next(s for s in specs_rare if s.name == "gbdt_balanced")
    # min_cls_fold = 12, max_mdl = max(2, int(12 * 0.25)) = 3
    assert bal_rare.params["min_data_in_leaf"] <= 3
    fine_rare = next(s for s in specs_rare if s.name == "gbdt_small_n_fine")
    assert fine_rare.params["min_data_in_leaf"] <= 3


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_small_n_fit_and_toggle(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(7)
    n = 600
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (2.5 * np.sin(X[:, 0]) + 1.5 * X[:, 1] ** 2 - 1.2 * X[:, 2] * X[:, 3] + rng.normal(scale=0.15, size=n)).astype(
        np.float32
    )
    X_tr, X_te = X[:480], X[480:]
    y_tr, y_te = y[:480], y[480:]

    is_cpu = device_type == "cpu"
    common = {
        "task": "regression",
        "preset": "fast",
        "nfold": 3 if is_cpu else 5,
        "include_oblique": not is_cpu,
        "num_boost_round": 80 if is_cpu else 500,
        "early_stopping_rounds": 20 if is_cpu else 50,
        "base_params": {"num_threads": 2} if is_cpu else {"cuda_plan": "auto,nonquant_deterministic:on"},
        "device_type": device_type,
        "seed": 42,
    }

    ens_off = flc.DiverseEnsemble(small_n_scaling=False, **common).fit(X_tr, y_tr)
    assert ens_off.small_n_applied_ is False
    rmse_off = float(np.sqrt(np.mean((y_te - ens_off.predict(X_te)) ** 2)))

    ens_on = flc.DiverseEnsemble(small_n_scaling=True, **common).fit(X_tr, y_tr)
    assert ens_on.small_n_applied_ is True
    assert any(s.name == "gbdt_small_n_fine" for s in ens_on.specs_)
    rmse_on = float(np.sqrt(np.mean((y_te - ens_on.predict(X_te)) ** 2)))

    # On full budget (CUDA), small-N scaling should materially beat unscaled min_data_in_leaf=20.
    if not is_cpu:
        assert rmse_on < rmse_off
    bst = ens_on.to_booster()
    np.testing.assert_allclose(bst.predict(X_te), ens_on.predict(X_te), rtol=1e-5, atol=1e-5)

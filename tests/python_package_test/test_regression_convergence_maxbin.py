# coding: utf-8
"""Tests for PR 7: native C++ regression convergence, adaptive max_bin, and nfold='auto'."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import _auto_max_bin_native, _auto_nfold_native


def test_native_auto_max_bin_policy():
    assert _auto_max_bin_native(999, 10, is_cuda=False) == 255
    assert _auto_max_bin_native(1000, 10, is_cuda=False) == 1023
    assert _auto_max_bin_native(50000, 24, is_cuda=False) == 1023
    assert _auto_max_bin_native(200000, 24, is_cuda=False) == 1023
    assert _auto_max_bin_native(200001, 24, is_cuda=False) == 255
    assert _auto_max_bin_native(1999, 25, is_cuda=False) == 255
    assert _auto_max_bin_native(2000, 25, is_cuda=False) == 511
    assert _auto_max_bin_native(20000, 96, is_cuda=False) == 511
    assert _auto_max_bin_native(20000, 97, is_cuda=False) == 255
    assert _auto_max_bin_native(10000, 0, is_cuda=False) == 255
    # CUDA uses 16-bit multi-chunk fast split finders (#929): 1023 on compact (<=10k, <=24),
    # 511 on medium (<=60k, <=96), and 255 on large/wide tables.
    assert _auto_max_bin_native(999, 10, is_cuda=True) == 255
    assert _auto_max_bin_native(1500, 10, is_cuda=True) == 1023
    assert _auto_max_bin_native(10000, 24, is_cuda=True) == 1023
    assert _auto_max_bin_native(10001, 24, is_cuda=True) == 511
    assert _auto_max_bin_native(20000, 81, is_cuda=True) == 511
    assert _auto_max_bin_native(60000, 96, is_cuda=True) == 511
    assert _auto_max_bin_native(60001, 24, is_cuda=True) == 255
    assert _auto_max_bin_native(20000, 97, is_cuda=True) == 255
    with pytest.raises(flc.basic.FalcataError, match="n_rows"):
        _auto_max_bin_native(-1, 10)
    with pytest.raises(flc.basic.FalcataError, match="n_features"):
        _auto_max_bin_native(1000, -1)
    with pytest.raises(OverflowError, match="n_features"):
        _auto_max_bin_native(1000, 2**32 + 2)


def test_native_auto_nfold_policy():
    assert _auto_nfold_native("fast", 39, 0) == 5
    assert _auto_nfold_native("fast", 40, 0) == 8
    assert _auto_nfold_native("fast", 3000, 0) == 8
    assert _auto_nfold_native("fast", 3000, 8) == 5
    assert _auto_nfold_native("fast", 3001, 8) == 5
    assert _auto_nfold_native("fast", 5000, 0) == 5
    assert _auto_nfold_native("standard", 39, 0) == 5
    assert _auto_nfold_native("standard", 40, 0) == 8
    assert _auto_nfold_native("standard", 250000, 250) == 8
    assert _auto_nfold_native("standard", 250001, 250) == 5
    assert _auto_nfold_native("standard", 5000, 249) == 5
    assert _auto_nfold_native("automl", 5000, 250) == 8
    assert _auto_nfold_native("standard", 5000, 7) == 5
    assert _auto_nfold_native("standard", 5000, 3) == 3
    assert _auto_nfold_native("standard", 5000, 1) == 2
    assert _auto_nfold_native("standard", 3, 0) == 3
    with pytest.raises(flc.basic.FalcataError, match="preset"):
        _auto_nfold_native("bogus", 5000, 0)
    with pytest.raises(flc.basic.FalcataError, match="n_rows"):
        _auto_nfold_native("standard", 1, 0)
    with pytest.raises(flc.basic.FalcataError, match="min_class_count"):
        _auto_nfold_native("standard", 5000, -1)
    with pytest.raises(flc.basic.FalcataError, match="min_class_count"):
        _auto_nfold_native("standard", 10, 11)
    with pytest.raises(OverflowError, match="n_rows"):
        _auto_nfold_native("standard", 2**64 + 50, 0)


def test_native_regression_convergence_catalog():
    # Regression standard preset with default 500 rounds expands GBDT budgets and adds fine families.
    specs_std = flc.default_diverse_specs(
        task="regression",
        preset="standard",
        n_rows=10000,
        nfold=5,
        num_boost_round=500,
        early_stopping_rounds=50,
    )
    by_name = {s.name: s for s in specs_std}
    assert "gbdt_fine_deep" in by_name
    assert "gbdt_lr015_reg" in by_name
    assert by_name["gbdt_balanced"].num_boost_round == 2500
    assert by_name["gbdt_balanced"].early_stopping_rounds == 75
    assert by_name["gbdt_fine_deep"].num_boost_round == 2500
    assert by_name["gbdt_fine_deep"].early_stopping_rounds == 75
    assert by_name["gbdt_lr015_reg"].num_boost_round == 3000
    assert by_name["gbdt_lr015_reg"].early_stopping_rounds == 80
    assert by_name["oblivious_d6"].num_boost_round == 1000
    assert by_name["oblivious_d6"].early_stopping_rounds == 60
    assert by_name["rf_deep"].num_boost_round == 250
    assert by_name["dart_med"].num_boost_round == 250

    # Explicit custom num_boost_round and early_stopping_rounds are strictly respected.
    specs_custom = flc.default_diverse_specs(
        task="regression",
        preset="standard",
        n_rows=10000,
        nfold=5,
        num_boost_round=120,
        early_stopping_rounds=15,
    )
    by_custom = {s.name: s for s in specs_custom}
    assert "gbdt_fine_deep" in by_custom
    assert by_custom["gbdt_balanced"].num_boost_round is None
    assert by_custom["gbdt_fine_deep"].num_boost_round is None
    assert by_custom["gbdt_lr015_reg"].early_stopping_rounds is None

    # Disabling early stopping (early_stopping_rounds=0) must NOT expand 500 rounds to 2500/3000.
    specs_no_es = flc.default_diverse_specs(
        task="regression",
        preset="standard",
        n_rows=10000,
        nfold=5,
        num_boost_round=500,
        early_stopping_rounds=0,
    )
    by_no_es = {s.name: s for s in specs_no_es}
    assert by_no_es["gbdt_balanced"].num_boost_round is None
    assert by_no_es["gbdt_fine_deep"].num_boost_round is None
    assert by_no_es["gbdt_lr015_reg"].num_boost_round is None

    # Binary and multiclass standard presets do not add regression-only families or bump rounds.
    for cls_task in ("binary", "multiclass"):
        specs_cls = flc.default_diverse_specs(task=cls_task, preset="standard", n_rows=10000, nfold=5)
        cls_names = {s.name for s in specs_cls}
        assert "gbdt_fine_deep" not in cls_names
        assert "gbdt_lr015_reg" not in cls_names
        bal_cls = next(s for s in specs_cls if s.name == "gbdt_balanced")
        assert bal_cls.num_boost_round is None


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_auto_max_bin_and_auto_nfold(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(123)
    n = 1200
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = (
        3.0 * np.sin(1.7 * X[:, 0])
        + 1.8 * X[:, 1] ** 2
        - 1.5 * X[:, 2] * X[:, 3]
        + 0.7 * np.cos(2.5 * X[:, 4])
        + rng.normal(scale=0.1, size=n)
    ).astype(np.float32)
    X_tr, X_te = X[:1000], X[1000:]
    y_tr, y_te = y[:1000], y[1000:]

    is_cpu = device_type == "cpu"
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold="auto",
        auto_max_bin=True,
        include_oblique=not is_cpu,
        include_linear_trees=False,
        num_boost_round=60 if is_cpu else 150,
        early_stopping_rounds=15,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.nfold_ == 8
    assert ens.auto_max_bin_ == 1023
    assert any(s.name == "gbdt_fine_deep" for s in ens.specs_)
    assert any(s.name == "gbdt_lr015_reg" for s in ens.specs_)

    preds = ens.predict(X_te)
    rmse = float(np.sqrt(np.mean((y_te - preds) ** 2)))
    assert rmse < 1.2
    bst = ens.to_booster()
    np.testing.assert_allclose(bst.predict(X_te), preds, rtol=1e-5, atol=1e-5)
    if is_cpu:
        assert "[max_bin: 1023]" in bst.model_to_string()

    # Disabling auto_max_bin or pinning max_bin (or alias max_bins) leaves auto_max_bin_ as None.
    ens_fixed = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold="auto",
        auto_max_bin=False,
        include_oblique=False,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_fixed.nfold_ == 8
    assert ens_fixed.auto_max_bin_ is None

    ens_pinned = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        auto_max_bin=True,
        include_oblique=False,
        num_boost_round=20,
        early_stopping_rounds=5,
        base_params={"max_bins": 127, "num_threads": 2} if is_cpu else {"max_bins": 127},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_pinned.auto_max_bin_ is None


def test_nfold_auto_with_explicit_fold_ids_and_validation():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y = rng.normal(size=120).astype(np.float32)
    fids = np.arange(120, dtype=np.int32) % 3
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold="auto",
        include_oblique=False,
        num_boost_round=20,
        early_stopping_rounds=5,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X, y, fold_ids=fids)
    assert ens.nfold_ == 3

    # Multiclass with missing class ID 0 (observed classes 1..7 with 6 rows each) must resolve nfold_=5, not 8.
    X_mc = rng.normal(size=(42, 4)).astype(np.float32)
    y_mc = np.repeat(np.arange(1, 8, dtype=np.int32), 6)
    ens_mc = flc.DiverseEnsemble(
        task="multiclass",
        preset="standard",
        nfold="auto",
        include_oblique=False,
        num_boost_round=10,
        early_stopping_rounds=5,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_mc, y_mc)
    assert ens_mc.nfold_ == 5

    for bad_nfold in ("invalid", True, 2.9, 1):
        with pytest.raises(ValueError, match="nfold"):
            flc.DiverseEnsemble(nfold=bad_nfold)

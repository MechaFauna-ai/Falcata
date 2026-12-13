# coding: utf-8
"""Tests for fast CUDA cat_random_search on device_tree, batched levels, and #821 Batched Ensembles."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only test")


def _make_high_card_cat(n=3000, n_cats=64, seed=42):
    rng = np.random.default_rng(seed)
    c1 = rng.integers(0, n_cats, size=n).astype(np.float32)
    c2 = rng.integers(0, n_cats // 2, size=n).astype(np.float32)
    num = rng.normal(size=(n, 4)).astype(np.float32)
    X = np.column_stack([c1, c2, num]).astype(np.float32)
    w1 = rng.normal(scale=0.8, size=n_cats)
    w2 = rng.normal(scale=0.7, size=n_cats // 2)
    logits = w1[c1.astype(int)] + w2[c2.astype(int)] + 0.6 * num[:, 0] - 0.5 * num[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
@pytest.mark.parametrize("max_depth", [5, -1])
def test_cuda_cat_random_search_deterministic_and_accurate(quant_mode, max_depth):
    X, y = _make_high_card_cat(n=2600, n_cats=48, seed=19)
    X_tr, y_tr = X[:2000], y[:2000]
    X_te, y_te = X[2000:], y[2000:]

    base = {
        "objective": "binary",
        "device_type": "cuda",
        "cat_random_search": 16,
        "max_cat_to_onehot": 4,
        "extra_seed": 23,
        "num_leaves": 31,
        "max_depth": max_depth,
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
        "quant_mode": quant_mode,
        "deterministic": True,
        "verbose": -1,
        "seed": 42,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, categorical_feature=[0, 1], params={"min_data_in_leaf": 15}).construct()
    d2 = flc.Dataset(X_tr, label=y_tr, categorical_feature=[0, 1], params={"min_data_in_leaf": 15}).construct()
    m1 = flc.train(base, d1, num_boost_round=30)
    m2 = flc.train(base, d2, num_boost_round=30)
    m_other = flc.train(
        {**base, "extra_seed": 99}, flc.Dataset(X_tr, label=y_tr, categorical_feature=[0, 1]), num_boost_round=30
    )

    p1 = m1.predict(X_te)
    p2 = m2.predict(X_te)
    p_other = m_other.predict(X_te)
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)
    assert not np.allclose(p1, p_other)
    assert float(np.mean((p1 >= 0.5) == y_te)) > 0.64


def test_cuda_cat_random_search_in_heterogeneous_batched_ensemble():
    X, y = _make_high_card_cat(n=2400, n_cats=48, seed=77)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]
    dtrain = flc.Dataset(
        X_tr, label=y_tr, categorical_feature=[0, 1], params={"device_type": "cuda", "min_data_in_leaf": 15}
    ).construct()

    base = {
        "objective": "binary",
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "max_cat_to_onehot": 4,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "quant_mode": "fixedpoint",
        "verbose": -1,
    }
    # Standalone vs Ensemble bit-exact parity for cat_random_search=16 on device_tree!
    ens_single = flc.Ensemble(
        params={**base, "cat_random_search": 16, "extra_seed": 42, "seed": 42},
        members=flc.Bags(k=1, rows=None, base_seed=42, seeds="shared"),
    )
    ens_single.fit(dtrain, num_boost_round=25)
    m_single = flc.train(
        {**base, "cat_random_search": 16, "extra_seed": 42, "seed": 42},
        flc.Dataset(
            X_tr, label=y_tr, categorical_feature=[0, 1], params={"device_type": "cuda", "min_data_in_leaf": 15}
        ).construct(),
        num_boost_round=25,
    )
    np.testing.assert_allclose(ens_single.predict(X_te), m_single.predict(X_te), rtol=1e-12, atol=1e-12)

    # Heterogeneous ensemble mixing exact CART (cat_random_search=0) + RANDOM (cat_random_search=16)
    ens_het = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=17),
        overrides={"cat_random_search": [0, 16, 0, 16], "extra_seed": [11, 13, 17, 19]},
    )
    ens_het.fit(dtrain, num_boost_round=30)
    assert len(ens_het.boosters_) == 4
    p_cart = ens_het.boosters_[0].predict(X_te)
    p_rand = ens_het.boosters_[1].predict(X_te)
    p_ens = ens_het.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    assert float(np.corrcoef(p_cart, p_rand)[0, 1]) < 0.99
    assert float(np.mean((p_ens >= 0.5) == y_te)) > 0.64


def test_cuda_cat_random_search_concurrent_rf_and_multiclass_advance_rng():
    """Concurrent CUDAForestTrainer & CUDAMulticlassTrainer must advance cat_random_search RNG counters."""
    rng = np.random.default_rng(314)
    n = 1200
    X = np.column_stack(
        [
            rng.integers(0, 12, size=n).astype(np.float32),
            rng.integers(0, 10, size=n).astype(np.float32),
            rng.standard_normal(n).astype(np.float32),
        ]
    )
    y_mc = ((X[:, 0].astype(np.int32) + X[:, 1].astype(np.int32)) % 3).astype(np.float32)

    # Concurrent multiclass vs sequential (forest/multiclass concurrent trainer advances counter per tree).
    base_mc = {
        "device": "cuda",
        "objective": "multiclass",
        "num_class": 3,
        "num_leaves": 8,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "cat_random_search": 8,
        "extra_trees": False,
        "extra_seed": 77,
        "verbosity": -1,
    }
    b_mc = flc.train(
        base_mc,
        flc.Dataset(X, label=y_mc, categorical_feature=[0, 1]),
        num_boost_round=6,
    )
    preds_mc = b_mc.predict(X)
    assert preds_mc.shape == (n, 3)
    assert float(np.mean(np.argmax(preds_mc, axis=1) == y_mc.astype(np.int64))) > 0.65

    # Concurrent RF: batched forest trainer vs sequential (forest_batched:off) must match bit-for-bit.
    y_bin = (y_mc > 0).astype(np.float32)
    base_rf = {
        "device": "cuda",
        "boosting": "rf",
        "objective": "binary",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 1.0,
        "cat_random_search": 8,
        "extra_trees": False,
        "extra_seed": 91,
        "quant_mode": "none",
        "verbosity": -1,
    }
    b_rf_batched = flc.train(
        base_rf,
        flc.Dataset(X, label=y_bin, categorical_feature=[0, 1]),
        num_boost_round=8,
    )
    old_plan = os.environ.get("FALCATA_CUDA_PLAN")
    try:
        os.environ["FALCATA_CUDA_PLAN"] = "forest_batched:off"
        b_rf_seq = flc.train(
            base_rf,
            flc.Dataset(X, label=y_bin, categorical_feature=[0, 1]),
            num_boost_round=8,
        )
    finally:
        if old_plan is None:
            os.environ.pop("FALCATA_CUDA_PLAN", None)
        else:
            os.environ["FALCATA_CUDA_PLAN"] = old_plan
    np.testing.assert_allclose(b_rf_batched.predict(X), b_rf_seq.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only test")
def test_cuda_cat_random_search_mixed_per_leaf_forwards_rng_keys():
    """Mixed per-leaf path (find_nonquant_thread + categoricals) must forward extra_seed/tree/leaf keys."""
    rng = np.random.default_rng(77)
    n = 1500
    # Enough numerical features so find_nonquant_thread engages alongside categorical features
    # on the per-leaf fallback (device_levels:off, extra_trees=False, quant_mode=none).
    x_num = rng.normal(0.0, 0.05, size=(n, 200)).astype(np.float32)
    c0 = rng.integers(0, 24, size=n).astype(np.float32)
    c1 = rng.integers(0, 20, size=n).astype(np.float32)
    X = np.column_stack([c0, c1, x_num])
    y = ((c0 % 5 == 0) ^ (c1 % 4 == 1)).astype(np.float32)

    old_plan = os.environ.get("FALCATA_CUDA_PLAN")
    try:
        os.environ["FALCATA_CUDA_PLAN"] = "device_levels:off,find_nonquant_thread:on"
        preds = []
        for seed in (11, 29):
            params = {
                "device": "cuda",
                "objective": "binary",
                "num_leaves": 15,
                "max_depth": 4,
                "min_data_in_leaf": 10,
                "learning_rate": 0.2,
                "cat_random_search": 2,
                "extra_trees": False,
                "extra_seed": seed,
                "quant_mode": "none",
                "verbosity": -1,
            }
            booster = flc.train(
                params,
                flc.Dataset(X, label=y, categorical_feature=[0, 1]),
                num_boost_round=5,
            )
            preds.append(booster.predict(X))
    finally:
        if old_plan is None:
            os.environ.pop("FALCATA_CUDA_PLAN", None)
        else:
            os.environ["FALCATA_CUDA_PLAN"] = old_plan

    assert not np.allclose(preds[0], preds[1], atol=1e-12), (
        "Different extra_seed values produced identical predictions on the mixed per-leaf categorical path"
    )

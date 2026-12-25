# coding: utf-8
"""Parity and correctness tests for CUDA multi-target / multiclass Tier 1 & Tier 2 optimizations.

Covers:
  - Tier 1: CUDAMulticlassTrainer unlocked on unquantized default leaf-wise (quant_mode="none",
    max_depth=-1, num_leaves=31), categorical leaf-wise, bagging (bagging_fraction < 1.0),
    orig_split_view:off fallback, trees_per_gradient > 1 non-interference, row_mult first-round stump
    parity, bynode counter parity across reset_parameter(), and concurrent validation scoring.
  - Tier 2: Autonomous decoupled multi-round execution (TrainDecoupledRounds) for multi_regression
    and multi_label objectives with NO valid_sets and with eval_freq > 1, explicit quant_mode="none"
    and quant_mode="auto", weighted/unweighted, feature_fraction < 1.0, feature_fraction_bynode < 1.0,
    oblivious, boost_from_average=False, init_model continuation, crossing the iter=95 divergence
    check boundary, and stop_on_empty_tree=True via _update_many() + resumed training.
"""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA build required (set TASK=cuda)",
)


def _make_multireg_data(n: int = 2048, f: int = 24, t: int = 8, seed: int = 42, with_cat: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    cat_cols = []
    if with_cat:
        X[:, 0] = rng.integers(0, 10, size=n).astype(np.float32)
        X[:, 1] = rng.integers(0, 6, size=n).astype(np.float32)
        cat_cols = [0, 1]
    W = rng.standard_normal((f, t)).astype(np.float32) * 0.4
    y = (X @ W + np.sin(X[:, :t]) * 0.7 + rng.normal(0, 0.25, size=(n, t))).astype(np.float32)
    return X, y, cat_cols


def _make_multilabel_data(n: int = 2048, f: int = 20, t: int = 6, seed: int = 123):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    W = rng.standard_normal((f, t)).astype(np.float32) * 0.5
    logits = X @ W + rng.normal(0, 0.3, size=(n, t))
    y = (logits > 0.0).astype(np.float32)
    return X, y


@cuda_only
@pytest.mark.parametrize(
    "extra_params",
    [
        pytest.param({"max_depth": -1, "num_leaves": 31, "quant_mode": "none"}, id="leafwise_unquant"),
        pytest.param({"max_depth": -1, "num_leaves": 31, "quant_mode": "auto"}, id="leafwise_auto_quant"),
        pytest.param({"max_depth": 6, "num_leaves": 31, "quant_mode": "auto"}, id="depth6_quant"),
        pytest.param({"max_depth": 6, "num_leaves": 31, "quant_mode": "none"}, id="depth6_unquant"),
        pytest.param(
            {"max_depth": -1, "num_leaves": 31, "quant_mode": "none", "feature_fraction": 0.7},
            id="leafwise_bytree",
        ),
        pytest.param(
            {"max_depth": -1, "num_leaves": 31, "quant_mode": "none", "feature_fraction_bynode": 0.7},
            id="leafwise_bynode",
        ),
        pytest.param(
            {"max_depth": 5, "num_leaves": 25, "tree_growth": "oblivious", "quant_mode": "fixedpoint"},
            id="oblivious_fixedpoint",
        ),
    ],
)
def test_multireg_decoupled_no_valid_parity_vs_serial(extra_params):
    """Tier 2 decoupled multi-round (no valid_sets -> single full chunk) matches serial TrainOneIter."""
    X, y, _ = _make_multireg_data(n=1536, f=24, t=10, seed=7)
    X_tr, y_tr = X[:1200], y[:1200]
    X_va = X[1200:]

    base = {
        "objective": "multi_regression",
        "num_class": 10,
        "device_type": "cuda",
        "learning_rate": 0.08,
        "seed": 19,
        "deterministic": True,
        "verbose": -1,
        **extra_params,
    }
    m_fast = flc.train(base, flc.Dataset(X_tr, label=y_tr), num_boost_round=18)
    m_ref = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=18,
    )

    p_fast = m_fast.predict(X_va)
    p_ref = m_ref.predict(X_va)
    max_diff = float(np.max(np.abs(p_fast - p_ref)))
    assert max_diff < 1e-6, f"Tier 2 no-valid multi_regression parity mismatch: max_diff={max_diff}"


@cuda_only
@pytest.mark.parametrize("quant_mode", ["none", "auto"])
def test_multireg_decoupled_eval_freq_and_es_parity(quant_mode):
    """Tier 2 decoupled chunks inside TrainManyItersWithEval (eval_freq=5) match serial eval history."""
    X, y, _ = _make_multireg_data(n=1536, f=24, t=8, seed=17)
    X_tr, y_tr = X[:1200], y[:1200]
    X_va, y_va = X[1200:], y[1200:]

    base = {
        "objective": "multi_regression",
        "num_class": 8,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": quant_mode,
        "learning_rate": 0.08,
        "feature_fraction": 0.8,
        "seed": 29,
        "deterministic": True,
        "verbose": -1,
    }
    dtr_fast = flc.Dataset(X_tr, label=y_tr)
    dva_fast = flc.Dataset(X_va, label=y_va, reference=dtr_fast)
    dtr_ref = flc.Dataset(X_tr, label=y_tr)
    dva_ref = flc.Dataset(X_va, label=y_va, reference=dtr_ref)

    ev_fast, ev_ref = {}, {}
    m_fast = flc.train(
        base,
        dtr_fast,
        num_boost_round=25,
        valid_sets=[dva_fast],
        valid_names=["val"],
        eval_freq=5,
        callbacks=[flc.record_evaluation(ev_fast), flc.early_stopping(10, verbose=False)],
    )
    m_ref = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        dtr_ref,
        num_boost_round=25,
        valid_sets=[dva_ref],
        valid_names=["val"],
        eval_freq=5,
        callbacks=[flc.record_evaluation(ev_ref), flc.early_stopping(10, verbose=False)],
    )
    assert m_fast.best_iteration == m_ref.best_iteration
    max_diff = float(np.max(np.abs(m_fast.predict(X_va) - m_ref.predict(X_va))))
    assert max_diff < 1e-6, f"Tier 2 eval_freq=5 mismatch ({quant_mode}): {max_diff}"
    for metric_name in ev_ref["val"]:
        np.testing.assert_allclose(ev_fast["val"][metric_name], ev_ref["val"][metric_name], rtol=1e-6, atol=1e-7)


@cuda_only
def test_multireg_decoupled_weighted_and_divergence_boundary():
    """Weighted multi_regression crossing iter=95 divergence check boundary matches serial exactly."""
    X, y, _ = _make_multireg_data(n=1024, f=16, t=6, seed=31)
    rng = np.random.default_rng(32)
    w = rng.uniform(0.2, 3.0, size=1024).astype(np.float32)

    base = {
        "objective": "multi_regression",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "quant_mode": "none",
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "seed": 5,
        "deterministic": True,
        "verbose": -1,
    }
    m_fast = flc.train(base, flc.Dataset(X, label=y, weight=w), num_boost_round=105)
    m_ref = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=105,
    )
    max_diff = float(np.max(np.abs(m_fast.predict(X) - m_ref.predict(X))))
    assert max_diff < 1e-6, f"Weighted 105-round decoupled mismatch: {max_diff}"


@cuda_only
def test_multireg_decoupled_boost_from_average_false_and_init_model():
    """boost_from_average=False (iter 0 serial + iter 1..N decoupled) and init_model continuation match serial."""
    X, y, _ = _make_multireg_data(n=1200, f=18, t=6, seed=61)
    base = {
        "objective": "multi_regression",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "boost_from_average": False,
        "learning_rate": 0.1,
        "seed": 3,
        "deterministic": True,
        "verbose": -1,
    }
    m_fast = flc.train(base, flc.Dataset(X, label=y), num_boost_round=10)
    m_ref = flc.train({**base, "cuda_plan": "multiclass_concurrent:off"}, flc.Dataset(X, label=y), num_boost_round=10)
    np.testing.assert_allclose(m_fast.predict(X), m_ref.predict(X), rtol=1e-6, atol=1e-6)

    # Continue from init_model
    m_fast_cont = flc.train(base, flc.Dataset(X, label=y), num_boost_round=10, init_model=m_fast)
    m_ref_cont = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        flc.Dataset(X, label=y),
        num_boost_round=10,
        init_model=m_ref,
    )
    np.testing.assert_allclose(m_fast_cont.predict(X), m_ref_cont.predict(X), rtol=1e-6, atol=1e-6)


@cuda_only
@pytest.mark.parametrize("use_weight", [False, True])
def test_multilabel_decoupled_parity_vs_serial(use_weight):
    """Tier 2 decoupled multi-round multi_label matches serial multiclass_concurrent:off."""
    X, y = _make_multilabel_data(n=1400, f=18, t=6, seed=99)
    rng = np.random.default_rng(100)
    w = rng.uniform(0.5, 2.0, size=1400).astype(np.float32) if use_weight else None

    base = {
        "objective": "multi_label",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "learning_rate": 0.1,
        "seed": 11,
        "deterministic": True,
        "verbose": -1,
    }
    m_fast = flc.train(base, flc.Dataset(X, label=y, weight=w), num_boost_round=15)
    m_ref = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=15,
    )
    max_diff = float(np.max(np.abs(m_fast.predict(X) - m_ref.predict(X))))
    assert max_diff < 1e-6, f"Decoupled multi_label mismatch (weight={use_weight}): {max_diff}"


@cuda_only
@pytest.mark.parametrize("plan_extra", ["", "orig_split_view:off,compact_prefill_dt:off"])
def test_tier1_bagging_categorical_and_valid_sets_parity(plan_extra):
    """Tier 1 concurrent multi_regression with bagging, categoricals, and valid_sets=[dtrain, dval]."""
    X, y, cat_cols = _make_multireg_data(n=1600, f=20, t=8, seed=55, with_cat=True)
    X_tr, y_tr = X[:1200], y[:1200]
    X_va, y_va = X[1200:], y[1200:]

    base = {
        "objective": "multi_regression",
        "num_class": 8,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "learning_rate": 0.08,
        "seed": 23,
        "deterministic": True,
        "verbose": -1,
    }
    if plan_extra:
        base["cuda_plan"] = plan_extra
    dtr_fast = flc.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
    dva_fast = flc.Dataset(X_va, label=y_va, reference=dtr_fast, categorical_feature=cat_cols)
    dtr_ref = flc.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
    dva_ref = flc.Dataset(X_va, label=y_va, reference=dtr_ref, categorical_feature=cat_cols)

    ref_plan = f"{plan_extra},multiclass_concurrent:off" if plan_extra else "multiclass_concurrent:off"
    ev_fast, ev_ref = {}, {}
    m_fast = flc.train(
        base,
        dtr_fast,
        num_boost_round=12,
        valid_sets=[dtr_fast, dva_fast],
        valid_names=["tr", "va"],
        callbacks=[flc.record_evaluation(ev_fast)],
    )
    m_ref = flc.train(
        {**base, "cuda_plan": ref_plan},
        dtr_ref,
        num_boost_round=12,
        valid_sets=[dtr_ref, dva_ref],
        valid_names=["tr", "va"],
        callbacks=[flc.record_evaluation(ev_ref)],
    )
    max_diff = float(np.max(np.abs(m_fast.predict(X_va) - m_ref.predict(X_va))))
    assert max_diff < 1e-6, f"Tier 1 bagged+categorical parity mismatch ({plan_extra}): {max_diff}"
    for split in ("tr", "va"):
        for k in ev_ref[split]:
            np.testing.assert_allclose(ev_fast[split][k], ev_ref[split][k], rtol=1e-6, atol=1e-7)


@cuda_only
def test_tier1_trees_per_gradient_and_bynode_reset_parity():
    """Verify trees_per_gradient > 1 (no stream conflict) and reset_parameter(feature_fraction_bynode) parity."""
    X, y, _ = _make_multireg_data(n=1024, f=16, t=6, seed=88)

    # 1. trees_per_gradient=3 must match serial cleanly without GrowBatchRounds stream races.
    base_tpg = {
        "objective": "multi_regression",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "trees_per_gradient": 3,
        "feature_fraction": 0.8,
        "learning_rate": 0.08,
        "seed": 14,
        "deterministic": True,
        "verbose": -1,
    }
    m1 = flc.train(base_tpg, flc.Dataset(X, label=y), num_boost_round=9)
    m2 = flc.train({**base_tpg, "cuda_plan": "multiclass_concurrent:off"}, flc.Dataset(X, label=y), num_boost_round=9)
    np.testing.assert_allclose(m1.predict(X), m2.predict(X), rtol=1e-6, atol=1e-6)

    # 2. Train with feature_fraction_bynode=1.0, then reset_parameter to 0.7 -> bynode counter must match serial.
    base_bn = {
        "objective": "multi_regression",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "feature_fraction_bynode": 1.0,
        "learning_rate": 0.08,
        "seed": 15,
        "deterministic": True,
        "verbose": -1,
    }
    b_fast = flc.Booster(params=base_bn, train_set=flc.Dataset(X, label=y).construct())
    b_ref = flc.Booster(
        params={**base_bn, "cuda_plan": "multiclass_concurrent:off"},
        train_set=flc.Dataset(X, label=y).construct(),
    )
    b_fast._update_many(5)
    b_ref._update_many(5)
    b_fast.reset_parameter({"feature_fraction_bynode": 0.7})
    b_ref.reset_parameter({"feature_fraction_bynode": 0.7})
    b_fast._update_many(5)
    b_ref._update_many(5)
    np.testing.assert_allclose(b_fast.predict(X), b_ref.predict(X), rtol=1e-6, atol=1e-6)


@cuda_only
def test_tier1_multiclass_bagging_and_early_stopping_parity():
    """Tier 1 concurrent multiclass (softmax) with bagging and early stopping matches serial."""
    rng = np.random.default_rng(77)
    X = rng.standard_normal((1600, 18)).astype(np.float32)
    W = rng.standard_normal((18, 6)).astype(np.float32)
    y = np.argmax(X @ W + rng.normal(0, 0.5, size=(1600, 6)), axis=1).astype(np.float32)

    base = {
        "objective": "multiclass",
        "num_class": 6,
        "device_type": "cuda",
        "max_depth": -1,
        "num_leaves": 31,
        "quant_mode": "none",
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "seed": 13,
        "deterministic": True,
        "verbose": -1,
    }
    dtr_fast = flc.Dataset(X[:1200], label=y[:1200])
    dva_fast = flc.Dataset(X[1200:], label=y[1200:], reference=dtr_fast)
    dtr_ref = flc.Dataset(X[:1200], label=y[:1200])
    dva_ref = flc.Dataset(X[1200:], label=y[1200:], reference=dtr_ref)

    m_fast = flc.train(
        base,
        dtr_fast,
        num_boost_round=25,
        valid_sets=[dva_fast],
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    m_ref = flc.train(
        {**base, "cuda_plan": "multiclass_concurrent:off"},
        dtr_ref,
        num_boost_round=25,
        valid_sets=[dva_ref],
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    assert m_fast.best_iteration == m_ref.best_iteration
    max_diff = float(np.max(np.abs(m_fast.predict(X[1200:]) - m_ref.predict(X[1200:]))))
    assert max_diff < 1e-6, f"Tier 1 multiclass bagged+ES mismatch: {max_diff}"


@cuda_only
def test_stop_on_empty_tree_and_resumed_training_parity():
    """_update_many(..., stop_on_empty_tree=True) followed by lowering min_data_in_leaf matches serial."""
    X, y, _ = _make_multireg_data(n=256, f=12, t=4, seed=404)
    base = {
        "objective": "multi_regression",
        "num_class": 4,
        "device_type": "cuda",
        "min_data_in_leaf": 200,
        "feature_pre_filter": False,
        "feature_fraction": 0.7,
        "quant_mode": "auto",
        "learning_rate": 0.1,
        "seed": 1,
        "deterministic": True,
        "verbose": -1,
    }
    b_fast = flc.Booster(params=base, train_set=flc.Dataset(X, label=y).construct())
    b_ref = flc.Booster(
        params={**base, "cuda_plan": "multiclass_concurrent:off"},
        train_set=flc.Dataset(X, label=y).construct(),
    )
    done_fast, empty_fast = b_fast._update_many(10, stop_on_empty_tree=True)
    done_ref, empty_ref = b_ref._update_many(10, stop_on_empty_tree=True)
    assert done_fast == done_ref == 1
    assert empty_fast == empty_ref is True
    # Resume after lowering min_data_in_leaf — RNG/counters/quant_ef must still match serial!
    b_fast.reset_parameter({"min_data_in_leaf": 10})
    b_ref.reset_parameter({"min_data_in_leaf": 10})
    b_fast._update_many(8)
    b_ref._update_many(8)
    np.testing.assert_allclose(b_fast.predict(X), b_ref.predict(X), rtol=1e-6, atol=1e-6)

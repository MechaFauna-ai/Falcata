# coding: utf-8
"""Tests for native CUDA GOSS sampling, device objectives, and CUDA metrics (#1079)."""

import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _binary_data(n=6000, m=16, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m)).astype(np.float32)
    z = X[:, 0] + 0.6 * X[:, 1] * X[:, 2] - 0.5 * X[:, 3] + 0.4 * rng.standard_normal(n)
    y = (z > 0.0).astype(np.float32)
    return X, y


def _regression_data(n=6000, m=16, seed=43):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] ** 2 + 0.25 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def _multiclass_data(n=6000, m=16, num_class=4, seed=44):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m)).astype(np.float32)
    logits = np.column_stack(
        [
            X[:, 0] - 0.5 * X[:, 1],
            -X[:, 0] + 0.7 * X[:, 2],
            0.8 * X[:, 1] + 0.4 * X[:, 3],
            -0.6 * X[:, 2] - 0.6 * X[:, 3],
        ]
    )
    logits += 0.3 * rng.standard_normal((n, num_class))
    y = np.argmax(logits, axis=1).astype(np.float32)
    return X, y


def _root_counts(booster):
    return [
        tree["tree_structure"].get("internal_count", tree["tree_structure"].get("leaf_count"))
        for tree in booster.dump_model()["tree_info"]
    ]


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
@pytest.mark.parametrize(
    ("objective", "metric", "extra"),
    [
        ("binary", "binary_logloss", {}),
        ("binary", "auc", {}),
        ("regression", "l2", {}),
        ("regression_l1", "l1", {}),
        ("quantile", "quantile", {"alpha": 0.9}),
        ("multiclass", "multi_logloss", {"num_class": 4}),
        ("multiclass", "auc_mu", {"num_class": 4}),
    ],
)
def test_cuda_goss_matches_cpu_quality_and_root_counts(quant_mode, objective, metric, extra):
    if objective == "binary":
        X, y = _binary_data(n=4000)
    elif objective == "multiclass":
        X, y = _multiclass_data(n=4000)
    else:
        X, y = _regression_data(n=4000)

    n_tr = 3000
    base = {
        "objective": objective,
        "metric": metric,
        "data_sample_strategy": "goss",
        "top_rate": 0.2,
        "other_rate": 0.1,
        "learning_rate": 0.25,
        "num_leaves": 15,
        "max_depth": 4,
        "quant_mode": quant_mode,
        "seed": 17,
        "verbose": -1,
        **extra,
    }

    dtr_gpu = flc.Dataset(X[:n_tr], label=y[:n_tr], params={"device_type": "cuda", "verbose": -1}).construct()
    dva_gpu = flc.Dataset(
        X[n_tr:], label=y[n_tr:], reference=dtr_gpu, params={"device_type": "cuda", "verbose": -1}
    ).construct()
    evals_gpu = {}
    bst_gpu = flc.train(
        {**base, "device_type": "cuda"},
        dtr_gpu,
        num_boost_round=20,
        valid_sets=[dva_gpu],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_gpu)],
    )

    dtr_cpu = flc.Dataset(X[:n_tr], label=y[:n_tr], params={"device_type": "cpu", "verbose": -1}).construct()
    dva_cpu = flc.Dataset(
        X[n_tr:], label=y[n_tr:], reference=dtr_cpu, params={"device_type": "cpu", "verbose": -1}
    ).construct()
    evals_cpu = {}
    bst_cpu = flc.train(
        {**base, "device_type": "cpu"},
        dtr_cpu,
        num_boost_round=20,
        valid_sets=[dva_cpu],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals_cpu)],
    )

    gpu_scores = evals_gpu["val"][metric]
    cpu_scores = evals_cpu["val"][metric]
    assert len(gpu_scores) == 20
    assert np.all(np.isfinite(gpu_scores))
    pred_gpu = bst_gpu.predict(X[n_tr:])
    assert np.all(np.isfinite(pred_gpu))

    # Verify actual sampled root counts after the 4-iteration warmup (floor(1/0.25) = 4).
    trees_per_iter = 4 if objective == "multiclass" else 1
    gpu_counts = _root_counts(bst_gpu)
    cpu_counts = _root_counts(bst_cpu)
    # Warmup trees use all rows.
    for c in gpu_counts[: 4 * trees_per_iter]:
        assert c == n_tr
    if objective in ("regression_l1", "quantile"):
        # Unweighted L1 and quantile(0.9) have massive ties at threshold_key (every row >= threshold),
        # so both CPU and CUDA keep all rows and avoid leaf-renewal sampling bias.
        for c_gpu, c_cpu in zip(gpu_counts[4 * trees_per_iter :], cpu_counts[4 * trees_per_iter :], strict=True):
            assert c_gpu == n_tr
            assert c_cpu == n_tr
    else:
        # Sampled trees keep ~30% of rows (top_rate=0.2 + other_rate=0.1).
        expected = int(round(0.30 * n_tr))
        for c in gpu_counts[4 * trees_per_iter :]:
            assert abs(c - expected) < 120, (c, expected)

    # Validation metric quality should closely match CPU GOSS.
    if metric in ("auc", "auc_mu"):
        assert gpu_scores[-1] > 0.80
        assert abs(gpu_scores[-1] - cpu_scores[-1]) < 0.04
    else:
        assert gpu_scores[-1] < gpu_scores[0]
        # CPU and CUDA GOSS draw independent subsamples, so allow moderate validation variance.
        assert abs(gpu_scores[-1] - cpu_scores[-1]) / max(abs(cpu_scores[-1]), 1e-6) < 0.20


@_REQUIRES_CUDA
def test_cuda_goss_deterministic_and_seed_sensitive():
    X, y = _binary_data(n=5000, seed=7)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "metric": "binary_logloss",
        "data_sample_strategy": "goss",
        "top_rate": 0.2,
        "other_rate": 0.1,
        "learning_rate": 0.5,
        "num_leaves": 15,
        "max_depth": 4,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 11,
        "bagging_seed": 101,
        "verbose": -1,
    }
    p1 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=12).predict(X)
    p2 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=12).predict(X)
    np.testing.assert_array_equal(p1, p2)

    p_other_seed = flc.train({**params, "bagging_seed": 202}, flc.Dataset(X, label=y), num_boost_round=12).predict(X)
    assert not np.array_equal(p1, p_other_seed)


@_REQUIRES_CUDA
def test_cuda_goss_reset_parameter_and_rotating_feature_views():
    X, y = _regression_data(n=4000, seed=19)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "data_sample_strategy": "goss",
        "top_rate": 0.2,
        "other_rate": 0.1,
        "learning_rate": 0.5,
        "num_leaves": 15,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 5,
        "verbose": -1,
    }

    def run(reset_at_5):
        bst = flc.Booster(base, flc.Dataset(X, label=y))
        for i in range(10):
            if reset_at_5 is not None and i == 5:
                bst.reset_parameter(reset_at_5)
            bst.update()
        return bst

    # No-op parameter reset preserves the Philox GOSS sampling stream identically.
    np.testing.assert_array_equal(run({"verbose": -1}).predict(X), run(None).predict(X))

    # Lowering learning_rate mid-training so iter < floor(1/lr) must release the active bag
    # across ALL rotating feature views (each view has its own tree learner).
    v0 = flc.Dataset(X, label=y, params={"device_type": "cuda", "verbose": -1}).construct()
    v1 = flc.Dataset(X + 0.05, label=y, reference=v0, params={"device_type": "cuda", "verbose": -1}).construct()
    bst_fv = flc.Booster(base, v0)
    bst_fv.set_feature_views([v0, v1])
    for i in range(10):
        if i == 6:
            bst_fv.reset_parameter({"learning_rate": 0.01})
        bst_fv.update()
    counts = _root_counts(bst_fv)
    # Iters 0-1 warmup (4000), iters 2-5 sampled (~1200), iters 6-9 back in warmup (all 4000 across both views).
    assert counts[:2] == [4000, 4000], counts
    assert all(c < 2000 for c in counts[2:6]), counts
    assert counts[6:] == [4000, 4000, 4000, 4000], counts


@_REQUIRES_CUDA
def test_cuda_goss_partial_ties_and_tiny_datasets():
    # Controlled partial ties: 800 rows at X=0 have larger tied |g*h| than 1200 rows at X=1.
    # With top_rate=0.2 (top_k=400) and other_rate=0.1 (other_k=200), the 400th largest value
    # ties across all 800 rows at X=0, so key >= threshold_key must retain all 800 rows unscaled
    # (leaf_count=800, leaf_weight=800) and sample the 1200 rows at X=1 with p=200/1200 and
    # multiply=1200/200=6 (giving unbiased leaf_weight near 1200).
    X_ctrl = np.zeros((2000, 1), dtype=np.float32)
    X_ctrl[800:, 0] = 1.0
    y_ctrl = np.where(X_ctrl[:, 0] == 0.0, 2.0, 1.0).astype(np.float32)
    ctrl_params = {
        "device_type": "cuda",
        "objective": "regression",
        "data_sample_strategy": "goss",
        "top_rate": 0.2,
        "other_rate": 0.1,
        "learning_rate": 0.5,
        "num_leaves": 2,
        "boost_from_average": False,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 7,
        "verbose": -1,
    }
    bst_ctrl = flc.train(ctrl_params, flc.Dataset(X_ctrl, label=y_ctrl), num_boost_round=3)
    assert np.all(np.isfinite(bst_ctrl.predict(X_ctrl)))
    # Tree 2 is the first sampled iteration (floor(1/0.5) = 2).
    root = bst_ctrl.dump_model()["tree_info"][2]["tree_structure"]
    left = root["left_child"]
    right = root["right_child"]
    assert left["leaf_count"] == 800
    assert left["leaf_weight"] == pytest.approx(800.0, rel=1e-5)
    assert 130 <= right["leaf_count"] <= 270
    # Unbiased reweighting: right leaf_weight == right leaf_count * (1200 / 200) == 6 * right leaf_count.
    assert right["leaf_weight"] == pytest.approx(6.0 * right["leaf_count"], rel=1e-5)

    # Tiny datasets where other_k == 0 or top_k + other_k >= num_data.
    rng = np.random.default_rng(123)
    params = {
        "device_type": "cuda",
        "objective": "binary",
        "data_sample_strategy": "goss",
        "learning_rate": 0.5,
        "num_leaves": 15,
        "seed": 7,
        "verbose": -1,
    }
    for n in (5, 10, 20):
        X_sm = rng.standard_normal((n, 4)).astype(np.float32)
        y_sm = (X_sm[:, 0] > 0).astype(np.float32)
        for rates in ((0.2, 0.1), (0.5, 0.5), (0.05, 0.05)):
            pred = flc.train(
                {
                    **params,
                    "top_rate": rates[0],
                    "other_rate": rates[1],
                    "min_data_in_leaf": 1,
                },
                flc.Dataset(X_sm, label=y_sm),
                num_boost_round=8,
            ).predict(X_sm)
            assert np.all(np.isfinite(pred))


@_REQUIRES_CUDA
def test_cuda_goss_dart_custom_objective_and_rf_fallbacks():
    X, y = _binary_data(n=3000, seed=31)
    # 1. DART + GOSS on CUDA (runs on device objective + CUDA metrics)
    dart_pred = flc.train(
        {
            "device_type": "cuda",
            "boosting": "dart",
            "objective": "binary",
            "metric": "binary_logloss",
            "data_sample_strategy": "goss",
            "learning_rate": 0.5,
            "num_leaves": 15,
            "seed": 3,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=12,
    ).predict(X)
    assert np.all(np.isfinite(dart_pred))

    # 2. Custom Python objective + GOSS on CUDA (falls back cleanly to host objective)
    def custom_l2(preds, train_data):
        labels = train_data.get_label()
        return preds - labels, np.ones_like(preds)

    bst_custom = flc.Booster(
        {
            "device_type": "cuda",
            "objective": "none",
            "data_sample_strategy": "goss",
            "learning_rate": 0.5,
            "num_leaves": 15,
            "seed": 3,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
    )
    for _ in range(8):
        bst_custom.update(fobj=custom_l2)
    assert np.all(np.isfinite(bst_custom.predict(X)))

    # 3. RF + GOSS on CUDA (keeps the existing host objective path)
    rf_pred = flc.train(
        {
            "device_type": "cuda",
            "boosting": "rf",
            "objective": "binary",
            "data_sample_strategy": "goss",
            "learning_rate": 0.5,
            "num_leaves": 15,
            "seed": 3,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=10,
    ).predict(X)
    assert np.all(np.isfinite(rf_pred))

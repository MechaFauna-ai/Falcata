# coding: utf-8
"""Bit-identical parity tests for Tree::AddPredictionToScore and SerialTreeLearner::AddPredictionToScore."""

import numpy as np
import pytest
from scipy import sparse

import falcata as flc


def _train_and_check_determinism(
    X_tr,
    y_tr,
    X_va,
    y_va,
    params,
    ds_params=None,
    num_round=8,
    categorical_feature="auto",
):
    """Verify 1-thread vs 4-thread bit-identical models, raw score buffers, and predict() parity."""
    ds_params = dict(ds_params or {})
    ds_params.setdefault("device_type", "cpu")
    results = {}
    for nt in (1, 4):
        p = dict(params)
        p.update(
            {
                "device_type": "cpu",
                "num_threads": nt,
                "verbosity": -1,
                "seed": 123,
                "deterministic": True,
                "force_col_wise": True,
            }
        )
        dtrain = flc.Dataset(
            X_tr, label=y_tr, params=ds_params, categorical_feature=categorical_feature
        ).construct()
        valid_sets = [dtrain]
        if X_va is not None:
            dvalid = flc.Dataset(
                X_va,
                label=y_va,
                reference=dtrain,
                params=ds_params,
                categorical_feature=categorical_feature,
            ).construct()
            valid_sets.append(dvalid)
        evals = {}
        bst = flc.train(
            p,
            dtrain,
            num_boost_round=num_round,
            valid_sets=valid_sets,
            callbacks=[flc.record_evaluation(evals)],
            keep_training_booster=True,
        )
        train_scores = bst._Booster__inner_predict(data_idx=0).copy()
        valid_scores = (
            bst._Booster__inner_predict(data_idx=1).copy() if X_va is not None else None
        )
        preds = bst.predict(X_va if X_va is not None else X_tr, raw_score=True)
        trees_only = bst.model_to_string().split("\nparameters:\n")[0]
        results[nt] = (trees_only, evals, preds, train_scores, valid_scores)

    assert results[1][0] == results[4][0], (
        "Tree structure/leaf outputs differ between 1 and 4 threads"
    )
    np.testing.assert_array_equal(results[1][2], results[4][2])
    np.testing.assert_array_equal(results[1][3], results[4][3])
    if X_va is not None:
        np.testing.assert_array_equal(results[1][4], results[4][4])
    for ds_name, metrics in results[1][1].items():
        for metric_name, vals in metrics.items():
            got = results[4][1][ds_name][metric_name]
            np.testing.assert_allclose(vals, got, rtol=1e-13, atol=1e-13)
    return results[4][0], results[4][1], results[4][2]


@pytest.mark.parametrize("max_bin", [15, 255, 511])
def test_dense_bin_widths_validation_and_predict_parity(max_bin):
    rng = np.random.default_rng(100 + max_bin)
    X_tr = rng.standard_normal((2500, 12)).astype(np.float32)
    y_tr = (X_tr[:, 0] * 1.3 - X_tr[:, 1] * 0.7 + rng.normal(0, 0.2, 2500)).astype(
        np.float32
    )
    X_va = rng.standard_normal((3000, 12)).astype(np.float32)
    y_va = (X_va[:, 0] * 1.3 - X_va[:, 1] * 0.7 + rng.normal(0, 0.2, 3000)).astype(
        np.float32
    )

    _, evals, preds = _train_and_check_determinism(
        X_tr,
        y_tr,
        X_va,
        y_va,
        params={
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "max_bin": max_bin,
        },
        ds_params={"max_bin": max_bin},
        num_round=10,
    )
    expected_rmse = float(np.sqrt(np.mean((preds - y_va) ** 2)))
    np.testing.assert_allclose(
        evals["valid_1"]["rmse"][-1], expected_rmse, rtol=1e-12, atol=1e-12
    )


def test_mixed_sparse_and_dense_fallback():
    rng = np.random.default_rng(202)
    n_tr, n_va = 2500, 2600
    X_tr = rng.standard_normal((n_tr, 8)).astype(np.float32)
    X_va = rng.standard_normal((n_va, 8)).astype(np.float32)
    # Make columns 4..7 >90% zero so they use SparseBin while 0..3 use DenseBin
    X_tr[:, 4:] *= (rng.random((n_tr, 4)) < 0.08).astype(np.float32)
    X_va[:, 4:] *= (rng.random((n_va, 4)) < 0.08).astype(np.float32)
    y_tr = (X_tr[:, 0] + 2.0 * X_tr[:, 5] + rng.normal(0, 0.2, n_tr)).astype(np.float32)
    y_va = (X_va[:, 0] + 2.0 * X_va[:, 5] + rng.normal(0, 0.2, n_va)).astype(np.float32)

    _, evals, preds = _train_and_check_determinism(
        sparse.csc_matrix(X_tr),
        y_tr,
        sparse.csc_matrix(X_va),
        y_va,
        params={
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "enable_bundle": False,
        },
        ds_params={"enable_bundle": False},
        num_round=8,
    )
    expected_rmse = float(np.sqrt(np.mean((preds - y_va) ** 2)))
    np.testing.assert_allclose(
        evals["valid_1"]["rmse"][-1], expected_rmse, rtol=1e-12, atol=1e-12
    )


def test_categorical_missing_and_zero_as_missing():
    rng = np.random.default_rng(303)
    n_tr, n_va = 2600, 2500
    X_tr = rng.standard_normal((n_tr, 6)).astype(np.float64)
    X_va = rng.standard_normal((n_va, 6)).astype(np.float64)
    # Low-card cat (col 0) and high-card >64 cat (col 1)
    X_tr[:, 0] = rng.integers(0, 12, size=n_tr)
    X_va[:, 0] = rng.integers(0, 12, size=n_va)
    X_tr[:, 1] = rng.integers(0, 80, size=n_tr)
    X_va[:, 1] = rng.integers(0, 80, size=n_va)
    # Inject NaNs and exact zeros into numerical columns 2..5
    X_tr_num = X_tr[:, 2:]
    X_va_num = X_va[:, 2:]
    X_tr_num[rng.random((n_tr, 4)) < 0.15] = np.nan
    X_va_num[rng.random((n_va, 4)) < 0.15] = np.nan
    X_tr_num[rng.random((n_tr, 4)) < 0.15] = 0.0
    X_va_num[rng.random((n_va, 4)) < 0.15] = 0.0
    y_tr = (
        np.nan_to_num(X_tr[:, 2]) + (X_tr[:, 0] % 3) - (X_tr[:, 1] % 5) * 0.2
    ).astype(np.float32)
    y_va = (
        np.nan_to_num(X_va[:, 2]) + (X_va[:, 0] % 3) - (X_va[:, 1] % 5) * 0.2
    ).astype(np.float32)

    for zero_as_missing in (False, True):
        _, evals, preds = _train_and_check_determinism(
            X_tr,
            y_tr,
            X_va,
            y_va,
            params={
                "objective": "regression",
                "metric": "rmse",
                "num_leaves": 31,
                "zero_as_missing": zero_as_missing,
                "use_missing": True,
                "min_data_per_group": 10,
            },
            ds_params={"zero_as_missing": zero_as_missing, "use_missing": True},
            num_round=8,
            categorical_feature=[0, 1],
        )
        expected_rmse = float(np.sqrt(np.mean((preds - y_va) ** 2)))
        np.testing.assert_allclose(
            evals["valid_1"]["rmse"][-1], expected_rmse, rtol=1e-12, atol=1e-12
        )


def test_bagging_oob_multiclass_skewed_and_linear_fallback():
    rng = np.random.default_rng(404)
    n_tr, n_va = 6000, 2500
    X_tr = rng.standard_normal((n_tr, 10)).astype(np.float32)
    X_va = rng.standard_normal((n_va, 10)).astype(np.float32)

    # 1. Bagging OOB (exercises Tree::AddPredictionToScore with used_data_indices)
    y_reg = (X_tr[:, 0] - 0.5 * X_tr[:, 1] + rng.normal(0, 0.3, n_tr)).astype(
        np.float32
    )
    y_reg_va = (X_va[:, 0] - 0.5 * X_va[:, 1] + rng.normal(0, 0.3, n_va)).astype(
        np.float32
    )
    _, evals, preds = _train_and_check_determinism(
        X_tr,
        y_reg,
        X_va,
        y_reg_va,
        params={
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
        },
        num_round=10,
    )
    np.testing.assert_allclose(
        evals["valid_1"]["rmse"][-1],
        float(np.sqrt(np.mean((preds - y_reg_va) ** 2))),
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Multiclass with validation
    y_mc = (np.argmax(X_tr[:, :4], axis=1)).astype(np.int32)
    y_mc_va = (np.argmax(X_va[:, :4], axis=1)).astype(np.int32)
    _train_and_check_determinism(
        X_tr,
        y_mc,
        X_va,
        y_mc_va,
        params={
            "objective": "multiclass",
            "num_class": 4,
            "metric": "multi_logloss",
            "num_leaves": 31,
        },
        num_round=6,
    )

    # 3. Highly skewed tree (min_data_in_leaf=1, imbalanced binary -> load-balanced leaf score)
    y_skew = (X_tr[:, 0] > 1.8).astype(np.float32)
    y_skew_va = (X_va[:, 0] > 1.8).astype(np.float32)
    _train_and_check_determinism(
        X_tr,
        y_skew,
        X_va,
        y_skew_va,
        params={
            "objective": "binary",
            "metric": "binary_logloss",
            "num_leaves": 63,
            "min_data_in_leaf": 1,
        },
        ds_params={"min_data_in_leaf": 1},
        num_round=8,
    )

    # 4. Linear tree fallback
    _, evals_lin, preds_lin = _train_and_check_determinism(
        X_tr[:2000],
        y_reg[:2000],
        X_va[:1500],
        y_reg_va[:1500],
        params={
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 15,
            "linear_tree": True,
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
        },
        ds_params={"linear_tree": True},
        num_round=5,
    )
    np.testing.assert_allclose(
        evals_lin["valid_1"]["rmse"][-1],
        float(np.sqrt(np.mean((preds_lin - y_reg_va[:1500]) ** 2))),
        rtol=1e-12,
        atol=1e-12,
    )

    # 5. Vector-leaf T=1 CPU reference mode
    _, evals_vl, preds_vl = _train_and_check_determinism(
        X_tr[:2000],
        y_reg[:2000],
        X_va[:1500],
        y_reg_va[:1500],
        params={
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 15,
            "tree_mode": "vector_leaf",
            "quant_mode": "none",
        },
        num_round=6,
    )
    np.testing.assert_allclose(
        evals_vl["valid_1"]["rmse"][-1],
        float(np.sqrt(np.mean((preds_vl - y_reg_va[:1500]) ** 2))),
        rtol=1e-12,
        atol=1e-12,
    )

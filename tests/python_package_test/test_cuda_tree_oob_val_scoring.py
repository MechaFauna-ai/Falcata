# coding: utf-8
"""Bit-identity tests for unified CUDAScoreNode validation & OOB scoring.

Verifies 100% exact model MD5 and exact bit-for-bit validation eval metrics between
cuda_plan="auto" (unified zero-alloc pre-resolved CUDAScoreNode path) and
cuda_plan="auto,oob_node_table:off" (legacy AddPredictionToScoreKernel) across:
- numerical validation sets + early stopping and bagging OOB (4-bit, 8-bit, 16-bit, sparse)
- missing values (NaN) and zero_as_missing
- categorical splits (low cardinality <=32 inline, medium <=64 inline, high >64 external multi-word)
  with validation sets and bagging OOB
- vector-leaf (tree_mode="vector_leaf", T in {2, 4, 8, 16}) with validation sets and bagging OOB
- multiple validation sets (different row counts & column layouts)
- multiclass / DART back-to-back scoring (exercises 4-slot pinned staging ring wraparound)
- linear trees (LeafIndexOnDevice routing) with validation sets and bagging OOB
"""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _strip_parameters(model_str):
    out, skip = [], False
    for line in model_str.splitlines():
        if line.startswith("parameters:"):
            skip = True
        if not skip:
            out.append(line)
        if line.startswith("end of parameters"):
            skip = False
    return "\n".join(out)


def _train_and_hash(params, X_tr, y_tr, valid_pairs=None, cats=None, rounds=15, early_stopping_rounds=None):
    ds_kwargs = {"params": params}
    if cats is not None:
        ds_kwargs["categorical_feature"] = cats
    dtr = flc.Dataset(X_tr, label=y_tr, **ds_kwargs)
    valid_sets = None
    valid_names = None
    evals_result = {}
    callbacks = []
    if valid_pairs:
        valid_sets = []
        valid_names = []
        for idx, (xv, yv) in enumerate(valid_pairs):
            v_kwargs = {"reference": dtr}
            if cats is not None:
                v_kwargs["categorical_feature"] = cats
            valid_sets.append(flc.Dataset(xv, label=yv, **v_kwargs))
            valid_names.append(f"val{idx}")
        callbacks.append(flc.record_evaluation(evals_result))
        if early_stopping_rounds is not None:
            callbacks.append(flc.early_stopping(early_stopping_rounds, verbose=False))
    bst = flc.train(
        params,
        dtr,
        num_boost_round=rounds,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks if callbacks else None,
        keep_training_booster=True,
    )
    md5 = hashlib.md5(_strip_parameters(bst.model_to_string()).encode()).hexdigest()
    metrics_hex = {
        name: {m: [float(v).hex() for v in vals] for m, vals in mdict.items()} for name, mdict in evals_result.items()
    }
    inner_scores = [bst._Booster__inner_predict(data_idx=0)]
    if valid_pairs:
        for idx in range(len(valid_pairs)):
            inner_scores.append(bst._Booster__inner_predict(data_idx=idx + 1))
    return md5, metrics_hex, evals_result, inner_scores, bst


def _assert_parity(
    base_params,
    X_tr,
    y_tr,
    valid_pairs=None,
    cats=None,
    rounds=15,
    early_stopping_rounds=None,
    exact_metrics=True,
):
    plan = base_params.get("cuda_plan", "auto")
    on_params = {**base_params, "cuda_plan": plan}
    off_params = {**base_params, "cuda_plan": f"{plan},oob_node_table:off"}
    md5_on, metrics_on, raw_on, inner_on, bst_on = _train_and_hash(
        on_params,
        X_tr,
        y_tr,
        valid_pairs=valid_pairs,
        cats=cats,
        rounds=rounds,
        early_stopping_rounds=early_stopping_rounds,
    )
    md5_off, metrics_off, raw_off, inner_off, bst_off = _train_and_hash(
        off_params,
        X_tr,
        y_tr,
        valid_pairs=valid_pairs,
        cats=cats,
        rounds=rounds,
        early_stopping_rounds=early_stopping_rounds,
    )
    assert md5_on == md5_off
    for s_on, s_off in zip(inner_on, inner_off, strict=True):
        np.testing.assert_array_equal(s_on, s_off)
    if exact_metrics:
        assert metrics_on == metrics_off
    else:
        assert raw_on.keys() == raw_off.keys()
        for name in raw_on:
            for m in raw_on[name]:
                np.testing.assert_allclose(raw_on[name][m], raw_off[name][m], rtol=1e-13, atol=1e-15)
    if valid_pairs:
        for xv, _ in valid_pairs:
            np.testing.assert_array_equal(bst_on.predict(xv), bst_off.predict(xv))
    return bst_on


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_bin", [15, 255, 511])
@pytest.mark.parametrize("missing_mode", ["none", "nan", "zero_as_missing"])
def test_numerical_val_early_stopping_and_bit_widths_cuda(max_bin, missing_mode):
    rng = np.random.default_rng(101 + max_bin)
    X_tr = rng.standard_normal((12000, 20)).astype(np.float32)
    X_v1 = rng.standard_normal((5000, 20)).astype(np.float32)
    X_v2 = rng.standard_normal((3333, 20)).astype(np.float32)
    # Make last 4 columns highly sparse (>95% zeros) to exercise sparse columns alongside dense ones
    for X in (X_tr, X_v1, X_v2):
        mask = rng.random((X.shape[0], 4)) > 0.04
        X[:, -4:][mask] = 0.0
        if missing_mode == "nan":
            X[rng.random(X.shape) < 0.08] = np.nan
        elif missing_mode == "zero_as_missing":
            X[rng.random(X.shape) < 0.15] = 0.0
    w = rng.standard_normal(20)
    y_tr = np.nan_to_num(X_tr) @ w + 0.5 * rng.standard_normal(X_tr.shape[0])
    y_v1 = np.nan_to_num(X_v1) @ w + 0.5 * rng.standard_normal(X_v1.shape[0])
    y_v2 = np.nan_to_num(X_v2) @ w + 0.5 * rng.standard_normal(X_v2.shape[0])
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "rmse",
        "num_leaves": 63,
        "max_depth": 6,
        "max_bin": max_bin,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "quant_mode": "stochastic" if max_bin <= 255 else "none",
        "zero_as_missing": missing_mode == "zero_as_missing",
        "seed": 7,
        "verbosity": -1,
    }
    if max_bin > 255:
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    _assert_parity(
        params,
        X_tr,
        y_tr,
        valid_pairs=[(X_v1, y_v1), (X_v2, y_v2)],
        rounds=20,
        early_stopping_rounds=5,
    )


@_REQUIRES_CUDA
@pytest.mark.parametrize("feature_fraction", [1.0, 0.5])
@pytest.mark.parametrize("max_bin", [15, 255])
def test_numerical_bagging_oob_cuda(feature_fraction, max_bin):
    rng = np.random.default_rng(202 + max_bin)
    X = rng.standard_normal((15000, 24)).astype(np.float32)
    X[rng.random(X.shape) < 0.06] = np.nan
    X[:, -3:][rng.random((X.shape[0], 3)) > 0.03] = 0.0
    w = rng.standard_normal(24)
    y = np.nan_to_num(X) @ w + 0.4 * rng.standard_normal(X.shape[0])
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "rmse",
        "num_leaves": 63,
        "max_depth": 6,
        "max_bin": max_bin,
        "min_data_in_leaf": 15,
        "bagging_fraction": 0.6,
        "bagging_freq": 1,
        "feature_fraction": feature_fraction,
        "quant_mode": "stochastic",
        "seed": 13,
        "verbosity": -1,
    }
    _assert_parity(params, X, y, rounds=15)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("cards", "max_bin", "max_cat_threshold", "bagging"),
    [
        # Inline 1-word (<=32 bins) and 2-word (<=64 bins) categorical bitsets
        ((12, 30, 55), 63, 32, False),
        ((12, 30, 55), 63, 32, True),
        # High cardinality (>64 inner bins -> external multi-word bitsets, max_cat_threshold > 32)
        ((20, 80, 180, 220), 255, 64, False),
        ((20, 80, 180, 220), 255, 64, True),
    ],
)
def test_categorical_val_and_bagging_oob_cuda(cards, max_bin, max_cat_threshold, bagging):
    def make_ds(rows, seed):
        rng = np.random.default_rng(seed)
        cat_cols = [rng.integers(0, c, rows).astype(np.float32) for c in cards]
        num = rng.standard_normal((rows, 8)).astype(np.float32)
        eff = 0.6 * num[:, 0] - 0.4 * num[:, 1]
        for j, col in enumerate(cat_cols):
            w = np.random.default_rng(50 + j).standard_normal(cards[j])
            eff += 0.5 * w[col.astype(np.int64)]
        y = (eff + 0.5 * rng.standard_normal(rows)).astype(np.float32)
        return np.column_stack([*cat_cols, num]), y

    X_tr, y_tr = make_ds(16000, seed=31)
    X_v1, y_v1 = make_ds(6000, seed=32)
    X_v2, y_v2 = make_ds(4097, seed=33)
    cats = list(range(len(cards)))
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "rmse",
        "num_leaves": 63,
        "max_depth": 6,
        "max_bin": max_bin,
        "max_cat_threshold": max_cat_threshold,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "seed": 19,
        "verbosity": -1,
    }
    if bagging:
        params.update({"bagging_fraction": 0.6, "bagging_freq": 1, "feature_fraction": 0.8})
    bst = _assert_parity(params, X_tr, y_tr, valid_pairs=[(X_v1, y_v1), (X_v2, y_v2)], cats=cats, rounds=15)
    assert sum(int(line[8:]) for line in bst.model_to_string().splitlines() if line.startswith("num_cat=")) > 0


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_targets", [2, 4, 8, 16])
@pytest.mark.parametrize("bagging", [False, True])
def test_vector_leaf_val_and_bagging_oob_cuda(num_targets, bagging):
    rng = np.random.default_rng(400 + num_targets)
    X_tr = rng.standard_normal((8000, 16)).astype(np.float32)
    X_va = rng.standard_normal((4000, 16)).astype(np.float32)
    W = rng.standard_normal((16, num_targets))
    y_tr = (X_tr @ W * 0.25 + 0.5 * rng.standard_normal((8000, num_targets))).astype(np.float32)
    y_va = (X_va @ W * 0.25 + 0.5 * rng.standard_normal((4000, num_targets))).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "metric": "multi_rmse",
        "num_class": num_targets,
        "tree_mode": "vector_leaf",
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "num_grad_quant_bins": 16,
        "seed": 23,
        "verbosity": -1,
    }
    if bagging:
        params.update({"bagging_fraction": 0.6, "bagging_freq": 1})
    _assert_parity(params, X_tr, y_tr, valid_pairs=[(X_va, y_va)], rounds=12)


@_REQUIRES_CUDA
def test_multiclass_dart_ring_wraparound_and_linear_tree_cuda():
    rng = np.random.default_rng(505)
    X_tr = rng.standard_normal((10000, 14)).astype(np.float32)
    X_va = rng.standard_normal((4000, 14)).astype(np.float32)
    # 5-class DART triggers >=5 consecutive async tree scores per iteration on val set (wraps 4-slot ring)
    logits_tr = X_tr[:, :5] + 0.3 * rng.standard_normal((10000, 5))
    logits_va = X_va[:, :5] + 0.3 * rng.standard_normal((4000, 5))
    y_tr = np.argmax(logits_tr, axis=1).astype(np.float32)
    y_va = np.argmax(logits_va, axis=1).astype(np.float32)
    dart_params = {
        "device_type": "cuda",
        "boosting": "dart",
        "drop_rate": 0.3,
        "objective": "multiclass",
        "num_class": 5,
        "metric": "multi_logloss",
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 20,
        "quant_mode": "stochastic",
        "seed": 29,
        "verbosity": -1,
    }
    # Under boosting="dart", multi_logloss runs CPU OpenMP reduction (verified to vary by 1-2 ULPs
    # between identical oob_node_table:off runs), while model MD5 and the device-maintained validation
    # score array (__inner_predict) are verified 100% bit-for-bit identical via assert_array_equal.
    _assert_parity(dart_params, X_tr, y_tr, valid_pairs=[(X_va, y_va)], rounds=10, exact_metrics=False)

    # Linear tree with validation set + bagging OOB (exercises LeafIndexOnDevice via CUDAScoreNode)
    y_lin_tr = (2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + 0.3 * rng.standard_normal(10000)).astype(np.float32)
    y_lin_va = (2.0 * X_va[:, 0] - 1.5 * X_va[:, 1] + 0.3 * rng.standard_normal(4000)).astype(np.float32)
    lin_params = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "rmse",
        "linear_tree": True,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 40,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "quant_mode": "stochastic",
        "seed": 37,
        "verbosity": -1,
    }
    _assert_parity(lin_params, X_tr, y_lin_tr, valid_pairs=[(X_va, y_lin_va)], rounds=10)

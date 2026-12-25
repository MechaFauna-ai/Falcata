"""Parity and early-stopping tests for all GPU-native CUDA metrics (PR A)."""

import os

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda" and (not flc._lib_has_cuda() if hasattr(flc, "_lib_has_cuda") else False),
    reason="CUDA not enabled",
)


def _check_xentropy(y, p, w):
    eps = 1e-16
    p_c = np.clip(p, eps, 1.0 - eps)
    loss = -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))
    return float(np.sum(w * loss) / np.sum(w))


def _check_xentropy_lambda(y, raw_or_pos, w):
    hhat = np.maximum(raw_or_pos, 0.0) + np.log1p(np.exp(-np.abs(raw_or_pos)))
    prob = 1.0 - np.exp(-w * hhat)
    eps = 1e-16
    p_c = np.clip(prob, eps, 1.0 - eps)
    loss = -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))
    return float(np.mean(loss))


def _check_kl(y, p, w):
    eps = 1e-12
    p_c = np.clip(p, eps, 1.0 - eps)
    xent = -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))
    yent = np.where(y > 0.0, y * np.log(np.maximum(y, eps)), 0.0) + np.where(
        1.0 - y > 0.0, (1.0 - y) * np.log(np.maximum(1.0 - y, eps)), 0.0
    )
    return float(np.sum(w * (xent + yent)) / np.sum(w))


@cuda_only
@pytest.mark.parametrize(
    "metric_name",
    ["auc", "average_precision", "cross_entropy", "cross_entropy_lambda", "kullback_leibler"],
)
def test_binary_and_xentropy_gpu_metrics_exact_reference(metric_name):
    rng = np.random.default_rng(42)
    n_train, n_val, d = 1500, 600, 10
    X_tr = rng.standard_normal((n_train, d)).astype(np.float32)
    X_va = rng.standard_normal((n_val, d)).astype(np.float32)
    logits_tr = 1.1 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + 0.4 * X_tr[:, 2]
    logits_va = 1.1 * X_va[:, 0] - 0.8 * X_va[:, 1] + 0.4 * X_va[:, 2]
    probs_tr = 1.0 / (1.0 + np.exp(-logits_tr))
    probs_va = 1.0 / (1.0 + np.exp(-logits_va))
    if metric_name in ("auc", "average_precision"):
        y_tr = (rng.uniform(size=n_train) < probs_tr).astype(np.float32)
        y_va = (rng.uniform(size=n_val) < probs_va).astype(np.float32)
        obj = "binary"
    elif metric_name == "cross_entropy_lambda":
        y_tr = np.clip(probs_tr, 0.01, 0.99).astype(np.float32)
        y_va = np.clip(probs_va, 0.01, 0.99).astype(np.float32)
        obj = "cross_entropy_lambda"
    else:
        y_tr = np.clip(probs_tr, 0.01, 0.99).astype(np.float32)
        y_va = np.clip(probs_va, 0.01, 0.99).astype(np.float32)
        obj = "cross_entropy"

    w_tr = rng.uniform(0.2, 2.0, size=n_train).astype(np.float32)
    w_va = rng.uniform(0.2, 2.0, size=n_val).astype(np.float32)
    if metric_name != "cross_entropy_lambda":
        w_va[:15] = 0.0

    eval_gpu: dict = {}
    params_gpu = {
        "objective": obj,
        "metric": [metric_name, "binary_logloss"] if obj == "binary" else [metric_name],
        "device_type": "cuda",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "verbose": -1,
        "seed": 7,
        "deterministic": True,
        "early_stopping_round": 10,
        "early_stopping_min_delta": 1e-4,
        "first_metric_only": True,
    }
    dtr_g = flc.Dataset(X_tr, label=y_tr, weight=w_tr)
    dva_g = flc.Dataset(X_va, label=y_va, weight=w_va, reference=dtr_g)
    bst_gpu = flc.train(
        params_gpu,
        dtr_g,
        num_boost_round=40,
        valid_sets=[dtr_g, dva_g],
        valid_names=["train", "valid"],
        callbacks=[flc.record_evaluation(eval_gpu)],
    )
    assert metric_name in eval_gpu["valid"]
    assert all(np.isfinite(v) for v in eval_gpu["valid"][metric_name])
    got = eval_gpu["valid"][metric_name][bst_gpu.best_iteration - 1]

    if metric_name == "auc":
        preds_va = bst_gpu.predict(X_va, raw_score=False)
        mask = w_va > 0
        expected = roc_auc_score(y_va[mask], preds_va[mask], sample_weight=w_va[mask])
        assert abs(got - expected) < 1e-6
    elif metric_name == "average_precision":
        preds_va = bst_gpu.predict(X_va, raw_score=False)
        mask = w_va > 0
        expected = average_precision_score(y_va[mask], preds_va[mask], sample_weight=w_va[mask])
        assert abs(got - expected) < 1e-6
    elif metric_name == "cross_entropy":
        preds_va = bst_gpu.predict(X_va, raw_score=False)
        expected = _check_xentropy(y_va.astype(np.float64), preds_va, w_va.astype(np.float64))
        assert abs(got - expected) < 1e-6
    elif metric_name == "cross_entropy_lambda":
        raw_va = bst_gpu.predict(X_va, raw_score=True)
        expected = _check_xentropy_lambda(y_va.astype(np.float64), raw_va, w_va.astype(np.float64))
        assert abs(got - expected) < 1e-6
    elif metric_name == "kullback_leibler":
        preds_va = bst_gpu.predict(X_va, raw_score=False)
        expected = _check_kl(y_va.astype(np.float64), preds_va, w_va.astype(np.float64))
        assert abs(got - expected) < 1e-6


@cuda_only
def test_r2_higher_is_better_early_stopping_and_auc_mu():
    rng = np.random.default_rng(123)
    n_tr, n_va, d = 1200, 500, 8
    X_tr = rng.standard_normal((n_tr, d)).astype(np.float32)
    X_va = rng.standard_normal((n_va, d)).astype(np.float32)
    y_tr = (2.5 * X_tr[:, 0] - 1.3 * X_tr[:, 1] + rng.normal(0, 0.3, n_tr)).astype(np.float32)
    y_va = (2.5 * X_va[:, 0] - 1.3 * X_va[:, 1] + rng.normal(0, 0.3, n_va)).astype(np.float32)
    w_va = rng.uniform(0.1, 3.0, size=n_va).astype(np.float32)

    eval_r2: dict = {}
    dtr = flc.Dataset(X_tr, label=y_tr)
    dva = flc.Dataset(X_va, label=y_va, weight=w_va, reference=dtr)
    bst = flc.train(
        {
            "objective": "regression",
            "metric": "r2",
            "device_type": "cuda",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 11,
        },
        dtr,
        num_boost_round=25,
        valid_sets=[dva],
        valid_names=["valid"],
        callbacks=[
            flc.record_evaluation(eval_r2),
            flc.early_stopping(8, min_delta=1e-4, min_iterations=5, verbose=False),
        ],
    )
    r2_curve = eval_r2["valid"]["r2"]
    assert bst.best_iteration >= 15, f"R2 early stopping selected low iter {bst.best_iteration}; curve={r2_curve}"
    assert r2_curve[bst.best_iteration - 1] > 0.85

    preds = bst.predict(X_va)
    y_mean = np.average(y_va, weights=w_va)
    expected_r2 = 1.0 - np.sum(w_va * (y_va - preds) ** 2) / np.sum(w_va * (y_va - y_mean) ** 2)
    assert abs(r2_curve[bst.best_iteration - 1] - expected_r2) < 1e-6

    K = 4
    logits_tr = X_tr[:, :K] * 1.2
    logits_va = X_va[:, :K] * 1.2
    yc_tr = np.argmax(logits_tr + rng.normal(0, 0.5, logits_tr.shape), axis=1).astype(np.float32)
    yc_va = np.argmax(logits_va + rng.normal(0, 0.5, logits_va.shape), axis=1).astype(np.float32)
    eval_mc: dict = {}
    dtr_m = flc.Dataset(X_tr, label=yc_tr)
    dva_m = flc.Dataset(X_va, label=yc_va, reference=dtr_m)
    bst_m = flc.train(
        {
            "objective": "multiclass",
            "num_class": K,
            "metric": ["auc_mu", "multi_logloss"],
            "device_type": "cuda",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 11,
            "early_stopping_round": 10,
            "first_metric_only": True,
        },
        dtr_m,
        num_boost_round=25,
        valid_sets=[dva_m],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(eval_mc)],
    )
    assert "auc_mu" in eval_mc["valid"]
    assert all(0.0 <= v <= 1.0 for v in eval_mc["valid"]["auc_mu"])
    assert bst_m.best_iteration >= 1


@cuda_only
@pytest.mark.parametrize("metric_name", ["ndcg", "map"])
def test_ranking_gpu_metrics_and_early_stopping(metric_name):
    rng = np.random.default_rng(99)
    q_tr = [20] * 30
    q_va = [15, 25, 10, 40, 1200]
    n_tr, n_va, d = sum(q_tr), sum(q_va), 8
    X_tr = rng.standard_normal((n_tr, d)).astype(np.float32)
    X_va = rng.standard_normal((n_va, d)).astype(np.float32)
    score_tr = X_tr[:, 0] - 0.5 * X_tr[:, 1]
    score_va = X_va[:, 0] - 0.5 * X_va[:, 1]
    if metric_name == "ndcg":
        y_tr = np.clip(np.round(score_tr + 1.5), 0, 4).astype(np.float32)
        y_va = np.clip(np.round(score_va + 1.5), 0, 4).astype(np.float32)
    else:
        y_tr = (score_tr > 0.3).astype(np.float32)
        y_va = (score_va > 0.3).astype(np.float32)

    dtr = flc.Dataset(X_tr, label=y_tr, group=q_tr)
    dva = flc.Dataset(X_va, label=y_va, group=q_va, reference=dtr)
    eval_res: dict = {}
    bst = flc.train(
        {
            "objective": "lambdarank",
            "metric": metric_name,
            "eval_at": [1, 3, 5],
            "device_type": "cuda",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 5,
            "early_stopping_round": 8,
        },
        dtr,
        num_boost_round=25,
        valid_sets=[dva],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(eval_res)],
    )
    assert f"{metric_name}@1" in eval_res["valid"]
    assert f"{metric_name}@5" in eval_res["valid"]
    assert all(0.0 <= v <= 1.0 for v in eval_res["valid"][f"{metric_name}@5"])
    assert bst.best_iteration >= 1


@cuda_only
@pytest.mark.parametrize("metric_name", ["auc", "average_precision"])
@pytest.mark.parametrize("es_mode", ["mean", "per_fold"])
def test_batched_cuda_cv_gpu_auc_and_ap_with_min_delta(metric_name, es_mode):
    rng = np.random.default_rng(77)
    n, d = 1200, 10
    X = rng.standard_normal((n, d)).astype(np.float32)
    logits = 1.0 * X[:, 0] - 0.7 * X[:, 1] + 0.3 * X[:, 2]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=n).astype(np.float32)

    params = {
        "objective": "binary",
        "metric": metric_name,
        "device_type": "cuda",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "verbose": -1,
        "seed": 19,
        "deterministic": True,
    }
    res_batched = flc.cv(
        params,
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=35,
        nfold=3,
        stratified=True,
        seed=19,
        early_stopping_mode=es_mode,
        batched=True,
        return_cvbooster=True,
        return_oof=True,
        callbacks=[flc.early_stopping(8, min_delta=[1e-4], verbose=False)],
    )
    mean_key = f"valid {metric_name}-mean"
    assert mean_key in res_batched
    assert len(res_batched[mean_key]) >= 1
    assert all(0.0 <= v <= 1.0 for v in res_batched[mean_key])

    oof = res_batched["oof_predictions"]
    fn = roc_auc_score if metric_name == "auc" else average_precision_score
    oof_score = fn(y, oof, sample_weight=w)
    assert oof_score > 0.65

    res_large_delta = flc.cv(
        params,
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=35,
        nfold=3,
        stratified=True,
        seed=19,
        early_stopping_mode=es_mode,
        batched=True,
        callbacks=[flc.early_stopping(4, min_delta=1.0, verbose=False)],
    )
    if es_mode == "mean":
        assert len(res_large_delta[mean_key]) == 1

    res_empty_list = flc.cv(
        params,
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=10,
        nfold=3,
        stratified=True,
        seed=19,
        early_stopping_mode="mean",
        batched="auto",
        callbacks=[flc.early_stopping(5, min_delta=[], verbose=False)],
    )
    assert mean_key in res_empty_list


@pytest.mark.parametrize("device_type", ["cuda", "cpu"])
def test_ensemble_metric_auc_and_per_member_min_delta_parity(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA test gated on TASK=cuda")
    rng = np.random.default_rng(314)
    n, d = 600, 8
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (1.2 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(0, 0.7, n) > 0).astype(np.int32)
    fids = (np.arange(n) % 3).astype(np.uint8)

    # Normal AUC early stopping on both CUDA and CPU ensembles
    ens = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": device_type,
            "metric": "auc",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "early_stopping_min_delta": 1e-4,
        },
        members=3,
        num_boost_round=25,
    )
    ens.fit(X, y, fold_ids=fids, early_stopping_rounds=6, early_stopping_mode="per_fold", return_oof=True)
    oof = ens.oof_predictions_
    assert oof is not None
    assert oof.shape == (n,)
    assert np.all(np.isfinite(oof))
    assert roc_auc_score(y, oof) > 0.75

    # Per-member early_stopping_min_delta=1.0 override must stop every member at best_iteration == 1
    ens_delta = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": device_type,
            "metric": "auc",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
        },
        members=[{"early_stopping_min_delta": 1.0} for _ in range(3)],
        num_boost_round=15,
    )
    ens_delta.fit(X, y, fold_ids=fids, early_stopping_rounds=3, early_stopping_mode="per_fold")
    assert list(ens_delta.best_iterations_) == [1, 1, 1]

    # Negative validation weights must fail identically on both CPU and CUDA
    w_bad = np.ones(n, dtype=np.float32)
    w_bad[0] = -1.0
    ens_bad_w = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": device_type,
            "metric": "auc",
            "verbose": -1,
        },
        members=3,
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="weights"):
        ens_bad_w.fit(
            flc.Dataset(X, label=y, weight=w_bad),
            fold_ids=fids,
            early_stopping_rounds=2,
            early_stopping_mode="mean",
        )

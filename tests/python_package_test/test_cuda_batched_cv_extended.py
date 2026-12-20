# coding: utf-8
"""Tests for TimeSeriesSplit and batched CUDA CV extensions (multiclass, ranking, time-series)."""

import os

import numpy as np
import pytest

import falcata as flc

_CUDA_AVAILABLE = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA-only test")


def _make_multiclass(n=900, p=10, num_class=4, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    W = rng.normal(size=(p, num_class)).astype(np.float32)
    logits = X @ W + 0.4 * rng.normal(size=(n, num_class)).astype(np.float32)
    y = np.argmax(logits, axis=1).astype(np.float32)
    return X, y


def _make_ranking(n_queries=45, items_per_query=12, p=10, seed=101):
    rng = np.random.default_rng(seed)
    n = n_queries * items_per_query
    X = rng.normal(size=(n, p)).astype(np.float32)
    groups = np.full(n_queries, items_per_query, dtype=np.int32)
    rel = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.9 * X[:, 2] * X[:, 3] + 0.4 * rng.normal(size=n)
    y = np.zeros(n, dtype=np.float32)
    for q in range(n_queries):
        s = q * items_per_query
        e = s + items_per_query
        q_rel = rel[s:e]
        edges = np.quantile(q_rel, [0.2, 0.4, 0.6, 0.8])
        y[s:e] = np.digitize(q_rel, edges).astype(np.float32)
    return X, y, groups


@pytest.mark.parametrize(
    ("n_samples", "n_splits", "max_train_size", "test_size", "gap"),
    [
        (100, 5, None, None, 0),
        (103, 4, None, 15, 0),
        (120, 5, 30, 12, 0),
        (120, 4, 40, 15, 5),
        (95, 3, None, None, 4),
    ],
)
def test_time_series_split_matches_sklearn(n_samples, n_splits, max_train_size, test_size, gap):
    sk_ms = pytest.importorskip("sklearn.model_selection")
    X = np.arange(n_samples).reshape(-1, 1)

    flc_tss = flc.TimeSeriesSplit(n_splits=n_splits, max_train_size=max_train_size, test_size=test_size, gap=gap)
    sk_tss = sk_ms.TimeSeriesSplit(n_splits=n_splits, max_train_size=max_train_size, test_size=test_size, gap=gap)
    assert flc_tss.get_n_splits() == n_splits

    flc_splits = list(flc_tss.split(X))
    sk_splits = list(sk_tss.split(X))
    assert len(flc_splits) == len(sk_splits) == n_splits
    for (tr1, te1), (tr2, te2) in zip(flc_splits, sk_splits, strict=True):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(te1, te2)


def test_time_series_split_validation_and_cpu_cv():
    with pytest.raises(ValueError, match="n_splits"):
        flc.TimeSeriesSplit(n_splits=1)
    with pytest.raises(ValueError, match="max_train_size"):
        flc.TimeSeriesSplit(n_splits=3, max_train_size=0)
    with pytest.raises(ValueError, match="test_size"):
        flc.TimeSeriesSplit(n_splits=3, test_size=0)
    with pytest.raises(ValueError, match="gap"):
        flc.TimeSeriesSplit(n_splits=3, gap=-1)
    with pytest.raises(ValueError, match="Too many splits"):
        flc.TimeSeriesSplit(n_splits=5, test_size=10, gap=10).fold_ranges(55)

    rng = np.random.default_rng(7)
    X = rng.normal(size=(240, 6)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + 0.2 * rng.normal(size=240)).astype(np.float32)
    tss = flc.TimeSeriesSplit(n_splits=4, max_train_size=80, test_size=30, gap=5)
    res = flc.cv(
        {"device_type": "cpu", "objective": "regression", "metric": "l2", "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=10,
        folds=tss,
        batched=False,
    )
    assert len(res["valid l2-mean"]) == 10
    assert np.all(np.isfinite(res["valid l2-mean"]))


@_skip_if_no_cuda
@pytest.mark.parametrize("metric", ["multi_logloss", "multi_error"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
def test_batched_cuda_cv_multiclass_parity(metric, quant_mode):
    X, y = _make_multiclass(n=800, p=10, num_class=4, seed=42)
    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 4,
        "metric": metric,
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": quant_mode,
        "deterministic": True,
        "seed": 13,
        "verbose": -1,
    }
    if quant_mode == "none":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"

    res_b = flc.cv(
        params,
        flc.Dataset(X, label=y),
        num_boost_round=15,
        nfold=4,
        stratified=True,
        seed=17,
        batched=True,
        return_oof=True,
        return_cvbooster=True,
    )
    res_seq = flc.cv(
        params,
        flc.Dataset(X, label=y),
        num_boost_round=15,
        nfold=4,
        stratified=True,
        seed=17,
        batched=False,
    )
    key = f"valid {metric}-mean"
    assert key in res_b
    assert len(res_b[key]) == 15
    tol = 0.03 if metric == "multi_logloss" else 0.05
    np.testing.assert_allclose(res_b[key][-1], res_seq[key][-1], atol=tol, rtol=0.08)

    oof = res_b["oof_predictions"]
    assert oof.shape == (len(X), 4)
    assert np.all(np.isfinite(oof))
    np.testing.assert_allclose(np.sum(oof, axis=1), 1.0, atol=1e-6)
    acc = float(np.mean(np.argmax(oof, axis=1) == y))
    assert acc > 0.60

    cvb = res_b["cvbooster"]
    assert len(cvb.boosters) == 4
    p0 = cvb.boosters[0].predict(X[:20])
    assert p0.shape == (20, 4)
    np.testing.assert_allclose(np.sum(p0, axis=1), 1.0, atol=1e-6)


@_skip_if_no_cuda
def test_batched_cuda_cv_multiclass_early_stopping_weights_oblivious_and_multiwave():
    X, y = _make_multiclass(n=720, p=8, num_class=3, seed=77)
    w = np.linspace(0.5, 2.0, len(X), dtype=np.float32)

    # 1. Mean ES + Per-fold ES + weights + bagging
    for es_mode in ("mean", "per_fold"):
        res = flc.cv(
            {
                "device_type": "cuda",
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "max_depth": 4,
                "num_leaves": 15,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "quant_mode": "fixedpoint",
                "learning_rate": 0.15,
                "seed": 5,
                "verbose": -1,
            },
            flc.Dataset(X, label=y, weight=w),
            num_boost_round=40,
            nfold=4,
            callbacks=[flc.early_stopping(5, verbose=False)],
            early_stopping_mode=es_mode,
            batched=True,
            return_oof=True,
            return_cvbooster=True,
        )
        assert res["oof_predictions"].shape == (len(X), 3)
        assert np.all(np.isfinite(res["oof_predictions"]))
        np.testing.assert_allclose(np.sum(res["oof_predictions"], axis=1), 1.0, atol=1e-6)
        if es_mode == "per_fold":
            assert len(res["best_iterations"]) == 4

    # 2. Oblivious multiclass batched CV + multi-wave (nfold=18 > kMaxConcurrentSlots=16)
    res_mw = flc.cv(
        {
            "device_type": "cuda",
            "objective": "multiclass",
            "num_class": 3,
            "tree_growth": "oblivious",
            "max_depth": 3,
            "quant_mode": "fixedpoint",
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=6,
        nfold=18,
        stratified=True,
        batched=True,
        return_oof=True,
    )
    assert res_mw["oof_predictions"].shape == (len(X), 3)
    assert np.all(np.isfinite(res_mw["oof_predictions"]))


@_skip_if_no_cuda
@pytest.mark.parametrize("objective", ["lambdarank", "rank_xendcg"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
def test_batched_cuda_cv_ranking_parity_and_es(objective, quant_mode):
    X, y, groups = _make_ranking(n_queries=45, items_per_query=12, p=10, seed=101)
    params = {
        "device_type": "cuda",
        "objective": objective,
        "eval_at": 5,
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": quant_mode,
        "deterministic": True,
        "seed": 23,
        "verbose": -1,
    }
    if quant_mode == "none":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"

    res_b = flc.cv(
        params,
        flc.Dataset(X, label=y, group=groups),
        num_boost_round=20,
        nfold=5,
        seed=23,
        batched=True,
        return_oof=True,
        return_cvbooster=True,
    )
    res_seq = flc.cv(
        params,
        flc.Dataset(X, label=y, group=groups),
        num_boost_round=20,
        nfold=5,
        seed=23,
        batched=False,
    )
    assert "valid ndcg@5-mean" in res_b
    assert len(res_b["valid ndcg@5-mean"]) == 20
    # Higher-is-better NDCG must improve over round 1 and match sequential GroupKFold closely.
    assert res_b["valid ndcg@5-mean"][-1] > 0.65
    np.testing.assert_allclose(res_b["valid ndcg@5-mean"][-1], res_seq["valid ndcg@5-mean"][-1], atol=0.05)

    oof = res_b["oof_predictions"]
    assert oof.shape == (len(X),)
    assert np.all(np.isfinite(oof))
    assert len(res_b["cvbooster"].boosters) == 5

    # Early stopping (both mean and per_fold) must maximize NDCG rather than minimize it!
    for es_mode in ("mean", "per_fold"):
        res_es = flc.cv(
            params,
            flc.Dataset(X, label=y, group=groups),
            num_boost_round=30,
            nfold=5,
            callbacks=[flc.early_stopping(6, verbose=False)],
            early_stopping_mode=es_mode,
            batched=True,
            return_oof=True,
        )
        assert np.all(np.isfinite(res_es["oof_predictions"]))
        assert max(res_es["valid ndcg@5-mean"]) > 0.65


@_skip_if_no_cuda
def test_batched_cuda_cv_timeseries_all_objectives():
    rng = np.random.default_rng(2026)
    n = 600
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y_reg = (2.0 * X[:, 0] - 1.3 * X[:, 1] + 0.5 * X[:, 2] ** 2 + 0.2 * rng.normal(size=n)).astype(np.float32)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    X_mc, y_mc = _make_multiclass(n=n, p=8, num_class=3, seed=99)

    tss = flc.TimeSeriesSplit(n_splits=4, max_train_size=240, test_size=80, gap=10)
    tr_s, tr_e, te_s, te_e = tss.fold_ranges(n)
    val_mask = np.zeros(n, dtype=bool)
    for s, e in zip(te_s, te_e, strict=True):
        val_mask[s:e] = True

    # 1. Regression, Binary, Multiclass parity against batched=False + exact NaN burn-in/gap OOF!
    for name, X_cur, y_cur, extra, mkey in [
        ("reg", X, y_reg, {"objective": "regression", "metric": "l2"}, "valid l2-mean"),
        ("bin", X, y_bin, {"objective": "binary", "metric": "binary_logloss"}, "valid binary_logloss-mean"),
        (
            "mc",
            X_mc,
            y_mc,
            {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss"},
            "valid multi_logloss-mean",
        ),
    ]:
        params = {
            "device_type": "cuda",
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "quant_mode": "fixedpoint",
            "deterministic": True,
            "seed": 31,
            "verbose": -1,
            **extra,
        }
        res_b = flc.cv(
            params,
            flc.Dataset(X_cur, label=y_cur),
            num_boost_round=12,
            folds=tss,
            batched=True,
            return_oof=True,
            return_cvbooster=True,
        )
        res_seq = flc.cv(
            params,
            flc.Dataset(X_cur, label=y_cur),
            num_boost_round=12,
            folds=tss,
            batched=False,
        )
        np.testing.assert_allclose(res_b[mkey][-1], res_seq[mkey][-1], atol=0.06, rtol=0.08, err_msg=name)
        oof = res_b["oof_predictions"]
        if name == "mc":
            assert oof.shape == (n, 3)
            assert np.all(np.isnan(oof[~val_mask]))
            assert np.all(np.isfinite(oof[val_mask]))
            np.testing.assert_allclose(np.sum(oof[val_mask], axis=1), 1.0, atol=1e-6)
        else:
            assert oof.shape == (n,)
            assert np.all(np.isnan(oof[~val_mask]))
            assert np.all(np.isfinite(oof[val_mask]))

    # 2. Query-aligned TimeSeriesSplit with ranking (every query has 10 items; test_size=60, gap=10 -> aligned!)
    X_r, y_r, g_r = _make_ranking(n_queries=40, items_per_query=10, p=8, seed=55)
    tss_r = flc.TimeSeriesSplit(n_splits=4, test_size=60, gap=10)
    res_r = flc.cv(
        {
            "device_type": "cuda",
            "objective": "lambdarank",
            "eval_at": 5,
            "max_depth": 4,
            "quant_mode": "fixedpoint",
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X_r, label=y_r, group=g_r),
        num_boost_round=12,
        folds=tss_r,
        batched=True,
        return_oof=True,
    )
    assert res_r["valid ndcg@5-mean"][-1] > 0.60
    assert np.all(np.isnan(res_r["oof_predictions"][:160]))
    assert np.all(np.isfinite(res_r["oof_predictions"][160:]))

    # 3. Non-query-aligned TimeSeriesSplit on ranking must be rejected under batched=True
    bad_tss = flc.TimeSeriesSplit(n_splits=4, test_size=55, gap=0)
    with pytest.raises(flc.basic.FalcataError, match="query"):
        flc.cv(
            {"device_type": "cuda", "objective": "lambdarank", "eval_at": 5, "verbose": -1},
            flc.Dataset(X_r, label=y_r, group=g_r),
            num_boost_round=5,
            folds=bad_tss,
            batched=True,
        )

    # 4. sklearn.model_selection.TimeSeriesSplit also works transparently on batched=True!
    sk_ms = pytest.importorskip("sklearn.model_selection")
    sk_tss = sk_ms.TimeSeriesSplit(n_splits=4, max_train_size=240, test_size=80, gap=10)
    res_sk = flc.cv(
        {
            "device_type": "cuda",
            "objective": "regression",
            "metric": "l2",
            "max_depth": 4,
            "quant_mode": "fixedpoint",
            "deterministic": True,
            "seed": 31,
            "verbose": -1,
        },
        flc.Dataset(X, label=y_reg),
        num_boost_round=12,
        folds=sk_tss,
        batched=True,
        return_oof=True,
    )
    assert np.all(np.isnan(res_sk["oof_predictions"][~val_mask]))
    assert np.all(np.isfinite(res_sk["oof_predictions"][val_mask]))


@_skip_if_no_cuda
def test_batched_cuda_cv_multiclass_per_fold_es_multiwave_oof_parity():
    """K > 16 multi-wave multiclass with per-fold ES must snapshot OOF on each member's actual slot stream."""
    rng = np.random.default_rng(701)
    n, f, c = 900, 10, 3
    X = rng.standard_normal((n, f)).astype(np.float32)
    W = rng.standard_normal((f, c)) * 0.7
    y = np.argmax(X @ W + rng.standard_normal((n, c)) * 0.9, axis=1).astype(np.float32)
    # Explicit 18 disjoint folds so K=18 > 16 concurrent slots and early-stopping folds cause slot reassignment.
    fold_ids = np.arange(n, dtype=np.int32) % 18
    idx = np.arange(n, dtype=np.int64)
    folds = [(idx[fold_ids != k], idx[fold_ids == k]) for k in range(18)]
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "verbose": -1}).construct()
    res = flc.cv(
        {
            "device_type": "cuda",
            "objective": "multiclass",
            "num_class": c,
            "metric": "multi_logloss",
            "num_leaves": 15,
            "learning_rate": 0.25,
            "quant_mode": "fixedpoint",
            "seed": 42,
            "verbose": -1,
        },
        ds,
        num_boost_round=20,
        folds=folds,
        callbacks=[flc.early_stopping(2, verbose=False)],
        early_stopping_mode="per_fold",
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    oof = res["oof_predictions"]
    assert oof.shape == (n, c)
    assert np.all(np.isfinite(oof))
    boosters = res["cvbooster"].boosters
    assert len(boosters) == 18
    # Every fold's OOF rows must match its booster evaluated at its own best_iteration.
    for f_idx, (_, te_idx) in enumerate(folds):
        bst = boosters[f_idx]
        bi = bst.best_iteration if bst.best_iteration > 0 else bst.current_iteration()
        preds = bst.predict(X[te_idx], num_iteration=bi)
        np.testing.assert_allclose(oof[te_idx], preds, rtol=1e-6, atol=1e-7)


@_skip_if_no_cuda
def test_batched_cuda_cv_multiclass_wide_36_classes_ties_bfa_false_and_aliases():
    """Cover >32-class zero-scratch softmax, exact multi_error tie semantics, boost_from_average=False, and aliases."""
    rng = np.random.default_rng(702)

    # 1. >32 classes (36 classes) parity vs sequential CUDA CV
    n, f, c = 540, 8, 36
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = np.tile(np.arange(c, dtype=np.float32), n // c)
    rng.shuffle(y)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "verbose": -1}).construct()
    params_36 = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": c,
        "metric": "multi_logloss",
        "quant_mode": "none",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "seed": 17,
        "verbose": -1,
    }
    res_b = flc.cv(params_36, ds, num_boost_round=4, nfold=3, stratified=False, return_oof=True, batched=True)
    res_s = flc.cv(params_36, ds, num_boost_round=4, nfold=3, stratified=False, batched=False)
    assert res_b["oof_predictions"].shape == (n, c)
    np.testing.assert_allclose(
        res_b["valid multi_logloss-mean"], res_s["valid multi_logloss-mean"], rtol=1e-5, atol=1e-5
    )

    # 2. Exact multi_error tie semantics on constant unsplittable 3-class data (all scores tied => error = 1.0)
    X_const = np.zeros((90, 3), dtype=np.float32)
    y_3 = np.tile(np.array([0.0, 1.0, 2.0], dtype=np.float32), 30)
    ds_const = flc.Dataset(X_const, label=y_3, params={"device_type": "cuda", "verbose": -1}).construct()
    params_tie = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_error",
        "boost_from_average": False,
        "quant_mode": "none",
        "verbose": -1,
    }
    res_tie_b = flc.cv(params_tie, ds_const, num_boost_round=3, nfold=3, stratified=False, batched=True)
    res_tie_s = flc.cv(params_tie, ds_const, num_boost_round=3, nfold=3, stratified=False, batched=False)
    np.testing.assert_allclose(res_tie_b["valid multi_error-mean"], res_tie_s["valid multi_error-mean"], atol=1e-12)
    np.testing.assert_allclose(res_tie_b["valid multi_error-mean"], [1.0, 1.0, 1.0], atol=1e-12)

    # 3. boost_from_average=False with a missing class (only classes 0 & 1 present in 3-class problem)
    y_miss = np.tile(np.array([0.0, 1.0], dtype=np.float32), 45)
    ds_miss = flc.Dataset(X_const, label=y_miss, params={"device_type": "cuda", "verbose": -1}).construct()
    params_miss = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boost_from_average": False,
        "quant_mode": "none",
        "verbose": -1,
    }
    res_mb = flc.cv(
        params_miss,
        ds_miss,
        num_boost_round=3,
        nfold=3,
        stratified=False,
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    res_ms = flc.cv(
        params_miss,
        ds_miss,
        num_boost_round=3,
        nfold=3,
        stratified=False,
        return_cvbooster=True,
        batched=False,
    )
    for b_bat, b_seq in zip(res_mb["cvbooster"].boosters, res_ms["cvbooster"].boosters, strict=True):
        np.testing.assert_allclose(b_bat.predict(X_const[:1]), b_seq.predict(X_const[:1]), rtol=1e-12, atol=1e-12)
    assert np.all(res_mb["oof_predictions"][:, 2] < 1e-6)
    oof_p = np.clip(res_mb["oof_predictions"][np.arange(len(y_miss)), y_miss.astype(int)], 1e-15, 1.0)
    np.testing.assert_allclose(res_mb["valid multi_logloss-mean"][-1], float(-np.mean(np.log(oof_p))), atol=1e-12)

    # 4. Conflicting num_class / num_classes aliases follow canonical precedence without OOF buffer mismatch
    y_4 = np.tile(np.arange(4, dtype=np.float32), 30)
    X_4 = rng.standard_normal((120, 6)).astype(np.float32)
    ds_4 = flc.Dataset(X_4, label=y_4, params={"device_type": "cuda", "verbose": -1}).construct()
    res_alias = flc.cv(
        {
            "device_type": "cuda",
            "objective": "multiclass",
            "num_class": 4,
            "num_classes": 2,
            "quant_mode": "fixedpoint",
            "verbose": -1,
        },
        ds_4,
        num_boost_round=3,
        nfold=3,
        return_oof=True,
        batched=True,
    )
    assert res_alias["oof_predictions"].shape == (120, 4)
    assert np.all(np.isfinite(res_alias["oof_predictions"]))


@_skip_if_no_cuda
def test_batched_cuda_cv_ranking_large_query_weights_and_edge_cases():
    """Cover >2048-item query (det & non-det), weighted zero-relevance query, inner-window reject, and unset eval_at."""
    rng = np.random.default_rng(703)
    q_sizes = np.array([2200, 60, 50, 70, 55, 65], dtype=np.int32)
    n = int(q_sizes.sum())
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = np.clip(np.floor(X[:, 0] * 1.1 + 2.0), 0, 4).astype(np.float32)
    # Make query 2 all-zero relevance (tests inv_max <= 0 => weighted NDCG = 1.0)
    y[2260:2310] = 0.0
    qw = np.array([1.5, 0.8, 2.0, 1.2, 0.6, 1.0], dtype=np.float32)
    w = np.repeat(qw, q_sizes)
    ds = flc.Dataset(X, label=y, group=q_sizes, weight=w, params={"device_type": "cuda", "verbose": -1}).construct()

    for det in (False, True):
        params = {
            "device_type": "cuda",
            "objective": "lambdarank",
            "eval_at": 5,
            "quant_mode": "none",
            "deterministic": det,
            "num_leaves": 7,
            "learning_rate": 0.1,
            "seed": 19,
            "verbose": -1,
        }
        rb = flc.cv(params, ds, num_boost_round=5, nfold=3, return_oof=True, batched=True)
        rs = flc.cv(params, ds, num_boost_round=5, nfold=3, batched=False)
        np.testing.assert_allclose(rb["valid ndcg@5-mean"], rs["valid ndcg@5-mean"], rtol=1e-5, atol=1e-5)
        assert np.all(np.isfinite(rb["oof_predictions"]))

    # Rolling training window strictly inside a query ([2, 4) inside [0, 10)) must be rejected!
    X_in = rng.standard_normal((18, 4)).astype(np.float32)
    y_in = rng.integers(0, 3, size=18).astype(np.float32)
    ds_in = flc.Dataset(X_in, label=y_in, group=[10, 4, 4], params={"device_type": "cuda", "verbose": -1}).construct()
    inner_tss = flc.TimeSeriesSplit(n_splits=2, test_size=4, gap=6, max_train_size=2)
    with pytest.raises(flc.basic.FalcataError, match="query"):
        flc.cv(
            {"device_type": "cuda", "objective": "lambdarank", "eval_at": 3, "verbose": -1},
            ds_in,
            num_boost_round=3,
            folds=inner_tss,
            batched=True,
        )

    # Unset eval_at defaults to [1,2,3,4,5] => rejected under batched=True, falls back cleanly under batched='auto'
    with pytest.raises(flc.basic.FalcataError, match="eval_at"):
        flc.cv(
            {"device_type": "cuda", "objective": "lambdarank", "verbose": -1},
            ds,
            num_boost_round=3,
            nfold=3,
            batched=True,
        )
    res_auto = flc.cv(
        {"device_type": "cuda", "objective": "lambdarank", "verbose": -1},
        ds,
        num_boost_round=3,
        nfold=3,
        batched="auto",
    )
    for k in range(1, 6):
        assert f"valid ndcg@{k}-mean" in res_auto


@_skip_if_no_cuda
def test_batched_cuda_cv_fallback_for_langevin_and_model_shrink_rate():
    """batched='auto' falls back cleanly for langevin=True and model_shrink_rate > 0 instead of crashing."""
    rng = np.random.default_rng(704)
    X = rng.standard_normal((180, 6)).astype(np.float32)
    y = (X[:, 0] + rng.standard_normal(180) * 0.5).astype(np.float32)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "verbose": -1}).construct()
    for extra in ({"langevin": True, "diffusion_temperature": 100.0}, {"model_shrink_rate": 0.05}):
        params = {
            "device_type": "cuda",
            "objective": "regression",
            "quant_mode": "none",
            "num_leaves": 7,
            "verbose": -1,
            **extra,
        }
        res = flc.cv(params, ds, num_boost_round=4, nfold=3, stratified=False, batched="auto")
        assert len(res["valid l2-mean"]) == 4
        with pytest.raises(flc.basic.FalcataError, match="langevin|model_shrink_rate"):
            flc.cv(params, ds, num_boost_round=4, nfold=3, stratified=False, batched=True)

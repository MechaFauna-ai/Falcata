"""Tests for QuerySoftMax and YetiRank ranking objectives (CPU & CUDA parity, batched CV, serialization, validation)."""

import os

import numpy as np
import pytest

import falcata as flc

IS_CUDA = os.environ.get("TASK") == "cuda"
skip_unless_cuda = pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")


def _make_ranking_data(query_sizes, n_features=12, seed=42, continuous_labels=False, weights_w=None):
    rng = np.random.default_rng(seed)
    n = int(sum(query_sizes))
    X = rng.standard_normal((n, n_features)).astype(np.float32)
    w = weights_w if weights_w is not None else rng.standard_normal(n_features).astype(np.float32)
    signal = X @ w + 0.5 * np.sin(X[:, 0] * 1.5) - 0.3 * X[:, 1] * X[:, 2]
    y = np.zeros(n, dtype=np.float32)
    offset = 0
    for q in query_sizes:
        if q > 0:
            sq = signal[offset : offset + q]
            if continuous_labels:
                lo, hi = float(sq.min()), float(sq.max())
                y[offset : offset + q] = (sq - lo) / max(hi - lo, 1e-6) * 4.0
            else:
                qs = np.quantile(sq, [0.3, 0.55, 0.78, 0.92])
                y[offset : offset + q] = np.digitize(sq, qs).astype(np.float32)
        offset += q
    return X, y, np.asarray(query_sizes, dtype=np.int32), w


def _mean_ndcg_at_k(y_true, y_score, group, k=5):
    ndcgs = []
    offset = 0
    for q in group:
        yt = y_true[offset : offset + q]
        ys = y_score[offset : offset + q]
        offset += q
        if q <= 1 or np.all(yt == 0):
            continue
        order = np.argsort(-ys, kind="mergesort")[:k]
        ideal = np.argsort(-yt, kind="mergesort")[:k]
        disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
        dcg = float(np.sum((2.0 ** yt[order] - 1.0) * disc))
        idcg = float(np.sum((2.0 ** yt[ideal] - 1.0) * disc))
        if idcg > 0.0:
            ndcgs.append(dcg / idcg)
    return float(np.mean(ndcgs)) if ndcgs else 0.0


@pytest.mark.parametrize("objective", ["query_softmax", "querysmax", "listnet", "yetirank", "yeti_rank"])
def test_ranking_objectives_cpu_train_and_ndcg(objective):
    """QuerySoftMax and YetiRank train cleanly on CPU, improve NDCG@5, and round-trip text & FALB."""
    X_tr, y_tr, g_tr, w_true = _make_ranking_data([25] * 30, seed=101)
    X_va, y_va, g_va, _ = _make_ranking_data([25] * 15, seed=202, weights_w=w_true)
    dtr = flc.Dataset(X_tr, label=y_tr, group=g_tr)
    dva = flc.Dataset(X_va, label=y_va, group=g_va, reference=dtr)

    params = {
        "objective": objective,
        "device_type": "cpu",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "eval_at": [5],
        "seed": 7,
        "objective_seed": 11,
        "verbosity": -1,
    }
    if objective in ("query_softmax", "querysmax", "listnet"):
        params["query_softmax_beta"] = 1.5
    else:
        params["yetirank_permutations"] = 8
        params["yetirank_decay"] = 0.85
        params["sigmoid"] = 1.2

    evals = {}
    bst = flc.train(
        params,
        dtr,
        num_boost_round=25,
        valid_sets=[dva],
        callbacks=[flc.record_evaluation(evals)],
    )
    preds = bst.predict(X_va)
    assert np.all(np.isfinite(preds))
    ndcg_final = _mean_ndcg_at_k(y_va, preds, g_va, k=5)
    assert ndcg_final > 0.72, f"{objective} NDCG@5 too low: {ndcg_final:.4f}"
    # Default metric alias should resolve to ndcg@5.
    assert "ndcg@5" in evals["valid_0"]

    # Round-trip text and FALB binary.
    rt_txt = flc.Booster(model_str=bst.model_to_string())
    rt_bin = flc.Booster(model_bin=bst.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X_va), preds, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rt_bin.predict(X_va), preds, rtol=1e-10, atol=1e-10)


def test_query_softmax_continuous_labels_and_all_zero_queries():
    """QuerySoftMax accepts continuous non-negative labels, empty/singleton/all-zero queries, and weights."""
    query_sizes = [0, 1, 8, 12, 15, 20]
    X, y, g, _ = _make_ranking_data(query_sizes, seed=303, continuous_labels=True)
    # Force query 2 (8 items) to all-zero labels.
    y[1:9] = 0.0
    w = np.linspace(0.5, 2.0, len(y), dtype=np.float32)
    dtr = flc.Dataset(X, label=y, group=g, weight=w)
    bst = flc.train(
        {
            "objective": "query_softmax",
            "metric": "None",
            "device_type": "cpu",
            "query_softmax_beta": 0.75,
            "num_leaves": 7,
            "min_data_in_leaf": 2,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=10,
    )
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))


def test_ranking_objectives_validation_errors():
    """Invalid parameters and invalid labels raise FalcataError."""
    X, y, g, _ = _make_ranking_data([10, 10, 10], seed=404)

    # Negative label rejected by query_softmax.
    y_neg = y.copy()
    y_neg[3] = -0.5
    with pytest.raises(flc.basic.FalcataError, match="query_softmax"):
        flc.train(
            {"objective": "query_softmax", "metric": "None", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y_neg, group=g),
            num_boost_round=2,
        )

    # Missing query/group metadata rejected by both objectives.
    for obj in ("query_softmax", "yetirank"):
        with pytest.raises(flc.basic.FalcataError, match="query"):
            flc.train(
                {"objective": obj, "metric": "None", "device_type": "cpu", "verbosity": -1},
                flc.Dataset(X, label=y),
                num_boost_round=2,
            )

    # Invalid hyperparameters.
    for bad in [
        {"objective": "query_softmax", "query_softmax_beta": 0.0},
        {"objective": "query_softmax", "query_softmax_beta": -1.0},
        {"objective": "yetirank", "yetirank_permutations": 0},
        {"objective": "yetirank", "yetirank_decay": 0.0},
        {"objective": "yetirank", "yetirank_decay": 1.5},
    ]:
        p = {"device_type": "cpu", "verbosity": -1, **bad}
        with pytest.raises(flc.basic.FalcataError, match="> 0|<= 1|Check failed"):
            flc.train(p, flc.Dataset(X, label=y, group=g), num_boost_round=2)


@skip_unless_cuda
@pytest.mark.parametrize("objective", ["query_softmax", "yetirank"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_vs_cpu_training_parity(objective, weighted):
    """CUDA and CPU training for query_softmax and yetirank produce matching models & predictions."""
    query_sizes = [0, 1, 2, 17, 64, 100, 130]
    X, y, g, _ = _make_ranking_data(query_sizes, seed=505)
    w = np.linspace(0.5, 1.5, len(y), dtype=np.float32) if weighted else None

    base = {
        "objective": objective,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.08,
        "eval_at": [5],
        "seed": 19,
        "objective_seed": 23,
        "quant_mode": "none",
        "deterministic": True,
        "verbosity": -1,
    }
    if objective == "query_softmax":
        base["query_softmax_beta"] = 1.25
    else:
        base["yetirank_permutations"] = 6
        base["yetirank_decay"] = 0.85
        base["sigmoid"] = 1.1

    # Round-1 tight parity when continuous weights break exact integer-label split ties.
    if weighted:
        bst_cpu_1 = flc.train(
            {**base, "device_type": "cpu", "force_col_wise": True}, flc.Dataset(X, label=y, group=g, weight=w), 1
        )
        bst_gpu_1 = flc.train({**base, "device_type": "cuda"}, flc.Dataset(X, label=y, group=g, weight=w), 1)
        np.testing.assert_allclose(bst_gpu_1.predict(X), bst_cpu_1.predict(X), rtol=1e-4, atol=1e-4)

    # Multi-round training parity and bit-identical CUDA determinism.
    bst_cpu = flc.train(
        {**base, "device_type": "cpu", "force_col_wise": True}, flc.Dataset(X, label=y, group=g, weight=w), 12
    )
    bst_gpu1 = flc.train({**base, "device_type": "cuda"}, flc.Dataset(X, label=y, group=g, weight=w), 12)
    bst_gpu2 = flc.train({**base, "device_type": "cuda"}, flc.Dataset(X, label=y, group=g, weight=w), 12)

    p_cpu = bst_cpu.predict(X)
    p_gpu1 = bst_gpu1.predict(X)
    p_gpu2 = bst_gpu2.predict(X)

    # Bit-identical determinism across repeated CUDA runs.
    np.testing.assert_array_equal(p_gpu1, p_gpu2)
    # Close CPU <-> CUDA multi-round parity (correlation & NDCG).
    corr = float(np.corrcoef(p_gpu1, p_cpu)[0, 1])
    assert corr > 0.995, f"{objective} CPU/GPU correlation too low: {corr:.5f}"
    assert abs(_mean_ndcg_at_k(y, p_gpu1, g, k=5) - _mean_ndcg_at_k(y, p_cpu, g, k=5)) < 0.02


@skip_unless_cuda
@pytest.mark.parametrize("objective", ["query_softmax", "yetirank"])
@pytest.mark.parametrize("query_sizes", [[50, 80, 120], [1500, 400], [2600, 120]])
def test_cuda_large_query_tiers_and_quantized(objective, query_sizes):
    """Exercise all three CUDA query tiers (<=1024, 1025..2048, >2048) with fixedpoint quantization."""
    X, y, g, _ = _make_ranking_data(query_sizes, seed=606)
    params = {
        "objective": objective,
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "eval_at": [5],
        "seed": 31,
        "objective_seed": 37,
        "verbosity": -1,
    }
    if objective == "yetirank":
        params["yetirank_permutations"] = 4
    bst = flc.train(params, flc.Dataset(X, label=y, group=g), 10)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))
    assert _mean_ndcg_at_k(y, preds, g, k=5) > 0.55


@skip_unless_cuda
@pytest.mark.parametrize("objective", ["query_softmax", "yetirank"])
def test_cuda_batched_cv_and_ensemble(objective):
    """QuerySoftMax and YetiRank work end-to-end in batched GPU flc.cv() and flc.Ensemble."""
    X, y, g, _ = _make_ranking_data([20] * 25, seed=707)
    dtrain = flc.Dataset(X, label=y, group=g)
    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "eval_at": [5],
        "seed": 41,
        "objective_seed": 43,
        "verbosity": -1,
    }
    if objective == "yetirank":
        params["yetirank_permutations"] = 5

    res = flc.cv(
        params,
        dtrain,
        num_boost_round=15,
        nfold=5,
        batched=True,
        return_oof=True,
        return_cvbooster=True,
    )
    assert "valid ndcg@5-mean" in res
    assert len(res["valid ndcg@5-mean"]) == 15
    assert np.all(np.isfinite(res["oof_predictions"]))
    assert res["oof_predictions"].shape == (len(y),)
    assert res["valid ndcg@5-mean"][-1] > 0.65

    # Batched Ensemble with 3 diverse members.
    ens = flc.Ensemble(
        params=params,
        members=flc.Bags(k=3, rows=None, seeds="per_member", base_seed=55),
        overrides={"learning_rate": [0.05, 0.1, 0.15]},
        num_boost_round=10,
    )
    ens.fit(dtrain)
    ens_preds = ens.predict(X)
    assert ens_preds.shape == (len(y),)
    assert np.all(np.isfinite(ens_preds))

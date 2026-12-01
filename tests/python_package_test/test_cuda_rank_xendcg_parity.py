"""Correctness, determinism, and parity tests for CUDA RankXENDCG fused gradient kernels.

Covers:
1. All query-size dispatch tiers: Register<1> (max_q <= 1024, covering block_dim 32..1024),
   Register<2> (1025..2048), and GlobalMemory (> 2048), including mixed sizes with singleton
   and empty queries.
2. CUDAPhi fast integer path (labels 0..10, including -0.0) and pow() fallback path
   (negative, fractional, and > 10 labels, including 11 where libdevice pow differs by 1 ULP).
3. Multi-round (25 rounds) PRNG state progression across iterations, weighted and unweighted
   datasets, quantized and unquantized deterministic paths, and CUDA-vs-CPU parity.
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


def _train_model_and_preds(params, X, y, group, rounds, *, weight=None):
    ds = flc.Dataset(X, label=y, group=group, weight=weight, params=params)
    booster = flc.train(params, ds, num_boost_round=rounds)
    model_str = booster.model_to_string()
    # Exclude the trailing parameters: block so MD5 compares trees/splits only
    tree_section = model_str.split("\nparameters:\n", 1)[0]
    md5 = hashlib.md5(tree_section.encode()).hexdigest()
    preds = booster.predict(X)
    return md5, preds


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_q", [10, 50, 100, 200, 500, 1200, 2500])
def test_cuda_rank_xendcg_all_tiers_deterministic_multi_round(max_q):
    """Verify exact bit-for-bit determinism across all SMEM/register/global-memory tiers."""
    rng = np.random.default_rng(1000 + max_q)
    n_full = max(4, min(16, 4000 // max_q))
    group = [1, max_q, max(2, max_q // 3), 0, max_q] + [max_q] * (n_full - 2)
    n = sum(group)
    X = rng.standard_normal((n, 12)).astype(np.float32)
    signal = 0.6 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * X[:, 2] + 0.5 * rng.standard_normal(n)
    y = np.digitize(signal, np.quantile(signal, [0.2, 0.4, 0.6, 0.8])).astype(np.float32)

    params = {
        "device_type": "cuda",
        "objective": "rank_xendcg",
        "metric": "None",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 42,
        "objective_seed": 17,
        "verbosity": -1,
    }
    md5_1, preds_1 = _train_model_and_preds(params, X, y, group, rounds=25)
    md5_2, preds_2 = _train_model_and_preds(params, X, y, group, rounds=25)
    assert md5_1 == md5_2
    assert np.array_equal(preds_1, preds_2)
    assert np.all(np.isfinite(preds_1))

    # Changing objective_seed must perturb the fused per-query RNG stream and produce different trees & predictions
    params_other_seed = {**params, "objective_seed": 99}
    md5_other, preds_other = _train_model_and_preds(params_other_seed, X, y, group, rounds=25)
    assert md5_other != md5_1
    assert not np.array_equal(preds_other, preds_1)


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_q", [50, 1200, 2500])
def test_cuda_rank_xendcg_phi_edge_labels(max_q):
    """Exercise both CUDAPhi fast integer path (0..10, -0.0) and pow() fallback (negative, fractional, >10)."""
    rng = np.random.default_rng(5000 + max_q)
    group = [max_q] * 4
    n = sum(group)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    edge_labels = np.array(
        [-2.0, -0.5, -0.0, 0.0, 0.5, 1.25, 2.0, 3.75, 10.0, 11.0, 29.5, 30.0, 31.0, 35.5],
        dtype=np.float32,
    )
    y = rng.choice(edge_labels, size=n).astype(np.float32)
    params = {
        "device_type": "cuda",
        "objective": "rank_xendcg",
        "metric": "None",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.05,
        "deterministic": True,
        "seed": 99,
        "verbosity": -1,
    }
    md5_1, preds_1 = _train_model_and_preds(params, X, y, group, rounds=20)
    md5_2, preds_2 = _train_model_and_preds(params, X, y, group, rounds=20)
    assert md5_1 == md5_2
    assert np.array_equal(preds_1, preds_2)
    assert np.all(np.isfinite(preds_1))


@_REQUIRES_CUDA
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("quantized", [True, False])
def test_cuda_rank_xendcg_weighted_and_quantized_modes(weighted, quantized):
    """Verify deterministic multi-round RankXENDCG across weighted/unweighted and quantized/nonquant modes."""
    rng = np.random.default_rng(777)
    group = [100] * 24
    n = sum(group)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    signal = 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.4 * rng.standard_normal(n)
    y = np.digitize(signal, np.quantile(signal, [0.2, 0.4, 0.6, 0.8])).astype(np.float32)
    weight = rng.uniform(0.5, 2.5, size=n).astype(np.float32) if weighted else None
    cuda_plan = "auto" if quantized else "auto,nonquant_deterministic:on"

    params = {
        "device_type": "cuda",
        "objective": "rank_xendcg",
        "metric": "None",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "use_quantized_grad": quantized,
        "cuda_plan": cuda_plan,
        "deterministic": True,
        "seed": 13,
        "verbosity": -1,
    }
    md5_1, preds_1 = _train_model_and_preds(params, X, y, group, rounds=25, weight=weight)
    md5_2, preds_2 = _train_model_and_preds(params, X, y, group, rounds=25, weight=weight)
    assert md5_1 == md5_2
    assert np.array_equal(preds_1, preds_2)
    assert np.all(np.isfinite(preds_1))


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_q", [50, 1200, 2500])
def test_cuda_rank_xendcg_matches_cpu_ndcg(max_q):
    """Verify CUDA RankXENDCG reaches matching NDCG quality vs CPU RankXENDCG on all kernel paths."""
    rng = np.random.default_rng(3000 + max_q)
    n_queries = max(4, min(40, 6000 // max_q))
    group = [max_q] * n_queries
    n = sum(group)
    X = rng.standard_normal((n, 10)).astype(np.float32)
    signal = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2] + 0.4 * rng.standard_normal(n)
    y = np.digitize(signal, np.quantile(signal, [0.2, 0.4, 0.6, 0.8])).astype(np.float32)

    common = {
        "objective": "rank_xendcg",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 23,
        "objective_seed": 23,
        "verbosity": -1,
    }
    cpu_eval = {}
    cpu_params = {**common, "device_type": "cpu", "num_threads": 4}
    ds_cpu = flc.Dataset(X, label=y, group=group, params=cpu_params)
    flc.train(
        cpu_params,
        ds_cpu,
        num_boost_round=20,
        valid_sets=[ds_cpu],
        valid_names=["tr"],
        callbacks=[flc.record_evaluation(cpu_eval)],
    )

    cuda_eval = {}
    cuda_params = {
        **common,
        "device_type": "cuda",
        "use_quantized_grad": False,
        "cuda_plan": "auto,nonquant_deterministic:on",
    }
    ds_cuda = flc.Dataset(X, label=y, group=group, params=cuda_params)
    flc.train(
        cuda_params,
        ds_cuda,
        num_boost_round=20,
        valid_sets=[ds_cuda],
        valid_names=["tr"],
        callbacks=[flc.record_evaluation(cuda_eval)],
    )

    assert abs(cuda_eval["tr"]["ndcg@10"][-1] - cpu_eval["tr"]["ndcg@10"][-1]) < 1e-2

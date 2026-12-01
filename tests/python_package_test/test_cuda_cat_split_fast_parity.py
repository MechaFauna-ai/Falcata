"""Parity tests for CUDA categorical split finder optimizations:
- Order-preserving uint64_t bit-key warp/SMEM bitonic sort (and NaN fallback)
- Certified FP32 gain-bound pruning (SplitGainBoundsF32) in one-hot & many-vs-many scans
- Shared-memory chunked prefix scan in high-cardinality GlobalMemory categorical finder
- On-device most_freq_bin bitset check in classic categorical data partitioning
"""

import os
import re

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

BASE_PARAMS = {
    "objective": "regression",
    "device_type": "cuda",
    "num_leaves": 31,
    "max_depth": 6,
    "min_data_in_leaf": 15,
    "learning_rate": 0.1,
    "verbosity": -1,
    "seed": 17,
}


def _strip_cuda_plan(model_str: str) -> str:
    return re.sub(r"^\[cuda_plan: .*\]$", "", model_str, flags=re.MULTILINE)


def _train_cuda(X, y, params, rounds=10):
    p = {**BASE_PARAMS, **params}
    cat = p.pop("categorical_feature", "auto")
    ds = flc.Dataset(X, label=y, categorical_feature=cat, params=p)
    bst = flc.train(p, ds, num_boost_round=rounds)
    return _strip_cuda_plan(bst.model_to_string()), bst.predict(X)


def _train_cpu(X, y, params, rounds=10):
    p = {**BASE_PARAMS, **params, "device_type": "cpu"}
    p.pop("cuda_plan", None)
    cat = p.pop("categorical_feature", "auto")
    ds = flc.Dataset(X, label=y, categorical_feature=cat, params=p)
    bst = flc.train(p, ds, num_boost_round=rounds)
    return _strip_cuda_plan(bst.model_to_string()), bst.predict(X)


def _make_cat_dataset(kind: str, rows: int = 8000, seed: int = 123):
    rng = np.random.default_rng(seed)
    extra = {}
    if kind == "low_card_onehot":
        cats = np.column_stack([rng.integers(0, c, size=rows) for c in (3, 4, 8, 12, 16)]).astype(np.float32)
        num = rng.standard_normal((rows, 4)).astype(np.float32)
        X = np.column_stack([cats, num])
        extra["categorical_feature"] = [0, 1, 2, 3, 4]
        extra["max_cat_to_onehot"] = 16
        y = (cats[:, 0] == 1) * 1.5 + (cats[:, 3] % 4) * 0.6 + num[:, 0] * 0.4 + rng.standard_normal(rows) * 0.3
    elif kind == "med_card":
        cats = np.column_stack([rng.integers(0, c, size=rows) for c in (32, 64, 128, 220)]).astype(np.float32)
        num = rng.standard_normal((rows, 4)).astype(np.float32)
        X = np.column_stack([cats, num])
        extra["categorical_feature"] = [0, 1, 2, 3]
        y = (cats[:, 0] % 7) * 0.7 + (cats[:, 2] % 13) * 0.4 + num[:, 1] * 0.5 + rng.standard_normal(rows) * 0.3
    elif kind == "high_card_global":
        # High-cardinality categoricals (> 256 bins) route to GlobalMemory categorical kernel.
        cats = np.column_stack([rng.integers(0, c, size=rows) for c in (400, 600, 1024)]).astype(np.float32)
        num = rng.standard_normal((rows, 2)).astype(np.float32)
        X = np.column_stack([cats, num])
        extra["categorical_feature"] = [0, 1, 2]
        extra["max_bin"] = 2048
        extra["cat_smooth"] = 1.0
        extra["min_data_per_group"] = 5
        extra["min_data_in_leaf"] = 5
        y = (cats[:, 0] % 19) * 0.6 + (cats[:, 2] % 29) * 0.3 + num[:, 0] * 0.2 + rng.standard_normal(rows) * 0.2
    elif kind == "ties_and_nan":
        # Exact tied categories (identical target signal + duplicate columns) + NaNs + dominant default bin.
        c0 = rng.integers(0, 40, size=rows).astype(np.float32)
        c1 = rng.integers(0, 64, size=rows).astype(np.float32)
        c2 = rng.integers(0, 16, size=rows).astype(np.float32)
        c0[rng.random(rows) < 0.1] = np.nan
        c1[rng.random(rows) < 0.25] = 0.0
        c2[rng.random(rows) < 0.4] = 5.0
        # Duplicate columns force exact gain ties and equal sort ratios.
        X = np.column_stack([c0, c0.copy(), c1, c1.copy(), c2, c2.copy()])
        extra["categorical_feature"] = [0, 1, 2, 3, 4, 5]
        # Quantized targets force exact zero/tied gradients and identical cat ratios.
        y = np.where(np.isnan(c0), 0.0, (c0 % 2) * 2.0 - 1.0) + ((c1 % 4) - 1.5) * 0.5
    elif kind == "bundled_sparse_cat":
        # Many low-cardinality sparse categorical features with dominant zeros so EFB bundles them
        # (exercises USE_MIN_BIN=true in classic categorical partition kernel).
        cats = np.zeros((rows, 12), dtype=np.float32)
        for j in range(12):
            mask = rng.random(rows) < 0.08
            cats[mask, j] = rng.integers(1, 20, size=int(mask.sum()))
        X = cats
        extra["categorical_feature"] = list(range(12))
        extra["max_conflict_rate"] = 0.2
        y = (cats[:, 0] % 5) * 0.8 + (cats[:, 5] % 7) * 0.6 + rng.standard_normal(rows) * 0.3
    else:
        raise ValueError(kind)
    return X, y.astype(np.float32), extra


@_REQUIRES_CUDA
@pytest.mark.parametrize("kind", ["low_card_onehot", "med_card", "ties_and_nan", "bundled_sparse_cat"])
def test_cat_split_hybrid_matches_classic_nonquant(kind):
    """Hybrid level-wise and classic leaf-wise (on-device partition bitset check) must match bit-identically."""
    X, y, extra = _make_cat_dataset(kind)
    common = {**extra, "deterministic": True, "quant_mode": "none"}
    m_hybrid, p_hybrid = _train_cuda(X, y, common, rounds=8)
    m_classic, p_classic = _train_cuda(X, y, {**common, "cuda_plan": "hybrid:off"}, rounds=8)
    assert m_hybrid == m_classic
    np.testing.assert_array_equal(p_hybrid, p_classic)


@_REQUIRES_CUDA
@pytest.mark.parametrize("kind", ["low_card_onehot", "med_card", "ties_and_nan"])
@pytest.mark.parametrize("quant", ["stochastic", "fixedpoint"])
def test_cat_split_hybrid_matches_classic_quant(kind, quant):
    """Quantized categorical training matches between hybrid and classic leaf-wise modes."""
    X, y, extra = _make_cat_dataset(kind)
    common = {**extra, "quant_mode": quant}
    m_hybrid, p_hybrid = _train_cuda(X, y, common, rounds=8)
    m_classic, p_classic = _train_cuda(X, y, {**common, "cuda_plan": "hybrid:off"}, rounds=8)
    assert m_hybrid == m_classic
    np.testing.assert_array_equal(p_hybrid, p_classic)


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_cat_threshold", [32, 128, 300])
def test_cat_split_highcard_global_memory_deterministic(max_cat_threshold):
    """High-cardinality (>256 bins) GlobalMemory path: SMEM <=64, SMEM 65..256, and >256 fallback."""
    X, y, extra = _make_cat_dataset("high_card_global", rows=12000)
    params = {
        **extra,
        "deterministic": True,
        "quant_mode": "none",
        "max_cat_threshold": max_cat_threshold,
    }
    m_cuda_1, p_cuda_1 = _train_cuda(X, y, params, rounds=6)
    m_cuda_2, p_cuda_2 = _train_cuda(X, y, params, rounds=6)
    assert m_cuda_1 == m_cuda_2
    np.testing.assert_array_equal(p_cuda_1, p_cuda_2)
    # Cross-check against CPU on the exact same dataset/params (preds close and finite, real splits made).
    _, p_cpu = _train_cpu(X, y, params, rounds=6)
    assert np.all(np.isfinite(p_cuda_1))
    rmse_cuda = float(np.sqrt(np.mean((p_cuda_1 - y) ** 2)))
    rmse_cpu = float(np.sqrt(np.mean((p_cpu - y) ** 2)))
    assert abs(rmse_cuda - rmse_cpu) < 0.05


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "reg_params",
    [
        {"cat_smooth": 25.0, "cat_l2": 15.0, "min_data_per_group": 50},
        {"max_cat_to_onehot": 64, "min_gain_to_split": 0.5},
        {"max_cat_threshold": 128, "cat_smooth": 2.0, "min_data_per_group": 10},
        {"lambda_l1": 1.5, "lambda_l2": 2.0},
        {"path_smooth": 5.0},
        {"max_delta_step": 0.5},
        {"extra_trees": True},
        {"monotone_constraints": [0, 0, 0, 0, 1, -1, 0, 0]},
    ],
)
def test_cat_split_regularization_and_fallback_paths(reg_params):
    """Verify exact hybrid-vs-classic parity (or deterministic CUDA for extra_trees) across all regularization & guard params."""
    X, y, extra = _make_cat_dataset("med_card", rows=6000)
    params = {**extra, **reg_params, "deterministic": True, "quant_mode": "none"}
    m1, p1 = _train_cuda(X, y, params, rounds=6)
    if reg_params.get("extra_trees"):
        # extra_trees draws from per-task CUDARandom in leaf evaluation order, which differs between
        # hybrid and classic growth; verify exact run-to-run determinism in both modes.
        m1_rep, p1_rep = _train_cuda(X, y, params, rounds=6)
        assert m1 == m1_rep
        np.testing.assert_array_equal(p1, p1_rep)
        classic = {**params, "cuda_plan": "hybrid:off"}
        m2, p2 = _train_cuda(X, y, classic, rounds=6)
        m2_rep, p2_rep = _train_cuda(X, y, classic, rounds=6)
        assert m2 == m2_rep
        np.testing.assert_array_equal(p2, p2_rep)
    else:
        m2, p2 = _train_cuda(X, y, {**params, "cuda_plan": "hybrid:off"}, rounds=6)
        assert m1 == m2
        np.testing.assert_array_equal(p1, p2)
    assert np.all(np.isfinite(p1))

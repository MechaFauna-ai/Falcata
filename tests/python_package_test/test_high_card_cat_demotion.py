# coding: utf-8
"""Tests for native C++ max_cat_bins top-K categorical bin capping and CUDA VRAM budgeting (#901)."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _has_categorical_split_on_feature(tree_dict: dict, feature: int) -> bool:
    if "decision_type" in tree_dict:
        if tree_dict["decision_type"] == "==" and tree_dict.get("split_feature") == feature:
            return True
        return _has_categorical_split_on_feature(tree_dict["left_child"], feature) or _has_categorical_split_on_feature(
            tree_dict["right_child"], feature
        )
    return False


def test_dataset_max_cat_bins_caps_high_cardinality_as_native_categorical():
    """C++ BinMapper::FindBin caps high-cardinality categoricals to <= max_cat_bins native categorical bins."""
    rng = np.random.default_rng(901)
    n = 2000
    # Skewed frequencies so top-K categories are clearly distinguishable from rare tail categories.
    hi_top = rng.integers(0, 40, size=n // 2)
    hi_tail = rng.integers(40, 600, size=n - n // 2)
    hi = np.concatenate([hi_top, hi_tail]).astype(np.float32)
    rng.shuffle(hi)
    lo = rng.integers(0, 20, size=n).astype(np.float32)
    x_num = rng.standard_normal(n).astype(np.float32)
    # Non-monotone parity signal on top categories so Fisher categorical splits dominate.
    y = (((hi < 40) & (hi.astype(np.int32) % 2 == 0)).astype(np.float32) + 0.3 * x_num > 0.3).astype(np.float32)

    X = np.column_stack([hi, lo, x_num])
    ds_no_cap = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 0, "device_type": "cpu"},
    ).construct()
    ds_capped_255 = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 255, "device_type": "cpu"},
    ).construct()
    ds_capped_256 = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 256, "device_type": "cpu"},
    ).construct()
    ds_small_cap = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 32, "device_type": "cpu"},
    ).construct()
    ds_cap2 = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 2, "device_type": "cpu"},
    ).construct()
    ds_cap1 = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 1, "device_type": "cpu"},
    ).construct()

    assert ds_no_cap.feature_num_bin(0) > 256
    assert ds_capped_255.feature_num_bin(0) == 255
    assert ds_capped_256.feature_num_bin(0) == 256
    assert ds_small_cap.feature_num_bin(0) == 32
    assert ds_cap2.feature_num_bin(0) == 2
    assert ds_cap1.feature_num_bin(0) == 0  # trivial feature filtered
    # Low-cardinality column remains an exact categorical feature untouched when cap >= card + 1.
    assert ds_capped_255.feature_num_bin(1) == ds_no_cap.feature_num_bin(1)

    with pytest.raises(flc.basic.FalcataError, match="max_cat_bins"):
        flc.train({"objective": "binary", "max_cat_bins": 128, "verbose": -1}, ds_capped_255, num_boost_round=1)

    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "device_type": "cpu", "verbose": -1},
        ds_capped_255,
        num_boost_round=10,
    )
    # Column 0 specifically must retain native categorical splits (decision_type == "==" on split_feature == 0).
    dump = bst.dump_model()
    assert any(_has_categorical_split_on_feature(t["tree_structure"], 0) for t in dump["tree_info"])
    preds = bst.predict(X[:50])
    assert preds.shape == (50,)
    assert np.all(np.isfinite(preds))


def test_max_cat_bins_sparse_high_id_fallback_and_nan_missing_modes():
    """Huge sparse raw integer IDs fall back safely to numerical bins, and NaNs never steal top-K slots."""
    rng = np.random.default_rng(1039)
    n = 600
    # 1. Sparse high-ID raw integer column (IDs up to 1e7) must fall back to numerical bins (no giant bitset).
    sparse_ids = np.where(rng.random(n) < 0.5, 10_000_000.0, rng.integers(1, 500, size=n).astype(np.float64))
    x_num = rng.standard_normal(n)
    y = ((sparse_ids > 1_000_000.0) | (x_num > 0.5)).astype(np.float32)
    X_sp = np.column_stack([sparse_ids, x_num])
    ds_sp = flc.Dataset(
        X_sp,
        label=y,
        categorical_feature=[0],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 255, "device_type": "cpu"},
    ).construct()
    assert ds_sp.feature_num_bin(0) <= 255
    bst_sp = flc.train({"objective": "binary", "num_leaves": 7, "device_type": "cpu", "verbose": -1}, ds_sp, 5)
    # Must NOT produce a 10M-bit categorical split.
    assert not any(_has_categorical_split_on_feature(t["tree_structure"], 0) for t in bst_sp.dump_model()["tree_info"])
    assert len(bst_sp.model_to_string()) < 100_000

    # 2. NaNs with use_missing=False or zero_as_missing=True must not steal a top-K slot as phantom category 0.
    cat_nan = np.array([7.0] * 80 + [8.0] * 60 + [9.0] * 40 + [np.nan] * 150, dtype=np.float32)
    y_nan = np.array([1.0] * 80 + [0.0] * 60 + [0.0] * 40 + [0.0] * 150, dtype=np.float32)
    for extra in ({"use_missing": False}, {"zero_as_missing": True}):
        ds_nan = flc.Dataset(
            cat_nan.reshape(-1, 1),
            label=y_nan,
            categorical_feature=[0],
            params={
                "max_bin": 255,
                "min_data_in_bin": 1,
                "min_data_in_leaf": 10,
                "max_cat_bins": 2,
                "device_type": "cpu",
                **extra,
            },
        ).construct()
        assert ds_nan.feature_num_bin(0) == 2
        bst_nan = flc.train(
            {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 10, "device_type": "cpu", "verbose": -1},
            ds_nan,
            5,
        )
        # Category 7 must be retained and separated from {8, 9, NaN}.
        assert any(_has_categorical_split_on_feature(t["tree_structure"], 0) for t in bst_nan.dump_model()["tree_info"])
        p7 = float(bst_nan.predict(np.array([[7.0]], dtype=np.float32))[0])
        p8 = float(bst_nan.predict(np.array([[8.0]], dtype=np.float32))[0])
        assert p7 > p8 + 0.1


@cuda_only
def test_max_cat_bins_cpu_cuda_parity_quantized_and_oblivious():
    """Top-K categorical bin capping matches across CPU/CUDA prediction, quantized CUDA, oblivious, and serialization."""
    rng = np.random.default_rng(1037)
    n = 2000
    hi_top = rng.integers(0, 40, size=n // 2)
    hi_tail = rng.integers(40, 700, size=n - n // 2)
    hi = np.concatenate([hi_top, hi_tail]).astype(np.float32)
    rng.shuffle(hi)
    hi[::17] = np.nan
    x_num = rng.standard_normal((n, 2)).astype(np.float32)
    X = np.column_stack([hi, x_num])
    hi_int = np.nan_to_num(hi, nan=-1).astype(np.int32)
    y = (((hi_int >= 0) & (hi_int < 40) & (hi_int % 2 == 0)).astype(np.float32) + 0.3 * x_num[:, 0] > 0.3).astype(
        np.float32
    )

    ds_cuda = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 255, "device_type": "cuda"},
    ).construct()
    assert ds_cuda.feature_num_bin(0) == 255
    for extra in (
        {"quant_mode": "none"},
        {"quant_mode": "fixedpoint"},
        {"tree_growth": "oblivious", "max_depth": 4},
    ):
        bst = flc.train(
            {"objective": "binary", "num_leaves": 15, "device_type": "cuda", "verbose": -1, **extra},
            ds_cuda,
            num_boost_round=15,
        )
        dump = bst.dump_model()
        assert any(_has_categorical_split_on_feature(t["tree_structure"], 0) for t in dump["tree_info"])
        p_cpu = bst.predict(X[:100], device="cpu")
        p_gpu = bst.predict(X[:100], device="cuda", deterministic=True)
        np.testing.assert_allclose(p_cpu, p_gpu, rtol=1e-6, atol=1e-6)
        bst_rt = flc.Booster(model_str=bst.model_to_string())
        np.testing.assert_allclose(bst_rt.predict(X[:100], device="cpu"), p_cpu, rtol=1e-6, atol=1e-6)


@cuda_only
def test_diverse_ensemble_unordered_high_card_cuda_parity():
    """Unordered pandas high-card categoricals use C++ max_cat_bins with exact Booster & compress parity."""
    rng = np.random.default_rng(2026)
    n_tr, n_te = 1200, 300
    n_tot = n_tr + n_te
    hi_ids = rng.integers(0, 600, size=n_tot)
    lo_ids = rng.integers(0, 24, size=n_tot)
    hi_effect = rng.normal(0.0, 1.2, size=600)
    lo_effect = rng.normal(0.0, 0.8, size=24)
    x_num = rng.standard_normal((n_tot, 4)).astype(np.float32)
    z = hi_effect[hi_ids] + lo_effect[lo_ids] + 0.7 * x_num[:, 0] - 0.5 * x_num[:, 1]
    y = (z + 0.5 * rng.standard_normal(n_tot) > 0.0).astype(np.float32)

    df = pd.DataFrame(
        {
            "hi_cat": pd.Categorical([f"h_{v}" for v in hi_ids], ordered=False),
            "lo_cat": pd.Categorical([f"l_{v}" for v in lo_ids], ordered=False),
            "x0": x_num[:, 0],
            "x1": x_num[:, 1],
            "x2": x_num[:, 2],
            "x3": x_num[:, 3],
        }
    )
    X_tr, X_te = df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)
    y_tr = y[:n_tr]

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        device_type="cuda",
        cat_ctr="auto",
        cat_high_card_threshold=255,
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    p_ens = ens.predict(X_te)
    bst = ens.to_booster()
    p_bst = bst.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    np.testing.assert_allclose(p_ens, p_bst, rtol=1e-6, atol=1e-6)

    comp = ens.compress("auto", X_sample=X_tr)
    p_comp = comp.predict(X_te)
    np.testing.assert_allclose(p_comp, p_ens, rtol=1e-5, atol=1e-5)

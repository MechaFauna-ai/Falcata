"""Comprehensive tests for native Apple Silicon Metal oblivious (symmetric) trees."""

from __future__ import annotations

import ctypes
import hashlib
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _c_str, _has_metal_predictor
from falcata.diverse_ensemble import DiverseEnsemble, ModelSpec
from falcata.ensemble import Bags, Ensemble
from falcata.imbalance import Subsample

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _assert_tree_is_oblivious(tree_structure: dict[str, Any], expected_max_depth: int | None = None) -> int:
    """Verify every internal node at depth d shares the identical split condition and all leaves share depth D."""
    if "leaf_value" in tree_structure:
        return 0
    level_nodes = [tree_structure]
    depth = 0
    while level_nodes:
        if all("leaf_value" in n for n in level_nodes):
            break
        assert all("split_feature" in n for n in level_nodes), f"Mixed leaf and internal nodes at depth {depth}"
        ref = level_nodes[0]
        ref_key = (
            ref["split_feature"],
            ref["decision_type"],
            ref["threshold"],
            ref.get("default_left", True),
        )
        next_level = []
        for node in level_nodes:
            key = (
                node["split_feature"],
                node["decision_type"],
                node["threshold"],
                node.get("default_left", True),
            )
            assert key == ref_key, f"Depth {depth} mismatch: {key} != {ref_key}"
            next_level.append(node["left_child"])
            next_level.append(node["right_child"])
        level_nodes = next_level
        depth += 1
    assert len(level_nodes) == (1 << depth)
    if expected_max_depth is not None:
        assert depth <= expected_max_depth
    return depth


def _make_regression(n: int = 2000, p: int = 16, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (
        2.0 * np.sin(X[:, 0] * 1.5)
        + 1.5 * X[:, 1] * X[:, 2]
        - 1.2 * X[:, 3]
        + 0.8 * (X[:, 4] > 0.2).astype(np.float32) * X[:, 5]
        + rng.normal(scale=0.25, size=n)
    ).astype(np.float32)
    return X, y


def _make_binary(n: int = 2000, p: int = 16, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] * X[:, 2] + 0.9 * np.sin(X[:, 3]) - 0.5 * X[:, 4]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


@pytest.mark.parametrize("depth", [1, 3, 6, 8, 10])
def test_metal_oblivious_structure_and_accuracy(depth: int) -> None:
    """Metal oblivious trees preserve exact symmetric structure across depths 1..10."""
    n = 3000 if depth <= 8 else 6000
    X, y = _make_regression(n=n, p=14, seed=10 + depth)
    params = {
        "objective": "regression",
        "device_type": "metal",
        "tree_growth": "oblivious",
        "max_depth": depth,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=12)
    dump = bst.dump_model()
    assert len(dump["tree_info"]) == 12
    for info in dump["tree_info"]:
        d = _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=depth)
        assert d >= 1
    preds = bst.predict(X, device="cpu")
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    assert rmse < float(np.std(y)) * 0.85


def test_metal_oblivious_cpu_parity_regression_binary_multiclass() -> None:
    """Tight CPU vs Metal oblivious parity across regression, binary, and multiclass."""
    Xr, yr = _make_regression(n=1800, p=12, seed=101)
    Xb, yb = _make_binary(n=1800, p=12, seed=202)

    for obj, X, y in [("regression", Xr, yr), ("binary", Xb, yb)]:
        base = {
            "objective": obj,
            "tree_growth": "oblivious",
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "lambda_l2": 1.0,
            "verbose": -1,
            "seed": 42,
        }
        m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=20)
        m_met = flc.train({**base, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=20)
        p_cpu = m_cpu.predict(X, device="cpu")
        p_met = m_met.predict(X, device="cpu")
        corr = float(np.corrcoef(p_cpu, p_met)[0, 1])
        min_corr = 0.9995 if obj == "regression" else 0.994
        assert corr > min_corr, f"CPU/Metal oblivious parity corr too low for {obj}: {corr}"
        if obj == "regression":
            assert float(np.max(np.abs(p_cpu - p_met))) < 2e-2
        else:
            assert float(np.mean(np.abs(p_cpu - p_met))) < 0.02

        # Exact bit parity between MetalPredictor and CPU predictor on Metal-trained oblivious model.
        p_mp = m_met.predict(X, device="metal", deterministic=True)
        np.testing.assert_array_equal(p_mp, p_met)

    # Multiclass parity
    rng = np.random.default_rng(303)
    Xmc = rng.normal(size=(1600, 10)).astype(np.float32)
    logits = np.column_stack(
        [
            1.2 * Xmc[:, 0] - 0.8 * Xmc[:, 1],
            -1.0 * Xmc[:, 0] + 1.1 * Xmc[:, 2],
            0.9 * Xmc[:, 1] + 0.9 * Xmc[:, 3],
            -0.7 * Xmc[:, 2] - 0.8 * Xmc[:, 3],
        ]
    )
    ymc = np.argmax(logits + rng.normal(scale=0.25, size=logits.shape), axis=1).astype(np.float32)
    mc_base = {
        "objective": "multiclass",
        "num_class": 4,
        "tree_growth": "oblivious",
        "max_depth": 4,
        "learning_rate": 0.12,
        "min_data_in_leaf": 12,
        "verbose": -1,
        "seed": 17,
    }
    mc_cpu = flc.train({**mc_base, "device_type": "cpu"}, flc.Dataset(Xmc, label=ymc), num_boost_round=15)
    mc_met = flc.train({**mc_base, "device_type": "metal"}, flc.Dataset(Xmc, label=ymc), num_boost_round=15)
    for info in mc_met.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=4)
    pm_cpu = mc_cpu.predict(Xmc, device="cpu")
    pm_met = mc_met.predict(Xmc, device="cpu")
    acc_cpu = float(np.mean(np.argmax(pm_cpu, axis=1) == ymc))
    acc_met = float(np.mean(np.argmax(pm_met, axis=1) == ymc))
    assert abs(acc_met - acc_cpu) < 0.03
    assert acc_met > 0.78
    np.testing.assert_array_equal(mc_met.predict(Xmc, device="metal", deterministic=True), pm_met)


@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
@pytest.mark.parametrize("renew_leaf", [False, True])
def test_metal_oblivious_determinism_and_quant_modes(quant_mode: str, renew_leaf: bool) -> None:
    """100% run-to-run MD5 determinism across all quant_modes and quant_train_renew_leaf."""
    if quant_mode == "none" and renew_leaf:
        pytest.skip("quant_train_renew_leaf only applies to quantized training")
    X, y = _make_regression(n=1500, p=14, seed=77)
    params: dict[str, Any] = {
        "objective": "regression",
        "device_type": "metal",
        "tree_growth": "oblivious",
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "quant_mode": quant_mode,
        "num_grad_quant_bins": 32,
        "quant_train_renew_leaf": renew_leaf,
        "seed": 99,
        "deterministic": True,
        "verbose": -1,
    }
    m1 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=25)
    m2 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=25)
    s1 = m1.model_to_string().encode("utf-8")
    s2 = m2.model_to_string().encode("utf-8")
    assert hashlib.md5(s1).hexdigest() == hashlib.md5(s2).hexdigest()
    p1 = m1.predict(X, device="cpu")
    rmse = float(np.sqrt(np.mean((p1 - y) ** 2)))
    assert rmse < float(np.std(y)) * 0.60
    m_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=25)
    rmse_cpu = float(np.sqrt(np.mean((m_cpu.predict(X, device="cpu") - y) ** 2)))
    assert abs(rmse - rmse_cpu) < 0.08


def test_metal_oblivious_missing_nan_zero_and_binary_feature() -> None:
    """Exact handling of NaNs, zero_as_missing, and 2-bin features with missing values."""
    rng = np.random.default_rng(123)
    n = 1800
    X = rng.normal(size=(n, 10)).astype(np.float32)
    X[rng.uniform(size=n) < 0.2, 0] = np.nan
    X[rng.uniform(size=n) < 0.15, 1] = np.nan
    # 2-bin feature with NaNs (tests num_bin == 2 with MissingType::NaN)
    X[:, 2] = np.where(rng.uniform(size=n) < 0.3, np.nan, 1.0).astype(np.float32)
    # Sparse zero-heavy columns
    X[rng.uniform(size=n) < 0.6, 3] = 0.0
    X[rng.uniform(size=n) < 0.5, 4] = 0.0
    y = (
        1.5 * np.nan_to_num(X[:, 0], nan=2.0)
        - 1.0 * np.nan_to_num(X[:, 1], nan=-1.5)
        + 0.9 * np.isnan(X[:, 2]).astype(np.float32)
        + 1.1 * X[:, 3]
        + rng.normal(scale=0.2, size=n)
    ).astype(np.float32)

    for zam in (False, True):
        base = {
            "objective": "regression",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "zero_as_missing": zam,
            "verbose": -1,
            "seed": 7,
        }
        m_cpu = flc.train(
            {**base, "device_type": "cpu"},
            flc.Dataset(X, label=y, params={"zero_as_missing": zam}),
            num_boost_round=18,
        )
        m_met = flc.train(
            {**base, "device_type": "metal"},
            flc.Dataset(X, label=y, params={"zero_as_missing": zam}),
            num_boost_round=18,
        )
        for info in m_met.dump_model()["tree_info"]:
            _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=5)
        p_cpu = m_cpu.predict(X, device="cpu")
        p_met = m_met.predict(X, device="cpu")
        assert float(np.corrcoef(p_cpu, p_met)[0, 1]) > 0.999


def test_metal_oblivious_categoricals_and_wide_bins() -> None:
    """Categoricals (onehot, Fisher sort, cat_random_search, missing) and wide features (>256 bins)."""
    rng = np.random.default_rng(456)
    n = 2000
    X = rng.normal(size=(n, 10)).astype(np.float32)
    c_low = rng.integers(0, 4, size=n).astype(np.float32)
    c_high = rng.integers(0, 16, size=n).astype(np.float32)
    c_high[rng.uniform(size=n) < 0.08] = np.nan
    X[:, 8] = c_low
    X[:, 9] = c_high
    y = (
        1.2 * X[:, 0]
        - 0.9 * X[:, 1]
        + 1.4 * (c_low == 2).astype(np.float32)
        - 1.1 * np.isin(c_high, [1, 3, 5, 7]).astype(np.float32)
        + 0.8 * np.isnan(c_high).astype(np.float32)
        + rng.normal(scale=0.25, size=n)
    ).astype(np.float32)

    for cat_rand, max_bin in [(0, 255), (8, 255), (0, 511)]:
        base = {
            "objective": "regression",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "max_cat_to_onehot": 4,
            "cat_smooth": 5.0,
            "cat_l2": 2.0,
            "cat_random_search": cat_rand,
            "max_bin": max_bin,
            "verbose": -1,
            "seed": 19,
        }
        ds_cpu = flc.Dataset(X, label=y, categorical_feature=[8, 9], params={"max_bin": max_bin})
        ds_met = flc.Dataset(X, label=y, categorical_feature=[8, 9], params={"max_bin": max_bin})
        m_cpu = flc.train({**base, "device_type": "cpu"}, ds_cpu, num_boost_round=16)
        m_met = flc.train({**base, "device_type": "metal"}, ds_met, num_boost_round=16)
        for info in m_met.dump_model()["tree_info"]:
            _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=5)
        p_cpu = m_cpu.predict(X, device="cpu")
        p_met = m_met.predict(X, device="cpu")
        assert float(np.corrcoef(p_cpu, p_met)[0, 1]) > 0.998
        np.testing.assert_array_equal(m_met.predict(X, device="metal", deterministic=True), p_met)


def test_metal_oblivious_regularization_subsampling_extra_trees_cegb() -> None:
    """Test L1/L2/path_smooth/max_delta_step, feature_fraction_bynode, bagging, extra_trees, and CEGB."""
    X, y = _make_regression(n=1600, p=12, seed=88)
    params = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "extra_trees": True,
        "lambda_l1": 0.5,
        "lambda_l2": 2.0,
        "path_smooth": 2.0,
        "max_delta_step": 1.5,
        "min_gain_to_split": 0.05,
        "feature_fraction": 0.75,
        "feature_fraction_bynode": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 31,
    }
    m_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=15)
    m_met = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=15)
    for info in m_met.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=5)
    p_cpu = m_cpu.predict(X, device="cpu")
    p_met = m_met.predict(X, device="cpu")
    assert float(np.corrcoef(p_cpu, p_met)[0, 1]) > 0.998

    # CEGB split + coupled feature penalties parity vs CPU
    coupled = [0.0, 50.0, 0.0, 25.0] + [0.0] * 8
    cegb_params = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "cegb_tradeoff": 1.0,
        "cegb_penalty_split": 0.01,
        "cegb_penalty_feature_coupled": coupled,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "verbose": -1,
        "seed": 5,
    }
    c_cpu = flc.train({**cegb_params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=12)
    c_met = flc.train({**cegb_params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=12)
    pc_cpu = c_cpu.predict(X, device="cpu")
    pc_met = c_met.predict(X, device="cpu")
    assert float(np.corrcoef(pc_cpu, pc_met)[0, 1]) > 0.999


def test_metal_oblivious_renew_objectives_rf_breiman_refit_and_int64() -> None:
    """Test RenewTreeOutput (L1/Huber), RF + Breiman binary, refit, and int64 outlier-gradient path."""
    Xr, yr = _make_regression(n=1400, p=10, seed=61)
    Xb, yb = _make_binary(n=1400, p=10, seed=62)

    # 1. RenewTreeOutput objectives (regression_l1, huber) with bagging
    for obj in ("regression_l1", "huber"):
        base = {
            "objective": obj,
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "min_data_in_leaf": 10,
            "verbose": -1,
            "seed": 11,
        }
        m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(Xr, label=yr), num_boost_round=12)
        m_met = flc.train({**base, "device_type": "metal"}, flc.Dataset(Xr, label=yr), num_boost_round=12)
        p_cpu = m_cpu.predict(Xr, device="cpu")
        p_met = m_met.predict(Xr, device="cpu")
        assert np.all(np.isfinite(p_met))
        assert float(np.corrcoef(p_cpu, p_met)[0, 1]) > 0.98

    # 2. Random Forest (regression & Breiman binary)
    rf_reg = flc.train(
        {
            "boosting_type": "rf",
            "objective": "regression",
            "device_type": "metal",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "verbose": -1,
            "seed": 7,
        },
        flc.Dataset(Xr, label=yr),
        num_boost_round=10,
    )
    for info in rf_reg.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=5)
    assert float(np.sqrt(np.mean((rf_reg.predict(Xr, device="cpu") - yr) ** 2))) < float(np.std(yr)) * 0.8

    rf_bin = flc.train(
        {
            "boosting_type": "rf",
            "objective": "binary",
            "device_type": "metal",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "rf_breiman_leaves": True,
            "verbose": -1,
            "seed": 9,
        },
        flc.Dataset(Xb, label=yb),
        num_boost_round=10,
    )
    pb = rf_bin.predict(Xb, device="cpu")
    assert np.all((pb >= 0.0) & (pb <= 1.0))
    assert float(np.mean((pb > 0.5) == yb)) > 0.72

    # 3. refit() (FitByExistingTree)
    refitted = rf_reg.refit(Xr, yr)
    assert np.all(np.isfinite(refitted.predict(Xr, device="cpu")))

    # 4. Extreme outlier target -> forces Metal int64 histogram path (use_i32_hist_ == false)
    y_out = yr.copy()
    y_out[0] = 1e6
    m_i64_cpu = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
            "seed": 3,
        },
        flc.Dataset(Xr, label=y_out),
        num_boost_round=8,
    )
    m_i64_met = flc.train(
        {
            "objective": "regression",
            "device_type": "metal",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
            "seed": 3,
        },
        flc.Dataset(Xr, label=y_out),
        num_boost_round=8,
    )
    p_i64_cpu = m_i64_cpu.predict(Xr, device="cpu")
    p_i64_met = m_i64_met.predict(Xr, device="cpu")
    assert float(np.corrcoef(p_i64_cpu, p_i64_met)[0, 1]) > 0.999


def test_metal_oblivious_predictor_shap_serialization_and_ensemble_routing() -> None:
    """Verify MetalPredictor, TreeSHAP, FALB/text serialization, and Ensemble/DiverseEnsemble Metal routing."""
    X, y = _make_regression(n=1000, p=10, seed=99)
    bst = flc.train(
        {
            "objective": "regression",
            "device_type": "metal",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
            "seed": 42,
        },
        flc.Dataset(X, label=y),
        num_boost_round=12,
    )
    p_cpu = bst.predict(X, device="cpu")
    p_met = bst.predict(X, device="metal", deterministic=True)
    np.testing.assert_array_equal(p_met, p_cpu)

    leaf_cpu = bst.predict(X, pred_leaf=True, device="cpu")
    leaf_met = bst.predict(X, pred_leaf=True, device="metal", deterministic=True)
    np.testing.assert_array_equal(leaf_met, leaf_cpu)

    shap_cpu = bst.predict(X[:100], pred_contrib=True, device="cpu")
    shap_met = bst.predict(X[:100], pred_contrib=True, device="metal", deterministic=True)
    np.testing.assert_allclose(shap_met, shap_cpu, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(shap_met.sum(axis=1), p_cpu[:100], atol=1e-5, rtol=1e-5)

    # Serialization round-trip (text + FALB)
    with tempfile.TemporaryDirectory() as tmp:
        txt_path = Path(tmp) / "obliv.txt"
        falb_path = Path(tmp) / "obliv.falb"
        bst.save_model(str(txt_path))
        bst.save_model(str(falb_path))
        b_txt = flc.Booster(model_file=str(txt_path))
        b_falb = flc.Booster(model_file=str(falb_path))
        np.testing.assert_allclose(b_txt.predict(X, device="cpu"), p_cpu, atol=1e-6)
        np.testing.assert_allclose(b_falb.predict(X, device="cpu"), p_cpu, atol=1e-6)

    # FLC_EnsembleResolveSpecDevice keeps oblivious specs on Metal
    out_len = ctypes.c_int64(0)
    for spec_str in ("tree_growth=oblivious max_depth=6", "growing_strategy=symmetric max_depth=8"):
        assert (
            _LIB.FLC_EnsembleResolveSpecDevice(_c_str("metal"), _c_str(spec_str), 0, ctypes.byref(out_len), None) == 0
        )
        buf = ctypes.create_string_buffer(out_len.value)
        assert (
            _LIB.FLC_EnsembleResolveSpecDevice(
                _c_str("metal"), _c_str(spec_str), out_len.value, ctypes.byref(out_len), buf
            )
            == 0
        )
        assert buf.value.decode("utf-8") == "metal"

    # Ensemble and DiverseEnsemble with oblivious specs on Metal
    ens = Ensemble(
        params={
            "objective": "regression",
            "device_type": "metal",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        members=Bags(k=3, rows=Subsample(0.85), base_seed=7),
        num_boost_round=12,
    ).fit(X[:800], y[:800])
    pe_cpu = ens.predict(X[800:], device="cpu")
    pe_met = ens.predict(X[800:], device="metal", deterministic=True)
    np.testing.assert_array_equal(pe_met, pe_cpu)

    de = DiverseEnsemble(
        task="regression",
        specs=[
            ModelSpec(name="obliv_d4", params={"tree_growth": "oblivious", "max_depth": 4, "num_leaves": 16}),
            ModelSpec(name="leaf_15", params={"tree_growth": "leaf_wise", "num_leaves": 15}),
        ],
        device_type="metal",
        nfold=3,
        num_boost_round=12,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        seed=13,
    ).fit(X[:600], y[:600])
    assert de.effective_device_type_ == "metal"
    pde = de.predict(X[600:700])
    assert pde.shape == (100,)
    assert np.all(np.isfinite(pde))


def test_metal_multiclass_switch_oblivious_to_leaf_wise_mid_training() -> None:
    """Switching a Metal multiclass booster from oblivious to leaf_wise must clear oblivious score state."""
    rng = np.random.default_rng(707)
    n = 1200
    X = rng.normal(size=(n, 10)).astype(np.float32)
    logits = np.column_stack(
        [
            1.3 * X[:, 0] - 0.7 * X[:, 1],
            -1.1 * X[:, 0] + 1.0 * X[:, 2],
            0.9 * X[:, 1] + 0.9 * X[:, 3],
        ]
    )
    y = np.argmax(logits + rng.normal(scale=0.2, size=logits.shape), axis=1).astype(np.float32)

    ds_met = flc.Dataset(X, label=y, params={"device_type": "metal", "verbose": -1}).construct()
    ds_cpu = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()

    base = {
        "objective": "multiclass",
        "num_class": 3,
        "tree_growth": "oblivious",
        "max_depth": 6,
        "num_leaves": 64,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "verbose": -1,
        "seed": 42,
    }
    b_met = flc.Booster(params={**base, "device_type": "metal"}, train_set=ds_met)
    b_cpu = flc.Booster(params={**base, "device_type": "cpu"}, train_set=ds_cpu)
    for _ in range(5):
        b_met.update()
        b_cpu.update()

    # Switch mid-training to leaf_wise with num_leaves=31 (< 64) so concurrent MetalMulticlassTrainer engages.
    leaf_params = {"tree_growth": "leaf_wise", "max_depth": 5, "num_leaves": 31}
    b_met.reset_parameter(leaf_params)
    b_cpu.reset_parameter(leaf_params)
    for _ in range(5):
        b_met.update()
        b_cpu.update()

    p_met = b_met.predict(X, device="cpu")
    p_cpu = b_cpu.predict(X, device="cpu")
    assert np.all(np.isfinite(p_met))
    acc_met = float(np.mean(np.argmax(p_met, axis=1) == y))
    acc_cpu = float(np.mean(np.argmax(p_cpu, axis=1) == y))
    assert abs(acc_met - acc_cpu) < 0.03
    assert acc_met > 0.80
    np.testing.assert_array_equal(b_met.predict(X, device="metal", deterministic=True), p_met)

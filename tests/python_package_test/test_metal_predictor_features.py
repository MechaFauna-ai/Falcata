"""Tests for Wave 1C Metal predictor features: TreeSHAP, column-major, early-stop, fast deterministic, and pred_leaf."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _train_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    objective: str = "regression",
    num_boost_round: int = 30,
    categorical_feature: Any = "auto",
    **extra: Any,
) -> flc.Booster:
    params: dict[str, Any] = {
        "objective": objective,
        "num_leaves": 31,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 42,
        "num_threads": 4,
    }
    params.update(extra)
    ds_keys = ("max_bin", "zero_as_missing", "use_missing", "verbose")
    ds_params = {k: v for k, v in params.items() if k in ds_keys}
    ds = flc.Dataset(X, label=y, categorical_feature=categorical_feature, params=ds_params)
    return flc.train(params, ds, num_boost_round=num_boost_round)


# ---------------------------------------------------------------------------
# 1. Native Metal GPU TreeSHAP (pred_contrib)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("deterministic", [False, True])
def test_metal_treeshap_regression_parity_and_efficiency(dtype: Any, deterministic: bool) -> None:
    rng = np.random.default_rng(101)
    X_tr = rng.standard_normal((1200, 16)).astype(np.float32)
    y_tr = 2.0 * X_tr[:, 0] - 1.3 * X_tr[:, 1] + X_tr[:, 2] * X_tr[:, 3] + 0.2 * rng.standard_normal(1200)
    bst = _train_model(X_tr, y_tr, num_boost_round=40)

    X_te = rng.standard_normal((512, 16)).astype(dtype)
    cpu_c = bst.predict(X_te, pred_contrib=True, device="cpu")
    met_c = bst.predict(X_te, pred_contrib=True, device="metal", deterministic=deterministic)
    raw = bst.predict(X_te, raw_score=True, device="cpu")

    assert met_c.shape == (512, 17)
    tol = 1e-10 if deterministic else 1e-4
    np.testing.assert_allclose(met_c, cpu_c, rtol=tol, atol=tol)
    # SHAP efficiency: sum(phi) + bias == raw prediction
    np.testing.assert_allclose(met_c.sum(axis=1), raw, rtol=tol, atol=tol)


@pytest.mark.parametrize(("objective", "num_class"), [("binary", 1), ("multiclass", 5)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_treeshap_binary_and_multiclass(objective: str, num_class: int, dtype: Any) -> None:
    rng = np.random.default_rng(102)
    n_feat = 14
    X_tr = rng.standard_normal((1500, n_feat)).astype(np.float32)
    if num_class == 1:
        y_tr = (X_tr[:, 0] - 0.7 * X_tr[:, 1] + 0.4 * rng.standard_normal(1500) > 0).astype(np.int32)
        extra: dict[str, Any] = {}
    else:
        logits = X_tr[:, :num_class] + 0.3 * rng.standard_normal((1500, num_class))
        y_tr = np.argmax(logits, axis=1).astype(np.int32)
        extra = {"num_class": num_class}
    bst = _train_model(X_tr, y_tr, objective=objective, num_boost_round=25, **extra)

    X_te = rng.standard_normal((300, n_feat)).astype(dtype)
    cpu_c = bst.predict(X_te, pred_contrib=True, device="cpu")
    met_c = bst.predict(X_te, pred_contrib=True, device="metal")
    raw = bst.predict(X_te, raw_score=True, device="cpu")

    assert met_c.shape == cpu_c.shape
    np.testing.assert_allclose(met_c, cpu_c, rtol=1e-4, atol=1e-4)
    if num_class == 1:
        np.testing.assert_allclose(met_c.sum(axis=1), raw, rtol=1e-4, atol=1e-4)
    else:
        reshaped = met_c.reshape(300, num_class, n_feat + 1)
        np.testing.assert_allclose(reshaped.sum(axis=2), raw, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_treeshap_categoricals_nans_and_missing_modes(dtype: Any) -> None:
    rng = np.random.default_rng(103)
    n = 1500
    X_tr = rng.standard_normal((n, 10)).astype(np.float32)
    X_tr[:, 2] = rng.integers(0, 12, size=n).astype(np.float32)
    X_tr[:, 5] = rng.integers(0, 8, size=n).astype(np.float32)
    # Inject NaNs and zeros
    X_tr[rng.random(n) < 0.1, 0] = np.nan
    X_tr[rng.random(n) < 0.2, 1] = 0.0
    y_tr = (
        np.nan_to_num(X_tr[:, 0], nan=1.2)
        + (X_tr[:, 2] % 3) * 0.8
        - (X_tr[:, 5] == 4).astype(np.float32)
        + 0.2 * rng.standard_normal(n)
    )

    for extra in (
        {"zero_as_missing": False, "use_missing": True},
        {"zero_as_missing": True, "use_missing": True},
        {"zero_as_missing": False, "use_missing": False},
    ):
        bst = _train_model(X_tr, y_tr, num_boost_round=25, categorical_feature=[2, 5], **extra)
        X_te = rng.standard_normal((256, 10)).astype(dtype)
        X_te[:, 2] = rng.integers(0, 14, size=256).astype(dtype)  # includes unseen categories
        X_te[:, 5] = rng.integers(-1, 9, size=256).astype(dtype)  # includes negative/unseen
        X_te[rng.random(256) < 0.15, 0] = np.nan
        X_te[rng.random(256) < 0.25, 1] = 0.0

        cpu_c = bst.predict(X_te, pred_contrib=True, device="cpu")
        met_c = bst.predict(X_te, pred_contrib=True, device="metal")
        met_det = bst.predict(X_te, pred_contrib=True, device="metal", deterministic=True)
        np.testing.assert_allclose(met_c, cpu_c, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(met_det, cpu_c, rtol=1e-10, atol=1e-10)


def test_metal_treeshap_wide_features_slices_constant_and_deep_trees() -> None:
    rng = np.random.default_rng(104)
    # 1) Wide features (> 64 -> *_dev non-TG phi path) + iteration slicing
    X_w = rng.standard_normal((1000, 80)).astype(np.float32)
    y_w = X_w[:, 0] - X_w[:, 40] + X_w[:, 79] + 0.1 * rng.standard_normal(1000)
    bst_w = _train_model(X_w, y_w, num_boost_round=30)
    X_te = rng.standard_normal((200, 80)).astype(np.float32)
    for start_it, num_it in [(0, 30), (5, 15), (10, 1)]:
        cpu_c = bst_w.predict(X_te, pred_contrib=True, start_iteration=start_it, num_iteration=num_it, device="cpu")
        met_c = bst_w.predict(X_te, pred_contrib=True, start_iteration=start_it, num_iteration=num_it, device="metal")
        np.testing.assert_allclose(met_c, cpu_c, rtol=1e-4, atol=1e-4)

    # 2) Constant trees (num_leaves=1 due to min_data_in_leaf > n)
    bst_const = _train_model(X_w[:100, :8], y_w[:100], num_boost_round=10, min_data_in_leaf=200)
    cpu_const = bst_const.predict(X_te[:64, :8], pred_contrib=True, device="cpu")
    met_const = bst_const.predict(X_te[:64, :8], pred_contrib=True, device="metal")
    np.testing.assert_allclose(met_const, cpu_const, rtol=1e-12, atol=1e-12)

    # 3) Deep trees (> 16 -> d32 path)
    X_d = rng.standard_normal((2000, 12)).astype(np.float32)
    y_d = np.sin(X_d[:, 0] * 3.0) + X_d[:, 1] * X_d[:, 2] + 0.05 * rng.standard_normal(2000)
    bst_d = _train_model(X_d, y_d, num_boost_round=15, num_leaves=127, max_depth=-1, min_data_in_leaf=5)
    cpu_d = bst_d.predict(X_d[:128], pred_contrib=True, device="cpu")
    met_d = bst_d.predict(X_d[:128], pred_contrib=True, device="metal")
    np.testing.assert_allclose(met_d, cpu_d, rtol=1e-4, atol=1e-4)


def test_metal_treeshap_linear_fallback_and_falb_without_stats(tmp_path: Path) -> None:
    rng = np.random.default_rng(105)
    X = rng.standard_normal((600, 8)).astype(np.float32)
    y = 2.0 * X[:, 0] + X[:, 1] + 0.1 * rng.standard_normal(600)

    # Linear tree falls back cleanly to CPU: normal predict matches CPU, pred_contrib raises same FalcataError
    bst_lin = _train_model(X, y, num_boost_round=10, linear_tree=True, num_leaves=15)
    np.testing.assert_allclose(
        bst_lin.predict(X[:64], device="metal"), bst_lin.predict(X[:64], device="cpu"), rtol=1e-12, atol=1e-12
    )
    with pytest.raises(flc.basic.FalcataError, match="linear"):
        bst_lin.predict(X[:64], pred_contrib=True, device="metal")

    # Core-only FALB file (no stats) must raise FalcataError cleanly on pred_contrib
    bst = _train_model(X, y, num_boost_round=10, num_leaves=15)
    falb_path = tmp_path / "core_only.falb"
    bst.save_model(str(falb_path), format="falb", with_stats=False)
    loaded = flc.Booster(model_file=str(falb_path))
    with pytest.raises(flc.basic.FalcataError, match="stats|count|TreeSHAP|contrib|FALB"):
        loaded.predict(X[:64], pred_contrib=True, device="metal")


def test_metal_choose_predict_device_contrib_routing() -> None:
    rng = np.random.default_rng(106)
    X = rng.standard_normal((1000, 20)).astype(np.float32)
    y = X[:, 0] - X[:, 1] + 0.2 * rng.standard_normal(1000)
    bst = _train_model(X, y, num_boost_round=50)

    out_flag = ctypes.c_int(0)
    # Large contrib batch -> Metal
    ret = _LIB.FLC_BoosterChoosePredictDeviceMetal(
        bst._handle,
        ctypes.c_int64(10000),
        ctypes.c_int32(20),
        ctypes.c_int(4),
        ctypes.c_int(3),  # C_API_PREDICT_CONTRIB
        ctypes.c_int(0),
        ctypes.c_int(0),
        ctypes.byref(out_flag),
    )
    assert ret == 0
    assert out_flag.value == 1

    # Tiny contrib batch (1 row * 50 trees = 50 < 2000) -> CPU
    ret = _LIB.FLC_BoosterChoosePredictDeviceMetal(
        bst._handle,
        ctypes.c_int64(1),
        ctypes.c_int32(20),
        ctypes.c_int(4),
        ctypes.c_int(3),
        ctypes.c_int(0),
        ctypes.c_int(0),
        ctypes.byref(out_flag),
    )
    assert ret == 0
    assert out_flag.value == 0


# ---------------------------------------------------------------------------
# 2. Native Metal Column-Major (is_row_major=0 / Fortran-order)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_colmajor_all_predict_modes_and_bit_exact_det(dtype: Any) -> None:
    rng = np.random.default_rng(201)
    X_tr = rng.standard_normal((1200, 24)).astype(np.float32)
    y_tr = (X_tr[:, 0] - 0.5 * X_tr[:, 1] + 0.3 * rng.standard_normal(1200) > 0).astype(np.int32)
    bst = _train_model(X_tr, y_tr, objective="binary", num_boost_round=40)

    X_f = np.asfortranarray(rng.standard_normal((2048, 24)).astype(dtype))
    assert X_f.flags["F_CONTIGUOUS"]
    assert not X_f.flags["C_CONTIGUOUS"]

    # Normal + raw
    np.testing.assert_allclose(bst.predict(X_f, device="metal"), bst.predict(X_f, device="cpu"), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        bst.predict(X_f, raw_score=True, device="metal"),
        bst.predict(X_f, raw_score=True, device="cpu"),
        rtol=1e-5,
        atol=1e-5,
    )
    # Bit-exact deterministic
    np.testing.assert_array_equal(
        bst.predict(X_f, device="metal", deterministic=True),
        bst.predict(X_f, device="cpu"),
    )
    # Leaf index
    np.testing.assert_array_equal(
        bst.predict(X_f, pred_leaf=True, device="metal"),
        bst.predict(X_f, pred_leaf=True, device="cpu"),
    )
    # TreeSHAP contrib
    np.testing.assert_allclose(
        bst.predict(X_f, pred_contrib=True, device="metal"),
        bst.predict(X_f, pred_contrib=True, device="cpu"),
        rtol=1e-4,
        atol=1e-4,
    )
    # Early stop bit-exact
    np.testing.assert_array_equal(
        bst.predict(X_f, pred_early_stop=True, pred_early_stop_freq=5, pred_early_stop_margin=1.5, device="metal"),
        bst.predict(X_f, pred_early_stop=True, pred_early_stop_freq=5, pred_early_stop_margin=1.5, device="cpu"),
    )


def test_metal_colmajor_extra_columns_and_large_page_aligned() -> None:
    rng = np.random.default_rng(202)
    X_tr = rng.standard_normal((1000, 16)).astype(np.float32)
    y_tr = X_tr[:, 0] + 0.5 * X_tr[:, 1] + 0.1 * rng.standard_normal(1000)
    bst = _train_model(X_tr, y_tr, num_boost_round=30)

    # Extra trailing columns (ncol=25 > num_feature=16)
    X_extra = np.asfortranarray(rng.standard_normal((1024, 25)).astype(np.float32))
    cpu_extra = bst.predict(X_extra, predict_disable_shape_check=True, device="cpu")
    met_extra = bst.predict(X_extra, predict_disable_shape_check=True, device="metal", deterministic=True)
    np.testing.assert_array_equal(met_extra, cpu_extra)

    # Large (> 4 MiB) Fortran array to exercise zero-copy / staging + tiled transpose
    X_big = np.asfortranarray(rng.standard_normal((70000, 16)).astype(np.float32))
    cpu_big = bst.predict(X_big, device="cpu")
    met_big_fast = bst.predict(X_big, device="metal")
    met_big_det = bst.predict(X_big, device="metal", deterministic=True)
    np.testing.assert_allclose(met_big_fast, cpu_big, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(met_big_det, cpu_big)


# ---------------------------------------------------------------------------
# 3. Native Metal pred_early_stop (100% CPU Bit-Exact)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("raw_score", [False, True])
@pytest.mark.parametrize(("freq", "margin"), [(1, 0.5), (5, 1.5), (10, 0.0), (100, 2.0), (5, 1e9)])
def test_metal_early_stop_binary_bit_exact(dtype: Any, raw_score: bool, freq: int, margin: float) -> None:
    rng = np.random.default_rng(301)
    X_tr = rng.standard_normal((2000, 20)).astype(np.float32)
    y_tr = (X_tr[:, 0] - 0.8 * X_tr[:, 1] + 0.3 * rng.standard_normal(2000) > 0).astype(np.int32)
    # Test both shallow (Eytzinger ES) and deep (N8/N16 ES)
    for max_depth in (6, -1):
        bst = _train_model(X_tr, y_tr, objective="binary", num_boost_round=60, max_depth=max_depth)
        X_te = rng.standard_normal((1024, 20)).astype(dtype)
        X_te[rng.random(1024) < 0.05, 0] = np.nan

        cpu_out = bst.predict(
            X_te,
            raw_score=raw_score,
            pred_early_stop=True,
            pred_early_stop_freq=freq,
            pred_early_stop_margin=margin,
            device="cpu",
        )
        met_out = bst.predict(
            X_te,
            raw_score=raw_score,
            pred_early_stop=True,
            pred_early_stop_freq=freq,
            pred_early_stop_margin=margin,
            device="metal",
        )
        if freq <= 60:
            np.testing.assert_array_equal(met_out, cpu_out)
        else:
            np.testing.assert_allclose(met_out, cpu_out, rtol=1e-5, atol=1e-5)
            met_det = bst.predict(
                X_te,
                raw_score=raw_score,
                pred_early_stop=True,
                pred_early_stop_freq=freq,
                pred_early_stop_margin=margin,
                deterministic=True,
                device="metal",
            )
            np.testing.assert_array_equal(met_det, cpu_out)


@pytest.mark.parametrize("num_class", [4, 20])  # 4 -> reg path (<=16), 20 -> dev path (>16)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_early_stop_multiclass_bit_exact(num_class: int, dtype: Any) -> None:
    rng = np.random.default_rng(302 + num_class)
    n_feat = 16
    X_tr = rng.standard_normal((2000, n_feat)).astype(np.float32)
    X_tr[:, 3] = rng.integers(0, 6, size=2000).astype(np.float32)
    y_tr = rng.integers(0, num_class, size=2000).astype(np.int32)
    bst = _train_model(
        X_tr,
        y_tr,
        objective="multiclass",
        num_class=num_class,
        num_boost_round=25,
        categorical_feature=[3],
        num_leaves=15,
    )

    X_te = rng.standard_normal((512, n_feat)).astype(dtype)
    X_te[:, 3] = rng.integers(0, 7, size=512).astype(dtype)
    for raw_score in (False, True):
        cpu_out = bst.predict(
            X_te,
            raw_score=raw_score,
            pred_early_stop=True,
            pred_early_stop_freq=4,
            pred_early_stop_margin=1.0,
            device="cpu",
        )
        met_out = bst.predict(
            X_te,
            raw_score=raw_score,
            pred_early_stop=True,
            pred_early_stop_freq=4,
            pred_early_stop_margin=1.0,
            device="metal",
        )
        np.testing.assert_array_equal(met_out, cpu_out)


# ---------------------------------------------------------------------------
# 4. Faster deterministic=True (100% CPU Bit-Exact including subnormals & NaNs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_depth", [6, -1])
@pytest.mark.parametrize("n_feat", [12, 50, 96])
def test_metal_deterministic_bit_exact_and_edge_floats(max_depth: int, n_feat: int) -> None:
    rng = np.random.default_rng(401 + n_feat)
    X_tr = rng.standard_normal((1500, n_feat)).astype(np.float32)
    y_tr = X_tr[:, 0] - 0.5 * X_tr[:, 1] + 0.2 * rng.standard_normal(1500)
    bst = _train_model(X_tr, y_tr, num_boost_round=80, max_depth=max_depth)

    X_te = rng.standard_normal((1024, n_feat)).astype(np.float32)
    # Inject IEEE-754 edge values: subnormals, +/-0.0, +/-inf, NaN
    X_te[0, :] = np.float32(1e-40)
    X_te[1, :] = np.float32(-1e-40)
    X_te[2, :] = np.float32(-0.0)
    X_te[3, :] = np.float32(0.0)
    X_te[4, :] = np.float32(np.inf)
    X_te[5, :] = np.float32(-np.inf)
    X_te[6, :] = np.float32(np.nan)
    X_te[7, :] = np.float32(1e-36)

    cpu_out = bst.predict(X_te, device="cpu")
    met_det = bst.predict(X_te, device="metal", deterministic=True)
    np.testing.assert_array_equal(met_det, cpu_out)


def test_metal_deterministic_multiclass_eytzinger_bit_exact() -> None:
    rng = np.random.default_rng(402)
    X_tr = rng.standard_normal((1500, 20)).astype(np.float32)
    y_tr = np.argmax(X_tr[:, :5], axis=1).astype(np.int32)
    bst = _train_model(X_tr, y_tr, objective="multiclass", num_class=5, num_boost_round=30, max_depth=6)

    X_te = rng.standard_normal((1024, 20)).astype(np.float32)
    for raw_score in (False, True):
        cpu_out = bst.predict(X_te, raw_score=raw_score, device="cpu")
        met_det = bst.predict(X_te, raw_score=raw_score, device="metal", deterministic=True)
        np.testing.assert_array_equal(met_det, cpu_out)


# ---------------------------------------------------------------------------
# 5. Faster Tiled pred_leaf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_feat", [20, 150])  # <=128 -> tgx32, >128 -> tiled
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_pred_leaf_tiled_exact(n_feat: int, dtype: Any) -> None:
    rng = np.random.default_rng(501 + n_feat)
    X_tr = rng.standard_normal((1200, n_feat)).astype(np.float32)
    X_tr[:, 2] = rng.integers(0, 8, size=1200).astype(np.float32)
    y_tr = X_tr[:, 0] + (X_tr[:, 2] == 3).astype(np.float32) + 0.2 * rng.standard_normal(1200)
    for cats in ("auto", [2]):
        bst = _train_model(X_tr, y_tr, num_boost_round=45, categorical_feature=cats)
        X_te = rng.standard_normal((1024, n_feat)).astype(dtype)
        X_te[:, 2] = rng.integers(0, 9, size=1024).astype(dtype)
        cpu_leaf = bst.predict(X_te, pred_leaf=True, start_iteration=5, num_iteration=35, device="cpu")
        met_leaf = bst.predict(X_te, pred_leaf=True, start_iteration=5, num_iteration=35, device="metal")
        np.testing.assert_array_equal(met_leaf, cpu_leaf)


def test_metal_treeshap_large_baseline_and_wide_deterministic() -> None:
    """Large-baseline leaf centering preserves small SHAP signal in both fast and deterministic paths."""
    rng = np.random.default_rng(601)
    # 1) Large baseline (1e8 + small signal): raw float32 leaves would round 1e8 +/- 1 to 1e8
    X_tr = rng.standard_normal((1000, 8)).astype(np.float32)
    y_tr = 1e8 + 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + 0.1 * rng.standard_normal(1000)
    bst = _train_model(X_tr, y_tr, num_boost_round=15, num_leaves=15)
    X_te = rng.standard_normal((128, 8)).astype(np.float32)
    cpu_c = bst.predict(X_te, pred_contrib=True, device="cpu")
    met_c = bst.predict(X_te, pred_contrib=True, device="metal")
    met_det = bst.predict(X_te, pred_contrib=True, device="metal", deterministic=True)
    # Feature contributions (excluding the ~1e8 bias column) must be non-trivial and tightly match CPU
    assert float(np.max(np.abs(cpu_c[:, :-1]))) > 1.0
    np.testing.assert_allclose(met_c[:, :-1], cpu_c[:, :-1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(met_c[:, -1], cpu_c[:, -1], rtol=1e-12, atol=1e-6)
    # CPU itself computes uncentered float64 (~1e8 * eps_f64 ~= 2e-8 rounding on a 1e8 baseline),
    # while centered Metal deterministic avoids that cancellation and agrees well within 1e-7.
    np.testing.assert_allclose(met_det[:, :-1], cpu_c[:, :-1], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(met_det[:, -1], cpu_c[:, -1], rtol=1e-12, atol=1e-6)

    # 2) Extreme baseline (1e14 and 1e14 + 1 balanced stump): uncentered double-double loses precision (~0.46875 vs 0.5)
    stump_model_str = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=Column_0 Column_1
feature_infos=[-1:1] [-1:1]
tree_sizes=280

Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=100000000000000 100000000000001
leaf_weight=100 100
leaf_count=100 100
internal_value=100000000000000.5
internal_weight=200
internal_count=200
is_linear=0
shrinkage=1

end of trees
"""
    stump = flc.Booster(model_str=stump_model_str)
    X_stump = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    cpu_stump = stump.predict(X_stump, pred_contrib=True, device="cpu")
    met_stump_fast = stump.predict(X_stump, pred_contrib=True, device="metal")
    met_stump_det = stump.predict(X_stump, pred_contrib=True, device="metal", deterministic=True)
    np.testing.assert_allclose(cpu_stump[:, 0], [-0.5, 0.5], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(met_stump_fast[:, :-1], cpu_stump[:, :-1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(met_stump_det[:, :-1], cpu_stump[:, :-1], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(met_stump_fast[:, -1], cpu_stump[:, -1])
    np.testing.assert_array_equal(met_stump_det[:, -1], cpu_stump[:, -1])

    # 3) Wide (> 64 features) deterministic TreeSHAP (device-memory accumulation + barriers)
    X_w = rng.standard_normal((800, 80)).astype(np.float32)
    y_w = X_w[:, 0] - X_w[:, 40] + X_w[:, 79] + 0.1 * rng.standard_normal(800)
    bst_w = _train_model(X_w, y_w, num_boost_round=15, num_leaves=15)
    X_w_te = rng.standard_normal((128, 80)).astype(np.float32)
    cpu_w = bst_w.predict(X_w_te, pred_contrib=True, device="cpu")
    met_w_fast = bst_w.predict(X_w_te, pred_contrib=True, device="metal")
    met_w_det = bst_w.predict(X_w_te, pred_contrib=True, device="metal", deterministic=True)
    np.testing.assert_allclose(met_w_fast, cpu_w, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(met_w_det, cpu_w, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("col_major", [False, True])
@pytest.mark.parametrize("n_rows", [16, 512])  # 16*20=320 (<4096 PredictOnCPU), 512*20=10240 (>=4096 GPU)
def test_metal_pred_leaf_zero_threshold_tiny_values(col_major: bool, n_rows: int) -> None:
    """pred_leaf must sanitize |x| <= kZeroThreshold identically on both GPU and PredictOnCPU fallback."""
    rng = np.random.default_rng(602)
    X_tr = np.zeros((400, 4), dtype=np.float32)
    X_tr[:200, 0] = 0.0
    X_tr[200:, 0] = 1.0
    X_tr[:, 1:] = rng.standard_normal((400, 3)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0.5).astype(np.float32) * 3.0 + 0.05 * rng.standard_normal(400)
    bst = _train_model(X_tr, y_tr, num_boost_round=20, num_leaves=7)

    X_te = rng.standard_normal((n_rows, 4)).astype(np.float64)
    X_te[0::4, 0] = 1e-36
    X_te[1::4, 0] = -1e-36
    X_te[2::4, 0] = 0.0
    X_te[3::4, 0] = 1e-34
    if col_major:
        X_te = np.asfortranarray(X_te)

    cpu_leaf = bst.predict(X_te, pred_leaf=True, device="cpu")
    met_leaf = bst.predict(X_te, pred_leaf=True, device="metal")
    np.testing.assert_array_equal(met_leaf, cpu_leaf)


# ---------------------------------------------------------------------------
# 6. PR 4: Native int32 Eytzinger pred_leaf, 4T det Eytzinger, Lockstep DD TreeSHAP,
#          GPU Softmax/Softplus, Unaligned NoCopy, Composite, CSR/CSC/Arrow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_depth", [6, 8, 12])
@pytest.mark.parametrize("unaligned", [False, True])
def test_metal_pred_leaf_native_i32_eytz_and_unaligned(max_depth: int, unaligned: bool) -> None:
    """Native int32 pred_leaf (Eytzinger d=6/8 & TreeNode8) matches CPU identically."""
    rng = np.random.default_rng(701 + max_depth)
    X_tr = rng.standard_normal((1500, 36)).astype(np.float32)
    y_tr = X_tr[:, 0] - 0.5 * X_tr[:, 1] + 0.2 * X_tr[:, 2] ** 2
    bst = _train_model(X_tr, y_tr, num_boost_round=50, num_leaves=63, max_depth=max_depth)

    X_raw = rng.standard_normal((1025, 36)).astype(np.float32)
    X_te = X_raw[1:] if unaligned else X_raw[:1024]
    cpu_leaf = bst.predict(X_te, pred_leaf=True, device="cpu")
    met_leaf = bst.predict(X_te, pred_leaf=True, device="metal")
    assert met_leaf.dtype == np.int32
    np.testing.assert_array_equal(met_leaf, cpu_leaf)

    # 4T deterministic Eytzinger (depth <= 6 & 7-8) must be bit-exact vs CPU
    cpu_det = bst.predict(X_te, device="cpu")
    met_det = bst.predict(X_te, device="metal", deterministic=True)
    np.testing.assert_array_equal(met_det, cpu_det)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_metal_unaligned_large_nocopy_exact(dtype: Any, order: str) -> None:
    """Page-down-aligned NoCopy on >512 KB unaligned slices matches CPU bit-for-bit."""
    rng = np.random.default_rng(702)
    X_tr = rng.standard_normal((800, 40)).astype(np.float32)
    y_tr = np.sin(X_tr[:, 0]) + X_tr[:, 1] - X_tr[:, 2]
    bst = _train_model(X_tr, y_tr, num_boost_round=40, num_leaves=31, max_depth=6)

    # 4097 * 40 * 4 = 655 KB (> 512 KB threshold), slice [1:] forces non-page-aligned address.
    X_big = np.array(rng.standard_normal((4097, 40)), dtype=dtype, order=order)
    X_slice = X_big[1:] if order == "C" else np.asfortranarray(X_big[1:])
    cpu_p = bst.predict(X_slice, device="cpu")
    met_det = bst.predict(X_slice, device="metal", deterministic=True)
    met_fast = bst.predict(X_slice, device="metal", deterministic=False)
    np.testing.assert_array_equal(met_det, cpu_p)
    np.testing.assert_allclose(met_fast, cpu_p, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("max_depth", [6, 12, 20])
@pytest.mark.parametrize("n_feat", [20, 80])
@pytest.mark.parametrize("use_cat", [False, True])
def test_metal_treeshap_lockstep_dd_exact(max_depth: int, n_feat: int, use_cat: bool) -> None:
    """Lockstep double-double TreeSHAP (deterministic=True) matches CPU tightly across depths/widths/cats."""
    rng = np.random.default_rng(703 + max_depth * 7 + n_feat)
    X_tr = rng.standard_normal((1200, n_feat)).astype(np.float32)
    X_tr[:, 1] = rng.integers(0, 6, size=1200).astype(np.float32)
    y_tr = X_tr[:, 0] + (X_tr[:, 1] == 2).astype(np.float32) - 0.5 * X_tr[:, 3]
    bst = _train_model(
        X_tr,
        y_tr,
        num_boost_round=25,
        num_leaves=min(63, 2 ** min(max_depth, 6) - 1) if max_depth <= 6 else 45,
        max_depth=max_depth,
        categorical_feature=[1] if use_cat else "auto",
    )
    for dt in (np.float32, np.float64):
        X_te = rng.standard_normal((96, n_feat)).astype(dt)
        X_te[:, 1] = rng.integers(0, 7, size=96).astype(dt)
        cpu_c = bst.predict(X_te, pred_contrib=True, device="cpu")
        met_det = bst.predict(X_te, pred_contrib=True, device="metal", deterministic=True)
        np.testing.assert_allclose(met_det, cpu_c, rtol=1e-10, atol=1e-10)
        # Efficiency property: sum of SHAP values + bias == raw prediction
        raw = bst.predict(X_te, raw_score=True, device="cpu")
        np.testing.assert_allclose(met_det.sum(axis=1), raw, rtol=1e-10, atol=1e-10)


def test_metal_gpu_softmax_and_softplus_exact() -> None:
    """GPU softmax (multiclass GBDT & RF averaging) and softplus match CPU tightly."""
    rng = np.random.default_rng(704)
    X_tr = rng.standard_normal((1500, 24)).astype(np.float32)
    y_mc = rng.integers(0, 7, size=1500)
    X_te = rng.standard_normal((2048, 24)).astype(np.float32)

    # Multiclass GBDT (GPU softmax post-pass)
    bst_mc = _train_model(X_tr, y_mc, objective="multiclass", num_class=7, num_boost_round=30, num_leaves=15)
    cpu_mc = bst_mc.predict(X_te, device="cpu")
    met_mc = bst_mc.predict(X_te, device="metal", deterministic=False)
    met_mc_det = bst_mc.predict(X_te, device="metal", deterministic=True)
    np.testing.assert_allclose(met_mc, cpu_mc, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(met_mc_det, cpu_mc)
    np.testing.assert_allclose(met_mc.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)

    # Multiclass RF (GPU averaging + GPU softmax post-pass)
    bst_rf = _train_model(
        X_tr,
        y_mc,
        objective="multiclass",
        num_class=7,
        boosting_type="rf",
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.8,
        num_boost_round=20,
        num_leaves=15,
    )
    cpu_rf = bst_rf.predict(X_te, device="cpu")
    met_rf = bst_rf.predict(X_te, device="metal", deterministic=False)
    np.testing.assert_allclose(met_rf, cpu_rf, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(met_rf.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)

    # Softplus objective (cross_entropy_lambda uses kSoftplus link)
    y_xent = np.clip(1.0 / (1.0 + np.exp(-0.5 * X_tr[:, 0] + 0.3 * X_tr[:, 1])), 1e-4, 1.0 - 1e-4)
    bst_sp = _train_model(X_tr, y_xent, objective="cross_entropy_lambda", num_boost_round=25, num_leaves=15)
    cpu_sp = bst_sp.predict(X_te, device="cpu")
    met_sp = bst_sp.predict(X_te, device="metal", deterministic=False)
    np.testing.assert_allclose(met_sp, cpu_sp, rtol=1e-6, atol=1e-12)
    assert np.all(met_sp > 0.0)

    # Extreme negative-margin softplus (-50) must stay strictly positive (no zero truncation)
    sp_stump = flc.Booster(
        model_str="""tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=0
objective=cross_entropy_lambda
feature_names=Column_0
feature_infos=[-10:10]
tree_sizes=220

Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=-50.0 50.0
leaf_weight=10 10
leaf_count=10 10
internal_value=0
internal_weight=20
internal_count=20
is_linear=0
shrinkage=1

end of trees
"""
    )
    X_sp_ext = np.repeat(np.array([[-1.0], [1.0]], dtype=np.float32), 2500, axis=0)
    cpu_sp_ext = sp_stump.predict(X_sp_ext, device="cpu")
    met_sp_ext = sp_stump.predict(X_sp_ext, device="metal", deterministic=False)
    assert np.all(met_sp_ext > 0.0)
    np.testing.assert_allclose(met_sp_ext, cpu_sp_ext, rtol=1e-6, atol=0.0)

    # Extreme-margin softmax ([0, -90, -150]) must preserve positive probabilities (no -87 truncation)
    sm_stump = flc.Booster(
        model_str="""tree
version=v4
num_class=3
num_tree_per_iteration=3
label_index=0
max_feature_idx=0
objective=multiclass num_class:3
feature_names=Column_0
feature_infos=[-1:1]

Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=0.0 0.0
leaf_weight=10 10
leaf_count=10 10
internal_value=0
internal_weight=20
internal_count=20
is_linear=0
shrinkage=1

Tree=1
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=-90.0 -90.0
leaf_weight=10 10
leaf_count=10 10
internal_value=-90
internal_weight=20
internal_count=20
is_linear=0
shrinkage=1

Tree=2
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=-150.0 -150.0
leaf_weight=10 10
leaf_count=10 10
internal_value=-150
internal_weight=20
internal_count=20
is_linear=0
shrinkage=1

end of trees
"""
    )
    X_sm_ext = np.zeros((2048, 1), dtype=np.float32)
    cpu_sm_ext = sm_stump.predict(X_sm_ext, device="cpu")
    met_sm_ext = sm_stump.predict(X_sm_ext, device="metal", deterministic=False)
    assert np.all(met_sm_ext > 0.0)
    np.testing.assert_allclose(met_sm_ext, cpu_sm_ext, rtol=1e-6, atol=0.0)


def test_metal_composite_boosting_all_kinds() -> None:
    """CompositeBoosting (additive, L2 stack, hybrid) predicts accurately on device='metal'."""
    rng = np.random.default_rng(705)
    X_tr = rng.standard_normal((1200, 16)).astype(np.float32)
    y_reg = 2.0 * X_tr[:, 0] - X_tr[:, 1] + 0.3 * X_tr[:, 2] ** 2 + 0.1 * rng.standard_normal(1200)
    y_bin = (y_reg > 0.0).astype(np.float32)
    X_te = rng.standard_normal((1024, 16)).astype(np.float32)
    X_te_f64 = X_te.astype(np.float64)

    # 1. kAdditiveResidual (both non-linear primary & linear secondary + clip bounds)
    p1 = _train_model(X_tr, y_reg, num_boost_round=25, num_leaves=15)
    res1 = y_reg - p1.predict(X_tr, device="cpu")
    s1 = _train_model(X_tr, res1, num_boost_round=15, num_leaves=7, linear_tree=True)
    comp_add = flc.Booster.create_composite_additive(
        primary=p1, secondary=s1, clip_bounds=(-2.0, 2.0), objective="regression"
    )
    assert comp_add.is_composite
    for arr in (X_te, X_te_f64, np.asfortranarray(X_te)):
        cpu_p = comp_add.predict(arr, device="cpu")
        met_det = comp_add.predict(arr, device="metal", deterministic=True)
        met_fast = comp_add.predict(arr, device="metal", deterministic=False)
        np.testing.assert_allclose(met_det, cpu_p, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(met_fast, cpu_p, rtol=1e-5, atol=1e-5)

    # 2. kL2ResidualStack (L1 strided multiclass/multi-family + L2 residual GBDT on GPU)
    l1 = _train_model(X_tr, rng.integers(0, 3, size=1200), objective="multiclass", num_class=3, num_boost_round=20)
    l1_raw = l1.predict(X_tr, raw_score=True, device="cpu")
    weights = np.array([0.5, -0.3, 0.2], dtype=np.float64)
    z_l1 = l1_raw @ weights + 0.1
    top_cols = [0, 1, 2, 3]
    meta = np.column_stack(
        [
            z_l1,
            l1_raw.std(axis=1),
            l1_raw.min(axis=1),
            l1_raw.max(axis=1),
            l1_raw.max(axis=1) - l1_raw.min(axis=1),
            l1_raw,
            X_tr[:, top_cols],
        ]
    ).astype(np.float32)
    l2 = _train_model(meta, y_bin - 1.0 / (1.0 + np.exp(-z_l1)), num_boost_round=20, num_leaves=15)
    comp_l2 = flc.Booster.create_composite_l2_stack(
        l1_strided=l1,
        l2_residual=l2,
        weights=weights,
        intercept=0.1,
        sig_scale=1.0,
        top_col_indices=top_cols,
        objective="binary",
    )
    for arr in (X_te, np.asfortranarray(X_te)):
        cpu_p = comp_l2.predict(arr, device="cpu")
        met_det = comp_l2.predict(arr, device="metal", deterministic=True)
        np.testing.assert_allclose(met_det, cpu_p, rtol=1e-12, atol=1e-12)
        cpu_raw = comp_l2.predict(arr, raw_score=True, device="cpu")
        met_raw = comp_l2.predict(arr, raw_score=True, device="metal", deterministic=True)
        np.testing.assert_allclose(met_raw, cpu_raw, rtol=1e-12, atol=1e-12)

    # 3. kHybridAdditive (primary + linear secondary + temperature scaling)
    p_bin = _train_model(X_tr, y_bin, objective="binary", num_boost_round=25, num_leaves=15)
    comp_hyb = flc.Booster.create_composite_hybrid(
        num_raw_features=16,
        primary=p_bin,
        linear=s1,
        linear_weight=0.25,
        linear_clip_bounds=(-1.5, 1.5),
        scalar_intercept=0.05,
        temperature=1.3,
        is_binary=True,
        objective="binary",
    )
    cpu_h = comp_hyb.predict(X_te, device="cpu")
    met_h = comp_hyb.predict(X_te, device="metal", deterministic=True)
    np.testing.assert_allclose(met_h, cpu_h, rtol=1e-12, atol=1e-12)

    # 4. Narrow row-major L2 input with predict_disable_shape_check=True (no OOB read on top_col_indices)
    X_narrow_c = np.ascontiguousarray(X_te[:, :2])
    X_narrow_f = np.asfortranarray(X_narrow_c)
    cpu_narrow = comp_l2.predict(X_narrow_c, device="cpu", predict_disable_shape_check=True)
    met_narrow_c = comp_l2.predict(X_narrow_c, device="metal", deterministic=True, predict_disable_shape_check=True)
    met_narrow_f = comp_l2.predict(X_narrow_f, device="metal", deterministic=True, predict_disable_shape_check=True)
    np.testing.assert_allclose(met_narrow_c, cpu_narrow, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(met_narrow_f, cpu_narrow, rtol=1e-12, atol=1e-12)

    # 5. Metal-trained composite preserves device_type="metal" metadata for device=None auto-routing
    p_met = _train_model(X_tr, y_reg, device_type="metal", num_boost_round=25, num_leaves=15)
    comp_met = flc.Booster.create_composite_additive(primary=p_met, secondary=s1, objective="regression")
    assert comp_met._trained_on_metal()
    np.testing.assert_allclose(comp_met.predict(X_te, device=None), comp_met.predict(X_te, device="cpu"), rtol=1e-12)


def test_metal_csr_csc_and_arrow_inputs() -> None:
    """CSR, CSC, and PyArrow Table inputs predict accurately on device='metal'."""
    pa = pytest.importorskip("pyarrow")
    sp = pytest.importorskip("scipy.sparse")

    rng = np.random.default_rng(706)
    X_tr = rng.standard_normal((1200, 20)).astype(np.float32)
    X_tr[rng.random(X_tr.shape) < 0.6] = 0.0
    y_tr = X_tr[:, 0] - 0.7 * X_tr[:, 3] + 0.5 * X_tr[:, 7] + 0.1 * rng.standard_normal(1200)
    bst = _train_model(X_tr, y_tr, num_boost_round=35, num_leaves=31, max_depth=6)

    X_dense = rng.standard_normal((1024, 20)).astype(np.float32)
    X_dense[rng.random(X_dense.shape) < 0.65] = 0.0

    # CSR (float32 & float64, normal, raw_score, pred_leaf, pred_contrib)
    for dt in (np.float32, np.float64):
        X_csr = sp.csr_matrix(X_dense.astype(dt))
        np.testing.assert_array_equal(
            bst.predict(X_csr, device="metal", deterministic=True),
            bst.predict(X_csr, device="cpu"),
        )
        np.testing.assert_allclose(
            bst.predict(X_csr, device="metal", deterministic=False),
            bst.predict(X_csr, device="cpu"),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            bst.predict(X_csr, pred_leaf=True, device="metal"),
            bst.predict(X_csr, pred_leaf=True, device="cpu"),
        )
        cpu_csr_contrib = bst.predict(X_dense[:64].astype(dt), pred_contrib=True, device="cpu")
        np.testing.assert_allclose(
            bst.predict(X_csr[:64], pred_contrib=True, device="metal", deterministic=True),
            cpu_csr_contrib,
            rtol=1e-10,
            atol=1e-10,
        )

    # CSC (float32 & float64, normal, pred_leaf)
    for dt in (np.float32, np.float64):
        X_csc = sp.csc_matrix(X_dense.astype(dt))
        np.testing.assert_array_equal(
            bst.predict(X_csc, device="metal", deterministic=True),
            bst.predict(X_csc, device="cpu"),
        )
        np.testing.assert_array_equal(
            bst.predict(X_csc, pred_leaf=True, device="metal"),
            bst.predict(X_csc, pred_leaf=True, device="cpu"),
        )

    # Strided CSR/CSC views ([::2]) must be copied contiguously before passing to Metal
    X_csr_s = sp.csr_matrix(X_dense[:64].astype(np.float32))
    X_csr_s.sort_indices()
    doubled = np.empty(X_csr_s.data.size * 2, dtype=np.float32)
    doubled[0::2] = X_csr_s.data
    doubled[1::2] = 999.0
    X_csr_s.data = doubled[::2]
    assert not X_csr_s.data.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        bst.predict(X_csr_s, device="metal", deterministic=True),
        bst.predict(X_csr_s, device="cpu"),
    )

    X_csc_s = sp.csc_matrix(X_dense[:64].astype(np.float32))
    X_csc_s.sort_indices()
    doubled_c = np.empty(X_csc_s.data.size * 2, dtype=np.float32)
    doubled_c[0::2] = X_csc_s.data
    doubled_c[1::2] = 999.0
    X_csc_s.data = doubled_c[::2]
    assert not X_csc_s.data.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        bst.predict(X_csc_s, device="metal", deterministic=True),
        bst.predict(X_csc_s, device="cpu"),
    )

    # PyArrow Table: float32, float64 with nulls/NaNs, and multi-chunked tables
    tbl_f32 = pa.table({f"f{i}": pa.array(X_dense[:, i], type=pa.float32()) for i in range(20)})
    np.testing.assert_array_equal(
        bst.predict(tbl_f32, device="metal", deterministic=True),
        bst.predict(tbl_f32, device="cpu"),
    )
    np.testing.assert_array_equal(
        bst.predict(tbl_f32, pred_leaf=True, device="metal"),
        bst.predict(tbl_f32, pred_leaf=True, device="cpu"),
    )

    cols_null = {}
    for i in range(20):
        arr_vals = X_dense[:, i].astype(np.float64)
        mask = np.zeros(len(arr_vals), dtype=bool)
        if i % 3 == 0:
            mask[i::17] = True
        cols_null[f"f{i}"] = pa.array(arr_vals, mask=mask, type=pa.float64())
    tbl_null = pa.concat_tables([pa.table(cols_null).slice(0, 500), pa.table(cols_null).slice(500)])
    np.testing.assert_array_equal(
        bst.predict(tbl_null, device="metal", deterministic=True),
        bst.predict(tbl_null, device="cpu"),
    )
    np.testing.assert_allclose(
        bst.predict(tbl_null.slice(0, 64), pred_contrib=True, device="metal", deterministic=True),
        bst.predict(tbl_null.slice(0, 64), pred_contrib=True, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )

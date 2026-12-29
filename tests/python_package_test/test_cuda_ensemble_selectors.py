# coding: utf-8
"""CUDA vs CPU parity tests for ensemble selectors and group-balanced blends (#1277)."""

from __future__ import annotations

import ctypes
import os
from typing import Any

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.ensemble import (
    _select_multiclass_weights_or_shares,
    fit_caruana_greedy,
    fit_group_balanced_blend,
    fit_multiclass_temperature_cv,
    fit_non_negative_logistic,
    fit_non_negative_ridge,
    select_and_merge_ensemble,
    select_ensemble_weights_cv,
    select_multiclass_ensemble_weights_cv,
    select_multiclass_ensemble_weights_cv_calibrated,
)

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


class _DeviceArray:
    """Minimal __cuda_array_interface__ buffer backed by libcudart cudaMalloc."""

    _cudart: Any = None

    @classmethod
    def _lib(cls) -> Any:
        if cls._cudart is None:
            lib = ctypes.CDLL("libcudart.so")
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.cudaMemcpy.restype = ctypes.c_int
            lib.cudaDeviceSynchronize.argtypes = []
            lib.cudaDeviceSynchronize.restype = ctypes.c_int
            cls._cudart = lib
        return cls._cudart

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.ascontiguousarray(arr)
        self._ptr = ctypes.c_void_p(0)
        self._nbytes = int(self._arr.nbytes)
        if self._nbytes > 0:
            rc = self._lib().cudaMalloc(ctypes.byref(self._ptr), self._nbytes)
            assert rc == 0, f"cudaMalloc failed: {rc}"
            rc = self._lib().cudaMemcpy(self._ptr, ctypes.c_void_p(self._arr.ctypes.data), self._nbytes, 1)
            assert rc == 0, f"cudaMemcpy H2D failed: {rc}"
            assert self._lib().cudaDeviceSynchronize() == 0
        self.__cuda_array_interface__ = {
            "shape": self._arr.shape,
            "typestr": self._arr.dtype.str,
            "data": (int(self._ptr.value or 0), False),
            "version": 3,
        }

    def to_numpy(self) -> np.ndarray:
        out = np.empty_like(self._arr)
        if self._nbytes > 0:
            rc = self._lib().cudaMemcpy(ctypes.c_void_p(out.ctypes.data), self._ptr, self._nbytes, 2)
            assert rc == 0, f"cudaMemcpy D2H failed: {rc}"
            assert self._lib().cudaDeviceSynchronize() == 0
        return out

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr is not None and ptr.value:
            self._lib().cudaFree(ptr)
            self._ptr = ctypes.c_void_p(0)


@_REQUIRES_CUDA
@pytest.mark.parametrize("standardize_members", [False, True])
@pytest.mark.parametrize("standardize_groups", [False, True])
def test_group_balanced_blend_cuda_parity(standardize_members: bool, standardize_groups: bool) -> None:
    rng = np.random.default_rng(1277)
    n, m = 4500, 7
    base = rng.normal(size=n)
    P = np.column_stack([base * (j + 1) + rng.normal(scale=0.3, size=n) + 5.0 * j for j in range(m)])
    P[:, 4] = 7.5  # constant column
    y = 1.5 * base + 0.3 + rng.normal(scale=0.2, size=n)
    sw = rng.uniform(0.1, 3.0, size=n)
    sw[::25] = 0.0
    folds = (np.arange(n) % 5).astype(np.uint8)
    groups = {"g0": [0, 1], "g1": [2, 3, 4], "g2": [5]}
    kw: dict[str, Any] = {
        "exclude": [6],
        "standardize_members": standardize_members,
        "standardize_groups": standardize_groups,
        "member_weights": {0: 1.0, 1: 2.0, 3: 0.0},
        "group_weights": {"g0": 1.0, "g1": 2.0, "g2": 0.5},
    }

    cpu = fit_group_balanced_blend(P, groups, y=y, fold_ids=folds, sample_weight=sw, **kw)

    # 1. Host arrays with explicit device="cuda"
    gpu_host = fit_group_balanced_blend(P, groups, y=y, fold_ids=folds, sample_weight=sw, device="cuda", **kw)
    np.testing.assert_allclose(gpu_host.weights, cpu.weights, atol=1e-11, rtol=1e-11)
    assert gpu_host.intercept == pytest.approx(cpu.intercept, abs=1e-11)
    assert gpu_host.oof_metric == pytest.approx(cpu.oof_metric, abs=1e-11)
    np.testing.assert_allclose(gpu_host.oof_prediction, cpu.oof_prediction, atol=1e-10)

    # 2. Device arrays (__cuda_array_interface__), including device out_oof_pred (zero D2H copy!)
    dP, dy, dsw, dfids = _DeviceArray(P), _DeviceArray(y), _DeviceArray(sw), _DeviceArray(folds)
    d_out = _DeviceArray(np.zeros(n, dtype=np.float64))
    gpu_dev = fit_group_balanced_blend(dP, groups, y=dy, fold_ids=dfids, sample_weight=dsw, out_oof_pred=d_out, **kw)
    assert gpu_dev.oof_prediction is d_out
    np.testing.assert_allclose(gpu_dev.weights, cpu.weights, atol=1e-11, rtol=1e-11)
    assert gpu_dev.intercept == pytest.approx(cpu.intercept, abs=1e-11)
    assert gpu_dev.oof_metric == pytest.approx(cpu.oof_metric, abs=1e-11)
    np.testing.assert_allclose(d_out.to_numpy(), cpu.oof_prediction, atol=1e-10)

    # 3. return_oof_prediction=False (weights + intercept + scalar loss only, zero row-sized D2H copy)
    gpu_nopred = fit_group_balanced_blend(
        dP, groups, y=dy, fold_ids=dfids, sample_weight=dsw, return_oof_prediction=False, **kw
    )
    assert gpu_nopred.oof_prediction is None
    np.testing.assert_allclose(gpu_nopred.weights, cpu.weights, atol=1e-11, rtol=1e-11)
    assert gpu_nopred.oof_metric == pytest.approx(cpu.oof_metric, abs=1e-11)


@_REQUIRES_CUDA
def test_group_balanced_blend_cuda_edge_cases() -> None:
    # Extreme offset, extreme weights, cancellation, underflow, held-out weight isolation
    both: dict[str, Any] = {"standardize_members": True, "standardize_groups": True, "device": "cuda"}
    offset = 2.0**42 + np.array([[-1.0], [1.0]])
    np.testing.assert_allclose(
        fit_group_balanced_blend(offset, {0: [0]}, **both).oof_prediction, [-1.0, 1.0], atol=1e-12
    )

    with pytest.raises(FalcataError, match="too small"):
        fit_group_balanced_blend(np.array([[0.0], [1e-200]]), {0: [0]}, **both)

    heavy = fit_group_balanced_blend(
        np.array([[1.0], [3.0]]), {0: [0]}, sample_weight=[5e307, 5e307], y=[4.0, 6.0], device="cuda"
    )
    assert heavy.oof_metric == pytest.approx(3.0)

    # Cancelling members produce exact 0 weight
    x = np.arange(1000) % 2.0
    res = fit_group_balanced_blend(np.c_[x, -0.3 * x + 5.0], {"g": [0, 1]}, **both)
    np.testing.assert_array_equal(res.weights, 0.0)

    # Outlier with tiny weight does not hide variance
    v = np.r_[1e8, np.arange(4095) % 2.0]
    w = np.r_[1e-10, np.ones(4095)]
    cpu = fit_group_balanced_blend(v[:, None], {"g": [0]}, standardize_members=True, sample_weight=w)
    gpu = fit_group_balanced_blend(
        _DeviceArray(v[:, None]), {"g": [0]}, standardize_members=True, sample_weight=_DeviceArray(w)
    )
    np.testing.assert_allclose(gpu.weights, cpu.weights, rtol=1e-9)

    # Held-out fold weight does not reach training side
    xh = np.array([[1.0], [3.0], [5.0], [7.0]]) * 1e-9
    res_h = fit_group_balanced_blend(
        _DeviceArray(xh),
        {0: [0]},
        standardize_members=True,
        sample_weight=[1.0, 1.0, 1e306, 1e306],
        fold_ids=[0, 0, 1, 1],
    )
    np.testing.assert_allclose(res_h.oof_prediction[2:], [3.0, 5.0], rtol=1e-12)

    # device="cpu" refuses CUDA arrays instead of silently copying
    with pytest.raises(ValueError, match="device='cpu'"):
        fit_group_balanced_blend(_DeviceArray(xh), {0: [0]}, device="cpu")


@_REQUIRES_CUDA
def test_direct_selectors_cuda_parity() -> None:
    rng = np.random.default_rng(77)
    n, m = 2400, 6
    s = rng.normal(size=n)
    X = np.column_stack([s * (0.6 + 0.1 * j) + rng.normal(scale=0.3 + 0.05 * j, size=n) for j in range(m)])
    X[:, 4] = 2.5  # constant column
    y_reg = 0.5 * X[:, 0] + 0.4 * X[:, 2] + 0.8 + rng.normal(scale=0.2, size=n)
    y_bin = (1.0 / (1.0 + np.exp(-(0.9 * X[:, 1] + 0.6 * X[:, 3] - 0.1))) > 0.5).astype(np.float64)
    sw = rng.uniform(0.5, 2.0, size=n)
    fids = (np.arange(n) % 4).astype(np.uint8)

    dX, dyr, dyb, dsw, df = (
        _DeviceArray(X),
        _DeviceArray(y_reg),
        _DeviceArray(y_bin),
        _DeviceArray(sw),
        _DeviceArray(fids),
    )

    for simplex in (False, True):
        wc, bc = fit_non_negative_ridge(X, y_reg, alpha=0.05, simplex=simplex, sample_weight=sw)
        wg, bg = fit_non_negative_ridge(dX, dyr, alpha=0.05, simplex=simplex, sample_weight=dsw)
        np.testing.assert_allclose(wg, wc, atol=1e-8)
        assert bg == pytest.approx(bc, abs=1e-8)

        wlc, blc = fit_non_negative_logistic(X, y_bin, alpha=0.05, simplex=simplex, sample_weight=sw)
        wlg, blg = fit_non_negative_logistic(dX, dyb, alpha=0.05, simplex=simplex, sample_weight=dsw)
        np.testing.assert_allclose(wlg, wlc, atol=1e-6)
        assert blg == pytest.approx(blc, abs=1e-6)

    for metric in ("mse", "logloss", "roc_auc", "pr_auc"):
        yc, yd = (y_reg, dyr) if metric == "mse" else (y_bin, dyb)
        wc, lc = fit_caruana_greedy(X, yc, metric=metric, max_steps=15, init_top_k=2, sample_weight=sw)
        wg, lg = fit_caruana_greedy(dX, yd, metric=metric, max_steps=15, init_top_k=2, sample_weight=dsw)
        np.testing.assert_allclose(wg, wc, atol=1e-6)
        assert lg == pytest.approx(lc, abs=1e-6)

    for method, es, yc, yd in (
        ("nn_ridge", 0, y_reg, dyr),
        ("nn_ridge_simplex", 0, y_reg, dyr),
        ("nn_logistic", 2, y_bin, dyb),
        ("nn_logistic_simplex", 2, y_bin, dyb),
    ):
        wc, bc, ac, lc = select_ensemble_weights_cv(
            X, yc, method=method, eval_space=es, fold_ids=fids, sample_weight=sw, alphas=[1e-3, 1e-1, 1.0]
        )
        wg, bg, ag, lg = select_ensemble_weights_cv(
            dX, yd, method=method, eval_space=es, fold_ids=df, sample_weight=dsw, alphas=[1e-3, 1e-1, 1.0]
        )
        assert ag == pytest.approx(ac)
        assert lg == pytest.approx(lc, abs=1e-6)
        assert bg == pytest.approx(bc, abs=1e-6)
        np.testing.assert_allclose(wg, wc, atol=1e-6)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("task", "method"),
    [
        ("regression", "best"),
        ("regression", "mean"),
        ("regression", "top_k"),
        ("regression", "caruana"),
        ("regression", "nn_ridge"),
        ("regression", "nn_ridge_simplex"),
        ("regression", "pearson_best"),
        ("regression", "pearson_top_k"),
        ("regression", "pearson_blend"),
        ("binary", "best"),
        ("binary", "mean"),
        ("binary", "prob_mean"),
        ("binary", "top_k"),
        ("binary", "caruana"),
        ("binary", "caruana_auc"),
        ("binary", "caruana_pr_auc"),
        ("binary", "nn_ridge"),
        ("binary", "nn_ridge_simplex"),
        ("binary", "nn_logistic"),
        ("binary", "nn_logistic_simplex"),
        ("binary", "caruana_pr_auc_calibrated"),
        ("binary", "caruana_auc_calibrated"),
        ("binary", "pr_auc_blend"),
        ("binary", "auc_blend"),
        ("binary", "roc_auc_optimal"),
        ("binary", "rank_mean"),
    ],
)
def test_select_and_merge_all_methods_cuda_parity(task: str, method: str) -> None:
    rng = np.random.default_rng(1337)
    n, m = 1000, 6
    s = rng.normal(size=n)
    X = np.column_stack([s + rng.normal(scale=0.35 * (j + 1), size=n) + 0.1 * j for j in range(m)])
    X[:, 5] = 1.0  # constant column
    y = (
        (1.3 * s + 0.2 + rng.normal(scale=0.25, size=n))
        if task == "regression"
        else (s + rng.normal(scale=0.3, size=n) > 0.1).astype(np.float64)
    )
    sw = rng.uniform(0.5, 1.5, size=n)
    fids = (np.arange(n) % 4).astype(np.uint8)
    alphas = (
        [0.0, 0.25, 0.5]
        if method == "pearson_blend"
        else ([1e-3, 1e-1, 1.0] if method not in ("pearson_best", "pearson_top_k") else None)
    )

    dX, dy, dsw, df = _DeviceArray(X), _DeviceArray(y), _DeviceArray(sw), _DeviceArray(fids)
    thr = "f1" if (task == "binary" and method != "rank_mean") else None

    cpu = select_and_merge_ensemble(
        X,
        y,
        task=task,
        method=method,
        fold_ids=fids,
        sample_weight=sw,
        alphas=alphas,
        top_k=3,
        caruana_steps=12,
        threshold_metric=thr,
    )
    gpu = select_and_merge_ensemble(
        dX,
        dy,
        task=task,
        method=method,
        fold_ids=df,
        sample_weight=dsw,
        alphas=alphas,
        top_k=3,
        caruana_steps=12,
        threshold_metric=thr,
    )
    assert gpu["prediction_space"] == cpu["prediction_space"]
    np.testing.assert_allclose(gpu["weights"], cpu["weights"], atol=1e-5)
    assert gpu["intercept"] == pytest.approx(cpu["intercept"], abs=1e-5)
    assert gpu["oof_metric"] == pytest.approx(cpu["oof_metric"], abs=1e-5)
    if thr is not None:
        assert gpu["threshold_stats"]["score"] == pytest.approx(cpu["threshold_stats"]["score"], abs=1e-6)

    # Also test top-level flc.select_ensemble_weights wrapper
    res_cpu = flc.select_ensemble_weights(
        X, y, task=task, method=method, fold_ids=fids, sample_weight=sw, alphas=alphas, top_k=3, caruana_steps=12
    )
    res_gpu = flc.select_ensemble_weights(
        dX, dy, task=task, method=method, fold_ids=df, sample_weight=dsw, alphas=alphas, top_k=3, caruana_steps=12
    )
    np.testing.assert_allclose(res_gpu.weights, res_cpu.weights, atol=1e-5)
    assert res_gpu.oof_metric == pytest.approx(res_cpu.oof_metric, abs=1e-5)


@_REQUIRES_CUDA
def test_multiclass_and_temperature_cuda_parity() -> None:
    rng = np.random.default_rng(2026)
    n, m, c = 1200, 5, 4
    y = rng.integers(0, c, size=n).astype(np.float64)
    sw = rng.uniform(0.5, 2.0, size=n)
    fids = (np.arange(n) % 4).astype(np.uint8)
    X = rng.normal(scale=0.6, size=(n, m, c))
    for i in range(n):
        yi = int(y[i])
        for j in range(m):
            X[i, j, yi] += 1.4 - 0.15 * j
    X_shares = np.exp(0.5 * X)
    X_shares /= X_shares.sum(axis=2, keepdims=True)

    dX, dXs, dy, dsw, df = (
        _DeviceArray(X),
        _DeviceArray(X_shares),
        _DeviceArray(y),
        _DeviceArray(sw),
        _DeviceArray(fids),
    )

    # Plain multiclass CV
    wc, bc, ac, lc = select_multiclass_ensemble_weights_cv(
        X, y, fold_ids=fids, sample_weight=sw, alphas=[1e-3, 1e-1, 1.0]
    )
    wg, bg, ag, lg = select_multiclass_ensemble_weights_cv(
        dX, dy, fold_ids=df, sample_weight=dsw, alphas=[1e-3, 1e-1, 1.0]
    )
    assert ag == pytest.approx(ac)
    assert lg == pytest.approx(lc, abs=1e-6)
    np.testing.assert_allclose(wg, wc, atol=1e-6)
    np.testing.assert_allclose(bg, bc, atol=1e-6)

    # Calibrated multiclass CV
    wc2, bc2, ac2, lc2, tc2, apc2 = select_multiclass_ensemble_weights_cv_calibrated(
        X, y, fold_ids=fids, sample_weight=sw, alphas=[1e-3, 1e-1, 1.0], calibrate_temperature=True
    )
    wg2, bg2, ag2, lg2, tg2, apg2 = select_multiclass_ensemble_weights_cv_calibrated(
        dX, dy, fold_ids=df, sample_weight=dsw, alphas=[1e-3, 1e-1, 1.0], calibrate_temperature=True
    )
    assert apg2 == apc2
    assert tg2 == pytest.approx(tc2, abs=1e-6)
    assert lg2 == pytest.approx(lc2, abs=1e-6)
    np.testing.assert_allclose(wg2, wc2, atol=1e-6)
    np.testing.assert_allclose(bg2, bc2, atol=1e-6)

    # Forest class_shares
    ws_c, bs_c, _, ls_c, _, _, cs_c = _select_multiclass_weights_or_shares(
        X_shares, y, fold_ids=fids, sample_weight=sw, alphas=[1e-3, 1e-1, 1.0], forest_shares=True
    )
    ws_g, bs_g, _, ls_g, _, _, cs_g = _select_multiclass_weights_or_shares(
        dXs, dy, fold_ids=df, sample_weight=dsw, alphas=[1e-3, 1e-1, 1.0], forest_shares=True
    )
    assert cs_g == cs_c
    assert ls_g == pytest.approx(ls_c, abs=1e-6)
    np.testing.assert_allclose(ws_g, ws_c, atol=1e-5)
    np.testing.assert_allclose(bs_g, bs_c, atol=1e-5)

    # Standalone temperature scaling
    logits = X.mean(axis=1) * 2.5
    tc_res = fit_multiclass_temperature_cv(logits, y, fold_ids=fids, sample_weight=sw)
    tg_res = fit_multiclass_temperature_cv(_DeviceArray(logits), dy, fold_ids=df, sample_weight=dsw)
    assert tg_res["applied"] == tc_res["applied"]
    assert tg_res["temperature"] == pytest.approx(tc_res["temperature"], abs=1e-6)
    assert tg_res["cal_cv_loss"] == pytest.approx(tc_res["cal_cv_loss"], abs=1e-6)


@_REQUIRES_CUDA
def test_cuda_ensemble_adversarial_edge_cases() -> None:
    """Regression tests covering large-row transpose, NaN validation, cancellation, subnormals, streams, and >64 classes."""
    # 1. Row count > 65535 * 32 = 2,097,120 (must not hit CUDA grid.y limit in transpose)
    n_big = 2_097_121
    y_big = (np.arange(n_big) & 1).astype(np.float64)
    X_big = np.column_stack([y_big + 0.1, 1.0 - y_big]).astype(np.float64)
    wg_big, lg_big = fit_caruana_greedy(X_big, y_big, metric="roc_auc", max_steps=1, device="cuda")
    np.testing.assert_allclose(wg_big, [1.0, 0.0], atol=1e-12)
    assert lg_big == pytest.approx(0.0, abs=1e-12)

    # 2. Regression nn_ridge rejects NaN under allow_non_finite=True (matches CPU)
    rng = np.random.default_rng(7)
    X_nan = rng.normal(size=(64, 3))
    y_nan = X_nan[:, 0].copy()
    X_nan[5, 1] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="must be finite"):
        flc.select_ensemble_weights(X_nan, y_nan, task="regression", method="nn_ridge", device="cuda")

    # 3. Negative / NaN alphas rejected inside SelectAndMergeCUDA
    X_ok = rng.normal(size=(64, 3))
    y_ok = X_ok[:, 0].copy()
    for bad_alphas in ([-1.0], [0.1, float("nan")]):
        with pytest.raises(flc.basic.FalcataError, match="must be finite and >= 0"):
            select_and_merge_ensemble(
                X_ok, y_ok, task="regression", method="nn_ridge", alphas=bad_alphas, device="cuda"
            )

    # 4. Caruana MSE Gram cancellation fallback
    X_cancel = np.array([[-1e9, 1_000_000_002.0, 1_000_000_001.0]], dtype=np.float64)
    y_cancel = np.array([0.0], dtype=np.float64)
    wc_c, lc_c = fit_caruana_greedy(X_cancel, y_cancel, metric="mse", max_steps=2, init_top_k=0)
    wg_c, lg_c = fit_caruana_greedy(X_cancel, y_cancel, metric="mse", max_steps=2, init_top_k=0, device="cuda")
    np.testing.assert_allclose(wg_c, wc_c, atol=1e-12)
    assert lg_c == pytest.approx(lc_c, abs=1e-12)

    # 5. Subnormal weights in group-balanced blend & overflow-sum weights in Pearson
    X_sub = np.array([[1.0], [3.0]], dtype=np.float64)
    y_sub = np.array([4.0, 6.0], dtype=np.float64)
    sw_sub = np.array([1e-310, 1e-310], dtype=np.float64)
    gb_c = fit_group_balanced_blend(
        X_sub, {"g": [0]}, y=y_sub, sample_weight=sw_sub, standardize_members=False, standardize_groups=False
    )
    gb_g = fit_group_balanced_blend(
        X_sub,
        {"g": [0]},
        y=y_sub,
        sample_weight=sw_sub,
        standardize_members=False,
        standardize_groups=False,
        device="cuda",
    )
    assert gb_g.oof_metric == pytest.approx(gb_c.oof_metric, abs=1e-12)

    X_ov = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]], dtype=np.float64)
    y_ov = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    sw_ov = np.array([1e308, 1e308, 1e308], dtype=np.float64)
    pr_c = select_and_merge_ensemble(X_ov, y_ov, task="regression", method="pearson_best", sample_weight=sw_ov)
    pr_g = select_and_merge_ensemble(
        X_ov, y_ov, task="regression", method="pearson_best", sample_weight=sw_ov, device="cuda"
    )
    np.testing.assert_allclose(pr_g["weights"], pr_c["weights"], atol=1e-12)

    # 6. Read-only, non-ndarray, aliased out_oof_pred, and invalid CUDA stream=0 rejected
    ro = np.zeros(2, dtype=np.float64)
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        fit_group_balanced_blend(X_sub, {"g": [0]}, y=y_sub, out_oof_pred=ro, device="cuda")
    with pytest.raises(ValueError, match="ndarray"):
        fit_group_balanced_blend(X_sub, {"g": [0]}, y=y_sub, out_oof_pred=[0.0, 0.0], device="cuda")
    with pytest.raises(ValueError, match="overlap"):
        fit_group_balanced_blend(X_sub, {"g": [0]}, y=y_sub, out_oof_pred=y_sub, device="cuda")

    class _BadStreamArray:
        def __init__(self, base: _DeviceArray, *, read_only: bool = False, stream: int | None = None) -> None:
            self._base = base
            self._ro = read_only
            self._stream = stream

        @property
        def __cuda_array_interface__(self) -> dict[str, object]:
            cai = dict(self._base.__cuda_array_interface__)
            cai["data"] = (cai["data"][0], self._ro)  # type: ignore[index]
            if self._stream is not None:
                cai["stream"] = self._stream
            return cai

    d_sub = _DeviceArray(X_sub)
    d_y_sub = _DeviceArray(y_sub)
    with pytest.raises(ValueError, match="writable"):
        fit_group_balanced_blend(d_sub, {"g": [0]}, y=d_y_sub, out_oof_pred=_BadStreamArray(d_y_sub, read_only=True))
    with pytest.raises(ValueError, match="overlap"):
        fit_group_balanced_blend(d_sub, {"g": [0]}, y=d_y_sub, out_oof_pred=d_y_sub)
    with pytest.raises(ValueError, match="stream"):
        fit_group_balanced_blend(_BadStreamArray(d_sub, stream=0), {"g": [0]}, y=d_y_sub)

    # 7. Multiclass > 64 classes exercises centered device-scratch Hessian fallback
    n_mc, m_mc, c_mc = 120, 4, 70
    lat = rng.normal(size=(n_mc, c_mc)) + 1e4  # large common offset tests centering precision
    y_mc = np.argmax(lat + rng.normal(scale=0.5, size=(n_mc, c_mc)), axis=1).astype(np.float64)
    X_mc = np.stack([lat + rng.normal(scale=0.4 * (j + 1), size=(n_mc, c_mc)) for j in range(m_mc)], axis=1)
    wc_mc, bc_mc, ac_mc, lc_mc = select_multiclass_ensemble_weights_cv(X_mc, y_mc, alphas=[0.1])
    wg_mc, bg_mc, ag_mc, lg_mc = select_multiclass_ensemble_weights_cv(X_mc, y_mc, alphas=[0.1], device="cuda")
    assert ag_mc == pytest.approx(ac_mc)
    assert lg_mc == pytest.approx(lc_mc, abs=1e-6)
    np.testing.assert_allclose(wg_mc, wc_mc, atol=1e-5)
    np.testing.assert_allclose(bg_mc, bc_mc, atol=1e-5)

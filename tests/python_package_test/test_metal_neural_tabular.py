# coding: utf-8
"""Metal GPU parity, gradient, raw-margin, multi-chunk, and C API tests for NeuralTabularModel."""

from __future__ import annotations

import ctypes
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _has_metal_predictor, _safe_call
from falcata.diverse_ensemble import DiverseEnsemble

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_metal_neural_tabular_fit_predict_parity_all_tasks(task: str) -> None:
    """Metal GPU TabM training, 1-epoch gradients, raw margins, and predictions match CPU."""
    rng = np.random.default_rng(123 if task == "regression" else (456 if task == "binary" else 789))
    n_rows, n_num, n_cat = 600, 10, 3
    X_num = rng.standard_normal((n_rows, n_num)).astype(np.float32)
    X_num[::29, 0] = np.nan
    X_cat = rng.integers(0, 6, size=(n_rows, n_cat), dtype=np.int32)
    X_cat[::37, 1] = -1
    fold_ids = (np.arange(n_rows) % 3).astype(np.int32)

    signal = 1.5 * np.nan_to_num(X_num[:, 0]) - 0.9 * X_num[:, 1] + 0.4 * (X_cat[:, 0] == 2).astype(np.float32)
    if task == "regression":
        y = (10.0 + 3.0 * signal + rng.normal(0.0, 0.3, n_rows)).astype(np.float64)
        num_class = 1
    elif task == "binary":
        probs = 1.0 / (1.0 + np.exp(-2.0 * signal))
        y = (rng.random(n_rows) < probs).astype(np.float64)
        num_class = 1
    else:
        logits = np.column_stack([signal, -signal, 0.5 * X_num[:, 2] - 0.3 * signal, -0.4 * X_num[:, 3]])
        y = np.argmax(logits + rng.normal(0.0, 0.3, logits.shape), axis=1).astype(np.float64)
        num_class = 4

    # 1-epoch tight gradient verification (shared shuffle & dropout=0 streams -> tightly matching OOF)
    kw1 = {
        "task": task,
        "num_class": num_class,
        "k_members": 4,
        "hidden_dim": 64,
        "max_epochs": 1,
        "patience": 5,
        "dropout": 0.0,
        "seed": 42,
    }
    m1_cpu = flc.NeuralTabularModel(**kw1, device_type="cpu").fit_cv(X_num, X_cat, y, fold_ids)
    m1_mtl = flc.NeuralTabularModel(**kw1, device_type="metal").fit_cv(X_num, X_cat, y, fold_ids)
    np.testing.assert_allclose(m1_mtl.oof_, m1_cpu.oof_, rtol=2e-3, atol=2e-3)

    # Full multi-epoch training parity
    kw = {**kw1, "max_epochs": 25, "patience": 8}
    m_cpu = flc.NeuralTabularModel(**kw, device_type="cpu").fit_cv(X_num, X_cat, y, fold_ids)
    m_mtl = flc.NeuralTabularModel(**kw, device_type="metal").fit_cv(X_num, X_cat, y, fold_ids)
    m_auto = flc.NeuralTabularModel(**kw, device_type="auto").fit_cv(X_num, X_cat, y, fold_ids)

    assert np.isfinite(m_mtl.cv_loss_)
    assert np.isfinite(m_auto.cv_loss_)
    assert np.all(np.isfinite(m_mtl.oof_))
    assert m_mtl.cv_loss_ == pytest.approx(m_cpu.cv_loss_, rel=0.05, abs=0.03)
    assert m_auto.cv_loss_ == pytest.approx(m_mtl.cv_loss_, rel=0.02, abs=0.02)

    X_te_num = rng.standard_normal((320, n_num)).astype(np.float32)
    X_te_num[::23, 2] = np.nan
    X_te_cat = rng.integers(0, 7, size=(320, n_cat), dtype=np.int32)
    X_te_cat[::31, 0] = -1

    for raw in (False, True):
        p_mtl = m_mtl.predict(X_te_num, X_te_cat, raw_score=raw, device_type="metal")
        p_cpu = m_mtl.predict(X_te_num, X_te_cat, raw_score=raw, device_type="cpu")
        p_auto = m_mtl.predict(X_te_num, X_te_cat, raw_score=raw, device_type="auto")
        np.testing.assert_allclose(p_mtl, p_cpu, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(p_auto, p_mtl, rtol=1e-4, atol=1e-4)

    # Serialization round-trip preserves Metal predictions
    assert len(m_mtl.to_bytes()) > 0
    m_rt = pickle.loads(pickle.dumps(m_mtl))
    p_rt = m_rt.predict(X_te_num, X_te_cat, device_type="metal")
    np.testing.assert_allclose(p_rt, m_mtl.predict(X_te_num, X_te_cat, device_type="metal"), rtol=1e-5, atol=1e-5)

    # Empty batch prediction works and rejects invalid device_type
    p_empty = m_mtl.predict(X_te_num[:0], X_te_cat[:0], device_type="metal")
    assert p_empty.shape[0] == 0
    with pytest.raises(ValueError, match="device_type"):
        m_mtl.predict(X_te_num[:0], X_te_cat[:0], device_type="bogus")


def test_metal_neural_tabular_high_confidence_binary_raw_margins_and_multichunk() -> None:
    """Verify dual-sigmoid exactness on high-confidence binary logits and multi-chunk val/predict offsets."""
    rng = np.random.default_rng(515)
    # n_rows=1800 with 2 folds -> n_va=900 > 512 (multi-chunk val) and n_te=1300 > 1024 (multi-chunk predict)
    # batch_size=128 (n_tr=900 -> 7 full batches + remainder), hidden_dim=128
    n_rows = 1800
    X_num = rng.standard_normal((n_rows, 8)).astype(np.float32)
    # Cleanly linearly separable signal produces confident logits |z| ~ 8..14
    y = (X_num[:, 0] + 0.7 * X_num[:, 1] > 0.0).astype(np.float64)
    fold_ids = (np.arange(n_rows) % 2).astype(np.int32)

    m = flc.NeuralTabularModel(
        task="binary",
        k_members=4,
        hidden_dim=128,
        max_epochs=35,
        patience=35,
        learning_rate=5e-3,
        dropout=0.0,
        device_type="metal",
        seed=17,
    ).fit_cv(X_num, None, y, fold_ids)

    X_te = rng.standard_normal((1300, 8)).astype(np.float32)
    X_te[:20, 0] = 6.0  # force confident positive margins
    X_te[20:40, 0] = -6.0  # force confident negative margins
    raw_mtl = m.predict(X_te, None, raw_score=True, device_type="metal")
    raw_cpu = m.predict(X_te, None, raw_score=True, device_type="cpu")
    assert float(np.max(raw_cpu)) > 6.0
    np.testing.assert_allclose(raw_mtl, raw_cpu, rtol=1e-3, atol=1e-3)


def test_metal_neural_tabular_edge_shapes_capi_ex2_and_diverse_ensemble() -> None:
    """Test odd GEMM dims, dropout, C API Ex2 device validation, time_limit, and DiverseEnsemble Metal routing."""
    rng = np.random.default_rng(909)
    n_rows = 135
    fold_ids = (np.arange(n_rows) % 3).astype(np.int32)

    # Odd hidden_dim=37, skipped 1-row final batch, dropout > 0
    X_num = rng.standard_normal((n_rows, 5)).astype(np.float32)
    y = (2.0 * X_num[:, 0] - X_num[:, 1] + rng.normal(0, 0.2, n_rows)).astype(np.float64)
    m_num = flc.NeuralTabularModel(
        task="regression",
        k_members=3,
        hidden_dim=37,
        max_epochs=10,
        patience=5,
        dropout=0.15,
        device_type="metal",
        seed=7,
    ).fit_cv(X_num, None, y, fold_ids, time_limit=30.0)
    np.testing.assert_allclose(
        m_num.predict(X_num, None, device_type="metal"),
        m_num.predict(X_num, None, device_type="cpu"),
        rtol=1e-4,
        atol=1e-4,
    )

    # Categorical-only
    X_cat = rng.integers(0, 10, size=(n_rows, 4), dtype=np.int32)
    y_bin = ((X_cat[:, 0] + X_cat[:, 1]) > 8).astype(np.float64)
    m_cat = flc.NeuralTabularModel(
        task="binary",
        k_members=5,
        hidden_dim=48,
        max_epochs=10,
        patience=5,
        dropout=0.1,
        device_type="metal",
        seed=9,
    ).fit_cv(None, X_cat, y_bin, fold_ids)
    np.testing.assert_allclose(
        m_cat.predict(None, X_cat, device_type="metal"),
        m_cat.predict(None, X_cat, device_type="cpu"),
        rtol=1e-4,
        atol=1e-4,
    )

    # Direct C API FLC_NeuralTabularFitCVEx2 / PredictEx2 device_mode validation (including empty predict)
    oof = np.empty(n_rows, dtype=np.float64)
    cv_loss = ctypes.c_double(0.0)
    handle = ctypes.c_void_p(0)
    tl_hit = ctypes.c_int(0)
    # Invalid device_mode=99 must fail
    ret_bad = _LIB.FLC_NeuralTabularFitCVEx2(
        X_num.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(n_rows),
        ctypes.c_int32(5),
        None,
        ctypes.c_int32(0),
        y.ctypes.data_as(ctypes.c_void_p),
        fold_ids.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int32(0),
        ctypes.c_int32(1),
        ctypes.c_int32(2),
        ctypes.c_int32(32),
        ctypes.c_int32(3),
        ctypes.c_int32(3),
        ctypes.c_float(2e-3),
        ctypes.c_float(1e-3),
        ctypes.c_float(0.0),
        ctypes.c_uint64(42),
        ctypes.c_int32(99),
        ctypes.c_int32(0),
        ctypes.c_double(0.0),
        oof.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(cv_loss),
        ctypes.byref(handle),
        ctypes.byref(tl_hit),
    )
    assert ret_bad != 0

    _safe_call(
        _LIB.FLC_NeuralTabularFitCVEx2(
            X_num.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(n_rows),
            ctypes.c_int32(5),
            None,
            ctypes.c_int32(0),
            y.ctypes.data_as(ctypes.c_void_p),
            fold_ids.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(0),
            ctypes.c_int32(1),
            ctypes.c_int32(2),
            ctypes.c_int32(32),
            ctypes.c_int32(3),
            ctypes.c_int32(3),
            ctypes.c_float(2e-3),
            ctypes.c_float(1e-3),
            ctypes.c_float(0.0),
            ctypes.c_uint64(42),
            ctypes.c_int32(2),
            ctypes.c_int32(0),
            ctypes.c_double(0.0),
            oof.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(cv_loss),
            ctypes.byref(handle),
            ctypes.byref(tl_hit),
        )
    )
    try:
        # Empty predict with invalid device_mode=99 must still fail
        ret_empty_bad = _LIB.FLC_NeuralTabularPredictEx2(
            handle,
            None,
            ctypes.c_int64(0),
            ctypes.c_int32(5),
            None,
            ctypes.c_int32(0),
            ctypes.c_int32(99),
            ctypes.c_int32(0),
            ctypes.c_int64(0),
            None,
        )
        assert ret_empty_bad != 0
    finally:
        _safe_call(_LIB.FLC_NeuralTabularFree(handle))

    # DiverseEnsemble with device_type="metal" routes NeuralTabularModel to Metal
    ens = DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        device_type="metal",
        neural_tabular=True,
        neural_max_epochs=6,
        seed=42,
    ).fit(X_num, y)
    assert np.all(np.isfinite(ens.predict(X_num)))

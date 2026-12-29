"""Tests for PR 25: Native C++/CUDA TabM-mini NeuralTabularModel and RFFKernelModel v2 (multiclass & wide)."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

import falcata as flc
from falcata.basic import FalcataError
from falcata.diverse_ensemble import DiverseEnsemble

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_mixed_dataset(n_rows: int = 700, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_num = rng.normal(size=(n_rows, 10)).astype(np.float32)
    X_num[rng.random(X_num.shape) < 0.08] = np.nan
    X_cat = rng.integers(0, 16, size=(n_rows, 3)).astype(np.int32)
    X_cat[rng.random(X_cat.shape) < 0.05] = -1
    x0 = np.nan_to_num(X_num[:, 0])
    x1 = np.nan_to_num(X_num[:, 1])
    cat_eff = np.where(X_cat[:, 0] >= 0, (X_cat[:, 0] % 4) * 0.45 - 0.6, 0.0)
    signal = np.sin(2.0 * x0) + 0.55 * (x1**2) + cat_eff
    y_reg = (signal + rng.normal(0.0, 0.25, size=n_rows)).astype(np.float64)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float64)
    y_mc = np.digitize(y_reg, np.quantile(y_reg, [0.25, 0.5, 0.75])).astype(np.float64)
    fids = (np.arange(n_rows) % 4).astype(np.int32)
    return X_num, X_cat, y_reg, y_bin, y_mc, fids


@pytest.mark.parametrize("device_type", DEVICES)
def test_neural_tabular_standalone_all_tasks_parity_and_pickle(device_type):
    X_num, X_cat, y_reg, y_bin, y_mc, fids = _make_mixed_dataset(n_rows=800, seed=13)
    n_tr = 500  # n_te = 300 >= 256 exercises CUDA PredictNeuralTabularFoldCUDA vs CPU parity directly
    X_num_te = X_num[n_tr:].copy()
    X_cat_te = X_cat[n_tr:].copy()
    # Inject unseen/negative categories, extreme values, and all-NaN row at inference
    X_cat_te[0, :] = 99999
    X_cat_te[1, :] = -1
    X_num_te[2, :] = np.nan
    X_num_te[3, 0] = 1e6

    # Regression
    m_reg = flc.NeuralTabularModel(
        task="regression",
        k_members=4,
        hidden_dim=64,
        max_epochs=45,
        patience=10,
        device_type=device_type,
        seed=42,
    ).fit_cv(X_num[:n_tr], X_cat[:n_tr], y_reg[:n_tr], fids[:n_tr])
    p_reg = m_reg.predict(X_num_te, X_cat_te, device_type=device_type)
    assert p_reg.shape == (len(X_num_te),)
    assert np.all(np.isfinite(p_reg))
    assert root_mean_squared_error(y_reg[n_tr:], p_reg) < 0.70

    # Exact CPU vs CUDA forward parity on identical weights
    if device_type == "cuda":
        p_reg_cpu = m_reg.predict(X_num_te, X_cat_te, device_type="cpu")
        np.testing.assert_allclose(p_reg, p_reg_cpu, rtol=1e-4, atol=1e-4)

    # Pickle / binary round-trip parity
    m_reg_pkl = pickle.loads(pickle.dumps(m_reg))
    np.testing.assert_allclose(m_reg_pkl.predict(X_num_te, X_cat_te, device_type=device_type), p_reg, atol=1e-12)

    # Binary
    m_bin = flc.NeuralTabularModel(
        task="binary",
        k_members=4,
        hidden_dim=64,
        max_epochs=45,
        patience=10,
        device_type=device_type,
        seed=42,
    ).fit_cv(X_num[:n_tr], X_cat[:n_tr], y_bin[:n_tr], fids[:n_tr])
    p_bin = m_bin.predict(X_num_te, X_cat_te, device_type=device_type)
    assert p_bin.shape == (len(X_num_te),)
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))
    assert roc_auc_score(y_bin[n_tr:], p_bin) > 0.85
    if device_type == "cuda":
        np.testing.assert_allclose(p_bin, m_bin.predict(X_num_te, X_cat_te, device_type="cpu"), rtol=1e-4, atol=1e-4)

    # Multiclass (4 classes)
    m_mc = flc.NeuralTabularModel(
        task="multiclass",
        num_class=4,
        k_members=4,
        hidden_dim=64,
        max_epochs=45,
        patience=10,
        device_type=device_type,
        seed=42,
    ).fit_cv(X_num[:n_tr], X_cat[:n_tr], y_mc[:n_tr], fids[:n_tr])
    p_mc = m_mc.predict(X_num_te, X_cat_te, device_type=device_type)
    assert p_mc.shape == (len(X_num_te), 4)
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-6)
    assert log_loss(y_mc[n_tr:], p_mc) < 0.95
    if device_type == "cuda":
        np.testing.assert_allclose(p_mc, m_mc.predict(X_num_te, X_cat_te, device_type="cpu"), rtol=1e-4, atol=1e-4)


def test_rff_kernel_v2_multiclass_and_wide():
    rng = np.random.default_rng(7)
    n_rows = 800
    X = rng.normal(size=(n_rows, 80)).astype(np.float32)  # wide > 64 cols
    X[rng.random(X.shape) < 0.05] = np.nan
    f = (
        1.5 * np.nan_to_num(X[:, 0])
        - 1.2 * np.nan_to_num(X[:, 1])
        + 0.9 * np.sin(1.5 * np.nan_to_num(X[:, 2]))
        + 0.7 * np.nan_to_num(X[:, 3])
    )
    y_mc = np.digitize(f, np.quantile(f, [0.25, 0.5, 0.75])).astype(np.float64)
    fids = (np.arange(n_rows) % 4).astype(np.int32)

    rff = flc.RFFKernelModel(task="multiclass", num_class=4, n_rff=128, seed=42).fit_cv(X[:640], y_mc[:640], fids[:640])
    assert rff.oof_ is not None
    assert rff.oof_.shape == (640, 4)
    assert rff.weights_ is not None
    assert rff.weights_.shape == (4, 1 + 80 + 128)
    probs = rff.predict(X[640:])
    assert probs.shape == (160, 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert log_loss(y_mc[640:], probs) < 0.95


@pytest.mark.parametrize("device_type", DEVICES)
def test_diverse_ensemble_neural_and_rff_v2_integration(device_type):
    X_num, X_cat, y_reg, y_bin, y_mc, _ = _make_mixed_dataset(n_rows=560, seed=99)
    df = pd.DataFrame({f"n{j}": X_num[:, j] for j in range(X_num.shape[1])})
    for c in range(X_cat.shape[1]):
        df[f"c{c}"] = pd.Categorical([None if v < 0 else f"v{v}" for v in X_cat[:, c]])
    n_tr = 440
    df_tr, df_te = df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)

    # 1) Regression with both neural_tabular=True and rff_kernel=True
    ens_reg = DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        batch_mode="by_family",
        device_type=device_type,
        seed=42,
        neural_tabular=True,
        neural_k=4,
        neural_hidden_dim=64,
        neural_max_epochs=45,
        rff_kernel=True,
        rff_n_features=64,
    ).fit(df_tr, y_reg[:n_tr])
    assert ens_reg.neural_applied_
    assert ens_reg.rff_applied_
    pred_reg = ens_reg.predict(df_te)
    assert pred_reg.shape == (len(df_te),)
    assert np.all(np.isfinite(pred_reg))
    assert root_mean_squared_error(y_reg[n_tr:], pred_reg) < 0.70

    # Pickle round-trip preserves exact predictions
    ens_pkl = pickle.loads(pickle.dumps(ens_reg))
    np.testing.assert_allclose(ens_pkl.predict(df_te), pred_reg, rtol=1e-5, atol=1e-5)

    # If neural or rff survived selection, to_booster() exports a native FLCC v2 CompositeBoosting Booster.
    if ens_reg.neural_weight_ > 0.0 or ens_reg.rff_weight_ > 0.0:
        bst_reg = ens_reg.to_booster()
        assert bst_reg.is_composite is True
        assert bst_reg.composite_kind == "hybrid_additive"
        np.testing.assert_allclose(bst_reg.predict(df_te), pred_reg, rtol=1e-6, atol=1e-6)
        rt_bin = flc.Booster(model_bin=bst_reg.model_to_binary())
        np.testing.assert_allclose(rt_bin.predict(df_te), pred_reg, rtol=1e-6, atol=1e-6)

    # 2) Multiclass with BOTH neural_tabular=True AND rff_kernel=True
    ens_mc = DiverseEnsemble(
        task="multiclass",
        num_class=4,
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_oblique=False,
        batch_mode="by_family",
        device_type=device_type,
        seed=42,
        neural_tabular=True,
        neural_k=4,
        neural_hidden_dim=64,
        neural_max_epochs=45,
        rff_kernel=True,
        rff_n_features=64,
    ).fit(df_tr, y_mc[:n_tr].astype(np.int32))
    assert ens_mc.neural_applied_
    assert ens_mc.rff_applied_
    proba_mc = ens_mc.predict_proba(df_te)
    assert proba_mc.shape == (len(df_te), 4)
    np.testing.assert_allclose(proba_mc.sum(axis=1), 1.0, atol=1e-6)
    assert log_loss(y_mc[n_tr:], proba_mc) < 1.05

    # 3) Preset defaults: max/tabarena enable auto when compression=None; standard & compressed keep False
    assert DiverseEnsemble(task="binary", preset="max").neural_tabular == "auto"
    assert DiverseEnsemble(task="multiclass", preset="tabarena").rff_kernel == "auto"
    assert DiverseEnsemble(task="binary", preset="standard").neural_tabular is False
    assert DiverseEnsemble(task="binary", preset="max", compression="auto").neural_tabular is False


def test_pr25_validation_and_malformed_bytes():
    with pytest.raises(ValueError, match="k_members"):
        flc.NeuralTabularModel(k_members=0)
    with pytest.raises(ValueError, match="hidden_dim"):
        flc.NeuralTabularModel(hidden_dim=8)
    with pytest.raises(ValueError, match="num_class"):
        flc.NeuralTabularModel(task="multiclass", num_class=1)
    with pytest.raises(ValueError, match="neural_tabular"):
        DiverseEnsemble(neural_tabular="bad")
    with pytest.raises(ValueError, match="neural_k"):
        DiverseEnsemble(neural_k=32)

    # Corrupted / truncated payload rejected cleanly
    m = flc.NeuralTabularModel()
    with pytest.raises(FalcataError, match="buffer too small|invalid magic"):
        m.__setstate__({"_serialized_bytes": b"NOT_FLNT_PAYLOAD_DATA_12345678901234567890"})
    with pytest.raises(ValueError, match="dropout"):
        flc.NeuralTabularModel(dropout=0.75)


def test_pr25_review_regressions_memory_math_and_edge_cases():
    """Targeted regression tests for every CRITICAL/HIGH/MEDIUM finding from PR 25 dual review."""
    rng = np.random.default_rng(2026)

    # 1) C1: Mutable Python metadata (num_class/task/n_num_) cannot cause native buffer overrun,
    #    and unpickling reconciles metadata from the authoritative native handle.
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y_mc = (np.arange(120) % 4).astype(np.float64)
    fids = (np.arange(120) % 3).astype(np.int32)
    m4 = flc.NeuralTabularModel(
        task="multiclass", num_class=4, k_members=2, hidden_dim=32, max_epochs=5, device_type="cpu", seed=7
    ).fit_cv(X, None, y_mc, fids)
    p_orig = m4.predict(X[:10])
    assert p_orig.shape == (10, 4)
    # Tamper with Python attributes: predict() must still use native dimensions and return (10, 4) safely!
    m4.num_class = 2
    m4.task = "binary"
    p_tampered = m4.predict(X[:10])
    np.testing.assert_allclose(p_tampered, p_orig, atol=1e-12)
    # Tampered pickle state restores authoritative native metadata!
    raw = m4.to_bytes()
    m_restored = flc.NeuralTabularModel()
    m_restored.__setstate__({"_serialized_bytes": raw, "task": "binary", "num_class": 1, "n_num_": 1, "n_cat_": 99})
    assert m_restored.task == "multiclass"
    assert m_restored.num_class == 4
    assert m_restored.n_num_ == 4
    assert m_restored.n_cat_ == 0
    np.testing.assert_allclose(m_restored.predict(X[:10]), p_orig, atol=1e-12)

    # Truncated valid payload & corrupted tensors cleanly rejected
    for cut in [16, len(raw) // 2, len(raw) - 1]:
        m_bad = flc.NeuralTabularModel()
        with pytest.raises(FalcataError, match="buffer too small|truncated"):
            m_bad.__setstate__({"_serialized_bytes": raw[:cut]})

    # 2) H4: Categorical-only input with all unique/rare levels (< 3 occurrences) fits, predicts, and pickles cleanly
    X_cat_rare = np.arange(36, dtype=np.int32).reshape(12, 3)
    y_bin_12 = (np.arange(12) % 2).astype(np.float64)
    fids_12 = (np.arange(12) % 3).astype(np.int32)
    m_rare = flc.NeuralTabularModel(
        task="binary", k_members=2, hidden_dim=16, max_epochs=4, device_type="cpu", seed=1
    ).fit_cv(None, X_cat_rare, y_bin_12, fids_12)
    p_rare = m_rare.predict(None, X_cat_rare)
    assert p_rare.shape == (12,)
    assert np.all(np.isfinite(p_rare))
    m_rare_rt = pickle.loads(pickle.dumps(m_rare))
    np.testing.assert_allclose(m_rare_rt.predict(None, X_cat_rare), p_rare, atol=1e-12)

    # 3) H5: 2-class Böhning MM multiclass RFF converges cleanly to exact analytic log-odds (no oscillation!)
    n_mm = 200
    X_const = np.zeros((n_mm, 2), dtype=np.float32)
    y_51 = np.zeros(n_mm, dtype=np.float64)
    y_51[:102] = 1.0  # 51% class 1
    fids_mm = (np.arange(n_mm) % 2).astype(np.int32)
    rff_c2 = flc.RFFKernelModel(task="multiclass", num_class=2, n_rff=16, lambdas=[1.0], max_iter=60, seed=42).fit_cv(
        X_const, y_51, fids_mm
    )
    logits_c2 = rff_c2.predict(X_const[:4], raw_score=True)
    # Exact centered optimum for p=0.51 is [-0.5*log(0.51/0.49), +0.5*log(0.51/0.49)] ~= [-0.020003, +0.020003]
    expected_half_logit = 0.5 * np.log(0.51 / 0.49)
    np.testing.assert_allclose(logits_c2[0], [-expected_half_logit, expected_half_logit], atol=2e-4)

    # 4) H6 & M3: Multiclass RFF weighted fold-complement has zero 1e20 cancellation and is 1e-40 scale-invariant
    X_w = np.zeros((3, 2), dtype=np.float32)
    y_w = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    f_w = np.array([0, 1, 2], dtype=np.int32)
    rff_w1 = flc.RFFKernelModel(task="multiclass", num_class=3, n_rff=8, lambdas=[1.0], seed=1).fit_cv(
        X_w, y_w, f_w, sample_weight=np.array([1.0, 1.0, 1.0])
    )
    rff_w_huge = flc.RFFKernelModel(task="multiclass", num_class=3, n_rff=8, lambdas=[1.0], seed=1).fit_cv(
        X_w, y_w, f_w, sample_weight=np.array([1e20, 1.0, 1.0])
    )
    np.testing.assert_allclose(rff_w_huge.oof_[0], rff_w1.oof_[0], atol=1e-6)
    rff_w_tiny = flc.RFFKernelModel(task="multiclass", num_class=3, n_rff=8, lambdas=[1.0], seed=1).fit_cv(
        X_w, y_w, f_w, sample_weight=np.array([1e-40, 1e-40, 1e-40])
    )
    np.testing.assert_allclose(rff_w_tiny.oof_, rff_w1.oof_, atol=1e-6)

    # 5) H9: Extreme regression targets (1e40 and 1e10+unit) & extreme float32 RankGauss inputs (2e38) stay finite
    X_ext = rng.normal(size=(80, 3)).astype(np.float32)
    X_ext[0, 0] = -3.3e38
    X_ext[1, 0] = 3.3e38
    fids_80 = (np.arange(80) % 4).astype(np.int32)
    y_1e40 = 1e40 + 1e39 * np.sin(np.arange(80, dtype=np.float64))
    m_ext = flc.NeuralTabularModel(
        task="regression", k_members=2, hidden_dim=32, max_epochs=5, device_type="cpu", seed=9
    ).fit_cv(X_ext, None, y_1e40, fids_80)
    assert np.all(np.isfinite(m_ext.oof_))
    X_te_ext = np.array([[2e38, 0.0, 0.0], [-2e38, 1.0, -1.0]], dtype=np.float32)
    p_ext = m_ext.predict(X_te_ext)
    assert np.all(np.isfinite(p_ext))

    # 6) M7: Fractional fold_ids and categorical codes rejected (no silent truncation)
    with pytest.raises(ValueError, match="integral"):
        flc.NeuralTabularModel(task="regression", max_epochs=2, device_type="cpu").fit_cv(
            X[:20], None, np.zeros(20), np.linspace(0.0, 1.5, 20)
        )
    with pytest.raises(ValueError, match="integral"):
        flc.NeuralTabularModel(task="regression", max_epochs=2, device_type="cpu").fit_cv(
            None, np.full((20, 2), 1.5), np.zeros(20), np.arange(20) % 2
        )

    # 7) M8, M11, L6: DataFrame with non-sequential integer labels [1,2,3,0] predicts identically on NumPy array,
    #    top-level flc.compress(ens, ...) works on neural hybrid, and non-raw hybrid rejects pred_leaf=True!
    X_arr = rng.normal(size=(160, 4)).astype(np.float32)
    y_b = (X_arr[:, 0] - 0.8 * X_arr[:, 1] + rng.normal(0.0, 0.3, size=160) > 0.0).astype(np.int32)
    df_int = pd.DataFrame(X_arr, columns=[1, 2, 3, 0])
    ens = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        batch_mode="by_family",
        device_type="cpu",
        neural_tabular=True,
        neural_k=2,
        neural_hidden_dim=32,
        neural_max_epochs=15,
        seed=42,
    ).fit(df_int.iloc[:120], y_b[:120])
    p_df = ens.predict(df_int.iloc[120:])
    p_np = ens.predict(X_arr[120:])
    np.testing.assert_allclose(p_np, p_df, rtol=1e-6, atol=1e-6)
    # Top-level flc.compress(ens, ...) succeeds cleanly even when neural_weight_ > 0
    cm_top = flc.compress(ens, "lossless-encoding")
    np.testing.assert_allclose(cm_top.predict(df_int.iloc[120:]), p_df, rtol=1e-5, atol=1e-5)
    # Non-raw selector rejects unsupported pred_leaf when neural/rff active
    ens.select(method="prob_mean")
    if ens.neural_weight_ > 0.0 or ens.rff_weight_ > 0.0:
        with pytest.raises(ValueError, match="not supported"):
            ens.predict(df_int.iloc[120:], pred_leaf=True)


def test_neural_tabular_cuda_no_silent_cpu_fallback():
    """Explicit device_type='cuda' must fail (never silently fall back to CPU) when no GPU is visible (#1512)."""
    assert flc.NeuralTabularModel().device_type == "auto"

    # Run in an isolated subprocess with CUDA_VISIBLE_DEVICES="" so the CUDA runtime sees zero devices
    # on both CUDA-enabled and CPU-only builds.
    script = """
import numpy as np
import falcata as flc
from falcata.basic import FalcataError

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 5)).astype(np.float32)
y = X[:, 0].astype(np.float64)
folds = (np.arange(300) % 3).astype(np.int32)

# 1. Default device_type='auto' succeeds cleanly on CPU when no GPU is visible (including n_rows >= 256).
m_auto = flc.NeuralTabularModel(k_members=2, hidden_dim=32, max_epochs=2)
assert m_auto.device_type == "auto"
p_auto = m_auto.fit_cv(X, None, y, folds).predict(X)
assert p_auto.shape == (300,) and np.all(np.isfinite(p_auto))

# 2. Explicit device_type='cuda' / 'gpu' must raise a [CUDA] FalcataError on fit_cv.
for dev in ("cuda", "gpu"):
    try:
        flc.NeuralTabularModel(k_members=2, hidden_dim=32, max_epochs=2, device_type=dev).fit_cv(X, None, y, folds)
    except FalcataError as exc:
        assert "[CUDA]" in str(exc), f"Expected [CUDA] error for {dev}, got: {exc}"
    else:
        raise AssertionError(f"Expected FalcataError for fit_cv with device_type={dev!r} and no GPU")

# 3. Explicit device_type='cuda' / 'gpu' must also raise a [CUDA] FalcataError on predict (non-empty and empty).
for dev in ("cuda", "gpu"):
    for batch in (X[:10], X[:0]):
        try:
            m_auto.predict(batch, device_type=dev)
        except FalcataError as exc:
            assert "[CUDA]" in str(exc), f"Expected [CUDA] error on predict({dev}), got: {exc}"
        else:
            raise AssertionError(f"Expected FalcataError for predict(n={len(batch)}, {dev!r}) with no GPU")

print("NO_SILENT_FALLBACK_OK")
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NO_SILENT_FALLBACK_OK" in proc.stdout

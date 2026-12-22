import os

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_numerai_like_panel(n_eras=12, rows_per_era=300, n_features=12, seed=42):
    """Multi-era panel where feature 0 has a strong but regime-flipping linear signal,
    while features 1..5 have a stable nonlinear/interaction signal across all eras."""
    rng = np.random.default_rng(seed)
    n = n_eras * rows_per_era
    X = rng.standard_normal((n, n_features)).astype(np.float64)
    eras = np.repeat(np.arange(n_eras, dtype=np.int32), rows_per_era)
    y = np.empty(n, dtype=np.float64)
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        xe = X[sl]
        # Regime-specific linear exposure on feature 0 (strong in most train eras, flips/decays in OOS)
        regime_w = 1.0 if e < n_eras // 2 else -0.6
        # Stable pure-nonlinear / interaction signal (orthogonal to linear features) across all eras
        stable = (
            0.9 * np.tanh(xe[:, 1] * xe[:, 2])
            + 0.7 * (xe[:, 3] ** 2 - 1.0) / np.sqrt(2.0)
            + 0.6 * (xe[:, 4] * xe[:, 5])
        )
        # Varying era volatility to test scale-invariant correlation optimization
        era_scale = 0.5 + 0.3 * (e % 4)
        y[sl] = era_scale * (regime_w * xe[:, 0] + stable + 0.6 * rng.standard_normal(rows_per_era))
    return X, y, eras


def _per_era_corr_and_sharpe(preds, y, eras):
    corrs = []
    for e in np.unique(eras):
        m = eras == e
        pe = preds[m]
        ye = y[m]
        if np.std(pe) > 1e-12 and np.std(ye) > 1e-12:
            corrs.append(float(np.corrcoef(pe, ye)[0, 1]))
    mean_c = float(np.mean(corrs))
    sharpe = float(mean_c / np.std(corrs, ddof=1)) if len(corrs) >= 2 and np.std(corrs, ddof=1) > 1e-12 else 0.0
    return mean_c, sharpe, corrs


def _max_feature_exposure(preds, X):
    exposures = []
    p_std = np.std(preds)
    if p_std <= 1e-12:
        return 0.0
    for j in range(X.shape[1]):
        x_std = np.std(X[:, j])
        if x_std > 1e-12:
            exposures.append(abs(float(np.corrcoef(preds, X[:, j])[0, 1])))
    return max(exposures) if exposures else 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
def test_era_objectives_train_and_eval_metrics(device, objective):
    X, y, eras = _make_numerai_like_panel(n_eras=10, rows_per_era=200, n_features=8, seed=7)
    split = 6 * 200
    dtrain = flc.Dataset(X[:split], label=y[:split], era=eras[:split])
    dval = flc.Dataset(X[split:], label=y[split:], era=eras[split:], reference=dtrain)

    evals_result = {}
    params = {
        "objective": objective,
        "metric": ["era_corr", "era_sharpe"],
        "device_type": device,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "num_threads": 4,
    }
    bst = flc.train(
        params,
        dtrain,
        num_boost_round=35,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[flc.record_evaluation(evals_result)],
    )
    tr_preds = bst.predict(X[:split])
    tr_corr, tr_sharpe, _ = _per_era_corr_and_sharpe(tr_preds, y[:split], eras[:split])
    assert tr_corr > 0.55
    assert tr_sharpe > 2.0
    assert evals_result["train"]["era_corr"][-1] == pytest.approx(tr_corr, abs=1e-6)
    assert evals_result["train"]["era_sharpe"][-1] == pytest.approx(tr_sharpe, abs=1e-5)

    val_preds = bst.predict(X[split:])
    val_corr, val_sharpe, _ = _per_era_corr_and_sharpe(val_preds, y[split:], eras[split:])
    assert evals_result["val"]["era_corr"][-1] == pytest.approx(val_corr, abs=1e-6)
    assert evals_result["val"]["era_sharpe"][-1] == pytest.approx(val_sharpe, abs=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("per_era", [False, True])
def test_feature_neutral_boosting_reduces_exposure(device, per_era):
    X, y, eras = _make_numerai_like_panel(n_eras=10, rows_per_era=250, n_features=10, seed=19)
    split = 6 * 250
    dtrain = flc.Dataset(X[:split], label=y[:split], era=eras[:split])

    base_params = {
        "objective": "regression",
        "device_type": device,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": 123,
        "deterministic": True,
        "num_threads": 4,
    }
    bst_base = flc.train(base_params, dtrain, num_boost_round=40)
    preds_base = bst_base.predict(X[:split])
    exp_base = _max_feature_exposure(preds_base, X[:split])

    fn_params = dict(base_params, feature_neutral_lambda=5.0, feature_neutral_per_era=per_era)
    bst_fn = flc.train(fn_params, flc.Dataset(X[:split], label=y[:split], era=eras[:split]), num_boost_round=60)
    preds_fn = bst_fn.predict(X[:split])
    exp_fn = _max_feature_exposure(preds_fn, X[:split])

    # In-training feature neutralization must substantially reduce maximum linear feature exposure
    assert exp_fn < 0.65 * exp_base

    # And on the regime-flipped OOS eras, neutralizing the unstable linear feature improves OOS correlation
    oos_base, _, _ = _per_era_corr_and_sharpe(bst_base.predict(X[split:]), y[split:], eras[split:])
    oos_fn, _, _ = _per_era_corr_and_sharpe(bst_fn.predict(X[split:]), y[split:], eras[split:])
    assert oos_fn > oos_base


@pytest.mark.parametrize("device", DEVICES)
def test_era_sharpe_combined_with_feature_neutral_and_era_splitting(device):
    X, y, eras = _make_numerai_like_panel(n_eras=10, rows_per_era=200, n_features=8, seed=29)
    split = 6 * 200
    dtrain = flc.Dataset(X[:split], label=y[:split], era=eras[:split])
    params = {
        "objective": "era_sharpe",
        "metric": ["era_corr", "era_sharpe"],
        "era_split_mode": "directional",
        "feature_neutral_lambda": 5.0,
        "feature_neutral_per_era": True,
        "feature_neutral_max_features": 6,
        "device_type": device,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": 55,
        "deterministic": (device == "cpu"),
        "num_threads": 4,
    }
    bst = flc.train(params, dtrain, num_boost_round=40)
    preds_oos = bst.predict(X[split:])
    oos_corr, _, _ = _per_era_corr_and_sharpe(preds_oos, y[split:], eras[split:])
    assert np.all(np.isfinite(preds_oos))
    assert oos_corr > 0.15


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA parity test requires TASK=cuda")
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
@pytest.mark.parametrize("fn_lambda", [0.0, 1.0])
def test_cpu_cuda_parity_era_objectives_and_feature_neutral(objective, fn_lambda):
    X, y, eras = _make_numerai_like_panel(n_eras=8, rows_per_era=180, n_features=8, seed=101)
    dtrain_cpu = flc.Dataset(X, label=y, era=eras)
    dtrain_gpu = flc.Dataset(X, label=y, era=eras)

    common = {
        "objective": objective,
        "metric": ["era_corr", "era_sharpe"],
        "feature_neutral_lambda": fn_lambda,
        "feature_neutral_per_era": fn_lambda > 0.0,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "quant_mode": "none",
        "verbosity": -1,
        "seed": 11,
        "deterministic": True,
        "num_threads": 4,
    }
    bst_cpu = flc.train(dict(common, device_type="cpu"), dtrain_cpu, num_boost_round=20)
    bst_gpu = flc.train(dict(common, device_type="cuda"), dtrain_gpu, num_boost_round=20)
    p_cpu = bst_cpu.predict(X)
    p_gpu = bst_gpu.predict(X)
    corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
    assert corr > 0.9999
    assert np.max(np.abs(p_cpu - p_gpu)) < 1e-3


def test_validation_errors():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    y = rng.standard_normal(200)
    dtrain_no_era = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="era"):
        flc.train({"objective": "era_corr", "verbosity": -1}, dtrain_no_era, num_boost_round=2)

    with pytest.raises(flc.basic.FalcataError, match="era"):
        flc.train(
            {
                "objective": "regression",
                "feature_neutral_lambda": 1.0,
                "feature_neutral_per_era": True,
                "verbosity": -1,
            },
            dtrain_no_era,
            num_boost_round=2,
        )

    # era_sharpe requires >= 2 valid eras
    dtrain_one_era = flc.Dataset(X, label=y, era=np.zeros(200, dtype=np.int32))
    with pytest.raises(flc.basic.FalcataError, match="at least 2 valid eras"):
        flc.train({"objective": "era_sharpe", "verbosity": -1}, dtrain_one_era, num_boost_round=2)

    # Invalid multi-class combo
    dtrain_mc = flc.Dataset(X, label=rng.integers(0, 3, size=200), era=np.repeat([0, 1], 100).astype(np.int32))
    with pytest.raises(flc.basic.FalcataError, match="single-output"):
        flc.train(
            {"objective": "multiclass", "num_class": 3, "feature_neutral_lambda": 1.0, "verbosity": -1},
            dtrain_mc,
            num_boost_round=2,
        )

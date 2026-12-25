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
        if np.std(ye) <= 1e-12:
            continue
        p_floor = max(1e-12 * abs(float(np.mean(pe))), 1e-30)
        corrs.append(float(np.corrcoef(pe, ye)[0, 1]) if float(np.std(pe)) > p_floor else 0.0)
    mean_c = float(np.mean(corrs)) if corrs else 0.0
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
    bst_base = flc.train(base_params, dtrain, num_boost_round=50)
    preds_base = bst_base.predict(X[:split])
    exp_base = _max_feature_exposure(preds_base, X[:split])

    fn_params = dict(base_params, feature_neutral_lambda=5.0, feature_neutral_per_era=per_era)
    bst_fn = flc.train(fn_params, flc.Dataset(X[:split], label=y[:split], era=eras[:split]), num_boost_round=50)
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
@pytest.mark.parametrize("per_era", [False, True])
def test_cpu_cuda_parity_era_objectives_and_feature_neutral(objective, fn_lambda, per_era):
    if fn_lambda == 0.0 and per_era:
        pytest.skip("redundant when fn_lambda == 0")
    X, y, eras = _make_numerai_like_panel(n_eras=8, rows_per_era=180, n_features=8, seed=101)
    dtrain_cpu = flc.Dataset(X, label=y, era=eras)
    dtrain_gpu = flc.Dataset(X, label=y, era=eras)

    common = {
        "objective": objective,
        "metric": ["era_corr", "era_sharpe"],
        "feature_neutral_lambda": fn_lambda,
        "feature_neutral_per_era": per_era,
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
    p_scale = max(float(np.std(p_cpu)), 1e-12)
    assert np.max(np.abs(p_cpu - p_gpu)) / p_scale < 5e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric_name", ["era_corr", "era_sharpe"])
def test_early_stopping_maximizes_era_metrics(device, metric_name):
    rng = np.random.default_rng(77)
    n_eras, rpe = 8, 150
    X = rng.standard_normal((n_eras * rpe, 6))
    eras = np.repeat(np.arange(n_eras, dtype=np.int32), rpe)
    y = 0.8 * X[:, 0] + 0.6 * np.tanh(X[:, 1] * X[:, 2]) + 0.3 * rng.standard_normal(n_eras * rpe)
    sp = 5 * rpe
    dtr = flc.Dataset(X[:sp], label=y[:sp], era=eras[:sp])
    dva = flc.Dataset(X[sp:], label=y[sp:], era=eras[sp:], reference=dtr)

    evals = {}
    bst = flc.train(
        {
            "objective": "era_corr",
            "metric": metric_name,
            "device_type": device,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "verbosity": -1,
            "seed": 7,
            "num_threads": 4,
        },
        dtr,
        num_boost_round=30,
        valid_sets=[dva],
        valid_names=["val"],
        callbacks=[flc.early_stopping(8, verbose=False), flc.record_evaluation(evals)],
        keep_training_booster=True,
    )
    hist = evals["val"][metric_name]
    assert bst.eval_valid()[0][3] is True
    assert bst.best_iteration >= 3
    assert hist[bst.best_iteration - 1] == pytest.approx(max(hist), abs=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_lifecycle_reset_parameter_rollback_mutation_dart_nesterov_and_saveload(device):
    X, y, eras = _make_numerai_like_panel(n_eras=6, rows_per_era=120, n_features=6, seed=31)
    dtr = flc.Dataset(X, label=y, era=eras, free_raw_data=False)

    # 1. reset_parameter updates era_corr_eps in serialized objective + LR schedule works cleanly
    bst = flc.Booster(
        {
            "objective": "era_corr",
            "era_corr_eps": 0.01,
            "feature_neutral_lambda": 1.0,
            "device_type": device,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "verbosity": -1,
            "num_threads": 4,
        },
        dtr,
    )
    bst.update()
    bst.reset_parameter({"era_corr_eps": 0.25, "learning_rate": 0.05})
    bst.update()
    model_str = bst.model_to_string()
    assert "corr_eps:0.25" in model_str

    # 2. Disabling neutralization cleanly resets without stale Hessians
    bst.reset_parameter({"feature_neutral_lambda": 0.0})
    bst.update()
    preds_before = bst.predict(X)
    assert np.all(np.isfinite(preds_before))

    # 3. Loaded model save/load round-trip AND reset_parameter on loaded model must not crash
    loaded = flc.Booster(model_str=bst.model_to_string())
    loaded.reset_parameter({"num_threads": 2})
    np.testing.assert_allclose(loaded.predict(X), preds_before, rtol=1e-6, atol=1e-6)

    # 4. Failed reset_parameter rollback (enable feature_neutral_per_era=True on dataset without eras)
    d_no_era = flc.Dataset(X, label=y, free_raw_data=False)
    bst_reg = flc.Booster(
        {
            "objective": "regression",
            "feature_neutral_lambda": 1.0,
            "device_type": device,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "verbosity": -1,
            "num_threads": 4,
        },
        d_no_era,
    )
    bst_reg.update()
    with pytest.raises(flc.basic.FalcataError, match="era"):
        bst_reg.reset_parameter({"learning_rate": 0.5, "feature_neutral_per_era": True})
    mstr = bst_reg.model_to_string()
    assert "[learning_rate: 0.1]" in mstr
    assert "[feature_neutral_per_era: 0]" in mstr
    bst_reg.update()

    # 5. Failed reset_training_data rollback (replace with dataset missing eras)
    d_era = flc.Dataset(X, label=y, era=eras, free_raw_data=False)
    bst_pe = flc.Booster(
        {
            "objective": "regression",
            "feature_neutral_lambda": 1.0,
            "feature_neutral_per_era": True,
            "device_type": device,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "verbosity": -1,
            "num_threads": 4,
        },
        d_era,
    )
    bst_pe.update()
    eval_before = bst_pe.eval_train()[0][2]
    d_bad = flc.Dataset(X, label=y + 1000.0, reference=d_era, free_raw_data=False)
    with pytest.raises(flc.basic.FalcataError, match="era"):
        bst_pe.update(train_set=d_bad)
    assert bst_pe.eval_train()[0][2] == pytest.approx(eval_before, rel=1e-9, abs=1e-9)

    # 6. In-place Dataset weight mutation refreshes neutralizer
    rng = np.random.default_rng(55)
    w = rng.uniform(0.2, 3.0, size=len(y)).astype(np.float32)
    d_mut = flc.Dataset(X, label=y, era=eras, free_raw_data=False)
    d_init = flc.Dataset(X, label=y, weight=w, era=eras, free_raw_data=False)
    p_mut = {
        "objective": "regression",
        "feature_neutral_lambda": 2.0,
        "device_type": device,
        "quant_mode": "none",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "deterministic": True,
        "verbosity": -1,
        "num_threads": 4,
    }
    b_mut = flc.Booster(p_mut, d_mut)
    d_mut.set_weight(w)
    b_init = flc.Booster(p_mut, d_init)
    for _ in range(5):
        b_mut.update()
        b_init.update()
    np.testing.assert_allclose(b_mut.predict(X), b_init.predict(X), rtol=1e-5, atol=1e-5)

    # 7. DART and Nesterov AGB compose cleanly
    for extra in [{"boosting": "dart", "drop_rate": 0.2}, {"nesterov": True}]:
        b_extra = flc.train(
            {
                "objective": "era_sharpe",
                "feature_neutral_lambda": 1.0,
                "device_type": device,
                "learning_rate": 0.08,
                "num_leaves": 7,
                "verbosity": -1,
                "seed": 9,
                "num_threads": 4,
                **extra,
            },
            flc.Dataset(X, label=y, era=eras),
            num_boost_round=8,
        )
        assert np.all(np.isfinite(b_extra.predict(X)))


def test_batched_cv_falls_back_cleanly_with_feature_neutral():
    X, y, eras = _make_numerai_like_panel(n_eras=6, rows_per_era=100, n_features=6, seed=91)
    dtr = flc.Dataset(X, label=y, era=eras)
    params = {
        "objective": "regression",
        "feature_neutral_lambda": 2.0,
        "device_type": "cuda" if CUDA_ENABLED else "cpu",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "verbosity": -1,
        "num_threads": 4,
    }
    res = flc.cv(params, dtr, num_boost_round=5, nfold=3, stratified=False, batched="auto")
    assert len(res["valid l2-mean"]) == 5
    assert np.all(np.isfinite(res["valid l2-mean"]))


def test_validation_errors():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    y = rng.standard_normal(200)
    eras = np.repeat([0, 1], 100).astype(np.int32)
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
    dtrain_mc = flc.Dataset(X, label=rng.integers(0, 3, size=200), era=eras)
    with pytest.raises(flc.basic.FalcataError, match="single-output"):
        flc.train(
            {"objective": "multiclass", "num_class": 3, "feature_neutral_lambda": 1.0, "verbosity": -1},
            dtrain_mc,
            num_boost_round=2,
        )

    # NaN labels and NaN weights must be rejected
    y_nan = y.copy()
    y_nan[5] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite labels"):
        flc.train({"objective": "era_corr", "verbosity": -1}, flc.Dataset(X, label=y_nan, era=eras), num_boost_round=2)

    w_nan = np.ones(200, dtype=np.float32)
    w_nan[3] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite sample weights"):
        flc.train(
            {"objective": "regression", "feature_neutral_lambda": 1.0, "verbosity": -1},
            flc.Dataset(X, label=y, weight=w_nan, era=eras),
            num_boost_round=2,
        )

    # Constant large weighted targets (1e8) must be rejected as degenerate
    w_nonunif = rng.uniform(0.3, 2.7, size=200).astype(np.float32)
    y_const_big = np.full(200, 1e8, dtype=np.float64)
    with pytest.raises(flc.basic.FalcataError, match="at least 1 valid era"):
        flc.train(
            {"objective": "era_corr", "verbosity": -1},
            flc.Dataset(X, label=y_const_big, weight=w_nonunif, era=eras),
            num_boost_round=2,
        )

    # Extreme eps bounds
    with pytest.raises(flc.basic.FalcataError, match="era_corr_eps"):
        flc.train(
            {"objective": "era_corr", "era_corr_eps": 1e-200, "verbosity": -1},
            flc.Dataset(X, label=y, era=eras),
            num_boost_round=2,
        )

    # feature_neutral_max_features=1 skips an era-constant column and neutralizes the varying column
    X_era_const = np.column_stack([eras.astype(np.float64), X[:, 0]])
    y_lin = X[:, 0] + 0.1 * rng.standard_normal(200)
    b0 = flc.train(
        {
            "objective": "regression",
            "feature_neutral_lambda": 0.0,
            "verbosity": -1,
            "num_leaves": 5,
            "enable_bundle": False,
        },
        flc.Dataset(X_era_const, label=y_lin, era=eras),
        num_boost_round=10,
    )
    b1 = flc.train(
        {
            "objective": "regression",
            "feature_neutral_lambda": 5.0,
            "feature_neutral_per_era": True,
            "feature_neutral_max_features": 1,
            "verbosity": -1,
            "num_leaves": 5,
            "enable_bundle": False,
        },
        flc.Dataset(X_era_const, label=y_lin, era=eras),
        num_boost_round=10,
    )
    assert np.std(b1.predict(X_era_const)) < 0.7 * np.std(b0.predict(X_era_const))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("objective", "n_eras"), [("era_corr", 1), ("era_corr", 25), ("era_sharpe", 25)])
def test_weak_signal_era_objectives_do_not_collapse(device, objective, n_eras):
    """Regression test for #1059: weak-signal data must not peak early and collapse."""

    def _gen(n, seed):
        r = np.random.default_rng(seed)
        X = r.normal(size=(n, 20)).astype(np.float32)
        s = 0.6 * X[:, 0] + 0.4 * X[:, 1] * X[:, 2] + 0.3 * np.sin(2.0 * X[:, 3])
        y = (s + 3.0 * r.normal(size=n)).astype(np.float32)
        return X, y

    X, y = _gen(50_000, 0)
    V, v = _gen(20_000, 1)
    era = (np.arange(len(y)) % n_eras).astype(np.int32)
    base_params = {
        "device_type": device,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "lambda_l2": 50.0,
        "seed": 1,
        "verbosity": -1,
        "num_threads": 4,
    }
    reg_p = dict(base_params, objective="regression")
    bst_reg = flc.train(reg_p, flc.Dataset(X, label=y, params=reg_p), num_boost_round=150)
    reg_r150 = float(np.corrcoef(bst_reg.predict(V, num_iteration=150), v)[0, 1])

    era_p = dict(base_params, objective=objective)
    bst = flc.train(era_p, flc.Dataset(X, label=y, params=era_p, era=era), num_boost_round=150)
    assert bst.current_iteration() == 150
    r20 = float(np.corrcoef(bst.predict(V, num_iteration=20), v)[0, 1])
    r150 = float(np.corrcoef(bst.predict(V, num_iteration=150), v)[0, 1])
    assert np.isfinite(r20)
    assert np.isfinite(r150)
    # Previously r collapsed by ~0.08-0.10 below both r20 and regression by round 150-200.
    assert r150 >= r20 - 0.015
    assert r150 >= reg_r150 - 0.015


@pytest.mark.parametrize("device", DEVICES)
def test_weak_signal_era_sharpe_uneven_weighted_heterogeneous_eras(device):
    """Verify era_sharpe remains stable with uneven era sizes, weights, and weak regime-shifting signals."""
    rng = np.random.default_rng(2026)
    era_sizes = [400 + 250 * (e % 5) for e in range(20)]
    n_tr = sum(era_sizes)
    X_tr = rng.standard_normal((n_tr, 16)).astype(np.float32)
    w_tr = rng.uniform(0.4, 2.2, size=n_tr).astype(np.float32)
    eras_tr = np.concatenate([np.full(sz, e, dtype=np.int32) for e, sz in enumerate(era_sizes)])
    y_tr = np.empty(n_tr, dtype=np.float32)
    off = 0
    for e, sz in enumerate(era_sizes):
        sl = slice(off, off + sz)
        xe = X_tr[sl]
        # Stable weak nonlinear signal + era-flipping linear distractor on feature 0
        flip = 0.35 if (e % 3 != 0) else -0.35
        sig = flip * xe[:, 0] + 0.55 * xe[:, 1] + 0.4 * xe[:, 2] * xe[:, 3]
        y_tr[sl] = (sig + 3.0 * rng.standard_normal(sz)).astype(np.float32)
        off += sz

    X_va = rng.standard_normal((12_000, 16)).astype(np.float32)
    y_va = (0.55 * X_va[:, 1] + 0.4 * X_va[:, 2] * X_va[:, 3] + 3.0 * rng.standard_normal(12_000)).astype(np.float32)
    params = {
        "objective": "era_sharpe",
        "device_type": device,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "lambda_l2": 50.0,
        "seed": 7,
        "verbosity": -1,
        "num_threads": 4,
    }
    bst = flc.train(params, flc.Dataset(X_tr, label=y_tr, weight=w_tr, params=params, era=eras_tr), num_boost_round=120)
    assert bst.current_iteration() == 120
    r20 = float(np.corrcoef(bst.predict(X_va, num_iteration=20), y_va)[0, 1])
    r120 = float(np.corrcoef(bst.predict(X_va, num_iteration=120), y_va)[0, 1])
    assert np.isfinite(r20)
    assert np.isfinite(r120)
    assert r120 >= r20 - 0.02
    assert r120 > 0.14


@pytest.mark.parametrize("device", DEVICES)
def test_era_corr_extreme_eps_finite_and_scale_invariant(device):
    """Verify curvature formula stays finite, splits non-trivially, and scales predictions linearly with era_corr_eps."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((1000, 6)).astype(np.float32)
    y = (0.5 * X[:, 0] + 0.3 * X[:, 1] * X[:, 2] + rng.standard_normal(1000)).astype(np.float32)
    era = (np.arange(1000) % 5).astype(np.int32)
    scaled_preds = {}
    for eps in (1e-12, 1e-2, 1.0, 1e6):
        params = {
            "objective": "era_corr",
            "metric": ["era_corr", "era_sharpe"],
            "era_corr_eps": eps,
            "device_type": device,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "quant_mode": "none",
            "deterministic": True,
            "verbosity": -1,
            "seed": 42,
            "num_threads": 4,
        }
        evals_res = {}
        dtr = flc.Dataset(X, label=y, params=params, era=era)
        bst = flc.train(
            params,
            dtr,
            num_boost_round=10,
            valid_sets=[dtr],
            valid_names=["tr"],
            callbacks=[flc.record_evaluation(evals_res)],
        )
        preds = bst.predict(X)
        assert np.all(np.isfinite(preds))
        assert np.std(preds) > 0.0
        # Confirm non-trivial trees were actually grown and native era metrics evaluate accurately even at eps=1e-12
        assert bst.feature_importance().sum() >= 10
        tr_corr, tr_sharpe, _ = _per_era_corr_and_sharpe(preds, y, era)
        assert tr_corr > 0.3
        assert evals_res["tr"]["era_corr"][-1] == pytest.approx(tr_corr, abs=1e-6)
        assert evals_res["tr"]["era_sharpe"][-1] == pytest.approx(tr_sharpe, abs=1e-5)
        scaled_preds[eps] = preds / eps

    ref = scaled_preds[1e-2]
    for eps in (1e-12, 1.0, 1e6):
        corr = float(np.corrcoef(ref, scaled_preds[eps])[0, 1])
        assert corr > 0.9999
        rel_err = float(np.max(np.abs(ref - scaled_preds[eps])) / np.std(ref))
        assert rel_err < 1e-3

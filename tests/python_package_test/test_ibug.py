import copy
import os
import tempfile

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.getenv("TASK", "").lower() == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_heteroscedastic(n: int = 1200, p: int = 6, seed: int = 42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1.5, 1.5, size=(n, p)).astype(np.float64)
    sigma = 0.2 + 1.4 * np.maximum(0.0, X[:, 0])
    y = 2.0 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * X[:, 2] ** 2 + sigma * rng.normal(size=n)
    return X, y, sigma


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("affinity", ["count", "normalized"])
@pytest.mark.parametrize("weighted", [False, True])
def test_ibug_heteroscedastic_calibration_and_intervals(device, affinity, weighted):
    """IBUG tracks heteroscedastic noise, improves NLL over homoscedastic baseline, and calibrates intervals."""
    X, y, true_sigma = _make_heteroscedastic(n=1400, p=6, seed=17)
    X_tr, y_tr = X[:800], y[:800]
    X_val, y_val = X[800:1100], y[800:1100]
    X_te, y_te, sig_te = X[1100:], y[1100:], true_sigma[1100:]

    bst = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "learning_rate": 0.08,
            "verbose": -1,
            "seed": 7,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=60,
    )

    with flc.IBUGRegressor(bst, affinity=affinity, weighted=weighted, device=device) as ibug:
        ibug.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, k_grid=(7, 15, 31, 61))
        assert ibug.best_val_nll_ is not None
        assert np.isfinite(ibug.best_val_nll_)

        mean, std = ibug.predict(X_te, return_std=True)
        mean_v, var = ibug.predict(X_te, return_var=True)
        np.testing.assert_allclose(mean, mean_v, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(std**2, var, rtol=1e-12, atol=1e-12)
        assert np.all(np.isfinite(std))
        assert np.all(std >= 0.0)

        # Positive correlation between predicted std and true heteroscedastic sigma
        corr = float(np.corrcoef(std, sig_te)[0, 1])
        assert corr > 0.6

        # Test Gaussian NLL beats homoscedastic variance
        homo_var = float(np.mean((y_val - bst.predict(X_val, device=device)) ** 2))
        homo_nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * homo_var) + ((y_te - mean) ** 2) / homo_var)))
        ibug_var = np.maximum(var, 1e-12)
        ibug_nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * ibug_var) + ((y_te - mean) ** 2) / ibug_var)))
        assert ibug_nll < homo_nll

        # Gaussian & empirical 90% intervals
        for method in ("gaussian", "empirical"):
            m, lo, hi = ibug.predict_interval(X_te, alpha=0.1, method=method)
            np.testing.assert_allclose(m, mean, rtol=1e-12, atol=1e-12)
            assert np.all(hi >= lo)
            cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
            assert 0.72 <= cov <= 0.99
            # High-noise region has wider intervals than low-noise region
            assert np.mean(hi[X_te[:, 0] > 0.5] - lo[X_te[:, 0] > 0.5]) > np.mean(
                hi[X_te[:, 0] < -0.5] - lo[X_te[:, 0] < -0.5]
            )


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
@pytest.mark.parametrize("affinity", ["count", "normalized"])
def test_ibug_cpu_cuda_exact_parity_and_reloaded_booster(affinity):
    """CPU and CUDA IBUG predictions, intervals, and calibration match (including loaded FALB models)."""
    X, y, _ = _make_heteroscedastic(n=600, p=5, seed=99)
    X_tr, y_tr = X[:400], y[:400]
    X_val, y_val = X[400:500], y[400:500]
    X_te = X[500:]

    bst = flc.train(
        {
            "objective": "regression",
            "boosting_type": "gbdt",
            "oblivious_tree": True,
            "max_depth": 5,
            "device_type": "cuda",
            "learning_rate": 0.1,
            "verbose": -1,
            "seed": 3,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=40,
    )
    with tempfile.TemporaryDirectory() as td:
        p_falb = os.path.join(td, "m.falb")
        bst.save_model(p_falb, format="falb")
        loaded = flc.Booster(model_file=p_falb)

    ibug_cpu = flc.IBUGRegressor(loaded, affinity=affinity, weighted=True, device="cpu").fit(
        X_tr, y_tr, X_val=X_val, y_val=y_val, k_grid=(5, 15, 31)
    )
    ibug_gpu = flc.IBUGRegressor(loaded, affinity=affinity, weighted=True, device="cuda").fit(
        X_tr, y_tr, X_val=X_val, y_val=y_val, k_grid=(5, 15, 31)
    )
    assert ibug_cpu.k == ibug_gpu.k
    np.testing.assert_allclose(ibug_cpu.best_val_nll_, ibug_gpu.best_val_nll_, rtol=1e-10, atol=1e-10)
    # The calibration minimizes the NLL by golden section. Near the minimum the NLL is flat, so rounding in the point
    # predictions, which predict(device="cuda") sums pairwise, moves gamma and delta by about sqrt(eps), and the
    # calibrated variance with them.
    np.testing.assert_allclose(ibug_cpu.gamma, ibug_gpu.gamma, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ibug_cpu.delta, ibug_gpu.delta, rtol=1e-6, atol=1e-6)

    mc, vc = ibug_cpu.predict(X_te, return_var=True)
    mg, vg = ibug_gpu.predict(X_te, return_var=True)
    np.testing.assert_allclose(mc, mg, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(vc, vg, rtol=1e-6, atol=1e-6)

    _, loc_c, hic_c = ibug_cpu.predict_interval(X_te, alpha=0.1, method="empirical")
    _, loc_g, hic_g = ibug_gpu.predict_interval(X_te, alpha=0.1, method="empirical")
    np.testing.assert_allclose(loc_c, loc_g, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hic_c, hic_g, rtol=1e-10, atol=1e-10)


def test_ibug_rf_knn_mean_and_validation_guards():
    """Works post-hoc on RF boosters and use_point_preds=False, and rejects invalid arguments cleanly."""
    X, y, _ = _make_heteroscedastic(n=250, p=4, seed=5)
    bst_rf = flc.train(
        {
            "boosting_type": "rf",
            "objective": "regression",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "num_leaves": 15,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 1,
        },
        flc.Dataset(X[:200], label=y[:200]),
        num_boost_round=25,
    )
    ibug = flc.IBUGRegressor(bst_rf, k=9, use_point_preds=False, device="cpu").fit(X[:200], y[:200])
    m, s = ibug.predict(X[200:], return_std=True)
    assert m.shape == (50,)
    assert np.all(np.isfinite(m))
    assert np.all(s >= 0.0)

    # Multi-output booster rejected
    bst_multi = flc.train(
        {"objective": "distributional", "dist_family": "normal", "device_type": "cpu", "verbose": -1},
        flc.Dataset(X[:100], label=y[:100]),
        num_boost_round=3,
    )
    with pytest.raises(ValueError, match="single-output regression Booster"):
        flc.IBUGRegressor(bst_multi)

    # Invalid arguments rejected cleanly
    with pytest.raises(ValueError, match="Unknown affinity"):
        flc.IBUGRegressor(bst_rf, affinity="cosine")
    with pytest.raises(ValueError, match="alpha must be finite"):
        ibug.predict_interval(X[200:], alpha=1.5)
    with pytest.raises(ValueError, match="Unknown interval method"):
        ibug.predict_interval(X[200:], method="bootstrap")
    y_bad = y[:200].copy()
    y_bad[0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="non-finite training label"):
        flc.IBUGRegressor(bst_rf, device="cpu").fit(X[:200], y_bad)
    with pytest.raises(RuntimeError, match="must be fitted"):
        flc.IBUGRegressor(bst_rf, device="cpu").predict(X[200:])

    # Binary classification & ranking boosters rejected
    y_bin = (y[:120] > 0).astype(np.float64)
    bst_bin = flc.train(
        {"objective": "binary", "device_type": "cpu", "verbose": -1},
        flc.Dataset(X[:120], label=y_bin),
        num_boost_round=3,
    )
    with pytest.raises(ValueError, match="scalar regression Booster"):
        flc.IBUGRegressor(bst_bin)

    bst_rank = flc.train(
        {"objective": "lambdarank", "device_type": "cpu", "verbose": -1},
        flc.Dataset(X[:120], label=(y[:120] > 0).astype(np.int32), group=[40, 40, 40]),
        num_boost_round=3,
    )
    with pytest.raises(ValueError, match="scalar regression Booster"):
        flc.IBUGRegressor(bst_rank)

    # Copy / deepcopy / pickle rejected (prevents double-free)
    with pytest.raises(TypeError, match="cannot be copied"):
        copy.copy(ibug)
    with pytest.raises(TypeError, match="cannot be deep-copied"):
        copy.deepcopy(ibug)

    # Strict integral & boolean validation (reject bools, floats, int32 overflow)
    with pytest.raises(TypeError, match="integer"):
        ibug.predict(X[200:], k=True)
    with pytest.raises(TypeError, match="integer"):
        ibug.predict(X[200:], k=1.6)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be in"):
        ibug.predict(X[200:], k=4294967297)

    # Reject 2D multi-column target array
    with pytest.raises(ValueError, match="1D"):
        flc.IBUGRegressor(bst_rf, device="cpu").fit(X[:60], np.zeros((30, 2)))

    # Transactional fit: failed refit keeps previous fitted index intact, and plain refit clears stale calibration
    ibug_cal = flc.IBUGRegressor(bst_rf, k=9, gamma=1.0, delta=0.0, device="cpu").fit(
        X[:150], y[:150], X_val=X[150:200], y_val=y[150:200], k_grid=(5, 11)
    )
    assert ibug_cal.best_val_nll_ is not None
    with pytest.raises(ValueError, match="both be provided"):
        ibug_cal.fit(X[:30], y[:30], X_val=X[30:40])
    # Previous index still works with original k
    assert ibug_cal.predict(X[200:]).shape == (50,)
    # Plain refit resets calibration state to constructor defaults
    ibug_cal.fit(X[:150], y[:150])
    assert ibug_cal.best_val_nll_ is None
    assert ibug_cal.k == 9
    assert ibug_cal.gamma == 1.0
    assert ibug_cal.delta == 0.0

    # Empty query array returns empty (0,) arrays cleanly
    em, es = ibug.predict(np.empty((0, 4)), return_std=True)
    assert em.shape == (0,)
    assert es.shape == (0,)

    # Single-tree booster & pinned num_iteration survive subsequent booster updates
    d_live = flc.Dataset(X[:150], label=y[:150])
    bst_live = flc.train(
        {"objective": "regression", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
        d_live,
        num_boost_round=1,
        keep_training_booster=True,
    )
    ib_pin = flc.IBUGRegressor(bst_live, k=5, device="cpu").fit(X[:150], y[:150])
    p1 = ib_pin.predict(X[150:200])
    bst_live.update()
    bst_live.update()
    p2 = ib_pin.predict(X[150:200])
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)

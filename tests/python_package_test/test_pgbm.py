import math
import os
import tempfile

import numpy as np
import pytest

import falcata as flc

CUDA_ENABLED = os.getenv("TASK", "").lower() == "cuda"
DEVICES = ["cpu", "cuda"] if CUDA_ENABLED else ["cpu"]


def _make_heteroscedastic_regression(n=600, p=6, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, p)).astype(np.float64)
    sigma = 0.15 + 1.5 * np.maximum(0.0, X[:, 0])
    y = 2.0 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * np.sin(X[:, 2]) + rng.normal(0.0, sigma)
    return X, y


def _gaussian_nll(y, mu, var):
    v = np.maximum(var, 1e-12)
    return float(np.mean(0.5 * (np.log(2.0 * np.pi * v) + ((y - mu) ** 2) / v)))


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_exact_analytical_oracle_single_tree(device):
    """Exact Eq. 9 leaf variance oracle on a single L2 tree with known leaf memberships."""
    rng = np.random.RandomState(123)
    n = 200
    x = np.concatenate([rng.uniform(-2.0, -0.5, size=n // 2), rng.uniform(0.5, 2.0, size=n // 2)])
    X = x.reshape(-1, 1)
    y = np.concatenate(
        [
            -1.0 + rng.normal(0.0, 0.2, size=n // 2),
            1.0 + rng.normal(0.0, 2.0, size=n // 2),
        ]
    )
    lr = 0.25
    lam = 2.0
    params = {
        "objective": "regression",
        "device_type": device,
        "quant_mode": "none",
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.0,
        "boost_from_average": False,
        "num_leaves": 2,
        "min_data_in_leaf": 10,
        "learning_rate": lr,
        "lambda_l2": lam,
        "verbose": -1,
        "seed": 7,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    leaf_idx = bst.predict(X, pred_leaf=True).ravel()
    mean, var = bst.predict_pgbm(X, tree_correlation=0.0, init_var=0.0, device=device)

    # For L2 with boost_from_average=False on round 0: g_i = -y_i, h_i = 1.0.
    # Eq. 9 gives raw_var = (1 / ((n_l - 1) * (1 + lam / n_l)^2)) * sum_i (g_i - mu_g)^2,
    # scaled by lr^2.
    for leaf_id in np.unique(leaf_idx):
        mask = leaf_idx == leaf_id
        n_l = int(np.sum(mask))
        g = -y[mask]
        h = np.ones(n_l, dtype=np.float64)
        mu_g = np.mean(g)
        mu_h = np.mean(h)
        h_hat = mu_h + lam / n_l
        r = mu_g / h_hat
        expected_raw_var = np.sum(((g - mu_g) - r * (h - mu_h)) ** 2) / ((n_l - 1) * (h_hat**2))
        expected_var = (lr**2) * expected_raw_var
        expected_mean = -lr * (np.sum(g) / (np.sum(h) + lam))
        np.testing.assert_allclose(mean[mask], expected_mean, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(var[mask], expected_var, rtol=1e-5, atol=1e-6)

    # High-noise leaf must have dramatically larger variance than low-noise leaf.
    assert np.mean(var[x > 0]) > 20.0 * np.mean(var[x < 0])


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_propagation_formula_multi_tree(device):
    """Verify tree-order variance propagation matches manual recurrence for rho > 0."""
    X, y = _make_heteroscedastic_regression(n=300, p=4, seed=9)
    params = {
        "objective": "regression",
        "device_type": device,
        "quant_mode": "none",
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.08,
        "boost_from_average": True,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "learning_rate": 0.15,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": 11,
    }
    n_rounds = 6
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=n_rounds)
    raw_mean_std = bst.predict(X, raw_score=True, device=device)

    mean, var = bst.predict_pgbm(X, tree_correlation=0.08, device=device)
    np.testing.assert_allclose(mean, raw_mean_std, rtol=1e-11, atol=1e-11)
    assert np.all(np.isfinite(var))
    assert np.all(var >= 0.0)

    # Reconstruct step-by-step from per-tree slices (start_iteration=t, num_iteration=1, init_var=0).
    manual_var = np.zeros(X.shape[0], dtype=np.float64)
    rho = 0.08
    for t in range(n_rounds):
        _, lv = bst.predict_pgbm(
            X, start_iteration=t, num_iteration=1, tree_correlation=0.0, init_var=0.0, device=device
        )
        manual_var = np.maximum(0.0, manual_var + lv - 2.0 * rho * np.sqrt(manual_var * lv))
    np.testing.assert_allclose(var, manual_var, rtol=1e-11, atol=1e-11)

    # Higher tree_correlation must monotonically reduce propagated variance.
    _, var_neg_rho = bst.predict_pgbm(X, tree_correlation=-0.3, device=device)
    _, var_lo_rho = bst.predict_pgbm(X, tree_correlation=0.0, device=device)
    _, var_hi_rho = bst.predict_pgbm(X, tree_correlation=0.4, device=device)
    assert np.all(var_neg_rho >= var_lo_rho - 1e-12)
    assert np.all(var_lo_rho >= var - 1e-12)
    assert np.all(var >= var_hi_rho - 1e-12)


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
@pytest.mark.parametrize("tree_growth", ["leafwise", "oblivious"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_pgbm_cpu_cuda_predict_parity_and_formats(tree_growth, quant_mode):
    """Exact CPU vs CUDA predict_pgbm parity across growth, quant_mode, float32/float64, and F-order."""
    X, y = _make_heteroscedastic_regression(n=500, p=6, seed=77)
    X_tr, y_tr = X[:400], y[:400]
    X_te = X[400:]
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "tree_growth": tree_growth,
        "quant_mode": quant_mode,
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": 19,
    }
    bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=20)

    for arr in [X_te, X_te.astype(np.float32), np.asfortranarray(X_te), np.asfortranarray(X_te.astype(np.float32))]:
        mu_cpu, var_cpu = bst.predict_pgbm(arr, device="cpu")
        mu_gpu, var_gpu = bst.predict_pgbm(arr, device="cuda")
        np.testing.assert_allclose(mu_cpu, mu_gpu, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(var_cpu, var_gpu, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_serialization_text_and_falb_and_clone(device):
    """Text, FALB binary, and Booster slicing preserve leaf_var_, pgbm_init_var_, and pgbm_tree_correlation_."""
    X, y = _make_heteroscedastic_regression(n=320, p=5, seed=31)
    params = {
        "objective": "regression",
        "device_type": device,
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.11,
        "num_leaves": 9,
        "min_data_in_leaf": 8,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 5,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=12)
    mu_ref, var_ref = bst.predict_pgbm(X, device=device)

    # Text model string roundtrip
    model_str = bst.model_to_string()
    assert "pgbm_init_var=" in model_str
    assert "pgbm_tree_correlation=" in model_str
    assert "leaf_var=" in model_str
    bst_txt = flc.Booster(model_str=model_str)
    mu_txt, var_txt = bst_txt.predict_pgbm(X, device=device)
    np.testing.assert_allclose(mu_txt, mu_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var_txt, var_ref, rtol=1e-12, atol=1e-12)

    # FALB binary roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = os.path.join(tmpdir, "pgbm.falb")
        bst.save_model(bin_path, format="falb")
        bst_bin = flc.Booster(model_file=bin_path)
        mu_bin, var_bin = bst_bin.predict_pgbm(X, device=device)
        np.testing.assert_allclose(mu_bin, mu_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(var_bin, var_ref, rtol=1e-12, atol=1e-12)

        # Also check text file roundtrip with num_iteration slice
        txt_slice = bst.model_to_string(num_iteration=6)
        bst_slice = flc.Booster(model_str=txt_slice)
        mu_s1, var_s1 = bst.predict_pgbm(X, num_iteration=6, device=device)
        mu_s2, var_s2 = bst_slice.predict_pgbm(X, device=device)
        np.testing.assert_allclose(mu_s1, mu_s2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(var_s1, var_s2, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_calibrate_and_intervals_and_conformal(device):
    """Calibration improves/matches NLL, updates booster default, and intervals cover targets."""
    X, y = _make_heteroscedastic_regression(n=1200, p=6, seed=101)
    X_tr, y_tr = X[:600], y[:600]
    X_cal, y_cal = X[600:900], y[600:900]
    X_te, y_te = X[900:], y[900:]

    params = {
        "objective": "regression",
        "device_type": device,
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.0,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.08,
        "verbose": -1,
        "seed": 3,
    }
    bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=50)

    mu_before, var_before = bst.predict_pgbm(X_cal, tree_correlation=0.0, device=device)
    nll_zero = _gaussian_nll(y_cal, mu_before, var_before)

    rho, best_nll = bst.calibrate_pgbm(X_cal, y_cal, device=device, update_booster=True)
    assert -1.0 <= rho <= 0.5
    assert best_nll <= nll_zero + 1e-9

    # Subsequent predict_pgbm without tree_correlation uses calibrated rho
    mu_def, var_def = bst.predict_pgbm(X_cal, device=device)
    mu_exp, var_exp = bst.predict_pgbm(X_cal, tree_correlation=rho, device=device)
    np.testing.assert_allclose(mu_def, mu_exp, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var_def, var_exp, rtol=1e-12, atol=1e-12)
    assert math.isclose(_gaussian_nll(y_cal, mu_def, var_def), best_nll, rel_tol=1e-9, abs_tol=1e-9)

    # Weighted calibration works
    w = np.linspace(0.5, 2.0, X_cal.shape[0])
    rho_w, nll_w = bst.calibrate_pgbm(X_cal, y_cal, sample_weight=w, device=device, update_booster=False)
    assert -1.0 <= rho_w <= 0.5
    assert math.isfinite(nll_w)

    # Intervals on test set: heteroscedastic widths wider on high-noise side
    mean_te, lo_te, hi_te = bst.predict_pgbm_interval(X_te, alpha=0.1, device=device)
    widths = hi_te - lo_te
    assert np.all(widths >= 0.0)
    assert np.mean(widths[X_te[:, 0] > 0.5]) > np.mean(widths[X_te[:, 0] < -0.5])
    cov = float(np.mean((y_te >= lo_te) & (y_te <= hi_te)))
    assert 0.70 <= cov <= 1.0

    # Pairing with normalized ConformalRegressor gives exact finite-sample distribution-free calibration
    _, var_cal = bst.predict_pgbm(X_cal, device=device)
    _, var_te = bst.predict_pgbm(X_te, device=device)
    cr = flc.ConformalRegressor(bst, method="normalized").calibrate(
        X_cal, y_cal, sigma_cal=np.sqrt(np.maximum(var_cal, 1e-6))
    )
    _, intervals = cr.predict_interval(X_te, alpha=0.1, sigma=np.sqrt(np.maximum(var_te, 1e-6)))
    c_cov = float(np.mean((y_te >= intervals[:, 0]) & (y_te <= intervals[:, 1])))
    assert 0.80 <= c_cov <= 0.99


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_objectives_poisson_binary_reg_sqrt(device):
    """Poisson (LogNormal moments), binary (delta-method prob variance), and reg_sqrt."""
    rng = np.random.RandomState(55)
    n, p = 350, 5
    X = rng.uniform(-1.5, 1.5, size=(n, p))
    eta = 0.5 + 0.7 * X[:, 0] - 0.3 * X[:, 1]
    y_pois = rng.poisson(np.exp(eta)).astype(np.float64)
    y_bin = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
    y_sqrt = (1.5 + 0.8 * X[:, 0] + rng.normal(0.0, 0.3, size=n)) ** 2

    # Poisson
    bst_p = flc.train(
        {
            "objective": "poisson",
            "device_type": device,
            "pgbm_leaf_variance": True,
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y_pois),
        num_boost_round=10,
    )
    mu_raw, var_raw = bst_p.predict_pgbm(X, raw_score=True, device=device)
    mu_p, var_p = bst_p.predict_pgbm(X, raw_score=False, device=device)
    expected_mu_p = np.exp(mu_raw + 0.5 * var_raw)
    expected_var_p = np.expm1(var_raw) * np.exp(2.0 * mu_raw + var_raw)
    np.testing.assert_allclose(mu_p, expected_mu_p, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(var_p, expected_var_p, rtol=1e-10, atol=1e-10)

    # Binary
    bst_b = flc.train(
        {
            "objective": "binary",
            "device_type": device,
            "pgbm_leaf_variance": True,
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y_bin),
        num_boost_round=10,
    )
    mu_b_raw, var_b_raw = bst_b.predict_pgbm(X, raw_score=True, device=device)
    mu_b, var_b = bst_b.predict_pgbm(X, raw_score=False, device=device)
    prob = 1.0 / (1.0 + np.exp(-mu_b_raw))
    np.testing.assert_allclose(mu_b, prob, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(var_b, (prob * (1.0 - prob)) ** 2 * var_b_raw, rtol=1e-10, atol=1e-10)

    # reg_sqrt
    bst_s = flc.train(
        {
            "objective": "regression",
            "reg_sqrt": True,
            "device_type": device,
            "pgbm_leaf_variance": True,
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y_sqrt),
        num_boost_round=10,
    )
    mu_s_raw, var_s_raw = bst_s.predict_pgbm(X, raw_score=True, device=device)
    mu_s, var_s = bst_s.predict_pgbm(X, raw_score=False, device=device)
    expected_mu_s = np.where(mu_s_raw >= 0.0, mu_s_raw**2, -(mu_s_raw**2))
    expected_var_s = 4.0 * (mu_s_raw**2) * var_s_raw + 2.0 * (var_s_raw**2)
    np.testing.assert_allclose(mu_s, expected_mu_s, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(var_s, expected_var_s, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_pgbm_rollback_model_shrink_early_stopping_and_empty_input(device):
    """Rollback, model_shrink_rate, early stopping, refit clearing, and nrow=0 edge cases."""
    X, y = _make_heteroscedastic_regression(n=300, p=4, seed=88)
    dtrain = flc.Dataset(X[:220], label=y[:220], free_raw_data=False)
    dval = flc.Dataset(X[220:], label=y[220:], reference=dtrain, free_raw_data=False)
    params = {
        "objective": "regression",
        "device_type": device,
        "pgbm_leaf_variance": True,
        "model_shrink_rate": 0.02,
        "num_leaves": 7,
        "min_data_in_leaf": 8,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": 13,
    }
    bst = flc.Booster(params, dtrain)
    for _ in range(5):
        bst.update()
    mu_5, var_5 = bst.predict_pgbm(X[220:], device=device)
    bst.update()
    bst.rollback_one_iter()
    mu_rb, var_rb = bst.predict_pgbm(X[220:], device=device)
    np.testing.assert_allclose(mu_rb, mu_5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(var_rb, var_5, rtol=1e-12, atol=1e-12)

    # Empty matrix edge case
    mu_e, var_e = bst.predict_pgbm(np.empty((0, 4), dtype=np.float64), device=device)
    assert mu_e.shape == (0,)
    assert var_e.shape == (0,)

    # Refit clears leaf variances -> predict_pgbm raises clear FalcataError
    bst_refit = bst.refit(X[:220], y[:220])
    with pytest.raises(flc.basic.FalcataError, match="pgbm_leaf_variance"):
        bst_refit.predict_pgbm(X[220:], device=device)

    # Early stopping works cleanly
    bst_es = flc.train(
        params,
        dtrain,
        num_boost_round=30,
        valid_sets=[dval],
        callbacks=[flc.early_stopping(3, verbose=False)],
    )
    mu_es, var_es = bst_es.predict_pgbm(X[220:], device=device)
    assert mu_es.shape == (80,)
    assert np.all(var_es >= 0.0)


def test_pgbm_validation_guards():
    """Incompatible configs and invalid prediction/calibration inputs fail loudly."""
    X, y = _make_heteroscedastic_regression(n=120, p=4, seed=4)
    y_mc = np.arange(120) % 3

    bad_configs = [
        {"objective": "regression", "pgbm_leaf_variance": True, "pgbm_tree_correlation": 0.6},
        {"objective": "regression", "pgbm_leaf_variance": True, "pgbm_tree_correlation": -1.1},
        {
            "objective": "regression",
            "pgbm_leaf_variance": True,
            "boosting": "rf",
            "bagging_freq": 1,
            "bagging_fraction": 0.8,
        },
        {"objective": "regression", "pgbm_leaf_variance": True, "boosting": "dart"},
        {"objective": "multiclass", "num_class": 3, "pgbm_leaf_variance": True},
        {"objective": "regression", "pgbm_leaf_variance": True, "linear_tree": True},
        {"objective": "regression", "pgbm_leaf_variance": True, "post_prune_gamma": 0.5},
        {"objective": "regression", "pgbm_leaf_variance": True, "honest": True},
        {"objective": "regression", "pgbm_leaf_variance": True, "trees_per_gradient": 2},
    ]
    for cfg in bad_configs:
        cfg = dict(cfg, device_type="cpu", verbose=-1)
        lbl = y_mc if cfg.get("objective") == "multiclass" else y
        with pytest.raises(flc.basic.FalcataError, match="pgbm_"):
            flc.train(cfg, flc.Dataset(X, label=lbl), num_boost_round=2)

    # Non-PGBM model refuses predict_pgbm and calibrate_pgbm
    plain = flc.train(
        {"objective": "regression", "device_type": "cpu", "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="pgbm_leaf_variance"):
        plain.predict_pgbm(X)
    with pytest.raises(flc.basic.FalcataError, match="pgbm_leaf_variance"):
        plain.calibrate_pgbm(X, y)

    # Cannot toggle pgbm_leaf_variance mid-training via reset_parameter
    dtrain = flc.Dataset(X, label=y, free_raw_data=False)
    bst = flc.Booster(
        {"objective": "regression", "pgbm_leaf_variance": True, "device_type": "cpu", "verbose": -1},
        dtrain,
    )
    bst.update()
    with pytest.raises(flc.basic.FalcataError, match="pgbm_leaf_variance"):
        bst.reset_parameter({"pgbm_leaf_variance": False})

    # Invalid alpha / tree_correlation / init_var / non-finite label
    with pytest.raises(ValueError, match="tree_correlation"):
        bst.predict_pgbm(X, tree_correlation=0.7)
    with pytest.raises(ValueError, match="init_var"):
        bst.predict_pgbm(X, init_var=-1.0)
    with pytest.raises(ValueError, match="alpha"):
        bst.predict_pgbm_interval(X, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        bst.predict_pgbm_interval(X, alpha=1.0)
    y_nan = y.copy()
    y_nan[0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="non-finite label"):
        bst.calibrate_pgbm(X, y_nan)

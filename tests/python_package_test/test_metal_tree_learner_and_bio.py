# coding: utf-8
"""Comprehensive Metal parity, determinism, and bioinformatics tests for PR 7.

Covers:
- Dynamic i32 histogram outlier handling (#1216 Bug 8a) & bagged StartDeviceTreeAsync (#1216 Bug 8b)
- Categorical random search (`cat_random_search`) on Metal (#1239)
- 64-bit `local_imputation` and `random_local_imputation` (#1239)
- `linear_split_gain=True` (GBDT-PL) GPU parity & determinism (#1239)
- Honest trees (`honest_trees=True`, including fixed-separation cache) on Metal (#1239)
- GPU leaf renewal (`regression_l1`, `quantile`, `mape`, `multi_quantile`, Breiman RF binary) (#1239)
- PGBM leaf variance (`pgbm_leaf_variance=True`) on Metal (#1239)
- `RefitTree` (both `refit` paths) on Metal (#1239)
- Langevin SGLB (`langevin=True`) & Nesterov boosting (`nesterov=True`) on Metal (#1239)
- Bioinformatics on Metal (#1248): `falcata.multilabel` (incl. `VectorLeafMultiLabelClassifier`),
  `scDblFinder` iterative loop, `negative_binomial` (fixed & profile-MLE dispersion),
  `offset`/`exposure`, deviance & NegBin metrics, `survival_aft` (Normal/Logistic/Extreme,
  all 4 censoring types), `survival_cox` (Breslow ties + shift invariance), `aft_nll`/`cox_nll`/`c_index`.
"""

import ctypes
import hashlib
import json

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB


def _has_metal() -> bool:
    # Resolving "auto" would initialize CUDA on a CUDA build, which breaks every CUDA test of a --forked run.
    try:
        out = ctypes.c_int(0)
        return _LIB.FLC_HasMetalPredictor(ctypes.byref(out)) == 0 and bool(out.value)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_metal(), reason="Apple Metal runtime unavailable")


def _tree_md5(bst: flc.Booster) -> str:
    return hashlib.md5(json.dumps(bst.dump_model()["tree_info"], sort_keys=True).encode()).hexdigest()


def test_metal_i32_outlier_cliff_and_bagged_rf_parity() -> None:
    """Moderate label outlier stays accurate and fast on Metal; bagged RF matches CPU."""
    rng = np.random.default_rng(101)
    n, p = 8000, 16
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] ** 2 + rng.normal(scale=0.3, size=n)).astype(np.float32)
    y[0] = 500.0  # Moderate outlier that previously forced 64-bit hist cliff

    common = {
        "objective": "regression",
        "num_leaves": 31,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
        "seed": 7,
        "verbose": -1,
    }
    bst_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=12)
    bst_mtl = flc.train({**common, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=12)
    p_cpu = bst_cpu.predict(X, device="cpu")
    p_mtl = bst_mtl.predict(X, device="metal")
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=2e-2, atol=2e-2)

    # Bagged RF (exercises StartDeviceTreeAsync / StartCompleteDeviceTreeAsync budget ordering)
    rf_params = {
        "boosting_type": "rf",
        "objective": "regression",
        "num_leaves": 31,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "min_data_in_leaf": 20,
        "seed": 19,
        "verbose": -1,
    }
    rf_cpu = flc.train({**rf_params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10)
    rf_mtl = flc.train({**rf_params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)
    np.testing.assert_allclose(rf_mtl.predict(X, device="metal"), rf_cpu.predict(X, device="cpu"), rtol=5e-2, atol=5e-2)


def test_metal_cat_random_search_parity_and_determinism() -> None:
    """Categorical random search matches CPU closely and is bit-exact deterministic on Metal."""
    rng = np.random.default_rng(202)
    n = 6000
    x_num = rng.normal(size=(n, 6)).astype(np.float32)
    c1 = rng.integers(0, 24, size=(n, 1)).astype(np.float32)
    c2 = rng.integers(0, 18, size=(n, 1)).astype(np.float32)
    X = np.hstack([x_num, c1, c2])
    cat_effect = np.sin(c1[:, 0] * 0.7) + np.cos(c2[:, 0] * 0.5)
    y = (1.2 * x_num[:, 0] + cat_effect + rng.normal(scale=0.3, size=n)).astype(np.float32)

    params = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "cat_random_search": 8,
        "min_data_per_group": 10,
        "seed": 42,
        "verbose": -1,
    }
    d_cpu = flc.Dataset(X, label=y, categorical_feature=[6, 7])
    d_m1 = flc.Dataset(X, label=y, categorical_feature=[6, 7])
    d_m2 = flc.Dataset(X, label=y, categorical_feature=[6, 7])
    b_cpu = flc.train({**params, "device_type": "cpu"}, d_cpu, num_boost_round=12)
    b_m1 = flc.train({**params, "device_type": "metal"}, d_m1, num_boost_round=12)
    b_m2 = flc.train({**params, "device_type": "metal"}, d_m2, num_boost_round=12)

    assert _tree_md5(b_m1) == _tree_md5(b_m2)
    rmse_cpu = float(np.sqrt(np.mean((b_cpu.predict(X, device="cpu") - y) ** 2)))
    rmse_mtl = float(np.sqrt(np.mean((b_m1.predict(X, device="metal") - y) ** 2)))
    assert abs(rmse_mtl - rmse_cpu) < 0.05


@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
def test_metal_local_imputation_64bit_parity(policy: str) -> None:
    """64-bit histogram local_imputation & random_local_imputation match CPU on Metal."""
    rng = np.random.default_rng(303)
    n, p = 6000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    mask = rng.random(size=(n, p)) < 0.15
    X[mask] = np.nan
    y = (np.nan_to_num(X[:, 0]) * 1.5 - np.nan_to_num(X[:, 1]) + rng.normal(scale=0.3, size=n)).astype(np.float32)
    # Two opposing huge outliers with boost_from_average=False provably force 64-bit histogram fallback
    # (i32_scale_g * mean_small_g < 256).
    y[0] = 1e8
    y[1] = -1e8

    params = {
        "objective": "regression",
        "boost_from_average": False,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "missing_value_policy": policy,
        "seed": 11,
        "verbose": -1,
    }
    b_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_mtl = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
    p_cpu = b_cpu.predict(X[2:], device="cpu")
    p_mtl = b_mtl.predict(X[2:], device="metal")
    assert np.all(np.isfinite(p_mtl))
    assert float(np.corrcoef(p_cpu, p_mtl)[0, 1]) > 0.99


def test_metal_linear_split_gain_parity_and_determinism() -> None:
    """Piecewise-linear split gain (GBDT-PL) GPU path matches CPU and is bit-exact deterministic."""
    rng = np.random.default_rng(404)
    n, p = 6000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[rng.random(size=(n, p)) < 0.05] = np.nan
    x0 = np.nan_to_num(X[:, 0])
    x1 = np.nan_to_num(X[:, 1])
    y = np.where(x0 > 0, 2.0 * x0 + 0.8 * x1, -1.5 * x0 + 0.3 * x1) + rng.normal(scale=0.2, size=n)
    y = y.astype(np.float32)

    params = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": True,
        "linear_lambda": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 40,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    b_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10)
    b_m1 = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)
    b_m2 = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)

    assert _tree_md5(b_m1) == _tree_md5(b_m2)
    p_cpu = b_cpu.predict(X, device="cpu")
    p_mtl = b_m1.predict(X, device="metal")
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("fixed_sep", [False, True])
def test_metal_honest_trees_gpu_parity(fixed_sep: bool) -> None:
    """Honest trees GPU split, fixed-separation cache, and GPU route/reduce match CPU."""
    rng = np.random.default_rng(505)
    n, p = 10000, 12
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.4, size=n)).astype(np.float32)

    params = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "honest_fixed_separation": fixed_sep,
        "seed": 23,
        "verbose": -1,
    }
    b_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10)
    b_mtl = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)
    p_cpu = b_cpu.predict(X, device="cpu")
    p_mtl = b_mtl.predict(X, device="metal")
    np.testing.assert_allclose(p_mtl, p_cpu, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("objective", ["regression_l1", "quantile", "mape"])
@pytest.mark.parametrize("weighted", [False, True])
def test_metal_quantile_leaf_renewal_parity(objective: str, weighted: bool) -> None:
    """GPU radix-select leaf renewal matches CPU for L1, quantile, and MAPE (unweighted & weighted)."""
    rng = np.random.default_rng(606)
    n, p = 6000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (np.abs(2.0 * X[:, 0] - X[:, 1]) + 2.0 + rng.normal(scale=0.3, size=n)).astype(np.float32)
    w = rng.uniform(0.2, 3.0, size=n).astype(np.float32) if weighted else None

    params = {
        "objective": objective,
        "alpha": 0.75,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 31,
        "verbose": -1,
    }
    b_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y, weight=w), num_boost_round=10)
    b_mtl = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y, weight=w), num_boost_round=10)
    np.testing.assert_allclose(b_mtl.predict(X, device="metal"), b_cpu.predict(X, device="cpu"), rtol=2e-2, atol=2e-2)


def test_metal_multi_quantile_breiman_pgbm_and_refit() -> None:
    """Multi-quantile vector_leaf renewal, Breiman RF binary, PGBM leaf variance, and RefitTree."""
    rng = np.random.default_rng(707)
    n, p = 6000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + rng.normal(scale=0.5, size=n)).astype(np.float32)

    # 1. Multi-quantile vector_leaf renewal
    mq_params = {
        "objective": "multi_quantile",
        "quantile_alpha": [0.2, 0.5, 0.8],
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 17,
        "verbose": -1,
    }
    mq_cpu = flc.train({**mq_params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    mq_mtl = flc.train({**mq_params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=8)
    np.testing.assert_allclose(mq_mtl.predict(X, device="metal"), mq_cpu.predict(X, device="cpu"), rtol=3e-2, atol=3e-2)

    # 2. Breiman RF binary renewal (rf_breiman_leaves=True)
    y_bin = (y > 0.0).astype(np.float32)
    br_params = {
        "boosting_type": "rf",
        "objective": "binary",
        "rf_breiman_leaves": True,
        "num_leaves": 15,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "seed": 29,
        "verbose": -1,
    }
    br_cpu = flc.train({**br_params, "device_type": "cpu"}, flc.Dataset(X, label=y_bin), num_boost_round=8)
    br_mtl = flc.train({**br_params, "device_type": "metal"}, flc.Dataset(X, label=y_bin), num_boost_round=8)
    np.testing.assert_allclose(br_mtl.predict(X, device="metal"), br_cpu.predict(X, device="cpu"), rtol=3e-2, atol=3e-2)

    # 3. PGBM leaf variance (verify predict_pgbm mean AND nonzero variance parity)
    pgbm_params = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "pgbm_leaf_variance": True,
        "seed": 37,
        "verbose": -1,
    }
    p_cpu = flc.train({**pgbm_params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10)
    p_mtl = flc.train({**pgbm_params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=10)
    mu_c, var_c = p_cpu.predict_pgbm(X[:1000])
    mu_m, var_m = p_mtl.predict_pgbm(X[:1000])
    assert float(np.mean(var_m)) > 1e-4
    np.testing.assert_allclose(mu_m, mu_c, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(var_m, var_c, rtol=5e-2, atol=5e-2)

    # 4. RefitTree (new data)
    X_new = rng.normal(size=(n, p)).astype(np.float32)
    y_new = (1.2 * X_new[:, 0] - 0.8 * X_new[:, 1] + rng.normal(scale=0.3, size=n)).astype(np.float32)
    ref_cpu = p_cpu.refit(X_new, y_new, decay_rate=0.5)
    ref_mtl = p_mtl.refit(X_new, y_new, decay_rate=0.5)
    np.testing.assert_allclose(
        ref_mtl.predict(X_new, device="metal"), ref_cpu.predict(X_new, device="cpu"), rtol=2e-2, atol=2e-2
    )


def test_metal_langevin_and_nesterov_parity() -> None:
    """Langevin SGLB & Nesterov boosting GPU paths (>= 65536 rows) match CPU."""
    rng = np.random.default_rng(808)
    n, p = 70000, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.5, size=n)).astype(np.float32)

    # Langevin SGLB
    sglb = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "langevin": True,
        "diffusion_temperature": 5000.0,
        "seed": 42,
        "verbose": -1,
    }
    l_cpu = flc.train({**sglb, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    l_mtl = flc.train({**sglb, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
    np.testing.assert_allclose(
        l_mtl.predict(X[:2000], device="metal"), l_cpu.predict(X[:2000], device="cpu"), rtol=2e-2, atol=2e-2
    )

    # Nesterov boosting with adaptive restart
    nest = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "nesterov": True,
        "nesterov_restart": True,
        "seed": 42,
        "verbose": -1,
    }
    n_cpu = flc.train({**nest, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    n_mtl = flc.train({**nest, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=8)
    np.testing.assert_allclose(
        n_mtl.predict(X[:2000], device="metal"), n_cpu.predict(X[:2000], device="cpu"), rtol=1e-2, atol=1e-2
    )


def test_metal_bio_negbin_offset_and_deviance_metrics() -> None:
    """Negative Binomial (fixed & profile-MLE), offset/exposure, and all 6 deviance/NegBin metrics."""
    rng = np.random.default_rng(909)
    n, p = 20000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    exposure = rng.uniform(0.5, 3.0, size=n).astype(np.float64)
    log_mu = 0.6 + 0.5 * X[:, 0] - 0.4 * X[:, 1] + np.log(exposure)
    mu = np.exp(np.clip(log_mu, -3.0, 4.0))
    r_true = 2.5
    gamma_sample = rng.gamma(shape=r_true, scale=mu / r_true)
    y_cnt = rng.poisson(gamma_sample).astype(np.float32)
    y_pos = np.maximum(y_cnt, 0.25).astype(np.float32)

    # 1. Negative Binomial with profile-MLE dispersion estimation + offset
    nb_params = {
        "objective": "negative_binomial",
        "negbin_estimate_dispersion": True,
        "metric": ["negbin", "negbin_deviance", "poisson_deviance"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ev_cpu, ev_mtl = {}, {}
    d_tr_c = flc.Dataset(X, label=y_cnt, init_score=np.log(exposure))
    d_tr_m = flc.Dataset(X, label=y_cnt, init_score=np.log(exposure))
    b_cpu = flc.train(
        {**nb_params, "device_type": "cpu"},
        d_tr_c,
        num_boost_round=12,
        valid_sets=[d_tr_c],
        callbacks=[flc.record_evaluation(ev_cpu)],
    )
    b_mtl = flc.train(
        {**nb_params, "device_type": "metal"},
        d_tr_m,
        num_boost_round=12,
        valid_sets=[d_tr_m],
        callbacks=[flc.record_evaluation(ev_mtl)],
    )
    for m in ("negbin", "negbin_deviance", "poisson_deviance"):
        np.testing.assert_allclose(ev_mtl["training"][m], ev_cpu["training"][m], rtol=2e-3, atol=2e-3)
        # Round-1 metric (identical initial score) must match to < 1e-5
        np.testing.assert_allclose(ev_mtl["training"][m][0], ev_cpu["training"][m][0], rtol=1e-5, atol=1e-5)
    p_nb_c = b_cpu.predict(X[:2000], device="cpu")
    p_nb_m = b_mtl.predict(X[:2000], device="metal")
    assert float(np.corrcoef(p_nb_c, p_nb_m)[0, 1]) > 0.999
    assert float(np.mean(np.abs(p_nb_m - p_nb_c))) < 1e-2

    # 2. Gamma & Tweedie deviance metrics
    gt_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.4,
        "metric": ["gamma_deviance", "mean_gamma_deviance", "tweedie_deviance"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ev_gt_c, ev_gt_m = {}, {}
    d_gc = flc.Dataset(X, label=y_pos)
    d_gm = flc.Dataset(X, label=y_pos)
    flc.train(
        {**gt_params, "device_type": "cpu"},
        d_gc,
        num_boost_round=8,
        valid_sets=[d_gc],
        callbacks=[flc.record_evaluation(ev_gt_c)],
    )
    flc.train(
        {**gt_params, "device_type": "metal"},
        d_gm,
        num_boost_round=8,
        valid_sets=[d_gm],
        callbacks=[flc.record_evaluation(ev_gt_m)],
    )
    for m in ("gamma_deviance", "mean_gamma_deviance", "tweedie_deviance"):
        np.testing.assert_allclose(ev_gt_m["training"][m], ev_gt_c["training"][m], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dist", ["normal", "logistic", "extreme"])
def test_metal_bio_survival_aft_parity(dist: str) -> None:
    """Survival AFT objective & aft_nll metric on Metal match CPU across all 3 distributions & 4 censorings."""
    rng = np.random.default_rng(1010)
    n, p = 20000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    log_t = 1.5 + 0.6 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n)
    t_true = np.exp(np.clip(log_t, -2.0, 4.0)).astype(np.float32)

    # Mix all 4 censoring types: 40% uncensored, 25% right, 15% left, 20% interval
    y_lo = t_true.copy()
    y_hi = t_true.copy()
    kind = rng.random(n)
    right = (kind >= 0.40) & (kind < 0.65)
    left = (kind >= 0.65) & (kind < 0.80)
    inter = kind >= 0.80
    y_hi[right] = np.inf
    y_lo[left] = 0.0
    y_lo[inter] = t_true[inter] * 0.7
    y_hi[inter] = t_true[inter] * 1.4

    params = {
        "objective": "survival_aft",
        "aft_loss_distribution": dist,
        "aft_loss_distribution_scale": 1.2,
        "metric": ["aft_nll", "c_index"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ev_c, ev_m = {}, {}
    dc = flc.Dataset(X, label=y_lo)
    dc.set_label_upper_bound(y_hi)
    dm = flc.Dataset(X, label=y_lo)
    dm.set_label_upper_bound(y_hi)
    bc = flc.train(
        {**params, "device_type": "cpu"},
        dc,
        num_boost_round=10,
        valid_sets=[dc],
        callbacks=[flc.record_evaluation(ev_c)],
    )
    bm = flc.train(
        {**params, "device_type": "metal"},
        dm,
        num_boost_round=10,
        valid_sets=[dm],
        callbacks=[flc.record_evaluation(ev_m)],
    )
    np.testing.assert_allclose(ev_m["training"]["aft_nll"], ev_c["training"]["aft_nll"], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(ev_m["training"]["c_index"], ev_c["training"]["c_index"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(
        bm.predict(X[:2000], device="metal"), bc.predict(X[:2000], device="cpu"), rtol=2e-2, atol=2e-2
    )


def test_metal_bio_survival_cox_parity() -> None:
    """Survival Cox objective (Breslow ties + weights) & cox_nll/c_index on Metal match CPU."""
    rng = np.random.default_rng(1111)
    n, p = 20000, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    hazard = np.exp(0.5 * X[:, 0] - 0.4 * X[:, 1])
    # Quantize times to 200 discrete levels to stress Breslow tie groups heavily
    times = np.round(rng.exponential(scale=1.0 / hazard), 2).astype(np.float32) + 0.05
    event = rng.random(n) < 0.65
    y_signed = np.where(event, times, -times).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=n).astype(np.float32)

    params = {
        "objective": "survival_cox",
        "metric": ["cox_nll", "c_index"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    ev_c, ev_m = {}, {}
    dc = flc.Dataset(X, label=y_signed, weight=w)
    dm = flc.Dataset(X, label=y_signed, weight=w)
    bc = flc.train(
        {**params, "device_type": "cpu"},
        dc,
        num_boost_round=10,
        valid_sets=[dc],
        callbacks=[flc.record_evaluation(ev_c)],
    )
    bm = flc.train(
        {**params, "device_type": "metal"},
        dm,
        num_boost_round=10,
        valid_sets=[dm],
        callbacks=[flc.record_evaluation(ev_m)],
    )
    np.testing.assert_allclose(ev_m["training"]["cox_nll"], ev_c["training"]["cox_nll"], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(ev_m["training"]["cox_nll"][0], ev_c["training"]["cox_nll"][0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ev_m["training"]["c_index"], ev_c["training"]["c_index"], rtol=5e-3, atol=5e-3)
    p_cox_c = bc.predict(X[:2000], device="cpu")
    p_cox_m = bm.predict(X[:2000], device="metal")
    assert float(np.corrcoef(p_cox_c, p_cox_m)[0, 1]) > 0.99
    assert float(np.mean(np.abs(p_cox_m - p_cox_c))) < 2e-2


def test_metal_bio_multilabel_and_scdblfinder() -> None:
    """All falcata.multilabel classes (incl. VectorLeafMultiLabelClassifier) & scDblFinder loop on Metal."""
    rng = np.random.default_rng(1212)
    n, p, L = 400, 14, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    W = rng.normal(scale=1.0, size=(p, L)).astype(np.float32)
    Y = (rng.random(size=(n, L)) < 1.0 / (1.0 + np.exp(-(X @ W)))).astype(np.int32)
    X_tr, Y_tr = X[:300], Y[:300]
    X_te, Y_te = X[300:], Y[300:]

    # MultiOutputFalcataClassifier + VectorLeafMultiLabelClassifier on device="metal" and "auto"
    for dev in ("metal", "auto"):
        vl = flc.multilabel.VectorLeafMultiLabelClassifier(
            n_estimators=20, num_leaves=15, max_depth=4, learning_rate=0.1, sketch_dim=4, seed=42, device=dev
        ).fit(X_tr, Y_tr)
        assert vl._resolved_device_ == "metal"
        probs = vl.predict_proba(X_te)
        assert probs.shape == Y_te.shape
        assert np.all(np.isfinite(probs))

    vl_cpu = flc.multilabel.VectorLeafMultiLabelClassifier(
        n_estimators=20, num_leaves=15, max_depth=4, learning_rate=0.1, sketch_dim=4, seed=42, device="cpu"
    ).fit(X_tr, Y_tr)
    np.testing.assert_allclose(probs, vl_cpu.predict_proba(X_te), rtol=3e-2, atol=3e-2)

    mo_mtl = flc.multilabel.MultiOutputFalcataClassifier(
        n_estimators=25, max_depth=3, learning_rate=0.1, seed=42, device="metal"
    ).fit(X_tr, Y_tr)
    mo_cpu = flc.multilabel.MultiOutputFalcataClassifier(
        n_estimators=25, max_depth=3, learning_rate=0.1, seed=42, device="cpu"
    ).fit(X_tr, Y_tr)
    p_mo_m = mo_mtl.predict_proba(X_te)
    p_mo_c = mo_cpu.predict_proba(X_te)
    assert float(np.mean(np.abs(p_mo_m - p_mo_c))) < 1e-2
    assert float(np.corrcoef(p_mo_m.ravel(), p_mo_c.ravel())[0, 1]) > 0.995

    # scDblFinder-style iterative doublet loop on Metal vs CPU
    y_dbl = (X[:, 0] + X[:, 1] > 0.5).astype(np.int32)
    sc_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "max_depth": 4,
        "num_leaves": 16,
        "learning_rate": 0.3,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "min_data_in_leaf": 5,
        "seed": 42,
        "verbose": -1,
    }
    b_sc_c = flc.train({**sc_params, "device_type": "cpu"}, flc.Dataset(X, label=y_dbl), num_boost_round=20)
    b_sc_m = flc.train({**sc_params, "device_type": "metal"}, flc.Dataset(X, label=y_dbl), num_boost_round=20)
    np.testing.assert_allclose(b_sc_m.predict(X, device="metal"), b_sc_c.predict(X, device="cpu"), rtol=5e-2, atol=5e-2)


def test_metal_review_regression_edge_cases() -> None:
    """Regression coverage for RF L1/quantile, scalar multi_quantile, reg_sqrt, tied weighted quantiles,
    wide-spread Cox fallback, and tiny-gradient GBDT-PL (all above GPU crossover thresholds)."""
    rng = np.random.default_rng(1313)
    n, p = 6000, 8
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + 5.0 + rng.normal(scale=0.3, size=n)).astype(np.float32)

    # 1. RF with regression_l1 & quantile (> 4096 rows)
    for obj in ("regression_l1", "quantile"):
        rf_p = {
            "boosting_type": "rf",
            "objective": obj,
            "alpha": 0.7,
            "num_leaves": 15,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "seed": 42,
            "verbose": -1,
        }
        bc = flc.train({**rf_p, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
        bm = flc.train({**rf_p, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
        np.testing.assert_allclose(
            bm.predict(X[:500], device="metal"), bc.predict(X[:500], device="cpu"), rtol=3e-2, atol=3e-2
        )

    # 2. Scalar (one-tree-per-class) multi_quantile (> 4096 rows)
    mq_sc = {
        "objective": "multi_quantile",
        "quantile_alpha": [0.1, 0.5, 0.95],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    bc = flc.train({**mq_sc, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    bm = flc.train({**mq_sc, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
    np.testing.assert_allclose(
        bm.predict(X[:500], device="metal"), bc.predict(X[:500], device="cpu"), rtol=2e-2, atol=2e-2
    )

    # 3. reg_sqrt=True with L1 & quantile (> 4096 rows)
    for obj in ("regression_l1", "quantile"):
        rs_p = {"objective": obj, "alpha": 0.6, "reg_sqrt": True, "num_leaves": 15, "seed": 42, "verbose": -1}
        bc = flc.train({**rs_p, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
        bm = flc.train({**rs_p, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
        np.testing.assert_allclose(
            bm.predict(X[:500], device="metal"), bc.predict(X[:500], device="cpu"), rtol=2e-2, atol=2e-2
        )

    # 4. Tied residuals + zero weights in weighted multi_quantile
    y_tied = np.where(X[:, 0] > 0, 10.0, 0.0).astype(np.float32)
    w_zero = np.ones(n, dtype=np.float32)
    w_zero[::5] = 0.0
    mq_w = {
        "objective": "multi_quantile",
        "quantile_alpha": [0.25, 0.5, 0.95],
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "seed": 42,
        "verbose": -1,
    }
    bc = flc.train({**mq_w, "device_type": "cpu"}, flc.Dataset(X, label=y_tied, weight=w_zero), num_boost_round=4)
    bm = flc.train({**mq_w, "device_type": "metal"}, flc.Dataset(X, label=y_tied, weight=w_zero), num_boost_round=4)
    np.testing.assert_allclose(
        bm.predict(X[:500], device="metal"), bc.predict(X[:500], device="cpu"), rtol=1e-3, atol=1e-3
    )

    # 5. Tiny-gradient GBDT-PL (scale shift > 2^30)
    y_tiny = (y * 1e-10).astype(np.float32)
    pl_tiny = {
        "objective": "regression",
        "linear_tree": True,
        "linear_split_gain": True,
        "num_leaves": 7,
        "min_data_in_leaf": 40,
        "seed": 42,
        "verbose": -1,
    }
    bc = flc.train({**pl_tiny, "device_type": "cpu"}, flc.Dataset(X, label=y_tiny), num_boost_round=4)
    bm = flc.train({**pl_tiny, "device_type": "metal"}, flc.Dataset(X, label=y_tiny), num_boost_round=4)
    np.testing.assert_allclose(
        bm.predict(X[:500], device="metal"), bc.predict(X[:500], device="cpu"), rtol=5e-2, atol=1e-11
    )

    # 6. Wide-spread Cox scores (> 16384 rows, score gap 100 -> clean CPU fallback & exact parity)
    n_cox = 18000
    Xc = rng.normal(size=(n_cox, 6)).astype(np.float32)
    tm = rng.exponential(scale=1.0, size=n_cox).astype(np.float32) + 0.1
    ev = rng.random(n_cox) < 0.7
    yc = np.where(ev, tm, -tm).astype(np.float32)
    init_s = np.zeros(n_cox, dtype=np.float64)
    init_s[int(np.argmin(tm))] = 100.0
    cox_p = {"objective": "survival_cox", "metric": ["cox_nll"], "num_leaves": 7, "seed": 42, "verbose": -1}
    ec, em = {}, {}
    dc = flc.Dataset(Xc, label=yc, init_score=init_s)
    dm = flc.Dataset(Xc, label=yc, init_score=init_s)
    flc.train(
        {**cox_p, "device_type": "cpu"}, dc, num_boost_round=3, valid_sets=[dc], callbacks=[flc.record_evaluation(ec)]
    )
    flc.train(
        {**cox_p, "device_type": "metal"}, dm, num_boost_round=3, valid_sets=[dm], callbacks=[flc.record_evaluation(em)]
    )
    np.testing.assert_allclose(em["training"]["cox_nll"], ec["training"]["cox_nll"], rtol=1e-4, atol=1e-4)

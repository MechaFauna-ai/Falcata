"""Tests for Feature 14: Count objectives, deviance metrics, Negative Binomial & offset/exposure."""

import math

import numpy as np
import pytest
from scipy.stats import nbinom
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance

import falcata as flc


def _has_cuda() -> bool:
    try:
        X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 2.0]], dtype=np.float32)
        y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        dtrain = flc.Dataset(X, label=y)
        flc.train(
            {"objective": "regression", "device_type": "cuda", "verbosity": -1, "min_data_in_leaf": 1},
            dtrain,
            num_boost_round=1,
        )
        return True
    except Exception:
        return False


HAS_CUDA = _has_cuda()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _extract_grad_hess(
    objective: str,
    extra_params: dict,
    y0: float,
    y1: float,
    f0: float,
    f1: float,
    device: str,
    w0: float = 1.0,
    w1: float = 1.0,
    weighted: bool = False,
) -> tuple[float, float, float, float]:
    """Recover exact (g0, h0, g1, h1) from a 2-leaf tree at lambda_l2=0 and lambda_l2=1."""
    k = 10
    X = np.array([[1.0]] * k + [[2.0]] * k, dtype=np.float32)
    y = np.array([y0] * k + [y1] * k, dtype=np.float32)
    init = np.array([f0] * k + [f1] * k, dtype=np.float64)
    w = np.array([w0] * k + [w1] * k, dtype=np.float32) if weighted else None

    def _fit_leaves(l2: float) -> np.ndarray:
        dtrain = flc.Dataset(X, label=y, weight=w, init_score=init, params={"min_data_in_bin": 1})
        params = {
            "objective": objective,
            "device_type": device,
            "use_quantized_grad": False,
            "quant_mode": "none",
            "gpu_use_dp": True,
            "min_data_in_bin": 1,
            "learning_rate": 1.0,
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_sum_hessian_in_leaf": 0.0,
            "min_split_gain": 0.0,
            "lambda_l2": l2,
            "lambda_l1": 0.0,
            "boost_from_average": False,
            "verbosity": -1,
            "num_threads": 1,
            "deterministic": True,
            "seed": 42,
        }
        params.update(extra_params)
        booster = flc.train(params, dtrain, num_boost_round=1)
        return np.asarray(booster.predict(X[[0, k]], raw_score=True, device="cpu"), dtype=np.float64)

    v_unreg = _fit_leaves(0.0)
    v_reg = _fit_leaves(1.0)
    # v_unreg = -g / h, v_reg = -(k*g) / (k*h + 1) => h = (1/k) * v_reg / (v_unreg - v_reg), g = -v_unreg * h
    h0 = (1.0 / k) * v_reg[0] / (v_unreg[0] - v_reg[0])
    g0 = -v_unreg[0] * h0
    h1 = (1.0 / k) * v_reg[1] / (v_unreg[1] - v_reg[1])
    g1 = -v_unreg[1] * h1
    return float(g0), float(h0), float(g1), float(h1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_count_objectives_gradients_hessians_finite_differences(device: str, weighted: bool) -> None:
    """Verify exact individual gradients & Hessians against central finite differences for all 4 count objectives."""
    eps = 1e-6
    eps_h = 1e-4
    w0, w1 = (1.75, 2.5) if weighted else (1.0, 1.0)

    # 1. Negative Binomial (y=0 and y>0 across multiple dispersions & scores)
    for r in (0.5, 2.5, 10.0):
        for y0, y1, f0, f1 in [(0.0, 5.0, -0.4, 0.7), (1.0, 17.0, 1.2, 0.2)]:
            g0, h0, g1, h1 = _extract_grad_hess(
                "negative_binomial", {"negbin_dispersion": r}, y0, y1, f0, f1, device, w0, w1, weighted
            )
            for yv, fv, wv, g_got, h_got in [(y0, f0, w0, g0, h0), (y1, f1, w1, g1, h1)]:

                def nb_loss(f: float, y: float = yv, r_: float = r, w_: float = wv) -> float:
                    return w_ * ((y + r_) * math.log(math.exp(f) + r_) - y * f)

                g_fd = (nb_loss(fv + eps) - nb_loss(fv - eps)) / (2.0 * eps)
                h_fd = (nb_loss(fv + eps_h) - 2.0 * nb_loss(fv) + nb_loss(fv - eps_h)) / (eps_h * eps_h)
                assert g_got == pytest.approx(g_fd, rel=1e-4, abs=1e-4)
                assert h_got == pytest.approx(h_fd, rel=1e-4, abs=1e-4)

    # 2. Poisson (note Falcata/LightGBM scales Hessian by exp(poisson_max_delta_step))
    mds = 0.7
    g0, h0, g1, h1 = _extract_grad_hess(
        "poisson", {"poisson_max_delta_step": mds}, 0.0, 6.0, 0.5, 1.1, device, w0, w1, weighted
    )
    for yv, fv, wv, g_got, h_got in [(0.0, 0.5, w0, g0, h0), (6.0, 1.1, w1, g1, h1)]:

        def pois_loss(f: float, y: float = yv, w_: float = wv) -> float:
            return w_ * (math.exp(f) - y * f)

        g_fd = (pois_loss(fv + eps) - pois_loss(fv - eps)) / (2.0 * eps)
        h_fd = (pois_loss(fv + eps_h) - 2.0 * pois_loss(fv) + pois_loss(fv - eps_h)) / (eps_h * eps_h)
        assert g_got == pytest.approx(g_fd, rel=1e-4, abs=1e-4)
        assert h_got == pytest.approx(h_fd * math.exp(mds), rel=1e-4, abs=1e-4)

    # 3. Tweedie (p=1.4)
    p = 1.4
    g0, h0, g1, h1 = _extract_grad_hess(
        "tweedie", {"tweedie_variance_power": p}, 0.0, 4.5, 0.4, 0.9, device, w0, w1, weighted
    )
    for yv, fv, wv, g_got, h_got in [(0.0, 0.4, w0, g0, h0), (4.5, 0.9, w1, g1, h1)]:

        def tw_loss(f: float, y: float = yv, w_: float = wv) -> float:
            return w_ * (math.exp((2.0 - p) * f) / (2.0 - p) - y * math.exp((1.0 - p) * f) / (1.0 - p))

        g_fd = (tw_loss(fv + eps) - tw_loss(fv - eps)) / (2.0 * eps)
        h_fd = (tw_loss(fv + eps_h) - 2.0 * tw_loss(fv) + tw_loss(fv - eps_h)) / (eps_h * eps_h)
        assert g_got == pytest.approx(g_fd, rel=1e-4, abs=1e-4)
        assert h_got == pytest.approx(h_fd, rel=1e-4, abs=1e-4)

    # 4. Gamma (positive labels)
    g0, h0, g1, h1 = _extract_grad_hess("gamma", {}, 1.2, 6.5, 0.5, 1.3, device, w0, w1, weighted)
    for yv, fv, wv, g_got, h_got in [(1.2, 0.5, w0, g0, h0), (6.5, 1.3, w1, g1, h1)]:

        def gamma_loss(f: float, y: float = yv, w_: float = wv) -> float:
            return w_ * (y * math.exp(-f) + f)

        g_fd = (gamma_loss(fv + eps) - gamma_loss(fv - eps)) / (2.0 * eps)
        h_fd = (gamma_loss(fv + eps_h) - 2.0 * gamma_loss(fv) + gamma_loss(fv - eps_h)) / (eps_h * eps_h)
        assert g_got == pytest.approx(g_fd, rel=1e-4, abs=1e-4)
        assert h_got == pytest.approx(h_fd, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_deviance_and_negbin_metrics_exact_reference(device: str) -> None:
    """Verify poisson_deviance, tweedie_deviance, mean_gamma_deviance, negbin, negbin_deviance on CPU & CUDA."""
    rng = np.random.default_rng(123)
    n = 400
    X = rng.normal(size=(n, 5)).astype(np.float32)
    mu_true = np.exp(0.3 + 0.4 * X[:, 0] - 0.3 * X[:, 1])
    y_cnt = rng.poisson(mu_true).astype(np.float32)
    y_pos = np.maximum(y_cnt, 0.5).astype(np.float32)
    w = rng.uniform(0.5, 2.5, size=n).astype(np.float32)

    for use_w in (False, True):
        weights = w if use_w else None
        # Poisson deviance
        dtr = flc.Dataset(X, label=y_cnt, weight=weights)
        ev: dict = {}
        bst = flc.train(
            {
                "objective": "poisson",
                "metric": ["poisson_deviance"],
                "device_type": device,
                "verbosity": -1,
                "seed": 42,
            },
            dtr,
            num_boost_round=15,
            valid_sets=[dtr],
            callbacks=[flc.record_evaluation(ev)],
        )
        preds = bst.predict(X, device="cpu")
        ref_pois = mean_poisson_deviance(y_cnt, preds, sample_weight=weights)
        assert ev["training"]["poisson_deviance"][-1] == pytest.approx(ref_pois, rel=1e-5, abs=1e-6)

        # Tweedie deviance
        p = 1.45
        dtr_tw = flc.Dataset(X, label=y_cnt, weight=weights)
        ev_tw: dict = {}
        bst_tw = flc.train(
            {
                "objective": "tweedie",
                "tweedie_variance_power": p,
                "metric": ["tweedie_deviance"],
                "device_type": device,
                "verbosity": -1,
                "seed": 42,
            },
            dtr_tw,
            num_boost_round=15,
            valid_sets=[dtr_tw],
            callbacks=[flc.record_evaluation(ev_tw)],
        )
        preds_tw = bst_tw.predict(X, device="cpu")
        ref_tw = mean_tweedie_deviance(y_cnt, preds_tw, power=p, sample_weight=weights)
        assert ev_tw["training"]["tweedie_deviance"][-1] == pytest.approx(ref_tw, rel=1e-5, abs=1e-6)

        # Mean Gamma deviance
        dtr_g = flc.Dataset(X, label=y_pos, weight=weights)
        ev_g: dict = {}
        bst_g = flc.train(
            {
                "objective": "gamma",
                "metric": ["mean_gamma_deviance"],
                "device_type": device,
                "verbosity": -1,
                "seed": 42,
            },
            dtr_g,
            num_boost_round=15,
            valid_sets=[dtr_g],
            callbacks=[flc.record_evaluation(ev_g)],
        )
        preds_g = bst_g.predict(X, device="cpu")
        ref_g = mean_gamma_deviance(y_pos, preds_g, sample_weight=weights)
        assert ev_g["training"]["mean_gamma_deviance"][-1] == pytest.approx(ref_g, rel=1e-5, abs=1e-6)

        # Negative Binomial NLL & deviance
        r = 2.2
        dtr_nb = flc.Dataset(X, label=y_cnt, weight=weights)
        ev_nb: dict = {}
        bst_nb = flc.train(
            {
                "objective": "negative_binomial",
                "negbin_dispersion": r,
                "metric": ["negbin", "negbin_deviance"],
                "device_type": device,
                "verbosity": -1,
                "seed": 42,
            },
            dtr_nb,
            num_boost_round=15,
            valid_sets=[dtr_nb],
            callbacks=[flc.record_evaluation(ev_nb)],
        )
        preds_nb = bst_nb.predict(X, device="cpu")
        # Exact reference NLL via scipy nbinom
        p_nb = r / (preds_nb + r)
        nll_pts = -nbinom.logpmf(y_cnt.astype(int), r, p_nb)
        # Exact reference NB deviance
        y64 = y_cnt.astype(np.float64)
        mu64 = np.maximum(preds_nb, 1e-10)
        t1 = np.where(y64 > 0.0, y64 * np.log(np.where(y64 > 0.0, y64 / mu64, 1.0)), 0.0)
        t2 = (y64 + r) * np.log((y64 + r) / (mu64 + r))
        dev_pts = np.maximum(2.0 * (t1 - t2), 0.0)
        if weights is None:
            ref_nll = float(np.mean(nll_pts))
            ref_dev = float(np.mean(dev_pts))
        else:
            w64 = weights.astype(np.float64)
            ref_nll = float(np.sum(w64 * nll_pts) / np.sum(w64))
            ref_dev = float(np.sum(w64 * dev_pts) / np.sum(w64))
        assert ev_nb["training"]["negbin"][-1] == pytest.approx(ref_nll, rel=1e-5, abs=1e-6)
        assert ev_nb["training"]["negbin_deviance"][-1] == pytest.approx(ref_dev, rel=1e-5, abs=1e-6)
        assert bst_nb.negbin_dispersion == pytest.approx(r, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_negbin_estimated_dispersion_recovery_and_roundtrip(device: str) -> None:
    """Estimated NB dispersion recovers true r from overdispersed synthetic counts and survives serialization."""
    rng = np.random.default_rng(77)
    n = 4000
    X = rng.normal(size=(n, 4)).astype(np.float32)
    true_r = 2.0
    mu = np.exp(1.2 + 0.6 * X[:, 0] - 0.5 * np.sin(X[:, 1]) + 0.3 * X[:, 2])
    # NB(mu, r) as Gamma-Poisson mixture: rate ~ Gamma(shape=r, scale=mu/r)
    lam = rng.gamma(shape=true_r, scale=mu / true_r)
    y = rng.poisson(lam).astype(np.float32)

    dtr = flc.Dataset(X, label=y)
    bst = flc.train(
        {
            "objective": "negative_binomial",
            "negbin_estimate_dispersion": True,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "metric": ["negbin", "negbin_deviance"],
            "device_type": device,
            "verbosity": -1,
            "seed": 42,
        },
        dtr,
        num_boost_round=80,
    )
    est_r = bst.negbin_dispersion
    assert est_r is not None
    # True r=2.0 should be recovered closely (within ~25% even with GBDT leaf estimation noise)
    assert 1.4 <= est_r <= 2.7, f"Expected estimated dispersion near {true_r}, got {est_r}"

    # Round-trip through model string preserves dispersion & predictions
    s = bst.model_to_string()
    bst2 = flc.Booster(model_str=s)
    assert bst2.negbin_dispersion == pytest.approx(est_r, rel=1e-6)
    np.testing.assert_allclose(bst.predict(X[:50], device="cpu"), bst2.predict(X[:50], device="cpu"), rtol=1e-12)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_negbin_cpu_cuda_parity() -> None:
    """CPU and CUDA Negative Binomial models (fixed & estimated dispersion) closely agree."""
    rng = np.random.default_rng(99)
    n = 1500
    X = rng.normal(size=(n, 6)).astype(np.float32)
    mu = np.exp(0.8 + 0.5 * X[:, 0] - 0.4 * X[:, 1])
    y = rng.poisson(rng.gamma(shape=3.0, scale=mu / 3.0)).astype(np.float32)

    for est in (False, True):
        common = {
            "objective": "negative_binomial",
            "negbin_dispersion": 3.0,
            "negbin_estimate_dispersion": est,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "verbosity": -1,
            "seed": 42,
            "deterministic": True,
            "use_quantized_grad": False,
            "quant_mode": "none",
            "gpu_use_dp": True,
        }
        bst_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=40)
        bst_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=40)
        p_cpu = bst_cpu.predict(X[:200], device="cpu")
        p_gpu = bst_gpu.predict(X[:200], device="cpu")
        np.testing.assert_allclose(p_cpu, p_gpu, rtol=1e-4, atol=1e-4)
        if est:
            assert bst_cpu.negbin_dispersion == pytest.approx(bst_gpu.negbin_dispersion, rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["poisson", "negative_binomial", "tweedie", "gamma"])
def test_offset_and_exposure_scale_invariance_and_sklearn(device: str, objective: str) -> None:
    """Exposure scaling invariance & Dataset / Booster / FalcataRegressor offset/exposure API."""
    rng = np.random.default_rng(2026)
    n_tr, n_te = 1200, 400
    X_tr = rng.normal(size=(n_tr, 5)).astype(np.float32)
    X_te = rng.normal(size=(n_te, 5)).astype(np.float32)
    # Realistic single-cell library sizes (2,000 to 25,000 UMIs)
    lib_tr = rng.lognormal(mean=9.0, sigma=0.5, size=n_tr)
    lib_te = rng.lognormal(mean=9.0, sigma=0.5, size=n_te)
    rate_tr = np.exp(-7.5 + 0.6 * X_tr[:, 0] - 0.4 * X_tr[:, 1])
    rate_te = np.exp(-7.5 + 0.6 * X_te[:, 0] - 0.4 * X_te[:, 1])
    mu_tr = lib_tr * rate_tr
    mu_te = lib_te * rate_te

    if objective == "gamma":
        y_tr = rng.gamma(shape=3.0, scale=mu_tr / 3.0).astype(np.float32)
        y_te = rng.gamma(shape=3.0, scale=mu_te / 3.0).astype(np.float32)
    elif objective == "negative_binomial":
        y_tr = rng.poisson(rng.gamma(shape=2.5, scale=mu_tr / 2.5)).astype(np.float32)
        y_te = rng.poisson(rng.gamma(shape=2.5, scale=mu_te / 2.5)).astype(np.float32)
    else:
        y_tr = rng.poisson(mu_tr).astype(np.float32)
        y_te = rng.poisson(mu_te).astype(np.float32)

    params = {
        "objective": objective,
        "negbin_dispersion": 2.5,
        "tweedie_variance_power": 1.3,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "device_type": device,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
    }
    # 1. Train with raw exposure = lib_tr
    bst1 = flc.train(params, flc.Dataset(X_tr, label=y_tr, exposure=lib_tr), num_boost_round=60)
    pred1 = bst1.predict(X_te, exposure=lib_te, device="cpu")

    # 2. Train with scaled exposure = lib_tr / 1e4 (CPM-like units) -> predictions MUST match!
    bst2 = flc.train(params, flc.Dataset(X_tr, label=y_tr, offset=np.log(lib_tr / 1e4)), num_boost_round=60)
    pred2 = bst2.predict(X_te, offset=np.log(lib_te / 1e4), device="cpu")
    np.testing.assert_allclose(pred1, pred2, rtol=1e-4, atol=1e-4)

    # 3. Verify predictions beat naive constant rate (positive correlation with true mu_te)
    corr = float(np.corrcoef(pred1, mu_te)[0, 1])
    assert corr > 0.85, f"{objective} ({device}) offset prediction correlation too low: {corr:.4f}"

    # 4. FalcataRegressor drop-in fit(..., exposure=...) and predict(..., exposure=...)
    reg = flc.FalcataRegressor(
        objective=objective,
        n_estimators=60,
        learning_rate=0.05,
        num_leaves=15,
        device_type=device,
        verbosity=-1,
        random_state=42,
        deterministic=True,
        negbin_dispersion=2.5,
        tweedie_variance_power=1.3,
    )
    reg.fit(X_tr, y_tr, exposure=lib_tr, eval_X=X_te, eval_y=y_te, eval_exposure=[lib_te])
    pred_sk = reg.predict(X_te, exposure=lib_te)
    np.testing.assert_allclose(pred_sk, pred1, rtol=1e-5, atol=1e-5)
    if objective == "negative_binomial":
        assert reg.negbin_dispersion_ == pytest.approx(2.5)


def test_offset_exposure_validation_errors() -> None:
    """Invalid or mutually exclusive offset/exposure inputs raise ValueError."""
    X = np.ones((5, 2), dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    with pytest.raises(ValueError, match="at most one"):
        flc.Dataset(X, label=y, offset=np.zeros(5), exposure=np.ones(5))
    with pytest.raises(ValueError, match="at most one"):
        flc.Dataset(X, label=y, init_score=np.zeros(5), offset=np.zeros(5))
    with pytest.raises(flc.basic.FalcataError, match="strictly positive"):
        flc.Dataset(X, label=y, exposure=np.array([1.0, 0.0, 2.0, 3.0, 4.0])).construct()

    bst = flc.train(
        {"objective": "poisson", "device_type": "cpu", "verbosity": -1}, flc.Dataset(X, label=y), num_boost_round=2
    )
    with pytest.raises(ValueError, match="at most one"):
        bst.predict(X, offset=np.zeros(5), exposure=np.ones(5))
    with pytest.raises(ValueError, match="strictly positive"):
        bst.predict(X, exposure=np.array([1.0, -1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="length"):
        bst.predict(X, offset=np.zeros(3))


def test_xgboost_alias_compatibility() -> None:
    """XGBoost-style count aliases (count:poisson, reg:tweedie, reg:gamma, count:negbin) work natively."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 3)).astype(np.float32)
    y = rng.poisson(np.exp(0.5 + 0.3 * X[:, 0])).astype(np.float32)
    y_pos = np.maximum(y, 0.5)
    for alias, lbl in [
        ("count:poisson", y),
        ("reg:tweedie", y),
        ("reg:gamma", y_pos),
        ("count:negbin", y),
    ]:
        bst = flc.train(
            {"objective": alias, "device_type": "cpu", "verbosity": -1}, flc.Dataset(X, label=lbl), num_boost_round=5
        )
        preds = bst.predict(X)
        assert np.all(np.isfinite(preds))
        assert np.all(preds > 0.0)

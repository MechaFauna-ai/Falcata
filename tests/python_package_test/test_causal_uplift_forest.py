# coding: utf-8
"""Tests for GPU/CPU GRF-style CausalForest, YDF-style UpliftForest, and uplift evaluation metrics."""

import concurrent.futures
import os
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")


def _make_confounded_cate_data(n: int = 3000, p: int = 8, seed: int = 42, binary_y: bool = False):
    """Wager & Athey (2018) / Kunzel-style confounded heterogeneous treatment effect DGP."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p).astype(np.float32)
    X[rng.rand(n, p) < 0.02] = np.nan
    x0 = np.nan_to_num(X[:, 0], nan=0.0).astype(np.float64)
    x1 = np.nan_to_num(X[:, 1], nan=0.0).astype(np.float64)
    x2 = np.nan_to_num(X[:, 2], nan=0.0).astype(np.float64)

    propensity = 1.0 / (1.0 + np.exp(-(0.6 * x0 - 0.5 * x2)))
    W = (rng.rand(n) < propensity).astype(np.float64)
    baseline = 1.5 * x0 + 0.8 * np.sin(x2) - 0.5 * x1
    true_tau = np.where(x0 > 0.0, 2.0, -1.0) + 1.0 * np.tanh(x1)

    if binary_y:
        logits_0 = -0.5 + 0.6 * x2
        logits_1 = logits_0 + 0.8 * true_tau
        p0 = 1.0 / (1.0 + np.exp(-logits_0))
        p1 = 1.0 / (1.0 + np.exp(-logits_1))
        true_tau = p1 - p0
        prob = np.where(W > 0.5, p1, p0)
        y = (rng.rand(n) < prob).astype(np.float64)
    else:
        y = baseline + W * true_tau + 0.5 * rng.randn(n)
    return X, y, W, true_tau


# ---------------------------------------------------------------------------
# 1. CPU vs CUDA parity across ALL 4 criteria, honest/non-honest, both aggs
# ---------------------------------------------------------------------------


@_REQUIRES_CUDA
@pytest.mark.parametrize("criterion", ["grf", "kl", "euclidean", "chi_squared"])
@pytest.mark.parametrize("honest", [True, False])
@pytest.mark.parametrize("aggregation", ["grf", "tree_mean"])
def test_causal_forest_cpu_cuda_parity(criterion, honest, aggregation):
    binary_y = criterion in ("kl", "chi_squared")
    X, y, W, _ = _make_confounded_cate_data(n=1000, p=6, seed=101, binary_y=binary_y)
    X_tr, y_tr, W_tr = X[:800], y[:800], W[:800]
    X_te = X[800:]

    kwargs = {
        "n_estimators": 24,
        "max_depth": 5,
        "max_leaves": 16,
        "min_samples_leaf": 10,
        "min_treatment_leaf": 4,
        "criterion": criterion,
        "honest": honest,
        "colsample_fraction": 0.8,
        "ci_group_size": 2,
        "aggregation": aggregation,
        "orthogonalize": False,
        "seed": 77,
    }
    m_cpu = flc.CausalForest(device_type="cpu", **kwargs).fit(X_tr, y_tr, W_tr)
    m_gpu = flc.CausalForest(device_type="cuda", **kwargs).fit(X_tr, y_tr, W_tr)

    cate_cpu, std_cpu = m_cpu.predict(X_te, return_std=True, device="cpu")
    cate_gpu, std_gpu = m_gpu.predict(X_te, return_std=True, device="cuda")
    # Bidirectional cross-device inference parity (GPU->CPU and CPU->GPU)
    cate_gpu_on_cpu, std_gpu_on_cpu = m_gpu.predict(X_te, return_std=True, device="cpu")
    cate_cpu_on_gpu, std_cpu_on_gpu = m_cpu.predict(X_te, return_std=True, device="cuda")

    np.testing.assert_allclose(cate_gpu_on_cpu, cate_gpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(std_gpu_on_cpu, std_gpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cate_cpu_on_gpu, cate_cpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(std_cpu_on_gpu, std_cpu, rtol=1e-10, atol=1e-10)

    # CPU vs CUDA training parity
    np.testing.assert_allclose(cate_gpu, cate_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(std_gpu, std_cpu, rtol=1e-4, atol=1e-4)
    assert m_gpu.feature_importances_ is not None
    np.testing.assert_allclose(m_gpu.feature_importances_, m_cpu.feature_importances_, rtol=1e-3, atol=1e-3)

    # ATE CPU vs CUDA parity
    ate_cpu = m_cpu.ate(X_te, device="cpu")
    ate_gpu = m_gpu.ate(X_te, device="cuda")
    np.testing.assert_allclose(ate_gpu, ate_cpu, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Statistical recovery, calibrated BLB CI coverage, ATE correlation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_causal_forest_recovers_confounded_cate_and_calibrated_ci(device):
    X, y, W, true_tau = _make_confounded_cate_data(n=4000, p=6, seed=42, binary_y=False)
    X_tr, y_tr, W_tr = X[:3200], y[:3200], W[:3200]
    X_te, tau_te = X[3200:], true_tau[3200:]

    cf = flc.CausalForest(
        n_estimators=160,
        max_depth=7,
        max_leaves=32,
        min_samples_leaf=15,
        min_treatment_leaf=5,
        criterion="grf",
        honest=True,
        orthogonalize=True,
        nuisance_folds=4,
        ci_group_size=2,
        device_type=device,
        seed=42,
    ).fit(X_tr, y_tr, W_tr)

    cate, lo, hi = cf.predict_interval(X_te, alpha=0.05)
    assert np.isfinite(cate).all()
    assert np.isfinite(lo).all()
    assert np.isfinite(hi).all()
    assert np.all(hi > lo), "Bayes-debiased BLB intervals must not collapse to zero width"

    corr = float(np.corrcoef(cate, tau_te)[0, 1])
    rmse = float(np.sqrt(np.mean((cate - tau_te) ** 2)))
    assert corr > 0.88, f"Expected CATE correlation > 0.88, got {corr:.4f}"
    assert rmse < 0.70, f"Expected CATE RMSE < 0.70, got {rmse:.4f}"

    ate_est, ate_lo, ate_hi = cf.ate(X_te)
    true_ate = float(np.mean(tau_te))
    assert abs(ate_est - true_ate) < 0.25
    assert ate_lo < ate_est < ate_hi

    assert cf.feature_importances_ is not None
    assert cf.feature_importances_[0] + cf.feature_importances_[1] > 0.65


def test_causal_forest_blb_interval_coverage_and_no_zero_width():
    """Repeated-simulation check verifying well-calibrated 95% BLB CIs with zero collapsed intervals."""
    coverages = []
    zero_widths = 0
    for data_seed in (10, 11, 12):
        rng = np.random.RandomState(data_seed)
        n = 2400
        X = rng.randn(n, 4).astype(np.float32)
        W = rng.randint(0, 2, size=n).astype(np.float64)
        # Piecewise-constant CATE so tree bias is minimal and coverage directly tests BLB variance
        true_tau = np.where(X[:, 0] > 0.0, 2.0, -1.0)
        y = 0.5 * X[:, 1] + W * true_tau + 1.0 * rng.randn(n)

        cf = flc.CausalForest(
            n_estimators=160,
            max_depth=5,
            max_leaves=16,
            min_samples_leaf=20,
            min_treatment_leaf=8,
            criterion="grf",
            honest=True,
            subsample_fraction=0.4,
            orthogonalize=False,
            ci_group_size=2,
            device_type="cpu",
            seed=100 + data_seed,
        ).fit(X[:2000], y[:2000], W[:2000])

        _, lo, hi = cf.predict_interval(X[2000:], alpha=0.05)
        zero_widths += int(np.sum(hi <= lo))
        cov = float(np.mean((lo <= true_tau[2000:]) & (true_tau[2000:] <= hi)))
        coverages.append(cov)

    mean_cov = float(np.mean(coverages))
    assert zero_widths == 0, f"Found {zero_widths} zero-width intervals"
    assert mean_cov >= 0.85, f"Expected 95% BLB CI coverage >= 0.85 on piecewise-constant DGP, got {mean_cov:.3f}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_ate_invariant_to_repeated_query_rows(device):
    """Repeating a query row 100x must NOT artificially shrink the joint BLB ATE interval."""
    X, y, W, _ = _make_confounded_cate_data(n=800, p=5, seed=31, binary_y=False)
    cf = flc.CausalForest(
        n_estimators=40,
        max_depth=5,
        criterion="grf",
        honest=True,
        orthogonalize=False,
        ci_group_size=2,
        device_type=device,
        seed=5,
    ).fit(X[:700], y[:700], W[:700])

    x_single = X[700:701]
    x_rep = np.repeat(x_single, 100, axis=0)
    ate_1, lo_1, hi_1 = cf.ate(x_single, alpha=0.05)
    ate_100, lo_100, hi_100 = cf.ate(x_rep, alpha=0.05)
    np.testing.assert_allclose([ate_100, lo_100, hi_100], [ate_1, lo_1, hi_1], rtol=1e-10, atol=1e-10)

    # Also matches predict_interval on that single row!
    c_1, plo_1, phi_1 = cf.predict_interval(x_single, alpha=0.05)
    np.testing.assert_allclose([ate_1, lo_1, hi_1], [c_1[0], plo_1[0], phi_1[0]], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_causal_forest_continuous_treatment_and_translation_invariance(device):
    """GRF CausalForest supports continuous treatments and is invariant to large constant offsets (1e10)."""
    rng = np.random.RandomState(55)
    n = 2000
    X = rng.randn(n, 5).astype(np.float32)
    W = rng.randn(n) + 0.4 * X[:, 0]
    true_slope = np.where(X[:, 0] > 0.0, 2.5, -1.5)
    y = 1.0 * X[:, 1] + W * true_slope + 0.3 * rng.randn(n)

    cf = flc.CausalForest(
        n_estimators=60,
        max_depth=6,
        criterion="grf",
        honest=True,
        orthogonalize=True,
        device_type=device,
        seed=9,
    ).fit(X[:1600], y[:1600], W[:1600])
    pred = cf.predict(X[1600:])
    corr = float(np.corrcoef(pred, true_slope[1600:])[0, 1])
    assert corr > 0.90, f"Expected continuous-treatment slope correlation > 0.90, got {corr:.4f}"

    # Translation invariance on raw un-orthogonalized continuous treatment with +1e10 offset
    W_const = rng.randn(600)
    y_const = 2.0 * W_const + 100.0
    X_const = np.zeros((600, 2), dtype=np.float32)
    m0 = flc.CausalForest(
        n_estimators=12, max_depth=3, honest=False, orthogonalize=False, device_type=device, seed=3
    ).fit(X_const, y_const, W_const)
    m_big = flc.CausalForest(
        n_estimators=12, max_depth=3, honest=False, orthogonalize=False, device_type=device, seed=3
    ).fit(X_const, y_const, W_const + 1e10)
    np.testing.assert_allclose(m0.predict(X_const[:10]), 2.0, atol=1e-4)
    np.testing.assert_allclose(m_big.predict(X_const[:10]), 2.0, atol=1e-4)


def test_default_orthogonalization_small_datasets():
    """Default orthogonalize=True works cleanly on small datasets (<400 rows)."""
    for n in (60, 100, 399):
        X, y, W, _ = _make_confounded_cate_data(n=n, p=4, seed=n, binary_y=False)
        cf = flc.CausalForest(
            n_estimators=16,
            max_depth=4,
            min_samples_leaf=5,
            min_treatment_leaf=2,
            orthogonalize=True,
            nuisance_folds=5,
            device_type="cpu",
            seed=7,
        ).fit(X, y, W)
        preds = cf.predict(X[:10])
        assert preds.shape == (10,)
        assert np.isfinite(preds).all()


def test_binary_min_treatment_leaf_preserved_after_orthogonalization():
    """Subtracting a constant propensity w_hat=0.5 must preserve min_treatment_leaf arm constraints."""
    rng = np.random.RandomState(88)
    n = 400
    X = np.zeros((n, 2), dtype=np.float32)
    X[:200, 0] = -1.0
    X[200:, 0] = 1.0
    W = np.zeros(n, dtype=np.float64)
    W[::2] = 1.0  # 100 treated & 100 control in each half
    y = np.where(X[:, 0] < 0.0, 0.0 * W, 2.0 * W) + 0.01 * rng.randn(n)

    # min_treatment_leaf=150 prevents splitting since each half only has 100 treated & 100 control
    common = {
        "n_estimators": 8,
        "max_depth": 4,
        "min_samples_leaf": 10,
        "min_treatment_leaf": 150,
        "honest": False,
        "subsample_fraction": 1.0,
        "ci_group_size": 1,
        "orthogonalize": True,
        "device_type": "cpu",
        "seed": 1,
    }
    m_zero = flc.CausalForest(**common).fit(X, y, W, y_hat=np.zeros(n), w_hat=np.zeros(n))
    m_half = flc.CausalForest(**common).fit(X, y, W, y_hat=np.zeros(n), w_hat=np.full(n, 0.5))

    probe = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    p_zero = m_zero.predict(probe)
    p_half = m_half.predict(probe)
    # Neither model may split; both must predict the pooled ~1.0 effect for both groups
    np.testing.assert_allclose(p_zero, p_half, atol=1e-6)
    np.testing.assert_allclose(p_half, [1.0, 1.0], atol=0.1)


def test_strict_honesty_never_reuses_structure_outcomes():
    """Honest trees with empty/degenerate estimation samples must NOT fall back to structure outcomes."""
    n = 200
    X = np.zeros((n, 2), dtype=np.float32)
    X[:100, 0] = -1.0
    X[100:, 0] = 1.0
    W = np.tile([0.0, 1.0], n // 2)
    y = np.where(X[:, 0] < 0.0, 0.0 * W, 2.0 * W)

    # Tiny honest_fraction -> every tree's estimation split is empty or single-arm -> must raise FalcataError
    with pytest.raises(FalcataError, match="no valid trees"):
        flc.CausalForest(
            n_estimators=4,
            max_depth=3,
            honest=True,
            honest_fraction=1e-9,
            subsample_fraction=0.5,
            orthogonalize=False,
            device_type="cpu",
            seed=42,
        ).fit(X, y, W)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_missing_only_feature_splits_cleanly(device):
    """A feature with 1 finite value plus NaNs can split finite vs NaN when missingness drives CATE."""
    rng = np.random.RandomState(91)
    n = 1200
    X = np.ones((n, 2), dtype=np.float32)
    is_miss = rng.rand(n) < 0.5
    X[is_miss, 0] = np.nan  # Feature 0 has ONLY {1.0, NaN}
    W = rng.randint(0, 2, size=n).astype(np.float64)
    true_tau = np.where(is_miss, 3.0, -1.0)
    y = W * true_tau + 0.2 * rng.randn(n)

    cf = flc.CausalForest(
        n_estimators=32,
        max_depth=3,
        honest=True,
        orthogonalize=False,
        device_type=device,
        seed=11,
    ).fit(X[:1000], y[:1000], W[:1000])

    probe = np.array([[1.0, 1.0], [np.nan, 1.0]], dtype=np.float32)
    pred = cf.predict(probe)
    assert pred[0] < -0.5, f"Expected finite group CATE < -0.5, got {pred}"
    assert pred[1] > 2.5, f"Expected missing group CATE > 2.5, got {pred}"


# ---------------------------------------------------------------------------
# 3. UpliftForest (KL, Euclidean, Chi-Squared, normalization) + tie-invariant metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("criterion", ["kl", "euclidean", "chi_squared"])
def test_uplift_forest_criteria_and_metrics(device, criterion):
    X, y, W, _ = _make_confounded_cate_data(n=3000, p=6, seed=73, binary_y=True)
    rng = np.random.RandomState(74)
    W_rct = rng.randint(0, 2, size=len(y)).astype(np.float64)
    x0 = np.nan_to_num(X[:, 0], nan=0.0).astype(np.float64)
    x1 = np.nan_to_num(X[:, 1], nan=0.0).astype(np.float64)
    p0 = 1.0 / (1.0 + np.exp(-(0.3 * x1 - 0.5)))
    tau_rct = np.where(x0 > 0.0, 0.30, -0.15)
    p1 = np.clip(p0 + tau_rct, 0.02, 0.98)
    y_rct = (rng.rand(len(y)) < np.where(W_rct > 0.5, p1, p0)).astype(np.float64)

    uf = flc.UpliftForest(
        n_estimators=80,
        max_depth=6,
        criterion=criterion,
        honest=True,
        normalization_penalty=True,
        device_type=device,
        seed=17,
    ).fit(X[:2200], y_rct[:2200], W_rct[:2200])

    pred = uf.predict(X[2200:])
    qini = flc.qini_auc_score(y_rct[2200:], pred, W_rct[2200:])
    auuc = flc.auuc_score(y_rct[2200:], pred, W_rct[2200:])
    top30 = flc.uplift_at_k(y_rct[2200:], pred, W_rct[2200:], k=0.3)
    overall = flc.uplift_at_k(y_rct[2200:], pred, W_rct[2200:], k=1.0)

    assert qini > 0.02, f"Expected positive Qini > 0.02 for {criterion}, got {qini:.5f}"
    assert auuc > 0.01, f"Expected positive AUUC > 0.01 for {criterion}, got {auuc:.5f}"
    assert top30 > overall + 0.08, f"Top-30% uplift ({top30:.4f}) should exceed overall ({overall:.4f})"


def test_uplift_metrics_tie_and_permutation_invariance():
    """Uplift metrics must be permutation-invariant under ties and exactly 0.0 for constant scores."""
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    t = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])

    # Constant predictions -> exact 0.0 Qini/AUUC and exact overall ATE for uplift_at_k
    const_u = np.full_like(y, 0.25)
    assert flc.qini_auc_score(y, const_u, t) == pytest.approx(0.0, abs=1e-12)
    assert flc.auuc_score(y, const_u, t) == pytest.approx(0.0, abs=1e-12)
    emp_ate = float(y[t == 1].mean() - y[t == 0].mean())
    assert flc.uplift_at_k(y, const_u, t, k=0.5) == pytest.approx(emp_ate, abs=1e-12)

    # Partially tied predictions -> invariant across arbitrary row permutations
    tied_u = np.array([0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.1, 0.1])
    q0 = flc.qini_auc_score(y, tied_u, t)
    a0 = flc.auuc_score(y, tied_u, t)
    u0 = flc.uplift_at_k(y, tied_u, t, k=0.5)
    rng = np.random.RandomState(99)
    for _ in range(10):
        perm = rng.permutation(len(y))
        assert flc.qini_auc_score(y[perm], tied_u[perm], t[perm]) == pytest.approx(q0, abs=1e-12)
        assert flc.auuc_score(y[perm], tied_u[perm], t[perm]) == pytest.approx(a0, abs=1e-12)
        assert flc.uplift_at_k(y[perm], tied_u[perm], t[perm], k=0.5) == pytest.approx(u0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Persistence (full metadata round-trip, corruption checks), concurrency, validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("aggregation", ["grf", "tree_mean"])
def test_causal_forest_persistence_weights_and_edge_cases(tmp_path: Path, device, aggregation):
    X, y, W, _ = _make_confounded_cate_data(n=500, p=5, seed=19, binary_y=False)
    rng = np.random.RandomState(20)
    sw = rng.uniform(0.5, 2.0, size=len(y))
    sw[rng.rand(len(y)) < 0.1] = 0.0

    cf = flc.CausalForest(
        n_estimators=19,  # rounded up to 20 for ci_group_size=2
        max_depth=4,
        criterion="grf",
        honest=True,
        aggregation=aggregation,
        orthogonalize=False,
        ci_group_size=2,
        device_type=device,
        seed=77,
    ).fit(X[:400], y[:400], W[:400], sample_weight=sw[:400])
    assert cf.n_estimators == 20

    X_te = X[400:]
    cate, std = cf.predict(X_te, return_std=True, device=device)

    empty_cate, empty_std = cf.predict(X_te[:0], return_std=True, device=device)
    assert empty_cate.shape == (0,)
    assert empty_std.shape == (0,)

    # File save/load preserves aggregation, seed, max_depth, and bit-identical default predictions
    fpath = tmp_path / f"causal_{aggregation}.flcf"
    cf.save(fpath)
    loaded_file = flc.CausalForest.load(fpath)
    assert loaded_file.aggregation == aggregation
    assert loaded_file.seed == 77
    assert loaded_file.max_depth == 4
    c_f, s_f = loaded_file.predict(X_te, return_std=True, device=device)
    np.testing.assert_allclose(c_f, cate, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(s_f, std, rtol=0.0, atol=0.0)

    loaded_bytes = flc.CausalForest.from_bytes(cf.to_bytes())
    assert loaded_bytes.aggregation == aggregation
    np.testing.assert_allclose(loaded_bytes.predict(X_te, device=device), cate, rtol=0.0, atol=0.0)

    unpickled = pickle.loads(pickle.dumps(cf))
    c_p, s_p = unpickled.predict(X_te, return_std=True, device=device)
    np.testing.assert_allclose(c_p, cate, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(s_p, std, rtol=0.0, atol=0.0)


def test_flcf_deserialization_rejects_corrupt_offsets_and_nodes():
    """Corrupt FLCF payloads (non-monotonic tree_node_offsets, OOB indices) fail cleanly without OOB reads."""
    X, y, W, _ = _make_confounded_cate_data(n=200, p=4, seed=5, binary_y=False)
    cf = flc.CausalForest(
        n_estimators=4, max_depth=3, honest=False, orthogonalize=False, device_type="cpu", seed=1
    ).fit(X, y, W)
    raw = bytearray(cf.to_bytes())

    # Header size: 4 (magic) + 4 (ver) + 17*4 (int32) + 7*8 (double) + 8 (u64) + 8 (i64) = 148 bytes.
    # tree_node_offsets starts right at byte 148: [off0=0, off1, off2, off3, off4=total_nodes].
    off_start = 148
    # 1. Corrupt intermediate offset off1 to negative (-5)
    corrupt_neg = bytearray(raw)
    struct.pack_into("<i", corrupt_neg, off_start + 4, -5)
    with pytest.raises(FalcataError, match="tree_node_offsets|non-monotonic"):
        flc.CausalForest.from_bytes(bytes(corrupt_neg))

    # 2. Corrupt intermediate offset off1 to > total_nodes (1_000_000)
    corrupt_huge = bytearray(raw)
    struct.pack_into("<i", corrupt_huge, off_start + 4, 1_000_000)
    with pytest.raises(FalcataError, match="tree_node_offsets|non-monotonic"):
        flc.CausalForest.from_bytes(bytes(corrupt_huge))

    # 3. Corrupt off2 < off1 (non-monotonic inside valid range)
    off1, off2 = struct.unpack_from("<ii", raw, off_start + 4)
    if off2 > off1:
        corrupt_swap = bytearray(raw)
        struct.pack_into("<ii", corrupt_swap, off_start + 4, off2, off1)
        with pytest.raises(FalcataError, match="tree_node_offsets|non-monotonic"):
            flc.CausalForest.from_bytes(bytes(corrupt_swap))


@_REQUIRES_CUDA
def test_concurrent_first_use_cuda_prediction():
    """Multiple threads concurrently triggering lazy GPU upload produce identical predictions."""
    X, y, W, _ = _make_confounded_cate_data(n=500, p=5, seed=61, binary_y=False)
    cf = flc.CausalForest(
        n_estimators=24, max_depth=5, honest=True, orthogonalize=False, device_type="cpu", seed=13
    ).fit(X[:400], y[:400], W[:400])
    X_te = X[400:]
    ref = cf.predict(X_te, device="cpu")

    def _worker(_: int) -> np.ndarray:
        return cf.predict(X_te, device="cuda")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(8)))
    for res in results:
        np.testing.assert_allclose(res, ref, rtol=1e-10, atol=1e-10)


def test_causal_forest_validation_errors():
    rng = np.random.RandomState(1)
    X = rng.randn(100, 4).astype(np.float32)
    y = rng.randn(100)
    W = rng.randint(0, 2, size=100).astype(np.float64)

    with pytest.raises(ValueError, match="criterion"):
        flc.CausalForest(criterion="invalid")
    with pytest.raises(ValueError, match="aggregation"):
        flc.CausalForest(aggregation="invalid")
    with pytest.raises(TypeError, match="integer"):
        flc.CausalForest(n_estimators=True)
    with pytest.raises(ValueError, match="32-bit"):
        flc.CausalForest(n_estimators=1 << 40)
    with pytest.raises(FalcataError, match="must be fitted"):
        flc.CausalForest().predict(X)
    with pytest.raises(FalcataError, match="outcomes y in"):
        flc.UpliftForest(criterion="kl", device_type="cpu").fit(X, y, W)
    with pytest.raises(FalcataError, match="binary treatment"):
        flc.UpliftForest(criterion="euclidean", device_type="cpu").fit(X, y, rng.randn(100))
    # Constant treatment rejected for GRF
    with pytest.raises(FalcataError, match="zero effective variance"):
        flc.CausalForest(orthogonalize=False, device_type="cpu").fit(X, y, np.ones(100))
    # Zero-weight control arm rejected for uplift
    sw_no_ctrl = np.where(W == 1.0, 1.0, 0.0)
    with pytest.raises(FalcataError, match="positive sample weight"):
        flc.UpliftForest(criterion="euclidean", device_type="cpu").fit(X, y, W, sample_weight=sw_no_ctrl)
    # subsample_fraction > 0.5 rejected when ci_group_size >= 2
    with pytest.raises(FalcataError, match="subsample_fraction"):
        flc.CausalForest(subsample_fraction=0.8, ci_group_size=2, orthogonalize=False, device_type="cpu").fit(X, y, W)
    # Allowed when ci_group_size == 1, and std returns NaN (not individual-tree dispersion)
    m_nob = flc.CausalForest(
        n_estimators=10, subsample_fraction=0.8, ci_group_size=1, orthogonalize=False, device_type="cpu"
    ).fit(X, y, W)
    _, std_nob = m_nob.predict(X[:5], return_std=True)
    assert np.all(np.isnan(std_nob))
    # 2-D y and complex y rejected
    with pytest.raises(ValueError, match="1-D"):
        flc.CausalForest(device_type="cpu").fit(X, y.reshape(-1, 1), W)
    with pytest.raises(TypeError, match="complex"):
        flc.CausalForest(device_type="cpu").fit(X, y + 1j, W)
    # Non-finite supplied y_hat rejected with clear message
    y_hat_bad = np.zeros(100)
    y_hat_bad[3] = np.nan
    with pytest.raises(FalcataError, match="y_hat"):
        flc.CausalForest(orthogonalize=True, device_type="cpu").fit(X, y, W, y_hat=y_hat_bad)
    # Corrupt magic rejected
    with pytest.raises(FalcataError, match="truncated|invalid magic"):
        flc.CausalForest.from_bytes(b"BAD_BYTES_12345")
    # Uplift metrics reject non-binary treatment and non-finite inputs
    with pytest.raises(FalcataError, match="binary"):
        flc.qini_auc_score(y, y, rng.randn(100))
    y_nan = y.copy()
    y_nan[0] = np.nan
    with pytest.raises(FalcataError, match="non-finite"):
        flc.qini_auc_score(y_nan, y, W)


@_REQUIRES_CUDA
def test_causal_forest_cuda_exact_prefix_and_empty_bin_parity():
    # 1. Exact 5-row boundary weight test: serial prefix (0.7 + 0.2) + 0.1 = 0.9999999999999999 < 1.0
    #    must match CPU identically instead of flipping split eligibility via parallel re-association.
    X_5 = np.array([[0.0], [1.0], [2.0], [3.0], [3.0]], dtype=np.float32)
    w_5 = np.array([0.7, 0.2, 0.1, 2.0, 2.0], dtype=np.float64)
    W_5 = np.array([0.0, 1.0, 2.0, 0.0, 2.0], dtype=np.float64)
    y_5 = np.array([0.0, 1.0, 2.0, 0.0, 0.0], dtype=np.float64)
    kw_5 = {
        "n_estimators": 1,
        "max_depth": 3,
        "max_leaves": 8,
        "min_samples_leaf": 1,
        "min_treatment_leaf": 1,
        "alpha_imbalance": 0.0,
        "subsample_fraction": 1.0,
        "honest": False,
        "ci_group_size": 1,
        "orthogonalize": False,
        "max_bins": 255,
        "seed": 42,
    }
    m_cpu_5 = flc.CausalForest(device_type="cpu", **kw_5).fit(X_5, y_5, W_5, sample_weight=w_5)
    m_gpu_5 = flc.CausalForest(device_type="cuda", **kw_5).fit(X_5, y_5, W_5, sample_weight=w_5)
    # Serialized size matches iff both models have identical node count (both unsplit or same splits).
    assert len(m_cpu_5.to_bytes()) == len(m_gpu_5.to_bytes())
    np.testing.assert_allclose(
        m_gpu_5.predict(X_5, device="cpu"),
        m_cpu_5.predict(X_5, device="cpu"),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(m_gpu_5.feature_importances_, m_cpu_5.feature_importances_, rtol=1e-12, atol=1e-12)

    # 2. Small-node 255-bin GRF exact model parity (empty bins must not win ties via ULP drift).
    rng = np.random.RandomState(31415)
    X_sp = rng.randn(320, 4).astype(np.float32)
    W_sp = (rng.rand(320) < 0.5).astype(np.float64)
    y_sp = (X_sp[:, 0] + (1.5 * (X_sp[:, 1] > 0.0) - 0.5) * W_sp + 0.2 * rng.randn(320)).astype(np.float64)
    kw_sp = {
        "n_estimators": 16,
        "max_depth": 6,
        "max_leaves": 32,
        "min_samples_leaf": 6,
        "min_treatment_leaf": 2,
        "subsample_fraction": 1.0,
        "honest": False,
        "ci_group_size": 1,
        "orthogonalize": False,
        "max_bins": 255,
        "seed": 7,
    }
    m_cpu_sp = flc.CausalForest(device_type="cpu", **kw_sp).fit(X_sp, y_sp, W_sp)
    m_gpu_sp = flc.CausalForest(device_type="cuda", **kw_sp).fit(X_sp, y_sp, W_sp)
    X_grid = rng.randn(256, 4).astype(np.float32)
    np.testing.assert_allclose(
        m_gpu_sp.predict(X_grid, device="cpu"),
        m_cpu_sp.predict(X_grid, device="cpu"),
        rtol=1e-10,
        atol=1e-10,
    )

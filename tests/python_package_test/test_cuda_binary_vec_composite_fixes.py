# coding: utf-8
"""Regression tests for:
- #1293: CUDA objective=binary soft labels in (0, 1) treated as positive (label > 0), matching CPU
- #1290: CUDA vector_leaf zero_as_missing=true with negative most-frequent bin (mfb_offset == 1)
- #1285: Composite with FeaturePool applies kZeroThreshold sanitization after FeaturePool on CPU and CUDA
"""

import os

import numpy as np
import pytest
import scipy.sparse as sp

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata")


# ---- #1293: CUDA objective=binary labels in (0, 1) ----


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_binary_soft_labels_match_hard_and_cpu(quant_mode, weighted):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 5)).astype(np.float32)
    soft = (1.0 / (1.0 + np.exp(-2.0 * X[:, 0]))).astype(np.float32)  # strictly inside (0, 1)
    soft[X[:, 1] < 0] = 0.0
    hard = (soft > 0).astype(np.float32)
    w = rng.uniform(0.3, 2.5, size=len(X)).astype(np.float32) if weighted else None

    base = {
        "objective": "binary",
        "num_leaves": 7,
        "quant_mode": quant_mode,
        "verbose": -1,
        "num_threads": 4,
    }
    cuda_params = {**base, "device_type": "cuda"}
    if quant_mode == "none":
        cuda_params["cuda_plan"] = "auto,nonquant_deterministic:on"
    cpu_params = {**base, "device_type": "cpu"}

    pred_cuda_soft = flc.train(cuda_params, flc.Dataset(X, soft, weight=w, params=cuda_params), 15).predict(X)
    pred_cuda_hard = flc.train(cuda_params, flc.Dataset(X, hard, weight=w, params=cuda_params), 15).predict(X)
    pred_cpu_soft = flc.train(cpu_params, flc.Dataset(X, soft, weight=w, params=cpu_params), 15).predict(X)

    # CUDA must treat every label > 0 identically to hard 1.0 (bit-identical)
    np.testing.assert_array_equal(pred_cuda_soft, pred_cuda_hard)
    if quant_mode == "none":
        np.testing.assert_allclose(pred_cuda_soft, pred_cpu_soft, rtol=1e-4, atol=1e-4)


# ---- #1290: CUDA vector_leaf zero_as_missing with negative MFB ----


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_cuda_vector_leaf_zero_as_missing_negative_mfb_repro(quant_mode):
    x = np.repeat([-2.0, -1.0, 0.0, 1.0], [800, 100, 100, 100])
    rng = np.random.default_rng(43)
    X = np.stack([x, rng.normal(size=1100)], 1)
    Y = np.stack([(x >= 0) * 2.0, (x >= 0) * -1.0], 1) + rng.normal(scale=0.1, size=(1100, 2))
    bins = {"zero_as_missing": True, "min_data_in_bin": 1}
    base = {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": 2,
        **bins,
        "quant_mode": quant_mode,
        "num_leaves": 4,
        "verbosity": -1,
        "num_threads": 4,
    }
    cpu_bst = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, Y, params=bins), 1)
    cuda_params = {**base, "device_type": "cuda"}
    if quant_mode == "none":
        cuda_params["cuda_plan"] = "auto,nonquant_deterministic:on"
    cuda_bst = flc.train(cuda_params, flc.Dataset(X, Y, params=bins), 1)

    root_cpu = cpu_bst.dump_model()["tree_info"][0]["tree_structure"]
    root_cuda = cuda_bst.dump_model()["tree_info"][0]["tree_structure"]

    assert root_cpu["split_feature"] == 0
    assert root_cuda["split_feature"] == 0
    assert root_cpu["default_left"] is False
    assert root_cuda["default_left"] is False
    assert root_cuda["split_gain"] > 800.0
    np.testing.assert_allclose(root_cuda["split_gain"], root_cpu["split_gain"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cuda_bst.predict(X), cpu_bst.predict(X), rtol=1e-4, atol=1e-4)


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_bins_target", [4, 32, 33, 64, 65, 130, 257])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("mfb_case", ["neg_mfb_mid_zero", "neg_mfb_last_zero", "zero_mfb", "pos_mfb"])
def test_cuda_vector_leaf_zero_as_missing_mfb_regimes(num_bins_target, quant_mode, mfb_case):
    # Skip 257 bins when mfb_offset == 0 (pos_mfb), because CUDA vector_leaf enforces <= 256 stored bins.
    if num_bins_target == 257 and mfb_case == "pos_mfb":
        pytest.skip("pos_mfb has mfb_offset == 0 so 257 bins exceeds 256 stored histogram bins")

    rng = np.random.default_rng(1290 + num_bins_target)
    # Put 75% of rows in bin 0 (> kSparseThreshold = 0.7) so mfb_offset == 1 is guaranteed!
    n = 2400
    n_mfb = 1800
    n_zero = 240
    n_rest = n - n_mfb - n_zero

    def _fill_exact(pool_vals, total):
        # Guarantee every intended bin value appears at least once so the bin count matches num_bins_target.
        reps = int(np.ceil(total / len(pool_vals)))
        return np.tile(pool_vals, reps)[:total]

    if mfb_case == "neg_mfb_mid_zero":
        neg_vals = np.linspace(-10.0, -0.5, max(2, num_bins_target // 2))
        pos_vals = np.linspace(0.5, 10.0, max(1, num_bins_target - len(neg_vals) - 1))
        rest_vals = np.concatenate([neg_vals[1:], pos_vals])
        x0 = np.concatenate([np.full(n_mfb, neg_vals[0]), np.zeros(n_zero), _fill_exact(rest_vals, n_rest)])
        cutoff = 0.0
    elif mfb_case == "neg_mfb_last_zero":
        neg_vals = np.linspace(-15.0, -0.5, max(2, num_bins_target - 1))
        x0 = np.concatenate([np.full(n_mfb, neg_vals[0]), np.zeros(n_zero), _fill_exact(neg_vals[1:], n_rest)])
        cutoff = 0.0
    elif mfb_case == "zero_mfb":
        pos_vals = np.linspace(0.5, 10.0, max(2, num_bins_target - 1))
        x0 = np.concatenate([np.zeros(n_mfb + n_zero), _fill_exact(pos_vals, n_rest)])
        cutoff = float(np.median(pos_vals))
    else:
        vals = np.linspace(-5.0, 5.0, max(3, num_bins_target - 1))
        vals = vals[np.abs(vals) > 0.05]
        mfb_val = vals[len(vals) // 2]
        x0 = np.concatenate([np.full(n_mfb, mfb_val), np.zeros(n_zero), _fill_exact(vals, n_rest)])
        cutoff = 0.0
    rng.shuffle(x0)

    # Discretized 3-value second feature so vec_max_scan_len_ equals feature 0's scan length and exercises
    # FindBestSplitsVectorWarpInner (PPL=1, 2), quantized warp (PPL=1, 2, 4, 8), block kernel, and 257-bin tail!
    x1 = rng.choice([-1.0, 0.0, 1.0], size=n)
    X = np.column_stack([x0, x1])
    Y = np.column_stack([(x0 >= cutoff) * 2.0, (x0 >= cutoff) * -1.5, (x0 < cutoff) * 1.0]) + rng.normal(
        scale=0.08, size=(n, 3)
    )
    max_bin = max(255, num_bins_target)
    bins = {"zero_as_missing": True, "min_data_in_bin": 1, "max_bin": max_bin, "verbosity": -1}
    base = {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": 3,
        **bins,
        "quant_mode": quant_mode,
        "num_leaves": 6,
        "num_threads": 4,
    }
    cpu_bst = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, Y, params=bins), 2)
    for plan in ("auto,hybrid:off,nonquant_deterministic:on", "auto,nonquant_deterministic:on"):
        cuda_bst = flc.train({**base, "device_type": "cuda", "cuda_plan": plan}, flc.Dataset(X, Y, params=bins), 2)
        np.testing.assert_allclose(cuda_bst.predict(X), cpu_bst.predict(X), rtol=1e-3, atol=1e-3)


@_REQUIRES_CUDA
def test_cuda_vector_leaf_zero_as_missing_weighted_bin0_count_rounding():
    # Weighted case where subtracting individually rounded counts from num_data disagrees with
    # rounding the reconstructed bin-0 Hessian directly (CPU estimates 81 rows left of zero, 19 right).
    x0 = np.repeat([-2.0, -1.0, 0.0, 1.0], [70, 11, 9, 10])
    w = np.repeat([58.0 / 64.0, 50.0 / 64.0, 64.0 / 64.0, 55.0 / 64.0], [70, 11, 9, 10]).astype(np.float32)
    X = np.column_stack([x0, np.arange(len(x0)) % 2])
    Y = np.column_stack([(x0 >= 0.0) * 2.0, (x0 >= 0.0) * -1.5])
    bins = {"zero_as_missing": True, "min_data_in_bin": 1, "verbosity": -1}
    base = {
        "objective": "multi_regression",
        "tree_mode": "vector_leaf",
        "num_class": 2,
        **bins,
        "min_data_in_leaf": 20,
        "num_leaves": 4,
        "quant_mode": "none",
        "num_threads": 4,
    }
    cpu_bst = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, Y, weight=w, params=bins), 1)
    cuda_bst = flc.train(
        {**base, "device_type": "cuda", "cuda_plan": "auto,nonquant_deterministic:on"},
        flc.Dataset(X, Y, weight=w, params=bins),
        1,
    )
    np.testing.assert_allclose(cuda_bst.predict(X), cpu_bst.predict(X), rtol=1e-6, atol=1e-6)


# ---- #1285: Composite + FeaturePool kZeroThreshold ordering ----


def _build_composite_feature_pool_models():
    rng = np.random.default_rng(0)
    n = 1200
    X = np.where(rng.random((n, 6)) < 0.5, 0.0, rng.choice([1e-37, 1.0, -1.0], (n, 6)))
    X[:, 5] = rng.normal(size=n)
    # Target depends directly on nonzero fraction so FeaturePool's row stats strongly distinguish 1e-37 from 0.0!
    y = 2.0 * (X[:, :5] != 0.0).mean(1) + 0.05 * X[:, 5]

    pool = flc.FeaturePool(max_freq_cols=0, enable_row_stats=True, svd_rank=0)
    Z = pool.fit_transform(X, y, numeric_cols=list(range(6)), categorical_cols=[], dtype=np.float64)
    params = {"objective": "regression", "verbose": -1, "device_type": "cpu", "num_threads": 4, "num_leaves": 7}
    plain = flc.train(params, flc.Dataset(Z, label=y), 12)
    plain.set_feature_pool(pool)

    # Verify the model actually depends on tiny nonzeros vs exact zero in FeaturePool row stats.
    X_zeroed = np.where(np.abs(X) <= 1e-35, 0.0, X)
    plain_raw = plain.predict(X, raw_score=True, device="cpu")
    plain_zeroed = plain.predict(X_zeroed, raw_score=True, device="cpu")
    assert float(np.abs(plain_raw - plain_zeroed).max()) > 0.05

    comp_add = flc.Booster.create_composite_additive(plain, plain)
    comp_hyb = flc.Booster.create_composite_hybrid(
        primary=plain, linear=plain, linear_weight=0.5, scalar_intercept=0.25
    )

    p_l1 = {
        "objective": "multiclass",
        "num_class": 2,
        "verbose": -1,
        "device_type": "cpu",
        "num_threads": 4,
        "num_leaves": 7,
    }
    l1 = flc.train(p_l1, flc.Dataset(Z, label=(y > np.median(y)).astype(np.int32)), 8)
    l1.set_feature_pool(pool)
    l1_raw = l1.predict(X, raw_score=True, device="cpu")
    l2_meta = np.column_stack(
        [
            l1_raw[:, 0],
            l1_raw[:, 1],
            l1_raw.mean(1),
            l1_raw.std(1),
            l1_raw.max(1) - l1_raw.min(1),
            0.5 * (l1_raw[:, 0] + l1_raw[:, 1]),
            l1_raw[:, 0] - l1_raw[:, 1],
            X[:, 0],
            X[:, 5],
        ]
    ).astype(np.float32)
    l2 = flc.train(
        {"objective": "regression", "verbose": -1, "device_type": "cpu", "num_threads": 4},
        flc.Dataset(l2_meta, label=y),
        5,
    )
    comp_l2 = flc.Booster.create_composite_l2_stack(
        l1, l2, weights=[0.6, 0.4], intercept=0.1, sig_scale=1.0, top_col_indices=[0, 5]
    )
    return X, plain, comp_add, comp_hyb, comp_l2


def test_composite_feature_pool_zero_threshold_cpu_matches_plain(tmp_path):
    X, plain, comp_add, comp_hyb, _ = _build_composite_feature_pool_models()
    plain_raw = plain.predict(X, raw_score=True, device="cpu")
    np.testing.assert_allclose(comp_add.predict(X, raw_score=True, device="cpu"), 2.0 * plain_raw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        comp_hyb.predict(X, raw_score=True, device="cpu"), 1.5 * plain_raw + 0.25, rtol=0, atol=1e-12
    )

    csv_path = tmp_path / "tiny_rows.csv"
    np.savetxt(csv_path, X[:50], delimiter=",", fmt="%.17g")

    for comp in (comp_add, comp_hyb):
        raw = comp.predict(X, raw_score=True, device="cpu")
        contrib = comp.predict(X, pred_contrib=True, device="cpu")
        np.testing.assert_allclose(contrib.sum(axis=1), raw, rtol=0, atol=1e-12)
        # Single-row, CSR, CSC, sparse-output contrib, and CSV file must agree with dense CPU
        np.testing.assert_allclose(comp.predict(X[:1], raw_score=True, device="cpu"), raw[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            comp.predict(sp.csr_matrix(X), raw_score=True, device="cpu"), raw, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            comp.predict(sp.csc_matrix(X), raw_score=True, device="cpu"), raw, rtol=0, atol=1e-12
        )
        csc_contrib = comp.predict(sp.csc_matrix(X[:50]), pred_contrib=True, device="cpu")
        if sp.issparse(csc_contrib):
            csc_contrib = csc_contrib.toarray()
        np.testing.assert_allclose(csc_contrib, contrib[:50], rtol=0, atol=1e-12)
        file_pred = comp.predict(str(csv_path), raw_score=True, device="cpu")
        np.testing.assert_allclose(file_pred, raw[:50], rtol=0, atol=1e-12)


@_REQUIRES_CUDA
def test_composite_feature_pool_zero_threshold_cpu_cuda_parity():
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    X, plain, comp_add, comp_hyb, comp_l2 = _build_composite_feature_pool_models()
    X_csr = sp.csr_matrix(X)
    X_csc = sp.csc_matrix(X)
    X_df = pd.DataFrame(X, columns=[f"Column_{i}" for i in range(X.shape[1])])
    X_pa = pa.table({f"Column_{i}": pa.array(X[:, i]) for i in range(X.shape[1])})

    for model, do_contrib in ((plain, True), (comp_add, True), (comp_hyb, True), (comp_l2, False)):
        for raw_score in (True, False):
            cpu = model.predict(X, raw_score=raw_score, device="cpu")
            cuda = model.predict(X, raw_score=raw_score, device="cuda")
            np.testing.assert_allclose(cpu, cuda, rtol=0, atol=1e-12)
        for Xm in (X[:1], np.asfortranarray(X), X_csr, X_csc, X_df, X_pa):
            cpu = model.predict(Xm, raw_score=True, device="cpu")
            cuda = model.predict(Xm, raw_score=True, device="cuda")
            np.testing.assert_allclose(cpu, cuda, rtol=0, atol=1e-12)
        if do_contrib:
            for Xm in (X, X[:1], X_csr, X_csc, X_df, X_pa):
                cpu = model.predict(Xm, pred_contrib=True, device="cpu")
                cuda = model.predict(Xm, pred_contrib=True, device="cuda")
                if sp.issparse(cpu):
                    cpu = cpu.toarray()
                    cuda = cuda.toarray()
                np.testing.assert_allclose(cpu, cuda, rtol=0, atol=1e-12)

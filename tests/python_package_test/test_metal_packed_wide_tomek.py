"""Metal backend tests for packed 1-bit/2-bit sub-byte bins, wide p >> n trees, and Tomek Links."""

from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.imbalance import find_tomek_links, find_tomek_links_cv

pytestmark = pytest.mark.skipif(not _has_metal_predictor(), reason="Metal backend not available")


def _pack_bits_lsb(arr: np.ndarray, bits: int) -> np.ndarray:
    """Pack (n, m) uint8 array into column-major LSB-first 1-bit or 2-bit bytes."""
    n, m = arr.shape
    if bits == 1:
        b_col = (n + 7) // 8
        out = np.zeros((m, b_col), dtype=np.uint8)
        for r in range(n):
            out[:, r >> 3] |= (arr[r, :] & 1) << (r & 7)
        return out
    assert bits == 2
    b_col = (n + 3) // 4
    out = np.zeros((m, b_col), dtype=np.uint8)
    for r in range(n):
        out[:, r >> 2] |= (arr[r, :] & 3) << ((r & 3) << 1)
    return out


def _make_wide_omics(n: int = 350, p: int = 4000, n_planted: int = 6, seed: int = 42, add_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    weights = np.array([2.0, -1.8, 1.6, -1.5, 1.4, -1.3, 1.2, -1.1][:n_planted], dtype=np.float32)
    y = (X[:, :n_planted] @ weights + rng.normal(scale=0.5, size=n)).astype(np.float32)
    if add_nans:
        X[rng.random(X.shape) < 0.05] = np.nan
    return X, y


@pytest.mark.parametrize("bits", [1, 2])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_metal_subbyte_packed_exact_parity_vs_float_and_cpu(
    bits: int, quant_mode: str, monkeypatch: pytest.MonkeyPatch
):
    """1-bit and 2-bit packed columns on Metal match true 8-bit Metal and CPU training."""
    rng = np.random.default_rng(100 + bits)
    n, m = 1500, 32
    vals = rng.integers(0, 1 << bits, size=(n, m), dtype=np.uint8)
    X_f32 = vals.astype(np.float32)
    y = (
        1.5 * X_f32[:, 0] - 1.2 * X_f32[:, 3] + 0.9 * X_f32[:, 7] * (X_f32[:, 11] > 0) + rng.normal(0.0, 0.25, size=n)
    ).astype(np.float32)

    packed = _pack_bits_lsb(vals, bits)
    ds_packed_metal = flc.dataset_from_packed_bits(
        packed,
        n_rows=n,
        n_cols=m,
        bits_per_value=bits,
        row_major=False,
        bitorder="little",
        label=y,
        params={"device_type": "metal", "min_data_in_leaf": 15},
    ).construct()
    bw_sb, _ = flc.dataset_bit_widths(ds_packed_metal)
    assert np.all(bw_sb == bits)

    monkeypatch.setenv("FALCATA_MIN_DENSE_BIN_BITS", "8")
    ds_dense_metal = flc.Dataset(X_f32, label=y, params={"device_type": "metal", "min_data_in_leaf": 15}).construct()
    ds_cpu = flc.Dataset(X_f32, label=y, params={"min_data_in_leaf": 15}).construct()
    bw_8, _ = flc.dataset_bit_widths(ds_dense_metal)
    assert np.all(bw_8 == 8)

    base_params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 15,
        "verbose": -1,
        "seed": 7,
    }
    bst_packed = flc.train(
        {**base_params, "device_type": "metal", "quant_mode": quant_mode},
        ds_packed_metal,
        num_boost_round=25,
    )
    bst_dense_metal = flc.train(
        {**base_params, "device_type": "metal", "quant_mode": quant_mode},
        ds_dense_metal,
        num_boost_round=25,
    )
    bst_cpu = flc.train({**base_params, "device_type": "cpu"}, ds_cpu, num_boost_round=25)

    p_packed = bst_packed.predict(X_f32, device="cpu")
    p_dense_metal = bst_dense_metal.predict(X_f32, device="cpu")
    p_cpu = bst_cpu.predict(X_f32, device="cpu")

    tol = 1e-4 if quant_mode == "none" else 5e-2
    np.testing.assert_allclose(p_packed, p_dense_metal, rtol=tol, atol=tol)
    assert float(np.corrcoef(p_packed, p_cpu)[0, 1]) > 0.998


@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_metal_subbyte_mixed_widths_bagging_and_subsampling(quant_mode: str, monkeypatch: pytest.MonkeyPatch):
    """Mixed 1-bit, 2-bit, 4-bit, 8-bit, and sparse columns on Metal with bagging & quantization."""
    rng = np.random.default_rng(2026)
    n = 1600
    x1 = rng.integers(0, 2, size=(n, 16)).astype(np.float32)
    x2 = rng.integers(0, 4, size=(n, 16)).astype(np.float32)
    x4 = rng.integers(0, 12, size=(n, 6)).astype(np.float32)
    x8 = rng.normal(size=(n, 8)).astype(np.float32)
    xs = np.where(rng.random((n, 6)) < 0.05, rng.normal(size=(n, 6)), 0.0).astype(np.float32)
    X = np.hstack([x1, x2, x4, x8, xs])
    y = (
        1.5 * x1[:, 0]
        - 0.8 * x2[:, 1]
        + 0.25 * x4[:, 2]
        + 0.9 * x8[:, 0]
        + 1.1 * xs[:, 0]
        + rng.normal(0.0, 0.3, size=n)
    ).astype(np.float32)

    monkeypatch.setenv("FALCATA_MIN_DENSE_BIN_BITS", "1")
    ds_metal = flc.Dataset(X, label=y, params={"device_type": "metal", "min_data_in_leaf": 12}).construct()
    bw, _ = flc.dataset_bit_widths(ds_metal)
    assert np.all(bw[:16] == 1)
    assert np.all(bw[16:32] == 2)

    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 12,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.7,
        "verbose": -1,
        "seed": 42,
    }
    bst_metal = flc.train(
        {**params, "device_type": "metal", "quant_mode": quant_mode},
        ds_metal,
        num_boost_round=30,
    )
    bst_cpu = flc.train(
        {**params, "device_type": "cpu"},
        flc.Dataset(X, label=y),
        num_boost_round=30,
    )
    pm = bst_metal.predict(X, device="cpu")
    pc = bst_cpu.predict(X, device="cpu")
    assert float(np.corrcoef(pm, pc)[0, 1]) > 0.99


def test_metal_subbyte_honest_routing_large_est(monkeypatch: pytest.MonkeyPatch):
    """Honest estimation with >= 4096 estimation rows and packed 1/2-bit splits stays safe & accurate."""
    rng = np.random.default_rng(808)
    n = 10000
    x1 = rng.integers(0, 2, size=(n, 16)).astype(np.float32)
    x8 = rng.normal(size=(n, 6)).astype(np.float32)
    X = np.hstack([x1, x8])
    y = (1.8 * x1[:, 0] - 1.2 * x1[:, 1] + 0.7 * x8[:, 0] + rng.normal(0.0, 0.3, n)).astype(np.float32)

    monkeypatch.setenv("FALCATA_MIN_DENSE_BIN_BITS", "1")
    ds_m = flc.Dataset(X, label=y, params={"device_type": "metal"}).construct()
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "verbose": -1,
        "seed": 19,
    }
    bm = flc.train({**params, "device_type": "metal"}, ds_m, num_boost_round=10)
    bc = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10)
    pm = bm.predict(X, device="cpu")
    pc = bc.predict(X, device="cpu")
    assert np.all(np.isfinite(pm))
    assert float(np.corrcoef(pm, pc)[0, 1]) > 0.98


def test_metal_subbyte_plink_bed_end_to_end(tmp_path: Path):
    """PLINK .bed 2-bit genotype matrix trains natively on Metal and matches CPU."""
    rng = np.random.default_rng(77)
    n, m = 400, 64
    G = rng.choice([0.0, 1.0, 2.0, np.nan], size=(n, m), p=[0.45, 0.35, 0.15, 0.05]).astype(np.float32)
    codes = np.zeros((n, m), dtype=np.uint8)
    codes[G == 1.0] = 2
    codes[G == 2.0] = 3
    codes[np.isnan(G)] = 1

    prefix = tmp_path / "geno"
    with open(prefix.with_suffix(".bed"), "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01]))
        b_per_snp = (n + 3) // 4
        for v in range(m):
            buf = np.zeros(b_per_snp, dtype=np.uint8)
            for r in range(n):
                buf[r >> 2] |= codes[r, v] << ((r & 3) << 1)
            f.write(buf.tobytes())
    with open(prefix.with_suffix(".bim"), "w", encoding="utf-8") as f:
        for v in range(m):
            f.write(f"1\trs{v}\t0\t{1000 + v * 10}\tA\tG\n")
    with open(prefix.with_suffix(".fam"), "w", encoding="utf-8") as f:
        for r in range(n):
            f.write(f"F{r}\tI{r}\t0\t0\t1\t{float(r % 2) + 1.0}\n")

    y = (np.nan_to_num(G[:, 0]) * 1.4 - np.nan_to_num(G[:, 5]) * 1.1 + rng.normal(0.0, 0.3, n)).astype(np.float32)
    ds_metal = flc.read_plink_bed(prefix, label=y, params={"device_type": "metal"})
    ds_cpu = flc.read_plink_bed(prefix, label=y)
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbose": -1,
        "seed": 11,
    }
    bm = flc.train({**params, "device_type": "metal"}, ds_metal, num_boost_round=25)
    bc = flc.train({**params, "device_type": "cpu"}, ds_cpu, num_boost_round=25)
    pm = bm.predict(G, device="cpu")
    pc = bc.predict(G, device="cpu")
    assert float(np.corrcoef(pm, pc)[0, 1]) > 0.995


@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
def test_metal_wide_p_gt_n_recovery_and_nans(boosting: str):
    """MetalWideTreeLearner (p >> n: 4,000 features, 350 samples) recovers planted signals with NaNs."""
    X, y = _make_wide_omics(n=350, p=4000, n_planted=6, seed=42, add_nans=True)
    X_tr, y_tr = X[:280], y[:280]
    X_te, y_te = X[280:], y[280:]

    params = {
        "objective": "regression",
        "boosting": boosting,
        "learning_rate": 0.08 if boosting == "gbdt" else 1.0,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.12,
        "wide_bynode_histograms": True,
        "device_type": "metal",
        "verbose": -1,
        "seed": 42,
    }
    if boosting == "rf":
        params.update({"bagging_fraction": 0.632, "bagging_freq": 1})

    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": "metal"})
    bst = flc.train(params, dtr, num_boost_round=100)
    preds = bst.predict(X_te, device="cpu")
    assert float(np.corrcoef(y_te, preds)[0, 1]) > 0.55

    imp = bst.feature_importance(importance_type="gain")
    top20 = set(np.argsort(imp)[-20:].tolist())
    assert len(top20.intersection(set(range(6)))) >= 5


def test_metal_wide_split_select_weights_always_split_and_feature_groups():
    """Weighted, always-split, and block-grouped node sampling run natively on Metal."""
    X, y = _make_wide_omics(n=300, p=2048, n_planted=4, seed=77)

    w = [1.0] * 2048
    w[0] = 0.0
    bst_w = flc.train(
        {
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "feature_fraction_bynode": 0.05,
            "split_select_weights": w,
            "device_type": "metal",
            "verbose": -1,
            "seed": 42,
        },
        flc.Dataset(X, label=y, params={"device_type": "metal"}),
        num_boost_round=25,
    )
    splits_w = bst_w.feature_importance(importance_type="split")
    assert splits_w[0] == 0
    assert splits_w[1] > 0

    bst_a = flc.train(
        {
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_data_in_leaf": 10,
            "feature_fraction_bynode": 0.002,
            "always_split_variables": [0],
            "device_type": "metal",
            "verbose": -1,
            "seed": 42,
        },
        flc.Dataset(X, label=y, params={"device_type": "metal"}),
        num_boost_round=15,
    )
    assert bst_a.feature_importance(importance_type="split")[0] >= 5

    groups = [0] * 8 + [1] * 2040
    bst_g = flc.train(
        {
            "objective": "regression",
            "learning_rate": 0.08,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "feature_fraction_bynode": 0.05,
            "feature_groups": groups,
            "feature_group_weights": [5.0, 1.0],
            "device_type": "metal",
            "verbose": -1,
            "seed": 99,
        },
        flc.Dataset(X, label=y, params={"device_type": "metal"}),
        num_boost_round=25,
    )
    assert int(bst_g.feature_importance(importance_type="split")[:8].sum()) >= 20


def test_metal_wide_resident_vs_streaming_exact_parity(monkeypatch: pytest.MonkeyPatch):
    """Streaming wide columns (FALCATA_WIDE_GPU_COL_BUDGET_MB=0) matches resident UMA slab bit-for-bit."""
    X, y = _make_wide_omics(n=300, p=2500, n_planted=5, seed=123, add_nans=True)
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.08,
        "wide_bynode_histograms": True,
        "device_type": "metal",
        "verbose": -1,
        "seed": 42,
    }
    monkeypatch.delenv("FALCATA_WIDE_GPU_COL_BUDGET_MB", raising=False)
    bst_res = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "metal"}), num_boost_round=20)

    monkeypatch.setenv("FALCATA_WIDE_GPU_COL_BUDGET_MB", "0")
    bst_stream = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "metal"}), num_boost_round=20)

    p_res = bst_res.predict(X, device="cpu")
    p_stream = bst_stream.predict(X, device="cpu")
    np.testing.assert_allclose(p_stream, p_res, rtol=1e-12, atol=1e-12)


def test_metal_wide_edge_cases_and_transitions():
    """Verify wide edge cases: Breiman RF, PGBM, refit, finite-vs-NaN, row_mult, wide->normal reset."""
    # 1. Binary RF with rf_breiman_leaves=True on wide shape must not crash (safely uses standard learner).
    X, y_reg = _make_wide_omics(n=300, p=1200, n_planted=4, seed=12)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    bst_breiman = flc.train(
        {
            "objective": "binary",
            "boosting": "rf",
            "rf_breiman_leaves": True,
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction_bynode": 0.1,
            "wide_bynode_histograms": True,
            "num_leaves": 7,
            "device_type": "metal",
            "verbose": -1,
            "seed": 1,
        },
        flc.Dataset(X, label=y_bin, params={"device_type": "metal"}),
        num_boost_round=5,
    )
    assert np.all(np.isfinite(bst_breiman.predict(X, device="cpu")))

    # 2. PGBM leaf variance on wide shape produces finite positive variances (safely uses standard learner).
    bst_pgbm = flc.train(
        {
            "objective": "regression",
            "pgbm_leaf_variance": True,
            "feature_fraction_bynode": 0.1,
            "wide_bynode_histograms": True,
            "num_leaves": 7,
            "device_type": "metal",
            "verbose": -1,
            "seed": 2,
        },
        flc.Dataset(X, label=y_reg, params={"device_type": "metal"}),
        num_boost_round=5,
    )
    assert np.all(np.isfinite(bst_pgbm.predict(X, device="cpu")))

    # 3. Single finite value + NaN feature is splittable in wide mode.
    rng = np.random.default_rng(55)
    n_na, p_na = 300, 1100
    X_na = rng.normal(size=(n_na, p_na)).astype(np.float32)
    is_miss = rng.random(n_na) < 0.4
    X_na[:, 0] = np.where(is_miss, np.nan, 1.0).astype(np.float32)
    y_na = np.where(is_miss, 5.0, -5.0).astype(np.float32)
    bst_na = flc.train(
        {
            "objective": "regression",
            "learning_rate": 0.2,
            "num_leaves": 7,
            "min_data_in_leaf": 10,
            "always_split_variables": [0],
            "feature_fraction_bynode": 0.01,
            "device_type": "metal",
            "verbose": -1,
            "seed": 3,
        },
        flc.Dataset(X_na, label=y_na, params={"device_type": "metal"}),
        num_boost_round=5,
    )
    assert bst_na.feature_importance("split")[0] > 0
    assert float(np.corrcoef(y_na, bst_na.predict(X_na, device="cpu"))[0, 1]) > 0.99

    # 4. Wide refit updates predictions cleanly without crashing.
    d_wide = flc.Dataset(X, label=y_reg, params={"device_type": "metal"}).construct()
    bst_w = flc.train(
        {
            "objective": "regression",
            "num_leaves": 7,
            "feature_fraction_bynode": 0.1,
            "wide_bynode_histograms": True,
            "device_type": "metal",
            "verbose": -1,
            "seed": 4,
        },
        d_wide,
        num_boost_round=5,
    )
    bst_refit = bst_w.refit(X, y_reg * 2.0, decay_rate=0.0)
    assert np.all(np.isfinite(bst_refit.predict(X, device="cpu")))

    # 5. ResetTrainingData transitioning from wide (n=500 < p=1200) -> normal (n=1500 > p=1200) works cleanly.
    X_small, y_small = _make_wide_omics(n=500, p=1200, n_planted=4, seed=21)
    X_big, y_big = _make_wide_omics(n=1500, p=1200, n_planted=4, seed=22)
    d_small = flc.Dataset(X_small, label=y_small, params={"device_type": "metal"}).construct()
    d_big = flc.Dataset(X_big, label=y_big, reference=d_small, params={"device_type": "metal"}).construct()
    bst_trans = flc.Booster(
        params={
            "objective": "regression",
            "num_leaves": 7,
            "feature_fraction_bynode": 0.1,
            "wide_bynode_histograms": True,
            "device_type": "metal",
            "verbose": -1,
            "seed": 5,
        },
        train_set=d_small,
    )
    bst_trans.update()
    bst_trans.reset_parameter({"num_leaves": 7})
    bst_trans.update(train_set=d_big)
    assert np.all(np.isfinite(bst_trans.predict(X_big[:100], device="cpu")))


def test_metal_wide_weighted_sampling_rejects_categorical_and_vector_leaf():
    """Weighted node sampling rejects categorical features and vector_leaf cleanly on Metal."""
    rng = np.random.default_rng(7)
    X = rng.integers(0, 5, size=(200, 12)).astype(np.float32)
    y = rng.normal(size=200).astype(np.float32)
    ds = flc.Dataset(X, label=y, categorical_feature=[0, 1], params={"device_type": "metal"})
    with pytest.raises(flc.basic.FalcataError, match="split_select_weights"):
        flc.train(
            {
                "objective": "regression",
                "split_select_weights": [1.0] * 12,
                "device_type": "metal",
                "verbose": -1,
            },
            ds,
            num_boost_round=5,
        )

    X_num = rng.normal(size=(200, 12)).astype(np.float32)
    y_mc = rng.integers(0, 3, size=200).astype(np.float32)
    ds_mc = flc.Dataset(X_num, label=y_mc, params={"device_type": "metal"})
    with pytest.raises(flc.basic.FalcataError, match="vector_leaf"):
        flc.train(
            {
                "objective": "multiclass",
                "num_class": 3,
                "tree_mode": "vector_leaf",
                "split_select_weights": [1.0] * 12,
                "device_type": "metal",
                "verbose": -1,
            },
            ds_mc,
            num_boost_round=3,
        )


@pytest.mark.parametrize("remove", ["majority", "both"])
@pytest.mark.parametrize("standardize", [True, False])
def test_metal_tomek_links_exact_parity_vs_cpu(remove: str, standardize: bool):
    """Metal Tomek Links (including auto at N >= 2000 and integer-grid ties) matches CPU bit-for-bit."""
    rng = np.random.default_rng(314)
    n, d = 2200, 24
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 3] = 5.0
    X[rng.random((n, d)) < 0.03] = np.nan
    # Inject exact integer-grid ties to stress fp-contract(off) tie-breaking parity.
    X[:20] = rng.integers(-2, 3, size=(20, d)).astype(np.float32)
    y = (rng.random(n) < 0.25).astype(np.float32)

    km_cpu, nl_cpu, _ = find_tomek_links(X, y, standardize=standardize, remove=remove, device="cpu")
    km_mtl, nl_mtl, _ = find_tomek_links(X, y, standardize=standardize, remove=remove, device="metal")
    km_auto, nl_auto, _ = find_tomek_links(X, y, standardize=standardize, remove=remove, device="auto")

    assert nl_mtl == nl_cpu
    assert nl_auto == nl_cpu
    np.testing.assert_array_equal(km_mtl, km_cpu)
    np.testing.assert_array_equal(km_auto, km_cpu)


def test_metal_tomek_links_cv_exact_parity_vs_cpu():
    """Metal Tomek Links CV exemption tracking matches CPU bit-for-bit."""
    rng = np.random.default_rng(2718)
    n, d = 900, 16
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(np.float32)
    folds = (np.arange(n) % 5).astype(np.uint8)

    km_cpu, ex_cpu, nl_cpu, _ = find_tomek_links_cv(X, y, folds, standardize=True, remove="majority", device="cpu")
    km_mtl, ex_mtl, nl_mtl, _ = find_tomek_links_cv(X, y, folds, standardize=True, remove="majority", device="metal")

    assert nl_mtl == nl_cpu
    np.testing.assert_array_equal(km_mtl, km_cpu)
    np.testing.assert_array_equal(ex_mtl, ex_cpu)

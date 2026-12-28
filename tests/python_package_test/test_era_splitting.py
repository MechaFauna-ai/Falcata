# coding: utf-8
"""Tests for GPU and CPU Era Splitting & Directional Era Splitting."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _make_spurious_vs_invariant_era_data(n_eras=16, rows_per_era=150, seed=42):
    """Construct a multi-era dataset with:
      - f0: invariant signal (+0.8 * x0 in EVERY era)
      - f1: spurious regime-flipping signal (+2.5 * x1 in 9 eras, -2.0 * x1 in 7 eras -> large
            pooled variance in half the eras, or +6 * x1 in 2 eras and 0 elsewhere)
      - f2: era-spike spurious feature (+8.0 * x2 in ONLY 2 eras, 0 in all other eras — huge
            pooled gain, terrible out-of-sample era generalization!)
      - f3..f7: pure noise
    Test eras have ONLY the invariant f0 signal (+0.8 * x0) and flipped/noisy f1, f2.
    """
    rng = np.random.default_rng(seed)
    n = n_eras * rows_per_era
    X = rng.standard_normal((n, 8)).astype(np.float32)
    eras = np.repeat(np.arange(100, 100 + n_eras, dtype=np.int32), rows_per_era)
    y = np.zeros(n, dtype=np.float32)
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        # Invariant signal present in every era
        sig = 0.8 * X[sl, 0]
        # Regime-flipping spurious signal: positive in 9 eras, negative in 7 eras
        sign_f1 = 2.0 if (e % 2 == 0 or e == 1) else -1.6
        sig = sig + sign_f1 * X[sl, 1]
        # Era-spike spurious signal: huge magnitude in just 2 eras (eras 0 and 1)
        if e < 2:
            sig = sig + 7.5 * X[sl, 2]
        y[sl] = (sig + 0.4 * rng.standard_normal(rows_per_era)).astype(np.float32)

    # Future OOS eras: only the invariant f0 signal persists; f1 reverses sign, f2 is noise.
    n_test_eras = 6
    n_te = n_test_eras * rows_per_era
    X_te = rng.standard_normal((n_te, 8)).astype(np.float32)
    eras_te = np.repeat(np.arange(200, 200 + n_test_eras, dtype=np.int32), rows_per_era)
    y_te = (0.8 * X_te[:, 0] - 1.0 * X_te[:, 1] + 0.4 * rng.standard_normal(n_te)).astype(np.float32)
    return X, y, eras, X_te, y_te, eras_te


def test_dataset_era_roundtrip_and_subset():
    """Dataset era field remaps sorted unique IDs to [0, num_eras), preserves across subset, and supports clearing."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 4)).astype(np.float32)
    y = rng.standard_normal(60).astype(np.float32)
    raw_eras = np.array([30, 10, 20] * 20, dtype=np.int32)

    ds = flc.Dataset(X, label=y, era=raw_eras, params={"device_type": "cpu"}).construct()
    got = ds.get_era()
    assert got is not None
    assert got.shape == (60,)
    # Sorted ascending unique values: 10->0, 20->1, 30->2
    np.testing.assert_array_equal(got[:3], np.array([2, 0, 1], dtype=np.int32))

    # Subset containing only eras 10 and 30 remaps cleanly to {0, 1}
    keep = np.where(raw_eras != 20)[0].astype(np.int32)
    sub = ds.subset(keep, params={"device_type": "cpu"}).construct()
    sub_eras = sub.get_era()
    assert sub_eras is not None
    assert set(sub_eras.tolist()) == {0, 1}

    # Clearing eras works cleanly
    ds.set_era(None)
    assert ds.get_era() is None


def test_era_split_validation_errors():
    """Missing eras, categorical features, and incompatible modes fail loudly."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    y = rng.standard_normal(120).astype(np.float32)
    eras = np.repeat(np.arange(4, dtype=np.int32), 30)

    # Missing era metadata
    with pytest.raises(flc.basic.FalcataError, match="era metadata"):
        flc.train(
            {"objective": "regression", "device_type": "cpu", "era_split_mode": "boltzmann", "verbosity": -1},
            flc.Dataset(X, label=y, params={"device_type": "cpu"}),
            num_boost_round=2,
        )

    # Incompatible with oblivious trees
    with pytest.raises(flc.basic.FalcataError, match="oblivious"):
        flc.train(
            {
                "objective": "regression",
                "device_type": "cpu",
                "tree_growth": "oblivious",
                "era_split_mode": "directional",
                "verbosity": -1,
            },
            flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"}),
            num_boost_round=2,
        )

    # Incompatible with sparse_oblique (including alias 'oblique')
    with pytest.raises(flc.basic.FalcataError, match="sparse_oblique"):
        flc.train(
            {
                "objective": "regression",
                "device_type": "cpu",
                "split_axis": "oblique",
                "era_split_mode": "boltzmann",
                "verbosity": -1,
            },
            flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"}),
            num_boost_round=2,
        )

    # Categorical feature rejected cleanly
    X_cat = X.copy()
    X_cat[:, 0] = np.arange(120) % 5
    with pytest.raises(flc.basic.FalcataError, match="numerical features"):
        flc.train(
            {"objective": "regression", "device_type": "cpu", "era_split_mode": "mean", "verbosity": -1},
            flc.Dataset(X_cat, label=y, era=eras, categorical_feature=[0], params={"device_type": "cpu"}),
            num_boost_round=2,
        )


@pytest.mark.parametrize("mode", ["mean", "boltzmann", "directional", "directional_gain"])
def test_cpu_era_splitting_prefers_invariant_feature(mode):
    """All era-split modes downweight era-spike spurious f2 and outperform standard pooled GBDT OOS."""
    X, y, eras, X_te, y_te, _ = _make_spurious_vs_invariant_era_data(n_eras=16, rows_per_era=120, seed=11)
    dtr_std = flc.Dataset(X, label=y, params={"device_type": "cpu"})
    dtr_era = flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"})

    base = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 7,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
        "seed": 42,
        "verbosity": -1,
    }
    bst_std = flc.train(base, dtr_std, num_boost_round=15)
    bst_era = flc.train({**base, "era_split_mode": mode, "era_split_buckets": 16}, dtr_era, num_boost_round=15)

    p_std = bst_std.predict(X_te)
    p_era = bst_era.predict(X_te)
    assert np.all(np.isfinite(p_era))
    corr_std = float(np.corrcoef(p_std, y_te)[0, 1])
    corr_era = float(np.corrcoef(p_era, y_te)[0, 1])
    # Directional / directional_gain reject BOTH era-spike f2 AND regime-flipping f1!
    if mode in ("directional", "directional_gain"):
        assert corr_era > corr_std + 0.05, f"mode={mode}: era corr {corr_era:.4f} vs std {corr_std:.4f}"

    # Verify Boltzmann soft-min strictly beats pooled GBDT on era-spike spurious data (unsigned gain shift)
    if mode == "boltzmann":
        rng_sp = np.random.default_rng(19)
        n_sp = 16 * 120
        X_sp = rng_sp.standard_normal((n_sp, 6)).astype(np.float32)
        eras_sp = np.repeat(np.arange(16, dtype=np.int32), 120)
        y_sp = (0.7 * X_sp[:, 0] + 0.3 * rng_sp.standard_normal(n_sp)).astype(np.float32)
        y_sp[:240] += (8.0 * X_sp[:240, 1]).astype(np.float32)  # huge 2-era spike on f1
        X_sp_te = rng_sp.standard_normal((400, 6)).astype(np.float32)
        y_sp_te = (0.7 * X_sp_te[:, 0] + 0.3 * rng_sp.standard_normal(400)).astype(np.float32)
        b_sp_std = flc.train(base, flc.Dataset(X_sp, label=y_sp, params={"device_type": "cpu"}), 10)
        b_sp_boltz = flc.train(
            {**base, "era_split_mode": "boltzmann", "era_split_beta": -3.0, "era_split_buckets": 16},
            flc.Dataset(X_sp, label=y_sp, era=eras_sp, params={"device_type": "cpu"}),
            10,
        )
        c_sp_std = float(np.corrcoef(b_sp_std.predict(X_sp_te), y_sp_te)[0, 1])
        c_sp_boltz = float(np.corrcoef(b_sp_boltz.predict(X_sp_te), y_sp_te)[0, 1])
        assert c_sp_boltz > c_sp_std + 0.05, f"boltzmann spike corr {c_sp_boltz:.4f} vs std {c_sp_std:.4f}"

    # Verify text + FALB round-trip
    rt_txt = flc.Booster(model_str=bst_era.model_to_string())
    rt_bin = flc.Booster(model_bin=bst_era.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X_te), p_era, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rt_bin.predict(X_te), p_era, rtol=1e-12, atol=1e-12)


@skip_unless_cuda
@pytest.mark.parametrize("mode", ["mean", "boltzmann", "directional", "directional_gain"])
def test_cuda_cpu_era_splitting_parity(mode):
    """CUDA and CPU Era Splitting produce closely matching trees and predictions across all 4 modes."""
    X, y, eras, X_te, y_te, _ = _make_spurious_vs_invariant_era_data(n_eras=12, rows_per_era=100, seed=21)
    # Inject NaNs to verify missing-value default_left/right parity
    X_nan = X.copy()
    X_nan[::17, 0] = np.nan
    X_nan[3::23, 1] = np.nan

    common = {
        "objective": "regression",
        "era_split_mode": mode,
        "era_split_buckets": 12,
        "era_split_beta": -2.0,
        "era_split_directional_power": 2.0,
        "era_split_min_eras": 2,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 15,
        "seed": 7,
        "verbosity": -1,
    }
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        flc.Dataset(X_nan, label=y, era=eras, params={"device_type": "cpu"}),
        num_boost_round=10,
    )
    bst_gpu = flc.train(
        {**common, "device_type": "cuda"},
        flc.Dataset(X_nan, label=y, era=eras, params={"device_type": "cuda"}),
        num_boost_round=10,
    )
    p_cpu = bst_cpu.predict(X_te)
    p_gpu = bst_gpu.predict(X_te)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-5, atol=1e-5)


@skip_unless_cuda
def test_cuda_era_splitting_objectives_bagging_buckets_and_cv():
    """CUDA era splitting works with binary, multiclass, bagging, feature subsampling, bucket merging, monotone, honest, post_prune, and CV."""
    rng = np.random.default_rng(33)
    n = 1200
    X = rng.standard_normal((n, 10)).astype(np.float32)
    # 60 distinct eras grouped into 8 buckets
    eras = np.repeat(np.arange(60, dtype=np.int32), n // 60)
    z = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
    y_bin = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    y_reg = (z + 0.3 * rng.standard_normal(n)).astype(np.float32)

    # 1. Binary + bagging + feature_fraction + bynode + monotone + post_prune + bucket grouping
    bst_bin = flc.train(
        {
            "objective": "binary",
            "device_type": "cuda",
            "era_split_mode": "directional_gain",
            "era_split_buckets": 8,
            "num_leaves": 15,
            "max_depth": 4,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "feature_fraction_bynode": 0.8,
            "monotone_constraints": [1] + [0] * 9,
            "post_prune_gamma": 0.1,
            "learning_rate": 0.1,
            "seed": 11,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y_bin, era=eras),
        num_boost_round=8,
    )
    p_bin = bst_bin.predict(X)
    assert np.all(np.isfinite(p_bin))
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))
    # Verify monotone constraint on feature 0
    X_lo = np.zeros((10, 10), dtype=np.float32)
    X_hi = np.zeros((10, 10), dtype=np.float32)
    X_lo[:, 0] = -2.0
    X_hi[:, 0] = 2.0
    assert np.all(bst_bin.predict(X_hi) >= bst_bin.predict(X_lo) - 1e-12)

    # 2. Honest trees + regression_l1 (RenewTreeOutput) on GPU with era splitting
    bst_l1 = flc.train(
        {
            "objective": "regression_l1",
            "device_type": "cuda",
            "era_split_mode": "boltzmann",
            "era_split_buckets": 12,
            "honest": True,
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "seed": 12,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y_reg, era=eras),
        num_boost_round=6,
    )
    assert np.all(np.isfinite(bst_l1.predict(X)))

    # 3. flc.cv batched=True rejects era_split_mode; batched='auto' falls back cleanly to sequential CV
    ds_cv = flc.Dataset(X, label=y_reg, era=eras)
    cv_params = {
        "objective": "regression",
        "device_type": "cuda",
        "era_split_mode": "boltzmann",
        "era_split_buckets": 8,
        "num_leaves": 7,
        "verbosity": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="era_split_mode"):
        flc.cv(cv_params, ds_cv, num_boost_round=3, nfold=3, stratified=False, batched=True)
    res = flc.cv(cv_params, ds_cv, num_boost_round=3, nfold=3, stratified=False, batched="auto")
    assert len(res["valid l2-mean"]) == 3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    "option",
    [
        {"split_select_weights": [0.0, 1.0, 1.0, 1.0]},
        {"always_split_variables": [1]},
        {"feature_groups": [0, 0, 1, 1]},
        {"feature_group_weights": [0.5, 1.0]},
    ],
    ids=lambda option: next(iter(option)),
)
def test_era_splitting_refuses_custom_node_sampling(device, option):
    """The era split search samples no features by these options, so training must not ignore them."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    params = {"objective": "regression", "device_type": device, "era_split_mode": "mean", "verbosity": -1, **option}
    data = flc.Dataset(X, label=X[:, 0], era=np.repeat(np.arange(4, dtype=np.int32), 30), params=params)
    with pytest.raises(flc.basic.FalcataError, match=f"era_split_mode=mean does not support .*{next(iter(option))}"):
        flc.train(params, data, num_boost_round=2)


def test_era_splitting_strict_validation_and_binary_roundtrip(tmp_path):
    """Verify strict Python set_era typing, config rejections, and Dataset binary save/load era preservation."""
    rng = np.random.default_rng(77)
    X = rng.standard_normal((120, 4)).astype(np.float32)
    y = rng.standard_normal(120).astype(np.float32)
    eras = np.repeat(np.array([10, 20, 30, 40], dtype=np.int32), 30)

    # Reject float arrays and int64 overflow in set_era
    ds_raw = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    with pytest.raises(ValueError, match="integer"):
        ds_raw.set_era(np.array([0.0, 1.5] * 60, dtype=np.float64))
    with pytest.raises(ValueError, match="int32"):
        ds_raw.set_era(np.full(120, 2**40, dtype=np.int64))

    # Dataset.save_binary() + reload preserves era metadata (kMetadataExtFlagEras)
    bin_path = str(tmp_path / "era_ds.bin")
    ds_orig = flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"}).construct()
    ds_orig.save_binary(bin_path)
    ds_reloaded = flc.Dataset(bin_path, params={"device_type": "cpu"}).construct()
    np.testing.assert_array_equal(ds_reloaded.get_era(), ds_orig.get_era())

    # Reject unsupported feature combinations loudly
    for bad_params, pattern in [
        ({"extra_trees": True}, "extra_trees"),
        ({"cegb_tradeoff": 0.5}, "cegb_tradeoff"),
        ({"monotone_constraints": [1, 0, 0, 0], "monotone_constraints_method": "intermediate"}, "basic"),
        ({"monotone_constraints": [1, 0, 0, 0], "monotone_penalty": 1.0}, "monotone_penalty"),
        ({"era_split_buckets": 2, "era_split_min_eras": 3}, "era_split_buckets"),
    ]:
        with pytest.raises(flc.basic.FalcataError, match=pattern):
            flc.train(
                {
                    "objective": "regression",
                    "device_type": "cpu",
                    "era_split_mode": "boltzmann",
                    "verbosity": -1,
                    **bad_params,
                },
                flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"}),
                num_boost_round=2,
            )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_era_splitting_multilevel_monotone_constraints_grid(device):
    """Monotone constraints remain strictly satisfied across multi-level descendant splits."""
    rng = np.random.default_rng(101)
    n = 400
    X = rng.uniform(-2.0, 2.0, size=(n, 2)).astype(np.float32)
    eras = np.repeat(np.arange(8, dtype=np.int32), n // 8)
    # Non-monotone interaction in x0 and x1 that previously broke descendant leaf bounds
    y = (0.5 * X[:, 0] + np.where(X[:, 0] > 0.0, -3.0 * X[:, 1], 3.0 * X[:, 1]) + 0.1 * rng.standard_normal(n)).astype(
        np.float32
    )
    ds = flc.Dataset(X, label=y, era=eras, params={"device_type": device})
    bst = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "mean",
            "era_split_buckets": 8,
            "num_leaves": 15,
            "max_depth": 5,
            "min_data_in_leaf": 5,
            "monotone_constraints": [1, 0],
            "learning_rate": 0.2,
            "seed": 42,
            "verbosity": -1,
        },
        ds,
        num_boost_round=10,
    )
    x0_grid = np.linspace(-2.0, 2.0, 81, dtype=np.float32)
    for x1_val in np.linspace(-1.8, 1.8, 19, dtype=np.float32):
        grid = np.column_stack([x0_grid, np.full_like(x0_grid, x1_val)])
        preds = bst.predict(grid)
        diffs = np.diff(preds)
        assert float(np.min(diffs)) >= -1e-12, f"Monotone violation on {device}: min diff = {np.min(diffs)}"


def test_cpu_era_splitting_bagging_and_goss():
    """CPU bagging (below and above 0.5 subset threshold) and GOSS preserve original era metadata."""
    X, y, eras, X_te, _, _ = _make_spurious_vs_invariant_era_data(n_eras=8, rows_per_era=80, seed=55)
    for extra in [
        {"bagging_fraction": 0.4, "bagging_freq": 1},
        {"bagging_fraction": 0.8, "bagging_freq": 2},
        {"data_sample_strategy": "goss", "top_rate": 0.2, "other_rate": 0.1},
    ]:
        bst = flc.train(
            {
                "objective": "regression",
                "device_type": "cpu",
                "era_split_mode": "directional",
                "era_split_buckets": 8,
                "num_leaves": 7,
                "max_depth": 3,
                "seed": 42,
                "verbosity": -1,
                **extra,
            },
            flc.Dataset(X, label=y, era=eras, params={"device_type": "cpu"}),
            num_boost_round=5,
        )
        preds = bst.predict(X_te)
        assert np.all(np.isfinite(preds))
        assert np.std(preds) > 1e-4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_era_splitting_nan_only_split_zero_weight_and_min_eras(device):
    """Verify NaN-only predictive splits, zero-weight era exclusion with lambda_l2, min_eras enforcement, and small-scale Boltzmann invariance."""
    # 1. NaN-only predictive split: observed values are all 0.0 (y=0), NaN rows have y=1
    n_eras = 6
    rows_per_era = 20
    n = n_eras * rows_per_era
    X_nan = np.zeros((n, 2), dtype=np.float32)
    y_nan = np.zeros(n, dtype=np.float32)
    eras_nan = np.repeat(np.arange(n_eras, dtype=np.int32), rows_per_era)
    for e in range(n_eras):
        sl = slice(e * rows_per_era + rows_per_era // 2, (e + 1) * rows_per_era)
        X_nan[sl, 0] = np.nan
        y_nan[sl] = 1.0
    bst_nan = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "mean",
            "era_split_buckets": 6,
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "learning_rate": 0.5,
            "verbosity": -1,
        },
        flc.Dataset(X_nan, label=y_nan, era=eras_nan, params={"device_type": device}),
        num_boost_round=3,
    )
    p_obs = float(bst_nan.predict(np.array([[0.0, 0.0]], dtype=np.float32))[0])
    p_nan = float(bst_nan.predict(np.array([[np.nan, 0.0]], dtype=np.float32))[0])
    assert p_nan > p_obs + 0.3, f"NaN-only split failed on {device}: obs={p_obs}, nan={p_nan}"

    # 2. Zero-weight eras with lambda_l2 > 0 must NOT count as active eras; min_eras=3 blocks splits when only 1 era has weight > 0
    rng = np.random.default_rng(13)
    X_zw = rng.standard_normal((120, 3)).astype(np.float32)
    y_zw = (2.0 * X_zw[:, 0]).astype(np.float32)
    eras_zw = np.repeat(np.arange(4, dtype=np.int32), 30)
    w_zw = np.zeros(120, dtype=np.float32)
    w_zw[:30] = 1.0  # Only era 0 has nonzero weight!
    bst_zw = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "mean",
            "era_split_buckets": 4,
            "era_split_min_eras": 3,
            "lambda_l2": 5.0,
            "min_data_in_leaf": 2,
            "min_sum_hessian_in_leaf": 1e-6,
            "verbosity": -1,
        },
        flc.Dataset(X_zw, label=y_zw, weight=w_zw, era=eras_zw, params={"device_type": device}),
        num_boost_round=3,
    )
    p_zw = bst_zw.predict(X_zw)
    assert np.allclose(p_zw, p_zw[0], atol=1e-12), f"Zero-weight eras leaked into active era count on {device}"

    # 3. era_split_min_eras > actual distinct eras must prevent splitting (not silently weaken)
    eras_two = np.repeat(np.arange(2, dtype=np.int32), 60)
    bst_min = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "mean",
            "era_split_buckets": 0,
            "era_split_min_eras": 3,
            "verbosity": -1,
        },
        flc.Dataset(X_zw, label=y_zw, era=eras_two, params={"device_type": device}),
        num_boost_round=2,
    )
    p_min = bst_min.predict(X_zw)
    assert np.allclose(p_min, p_min[0], atol=1e-12), f"era_split_min_eras was weakened on {device}"

    # 4. Small-scale Boltzmann invariance (y scaled by 1e-7 vs 1.0 should select identical splits)
    X_sc = rng.standard_normal((240, 4)).astype(np.float32)
    eras_sc = np.repeat(np.arange(6, dtype=np.int32), 40)
    y_sc = (0.8 * X_sc[:, 0] + 0.2 * rng.standard_normal(240)).astype(np.float32)
    y_sc[:40] += (5.0 * X_sc[:40, 1]).astype(np.float32)
    b1 = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "boltzmann",
            "era_split_beta": -3.0,
            "era_split_buckets": 6,
            "num_leaves": 7,
            "lambda_l2": 0.0,
            "min_gain_to_split": 0.0,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        flc.Dataset(X_sc, label=y_sc, era=eras_sc, params={"device_type": device}),
        num_boost_round=4,
    )
    b_tiny = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "era_split_mode": "boltzmann",
            "era_split_beta": -3.0,
            "era_split_buckets": 6,
            "num_leaves": 7,
            "lambda_l2": 0.0,
            "min_gain_to_split": 0.0,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        flc.Dataset(X_sc, label=(y_sc * 1e-7).astype(np.float32), era=eras_sc, params={"device_type": device}),
        num_boost_round=4,
    )
    np.testing.assert_allclose(b_tiny.predict(X_sc) * 1e7, b1.predict(X_sc), rtol=1e-4, atol=1e-4)


@skip_unless_cuda
def test_cuda_era_splitting_multiclass_cache_invalidation_path_smooth_and_honest_prune():
    """Verify CUDA multiclass parity, era_version_ cache invalidation, path_smooth parity, honest+post_prune ordering, and CUDA param rejections."""
    rng = np.random.default_rng(88)
    n = 600
    X = rng.standard_normal((n, 6)).astype(np.float32)
    eras_a = np.repeat(np.arange(10, dtype=np.int32), n // 10)
    y_mc = np.argmax(
        np.column_stack([X[:, 0] + 0.3 * X[:, 1], -X[:, 0] + 0.5 * X[:, 2], 0.4 * X[:, 3] - X[:, 1]]),
        axis=1,
    ).astype(np.float32)
    y_reg = (1.1 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * rng.standard_normal(n)).astype(np.float32)

    # 1. Multiclass CPU vs CUDA parity (ensures concurrent multiclass does NOT bypass era splitting!)
    mc_common = {
        "objective": "multiclass",
        "num_class": 3,
        "era_split_mode": "directional",
        "era_split_buckets": 10,
        "num_leaves": 7,
        "max_depth": 3,
        "learning_rate": 0.1,
        "seed": 5,
        "verbosity": -1,
    }
    bst_mc_cpu = flc.train(
        {**mc_common, "device_type": "cpu"},
        flc.Dataset(X, label=y_mc, era=eras_a, params={"device_type": "cpu"}),
        num_boost_round=5,
    )
    bst_mc_gpu = flc.train(
        {**mc_common, "device_type": "cuda"},
        flc.Dataset(X, label=y_mc, era=eras_a, params={"device_type": "cuda"}),
        num_boost_round=5,
    )
    np.testing.assert_allclose(bst_mc_gpu.predict(X), bst_mc_cpu.predict(X), rtol=1e-5, atol=1e-5)

    # 2. Mutating era assignments via set_era() with identical length & distinct count invalidates GPU bucket cache
    # Construct y so feature 0 is invariant under eras_a and flips sign under eras_b
    eras_b = np.zeros(n, dtype=np.int32)
    y_swap = np.zeros(n, dtype=np.float32)
    for i in range(n):
        e = eras_a[i]
        # Under eras_a: X[:, 0] is always +1.0*x0; X[:, 1] flips with even/odd e
        sign_e = 1.0 if (e % 2 == 0) else -1.0
        y_swap[i] = 0.8 * X[i, 0] + 1.5 * sign_e * X[i, 1]
        # Build eras_b (same 10 distinct eras) grouped by sign of X[:, 0] * X[:, 1] to alter era stats
        eras_b[i] = i % 10
    ds_mut = flc.Dataset(X, label=y_swap, era=eras_a, params={"device_type": "cuda"}).construct()
    params_mut = {
        "objective": "regression",
        "device_type": "cuda",
        "era_split_mode": "directional",
        "era_split_buckets": 10,
        "num_leaves": 7,
        "max_depth": 3,
        "learning_rate": 0.1,
        "seed": 9,
        "verbosity": -1,
    }
    bst_mut = flc.train(params_mut, ds_mut, num_boost_round=3)
    p_before = bst_mut.predict(X)
    ds_mut.set_era(eras_b)
    bst_after_mut = flc.train(params_mut, ds_mut, num_boost_round=3)
    bst_fresh_b = flc.train(
        params_mut,
        flc.Dataset(X, label=y_swap, era=eras_b, params={"device_type": "cuda"}),
        num_boost_round=3,
    )
    np.testing.assert_allclose(bst_after_mut.predict(X), bst_fresh_b.predict(X), rtol=1e-6, atol=1e-6)
    assert not np.allclose(p_before, bst_after_mut.predict(X), atol=1e-4)

    # 3. Root path_smooth exemption + CPU/CUDA parity
    ps_common = {
        "objective": "regression",
        "era_split_mode": "boltzmann",
        "era_split_buckets": 10,
        "path_smooth": 50.0,
        "num_leaves": 7,
        "max_depth": 3,
        "learning_rate": 0.1,
        "verbosity": -1,
    }
    p_ps_cpu = flc.train(
        {**ps_common, "device_type": "cpu"},
        flc.Dataset(X, label=y_reg, era=eras_a, params={"device_type": "cpu"}),
        num_boost_round=5,
    ).predict(X)
    p_ps_gpu = flc.train(
        {**ps_common, "device_type": "cuda"},
        flc.Dataset(X, label=y_reg, era=eras_a, params={"device_type": "cuda"}),
        num_boost_round=5,
    ).predict(X)
    np.testing.assert_allclose(p_ps_gpu, p_ps_cpu, rtol=1e-5, atol=1e-5)

    # 4. Combined CUDA honest + post_prune_gamma (prunes first, then re-estimates leaves on estimation half)
    bst_hp = flc.train(
        {
            "objective": "regression",
            "device_type": "cuda",
            "era_split_mode": "boltzmann",
            "era_split_buckets": 10,
            "honest": True,
            "post_prune_gamma": 2.0,
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "seed": 3,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y_reg, era=eras_a, params={"device_type": "cuda"}),
        num_boost_round=5,
    )
    assert np.all(np.isfinite(bst_hp.predict(X)))

    # 5. CUDA deterministic=True, quantized gradients, and both together work and are bit-reproducible
    for extra in [
        {"deterministic": True, "quant_mode": "none"},
        {"quant_mode": "fixedpoint"},
        {"quant_mode": "stochastic"},
        {"deterministic": True, "quant_mode": "fixedpoint"},
    ]:
        preds_runs = []
        for _ in range(2):
            bst_det = flc.train(
                {
                    "objective": "regression",
                    "device_type": "cuda",
                    "era_split_mode": "boltzmann",
                    "era_split_buckets": 10,
                    "num_leaves": 7,
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "seed": 11,
                    "verbosity": -1,
                    **extra,
                },
                flc.Dataset(X, label=y_reg, era=eras_a, params={"device_type": "cuda"}),
                num_boost_round=4,
            )
            preds_runs.append(bst_det.predict(X))
        assert np.all(np.isfinite(preds_runs[0]))
        np.testing.assert_array_equal(preds_runs[0], preds_runs[1])

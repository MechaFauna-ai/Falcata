# coding: utf-8
"""Tests for QuickScorer, v-QuickScorer (AVX2), and RapidScorer lossless compressors."""

from typing import Any

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import QuickScorerModel, available_compressors


def test_quickscorer_variants_registered() -> None:
    avail = available_compressors()
    assert "quickscorer" in avail
    assert "v-quickscorer" in avail
    assert "rapidscorer" in avail


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quickscorer_exact_parity_gbdt_and_wide_trees(variant: str, dtype: Any) -> None:
    X, y = make_classification(n_samples=1500, n_features=16, n_informative=12, random_state=42)
    X = X.astype(dtype)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train deep trees with >64 leaves to exercise both single-word and wide multi-word bitvectors.
    bst = flc.train(
        {
            "objective": "binary",
            "max_depth": 8,
            "num_leaves": 127,
            "learning_rate": 0.08,
            "min_data_in_leaf": 5,
            "verbosity": -1,
            "seed": 42,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=30,
    )

    qs = bst.compress(variant)
    assert isinstance(qs, QuickScorerModel)
    assert qs.stats.extra["num_wide_trees"] > 0
    if variant == "rapidscorer":
        assert qs.stats.extra["threshold_dedup_ratio"] >= 1.0

    np.testing.assert_allclose(qs.predict(X_te, num_threads=1), bst.predict(X_te, num_threads=1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(qs.predict(X_te, num_threads=4), bst.predict(X_te, num_threads=4), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        qs.predict(X_te, raw_score=True, num_threads=4),
        bst.predict(X_te, raw_score=True, num_threads=4),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
def test_quickscorer_rf_average_output_and_nans(variant: str) -> None:
    rng = np.random.default_rng(17)
    X, y = make_regression(n_samples=600, n_features=10, n_informative=8, random_state=17)
    X = X.astype(np.float32)
    X[rng.random(X.shape) < 0.15] = np.nan
    y = y.astype(np.float32)

    rf = flc.train(
        {
            "boosting": "rf",
            "objective": "regression",
            "max_depth": 5,
            "num_leaves": 31,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.7,
            "verbosity": -1,
            "seed": 17,
        },
        flc.Dataset(X, label=y),
        num_boost_round=25,
    )

    qs = rf.compress(variant)
    np.testing.assert_allclose(qs.predict(X), rf.predict(X), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(qs.predict(X, raw_score=True), rf.predict(X, raw_score=True), rtol=1e-9, atol=1e-9)


def test_quickscorer_train_diverse_ensemble_and_sklearn() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    params = {
        "objective": "binary",
        "max_depth": 5,
        "num_leaves": 31,
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
        "num_threads": 2,
    }
    dtrain = flc.Dataset(X_tr, label=y_tr)
    bst = flc.train(params, dtrain, num_boost_round=40, compression=None)
    comp = flc.train(params, dtrain, num_boost_round=40, compression="rapidscorer")
    np.testing.assert_allclose(comp.predict(X_te), bst.predict(X_te), rtol=1e-9, atol=1e-9)

    specs = [
        flc.ModelSpec(
            name="gbdt_s",
            params={"boosting": "gbdt", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.1},
            num_boost_round=20,
            early_stopping_rounds=0,
        ),
        flc.ModelSpec(
            name="rf_s",
            params={
                "boosting": "rf",
                "max_depth": 5,
                "num_leaves": 31,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
                "rf_breiman_leaves": True,
            },
            num_boost_round=20,
            early_stopping_rounds=0,
        ),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        selector="nn_logistic",
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)
    orig = ens.predict(X_te)
    rs = ens.compress("rapidscorer")
    np.testing.assert_allclose(rs.predict(X_te), orig, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens.predict(X_te), orig, rtol=1e-9, atol=1e-9)

    clf = flc.FalcataClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=25,
        verbosity=-1,
        random_state=42,
        compression="v-quickscorer",
    ).fit(X_tr, y_tr.astype(int))
    np.testing.assert_allclose(clf.predict_proba(X_te)[:, 1], clf.booster_.predict(X_te), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_quickscorer_adaptive_tiling_block_parallel_and_wide_chunks(variant: str, zero_as_missing: bool) -> None:
    """Exercise block-parallel tiny batches, 8-row aligned AVX2 super-tiles, scalar tails,
    and wide 128/256-tree chunking across edge batch sizes and thread counts (#1028)."""
    rng = np.random.default_rng(1028 if not zero_as_missing else 2028)
    n_train, n_test, n_features = 800, 300, 60
    X_tr = rng.standard_normal((n_train, n_features)).astype(np.float32)
    X_te = rng.standard_normal((n_test, n_features)).astype(np.float32)
    X_tr[rng.random(X_tr.shape) < 0.05] = np.nan
    X_te[rng.random(X_te.shape) < 0.05] = np.nan
    if zero_as_missing:
        X_tr[rng.random(X_tr.shape) < 0.1] = 0.0
        X_te[rng.random(X_te.shape) < 0.1] = 0.0
        # Include hostile edge values near kZeroThreshold, -0.0, +/-inf
        X_te[0, 0] = -0.0
        X_te[1, 0] = 1e-36
        X_te[2, 0] = -1e-36
        X_te[3, 0] = np.inf
        X_te[4, 0] = -np.inf
    y_tr = (np.nan_to_num(X_tr[:, 0]) - 0.5 * np.nan_to_num(X_tr[:, 1]) + 0.2 * rng.standard_normal(n_train)).astype(
        np.float32
    )

    # 1100 single-word trees on 60 features -> exercises 256-tree L2 chunking + L1 active-feature transpose
    base_bst = flc.train(
        {
            "objective": "regression",
            "max_depth": 5,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "zero_as_missing": zero_as_missing,
            "verbosity": -1,
            "num_threads": 4,
            "seed": 1028,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=110,
    )
    merged = flc.merge_boosters([base_bst] * 10, weights=[0.1] * 10)
    assert merged.num_trees() == 1100

    qs = merged.compress(variant)
    ref_f32 = merged.predict(X_te, device="cpu", num_threads=4)
    ref_f64 = merged.predict(X_te.astype(np.float64), device="cpu", num_threads=4)

    for n in (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 100, 255, 256, 300):
        for nt in (1, 2, 4, 8):
            pred32 = qs.predict(X_te[:n], num_threads=nt)
            np.testing.assert_allclose(pred32, ref_f32[:n], rtol=1e-11, atol=1e-11)
        pred64 = qs.predict(X_te[:n].astype(np.float64), num_threads=4)
        np.testing.assert_allclose(pred64, ref_f64[:n], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize(("use_missing", "zero_as_missing"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
def test_quickscorer_zero_threshold_sanitization_parity(use_missing: bool, zero_as_missing: bool, variant: str) -> None:
    """Exact parity with PrepareDenseRow |x| <= kZeroThreshold sanitization across missing modes."""
    rng = np.random.default_rng(20261223)
    X_tr = rng.standard_normal((500, 120)).astype(np.float32)
    X_tr[rng.random(X_tr.shape) < 0.15] = 0.0
    if use_missing:
        X_tr[rng.random(X_tr.shape) < 0.08] = np.nan
    y_tr = (np.nan_to_num(X_tr[:, 0]) - 0.5 * np.nan_to_num(X_tr[:, 1]) + 0.2 * rng.standard_normal(500)).astype(
        np.float32
    )
    bst = flc.train(
        {
            "objective": "regression",
            "max_depth": 6,
            "num_leaves": 64,
            "learning_rate": 0.08,
            "feature_fraction": 0.8,
            "use_missing": use_missing,
            "zero_as_missing": zero_as_missing,
            "verbosity": -1,
            "num_threads": 4,
            "seed": 1000,
        },
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=60,
    )

    specials = np.array(
        [0.0, -0.0, np.nan, np.inf, -np.inf, 1e-35, -1e-35, 1e-36, -1e-36, 1e-34, -1e-34], dtype=np.float32
    )
    X_te = rng.standard_normal((65, 120)).astype(np.float32)
    smask = rng.random(X_te.shape) < 0.15
    X_te[smask] = rng.choice(specials, size=int(smask.sum()))

    qs = bst.compress(variant)
    ref32 = bst.predict(X_te, device="cpu", num_threads=4)
    ref64 = bst.predict(X_te.astype(np.float64), device="cpu", num_threads=4)
    for nt in (1, 4):
        np.testing.assert_allclose(qs.predict(X_te, num_threads=nt), ref32, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(qs.predict(X_te.astype(np.float64), num_threads=4), ref64, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
@pytest.mark.parametrize("order_case", ["cancel_then_one", "one_swallowed_then_cancel"])
def test_quickscorer_block_parallel_exact_tree_order_cancellation(variant: str, order_case: str) -> None:
    """Block-parallel QuickScorer must match native/1T bit-for-bit under catastrophic cancellation."""
    n_trees = 1024
    # Build a synthetic 1024-stump Falcata text model where every row takes leaf 0 (x[0] <= 0.0).
    # Tree 0 has +1e16; depending on order_case either tree 512=-1e16 and tree 576=+1.0 (sum=1.0),
    # or tree 1=+1.0 and tree 512=-1e16 (sum=0.0 because 1e16+1.0==1e16 in float64).
    lines = [
        "tree",
        "version=v4",
        "num_class=1",
        "num_tree_per_iteration=1",
        "label_index=0",
        "max_feature_idx=0",
        "objective=regression",
        "feature_names=f0",
        "feature_infos=[0:1]",
        "",
    ]
    for t in range(n_trees):
        v0 = 0.0
        if order_case == "cancel_then_one":
            if t == 0:
                v0 = 1e16
            elif t == 512:
                v0 = -1e16
            elif t == 576:
                v0 = 1.0
        else:
            if t == 0:
                v0 = 1e16
            elif t == 1:
                v0 = 1.0
            elif t == 512:
                v0 = -1e16
        lines.extend(
            [
                f"Tree={t}",
                "num_leaves=2",
                "num_cat=0",
                "split_feature=0",
                "split_gain=1",
                "threshold=0.5",
                "decision_type=2",
                "left_child=-1",
                "right_child=-2",
                f"leaf_value={v0:.17g} 0",
                "leaf_weight=1 1",
                "leaf_count=1 1",
                "internal_value=0",
                "internal_weight=2",
                "internal_count=2",
                "is_linear=0",
                "shrinkage=1",
                "",
            ]
        )
    bst = flc.Booster(model_str="\n".join(lines))
    qs = bst.compress(variant)
    expected_val = 1.0 if order_case == "cancel_then_one" else 0.0
    X = np.zeros((64, 1), dtype=np.float32)

    for n in (1, 7, 8, 9, 16, 64):
        ref = bst.predict(X[:n], device="cpu", num_threads=1)
        np.testing.assert_array_equal(ref, np.full(n, expected_val, dtype=np.float64))
        for nt in (1, 2, 4, 8, 16):
            pred = qs.predict(X[:n], num_threads=nt)
            np.testing.assert_array_equal(pred, ref)


@pytest.mark.parametrize("variant", ["quickscorer", "v-quickscorer", "rapidscorer"])
def test_quickscorer_constant_tree_accumulation_order_and_explicit_block_size(variant: str) -> None:
    """Constant (1-leaf) trees preserve original tree order under cancellation; explicit block_size=64 is honored."""
    # Two stumps (+1e16, -1e16) followed by a constant 1-leaf tree (+1.0): exact sum is 1.0, not 0.0.
    model_str = "\n".join(
        [
            "tree",
            "version=v4",
            "num_class=1",
            "num_tree_per_iteration=1",
            "label_index=0",
            "max_feature_idx=0",
            "objective=regression",
            "feature_names=f0",
            "feature_infos=[0:1]",
            "",
            "Tree=0",
            "num_leaves=2",
            "num_cat=0",
            "split_feature=0",
            "split_gain=1",
            "threshold=0.5",
            "decision_type=2",
            "left_child=-1",
            "right_child=-2",
            "leaf_value=1e+16 0",
            "leaf_weight=1 1",
            "leaf_count=1 1",
            "internal_value=0",
            "internal_weight=2",
            "internal_count=2",
            "is_linear=0",
            "shrinkage=1",
            "",
            "Tree=1",
            "num_leaves=2",
            "num_cat=0",
            "split_feature=0",
            "split_gain=1",
            "threshold=0.5",
            "decision_type=2",
            "left_child=-1",
            "right_child=-2",
            "leaf_value=-1e+16 0",
            "leaf_weight=1 1",
            "leaf_count=1 1",
            "internal_value=0",
            "internal_weight=2",
            "internal_count=2",
            "is_linear=0",
            "shrinkage=1",
            "",
            "Tree=2",
            "num_leaves=1",
            "num_cat=0",
            "leaf_value=1",
            "is_linear=0",
            "shrinkage=1",
            "",
        ]
    )
    bst = flc.Booster(model_str=model_str)
    qs = bst.compress(variant)
    X32 = np.zeros((16, 1), dtype=np.float32)
    X64 = np.zeros((16, 1), dtype=np.float64)
    ref32 = bst.predict(X32, device="cpu", num_threads=1)
    ref64 = bst.predict(X64, device="cpu", num_threads=1)
    np.testing.assert_array_equal(ref32, np.ones(16, dtype=np.float64))
    np.testing.assert_array_equal(qs.predict(X32, num_threads=1), ref32)
    np.testing.assert_array_equal(qs.predict(X32, num_threads=4), ref32)
    np.testing.assert_array_equal(qs.predict(X64, num_threads=1), ref64)

    # Explicit block_size=64 on a >=1024-tree, >=48-feature forest must keep 64-tree blocks,
    # whereas default (auto) widens to 256-tree blocks.
    rng = np.random.default_rng(10280)
    Xw = rng.standard_normal((400, 60)).astype(np.float32)
    yw = (Xw[:, 0] - 0.3 * Xw[:, 1] + 0.1 * rng.standard_normal(400)).astype(np.float32)
    base = flc.train(
        {
            "objective": "regression",
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "verbosity": -1,
            "num_threads": 4,
            "seed": 10280,
        },
        flc.Dataset(Xw, label=yw),
        num_boost_round=128,
    )
    wide_bst = flc.merge_boosters([base] * 8, weights=[0.125] * 8)
    assert wide_bst.num_trees() == 1024

    qs_auto = wide_bst.compress(variant)
    qs_explicit = wide_bst.compress(variant, block_size=64)
    assert qs_auto.stats.extra["block_size"] == "auto"
    assert qs_auto.stats.extra["num_blocks"] == 4
    assert qs_explicit.stats.extra["block_size"] == 64
    assert qs_explicit.stats.extra["num_blocks"] == 16
    np.testing.assert_array_equal(qs_auto.predict(Xw[:16], num_threads=4), qs_explicit.predict(Xw[:16], num_threads=4))


@pytest.mark.parametrize("variant", ["v-quickscorer", "rapidscorer"])
@pytest.mark.parametrize("missing", ["nan", "zero"])
@pytest.mark.parametrize("data", ["normal", "one-float32-step", "near-zero"])
def test_quickscorer_float64_matches_booster_exactly(variant: str, missing: str, data: str) -> None:
    """float64 rows run on the float32 kernels, also where float32 cannot tell values and thresholds apart (#1149)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 4))
    if data == "one-float32-step":
        X = 1.0 + rng.integers(0, 400, size=X.shape) * 2.0**-30  # float32 steps are 2**-23 here
    elif data == "near-zero":
        X = X * 1e-35  # around the |x| <= 1e-35 that counts as zero
    y = np.argsort(np.argsort(X[:, 0])) / 1500.0 + rng.normal(size=3000) + (X[:, 1] > np.median(X[:, 1]))
    params = {"objective": "regression", "num_leaves": 31, "min_data_in_leaf": 5, "min_data_in_bin": 1, "verbose": -1}
    params.update({"device_type": "cpu", "num_threads": 2, "zero_as_missing": missing == "zero"})
    X_train = X.copy()
    X_train[rng.random(X.shape) < 0.05] = np.nan
    bst = flc.train(params, flc.Dataset(X_train, label=y), num_boost_round=40)

    # the thresholds themselves and their neighbours, then values float32 cannot hold
    thresholds = bst.trees_to_dataframe()["threshold"].dropna().to_numpy(dtype=np.float64)
    edges = np.concatenate([thresholds, np.nextafter(thresholds, np.inf), np.nextafter(thresholds, -np.inf)])
    special = np.array([np.nan, np.inf, -np.inf, 1e300, -1e300, 3.5e38, 0.0, -0.0, 1e-35, -1e-35, 1e-320, 1e-46])
    X_edges = rng.choice(edges, size=(4000, 4))
    X_special = np.where(rng.random((400, 4)) < 0.3, rng.choice(special, size=(400, 4)), X[:400])
    X_test = np.vstack([X_train, X_edges, X_special])

    compressed = flc.compress(bst, method=variant)
    expected = bst.predict(X_test, device="cpu", num_threads=2)
    for num_threads in (1, 4):
        np.testing.assert_array_equal(compressed.predict(X_test, num_threads=num_threads), expected)
    np.testing.assert_array_equal(compressed.predict(X_test[:13], num_threads=1), expected[:13])

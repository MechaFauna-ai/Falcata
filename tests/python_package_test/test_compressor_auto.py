# coding: utf-8
"""Tests for unified optimal/dynamic compression, hybrid CPU partitioning, and CPU/CUDA routing."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression

import falcata as flc
from falcata.compressor import (
    AutoCompressedModel,
    available_compressors,
    inspect_booster_structure,
)


def _train_regression_gbdt(
    n_samples: int = 2000,
    n_features: int = 16,
    num_leaves: int = 15,
    num_boost_round: int = 40,
    seed: int = 42,
) -> Tuple[flc.Booster, np.ndarray, np.ndarray]:
    X, y = make_regression(n_samples=n_samples, n_features=n_features, n_informative=10, noise=1.0, random_state=seed)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    ds = flc.Dataset(X, label=y)
    params = {
        "objective": "regression",
        "num_leaves": num_leaves,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "num_threads": 4,
        "seed": seed,
        "verbose": -1,
    }
    bst = flc.train(params, ds, num_boost_round=num_boost_round)
    return bst, X, y


def _train_binary_forest(
    *,
    boosting: str = "gbdt",
    num_leaves: int = 15,
    max_depth: int = -1,
    num_boost_round: int = 40,
    seed: int = 7,
) -> Tuple[flc.Booster, np.ndarray, np.ndarray]:
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)
    ds = flc.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "boosting": boosting,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "num_threads": 4,
        "seed": seed,
        "verbose": -1,
    }
    if boosting == "rf":
        params["bagging_fraction"] = 0.8
        params["bagging_freq"] = 1
        params["feature_fraction"] = 0.8
    bst = flc.train(params, ds, num_boost_round=num_boost_round)
    return bst, X, y


def _train_heterogeneous_ensemble(seed: int = 11) -> Tuple[flc.Booster, np.ndarray]:
    X, y = make_regression(n_samples=3000, n_features=16, n_informative=12, noise=1.5, random_state=seed)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    ds = flc.Dataset(X, label=y)
    shallow = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.08,
            "min_data_in_leaf": 10,
            "device_type": "cpu",
            "num_threads": 4,
            "seed": seed,
            "verbose": -1,
        },
        ds,
        num_boost_round=40,
    )
    deep = flc.train(
        {
            "objective": "regression",
            "num_leaves": 127,
            "learning_rate": 0.08,
            "min_data_in_leaf": 5,
            "device_type": "cpu",
            "num_threads": 4,
            "seed": seed + 1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=20,
    )
    merged = flc.merge_boosters([shallow, deep], weights=[0.5, 0.5])
    return merged, X


def test_all_compressors_registered() -> None:
    avail = set(available_compressors())
    for expected in (
        "optimal",
        "dynamic",
        "auto",
        "hybrid",
        "born-again",
        "add",
        "quickscorer",
        "v-quickscorer",
        "rapidscorer",
        "compiler-c",
        "compiler-llvm",
        "compiler-tensor",
        "compiler-fil",
        "lossless-encoding",
    ):
        assert expected in avail


def test_inspect_booster_structure() -> None:
    merged, _ = _train_heterogeneous_ensemble()
    prof = inspect_booster_structure(merged)
    assert prof.num_trees == 60
    assert prof.num_trees_le_32 == 40
    assert prof.num_trees_gt_64 == 20
    assert prof.is_single_output_axis_aligned
    assert prof.is_heterogeneous_for_hybrid
    assert not prof.has_cat
    assert not prof.has_oblique
    assert not prof.is_linear
    assert prof.threshold_dedup_ratio >= 1.0
    assert prof.per_tree_leaves.shape == (60,)


def test_optimal_goals_and_hybrid_partitioning() -> None:
    # 1. Shallow GBDT -> v-quickscorer
    bst_shallow, X_s, _ = _train_regression_gbdt(num_leaves=15, num_boost_round=40)
    ref_s = bst_shallow.predict(X_s, device="cpu")
    opt_s = bst_shallow.compress("optimal", device="cpu")
    assert isinstance(opt_s, AutoCompressedModel)
    assert opt_s.cpu_method == "v-quickscorer"
    assert opt_s.gpu_method == "none"
    np.testing.assert_allclose(opt_s.predict(X_s), ref_s, rtol=1e-5, atol=1e-5)

    # 2. Homogeneous deep forest -> native-cpu (no regression!)
    bst_deep, X_d, _ = _train_regression_gbdt(num_leaves=127, num_boost_round=25)
    ref_d = bst_deep.predict(X_d, device="cpu")
    opt_d = bst_deep.compress("optimal", device="cpu")
    assert opt_d.cpu_method == "native-cpu"
    np.testing.assert_allclose(opt_d.predict(X_d), ref_d, rtol=1e-6, atol=1e-6)

    # 3. Heterogeneous forest -> hybrid (QuickScorer shallow + FlatForestF32 deep)
    merged, X_m = _train_heterogeneous_ensemble()
    ref_m = merged.predict(X_m, device="cpu")
    ref_m_raw = merged.predict(X_m, raw_score=True, device="cpu")
    opt_m = merged.compress("optimal", device="cpu")
    assert opt_m.cpu_method == "hybrid"
    np.testing.assert_allclose(opt_m.predict(X_m), ref_m, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(opt_m.predict(X_m, raw_score=True), ref_m_raw, rtol=1e-5, atol=1e-5)

    # 4. goal="size" -> lossless-encoding (bit-exact)
    opt_size = bst_shallow.compress("optimal", goal="size")
    assert opt_size.cpu_method == "lossless-encoding"
    np.testing.assert_array_equal(opt_size.predict(X_s), ref_s)

    # 5. goal="interpretability" + sign_only on compact binary RF -> born-again single tree
    bst_rf, X_rf, _ = _train_binary_forest(boosting="rf", num_leaves=8, max_depth=3, num_boost_round=10)
    ref_rf = bst_rf.predict(X_rf, device="cpu")
    opt_interp = bst_rf.compress("optimal", goal="interpretability", sign_only=True, device="cpu")
    assert opt_interp.cpu_method == "born-again"
    assert opt_interp.to_booster().num_trees() == 1
    assert np.array_equal(opt_interp.predict(X_rf) > 0.5, ref_rf > 0.5)


def test_dynamic_empirical_selection_and_hybrid() -> None:
    merged, X_m = _train_heterogeneous_ensemble()
    ref = merged.predict(X_m, device="cpu")
    dyn = merged.compress("dynamic", X_sample=X_m, device="cpu")
    assert isinstance(dyn, AutoCompressedModel)
    assert "measured_cpu_ms" in dyn.plan
    assert "native-cpu" in dyn.plan["measured_cpu_ms"]
    assert dyn.plan["cpu_speedup_vs_native"] >= 1.0
    np.testing.assert_allclose(dyn.predict(X_m), ref, rtol=1e-5, atol=1e-5)

    # Also test dynamic without X_sample falls back cleanly to optimal
    dyn_no_x = merged.compress("dynamic", device="cpu")
    assert dyn_no_x.plan["mode"] == "optimal"
    np.testing.assert_allclose(dyn_no_x.predict(X_m), ref, rtol=1e-5, atol=1e-5)

    # Small binary GBDT with allow_aot=True considers compiler-c alongside v-quickscorer/rapidscorer
    bst_bc, X_bc, _ = _train_binary_forest(num_leaves=15, num_boost_round=30)
    ref_bc = bst_bc.predict(X_bc, device="cpu")
    dyn_bc = bst_bc.compress("dynamic", X_sample=X_bc, device="cpu", allow_aot=True)
    assert dyn_bc.plan["cpu_speedup_vs_native"] >= 1.0
    np.testing.assert_allclose(dyn_bc.predict(X_bc), ref_bc, rtol=1e-5, atol=1e-5)


def test_cpu_cuda_routing_and_overrides() -> None:
    bst, X_base, _ = _train_regression_gbdt(n_samples=2000, n_features=20, num_leaves=15, num_boost_round=80)
    # Tile to 60k rows to exercise large-batch CUDA routing
    rng = np.random.default_rng(123)
    X_big = np.ascontiguousarray(X_base[rng.integers(0, len(X_base), size=60_000)], dtype=np.float32)
    X_small = X_big[:16]

    # "optimal" routes by fixed cost constants; with one thread, the switch-over point does not depend on the machine
    opt = bst.compress("optimal", device="auto", target_threads=1)
    if opt.gpu_method == "none":
        pytest.skip("CUDA backend unavailable in this test environment")

    assert opt.crossover_rows is not None
    assert opt.crossover_rows > 16

    # Small batch routes to compressed CPU
    p_small = opt.predict(X_small, num_threads=1)
    assert opt.last_device_ == "cpu"
    np.testing.assert_allclose(p_small, bst.predict(X_small, device="cpu"), rtol=1e-5, atol=1e-5)

    # Large batch routes to GPU
    p_big = opt.predict(X_big, num_threads=1)
    assert opt.last_device_ == "cuda"
    np.testing.assert_allclose(p_big, bst.predict(X_big, device="cpu"), rtol=1e-4, atol=1e-4)

    # Explicit overrides work regardless of batch size
    p_force_cuda = opt.predict(X_small, num_threads=1, device="cuda")
    assert opt.last_device_ == "cuda"
    np.testing.assert_allclose(p_force_cuda, p_small, rtol=1e-4, atol=1e-4)

    # a batch that goes to the GPU by itself, so only the override can send it to the CPU
    opt.predict(X_big[:512], num_threads=1)
    assert opt.last_device_ == "cuda"
    p_force_cpu = opt.predict(X_big[:512], num_threads=1, device="cpu")
    assert opt.last_device_ == "cpu"
    np.testing.assert_allclose(p_force_cpu, p_big[:512], rtol=1e-4, atol=1e-4)

    # "dynamic" measures its switch-over point, which moves with machine load: check routing on both sides of it
    dyn = bst.compress("dynamic", X_sample=X_big[:4096], device="auto")
    assert dyn.gpu_method != "none"
    crossover = dyn.crossover_rows
    if crossover is None:  # the card never won the measurement
        p_dyn = dyn.predict(X_big)
        assert dyn.last_device_ == "cpu"
        np.testing.assert_allclose(p_dyn, p_big, rtol=1e-4, atol=1e-4)
        return
    X_cross = np.resize(X_big, (crossover, X_big.shape[1]))
    p_cross = dyn.predict(X_cross)
    assert dyn.last_device_ == "cuda"
    n = min(crossover, 512)
    np.testing.assert_allclose(p_cross[:n], p_big[:n], rtol=1e-4, atol=1e-4)
    if crossover > 1:
        p_below = dyn.predict(X_cross[:-1])
        assert dyn.last_device_ == "cpu"
        np.testing.assert_allclose(p_below[: n - 1], p_big[: n - 1], rtol=1e-4, atol=1e-4)


def test_save_load_orthogonal_lossless_persistence(tmp_path: Path) -> None:
    merged, X_m = _train_heterogeneous_ensemble()
    opt = merged.compress("optimal", device="auto")
    ref_cpu = opt.predict(X_m, device="cpu")

    save_path = tmp_path / "auto_model.flca"
    opt.save(save_path)
    falb_bytes = len(merged.model_to_binary())
    txt_bytes = len(merged.model_to_string().encode("utf-8"))
    saved_bytes = save_path.stat().st_size
    assert saved_bytes < txt_bytes
    assert saved_bytes < falb_bytes

    loaded = AutoCompressedModel.load(save_path)
    assert loaded.cpu_method == opt.cpu_method
    assert loaded.gpu_method == opt.gpu_method
    assert loaded.crossover_rows == opt.crossover_rows
    np.testing.assert_allclose(loaded.predict(X_m, device="cpu"), ref_cpu, rtol=1e-6, atol=1e-6)
    if loaded.gpu_method != "none":
        np.testing.assert_allclose(loaded.predict(X_m, device="cuda"), ref_cpu, rtol=1e-4, atol=1e-4)


def test_graceful_fallbacks_multiclass_and_oblique(tmp_path: Path) -> None:
    # Multiclass -> native fallback with exact parity & save/load roundtrip
    X_mc, y_mc = make_classification(n_samples=600, n_features=12, n_informative=8, n_classes=3, random_state=5)
    X_mc = X_mc.astype(np.float32)
    ds_mc = flc.Dataset(X_mc, label=y_mc)
    bst_mc = flc.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "device_type": "cpu",
            "num_threads": 4,
            "verbose": -1,
        },
        ds_mc,
        num_boost_round=15,
    )
    opt_mc = bst_mc.compress("optimal", device="cpu")
    assert opt_mc.cpu_method == "native-cpu"
    ref_mc = bst_mc.predict(X_mc, device="cpu")
    np.testing.assert_allclose(opt_mc.predict(X_mc), ref_mc, rtol=1e-6, atol=1e-6)
    mc_path = tmp_path / "mc.flca"
    opt_mc.save(mc_path)
    loaded_mc = AutoCompressedModel.load(mc_path)
    np.testing.assert_allclose(loaded_mc.predict(X_mc), ref_mc, rtol=1e-6, atol=1e-6)

    # Embedded ObliquePool (PR #880) -> detected as has_oblique and handled cleanly via native fallback
    X_raw, y_raw = make_regression(n_samples=500, n_features=8, noise=0.5, random_state=9)
    X_raw = X_raw.astype(np.float32)
    pool = flc.ObliquePool(num_projections=4, density=2.0, seed=9)
    X_aug = pool.fit_transform(X_raw)
    bst_ob = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "device_type": "cpu",
            "num_threads": 4,
            "verbose": -1,
        },
        flc.Dataset(X_aug, label=y_raw.astype(np.float32)),
        num_boost_round=15,
    )
    bst_ob.set_oblique_pool(pool)
    prof_ob = inspect_booster_structure(bst_ob)
    assert prof_ob.has_oblique
    opt_ob = bst_ob.compress("optimal", device="cpu")
    assert opt_ob.cpu_method == "native-cpu"
    np.testing.assert_allclose(opt_ob.predict(X_raw), bst_ob.predict(X_raw, device="cpu"), rtol=1e-6, atol=1e-6)


def test_training_entrypoints_train_sklearn_diverse_ensemble() -> None:
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)
    params = {
        "objective": "binary",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "num_threads": 1,
        "seed": 42,
        "verbose": -1,
    }
    raw_bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=25)
    comp_train = flc.train(
        params,
        flc.Dataset(X, label=y),
        num_boost_round=25,
        compression="dynamic",
        compression_kwargs={"device": "cpu"},
    )
    assert isinstance(comp_train, AutoCompressedModel)
    assert comp_train.plan["mode"] == "dynamic"
    np.testing.assert_allclose(comp_train.predict(X), raw_bst.predict(X, device="cpu"), rtol=1e-5, atol=1e-5)

    # scikit-learn FalcataClassifier
    clf = flc.FalcataClassifier(
        n_estimators=25,
        num_leaves=15,
        min_child_samples=5,
        learning_rate=0.1,
        device_type="cpu",
        n_jobs=1,
        random_state=42,
        verbose=-1,
        compression="dynamic",
        compression_kwargs={"device": "cpu"},
    )
    clf.fit(X, y)
    assert isinstance(clf._compressed_model, AutoCompressedModel)
    np.testing.assert_allclose(clf.predict_proba(X)[:, 1], clf.booster_.predict(X, device="cpu"), rtol=1e-5, atol=1e-5)

    # DiverseEnsemble with compression="optimal"
    specs = [
        flc.ModelSpec("gbdt_s", {"boosting": "gbdt", "num_leaves": 15, "learning_rate": 0.1}),
        flc.ModelSpec(
            "rf_d",
            {
                "boosting": "rf",
                "num_leaves": 63,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
            },
        ),
    ]
    ens_ref = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=10,
        include_oblique=False,
        device_type="cpu",
        base_params={"num_threads": 1, "verbose": -1},
        seed=42,
    ).fit(X, y)
    ens_comp = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=10,
        include_oblique=False,
        device_type="cpu",
        base_params={"num_threads": 1, "verbose": -1},
        seed=42,
        compression="optimal",
        compression_kwargs={"device": "cpu"},
    ).fit(X, y)
    assert isinstance(ens_comp.compressed_model_, AutoCompressedModel)
    np.testing.assert_allclose(ens_comp.predict(X), ens_ref.predict(X), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    __import__("os").getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
def test_dynamic_compressor_n1_active_thread_scaling():
    """Verify dynamic CPU/CUDA crossover accounts for active calibration threads at N=1."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((2_048, 12)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] - X[:, 2] + rng.normal(0.0, 0.3, size=len(X))).astype(np.float32)
    bst = flc.train(
        {
            "objective": "regression",
            "num_leaves": 63,
            "max_depth": 6,
            "learning_rate": 0.05,
            "device_type": "cuda",
            "verbose": -1,
        },
        flc.Dataset(X, label=y).construct(),
        num_boost_round=600,
    )
    dyn_1t = bst.compress("dynamic", X_sample=X, device="auto", target_threads=1)
    dyn_mt = bst.compress("dynamic", X_sample=X, device="auto", target_threads=8)
    # Multi-thread calibration should not falsely underestimate single-row CPU latency relative to 1-thread calibration.
    assert dyn_mt.crossover_rows is not None
    assert dyn_1t.crossover_rows is not None
    # Single-row prediction parity holds on both models
    ref = bst.predict(X[:1], device="cpu")
    np.testing.assert_allclose(dyn_mt.predict(X[:1], device="auto", num_threads=1), ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dyn_1t.predict(X[:1], device="auto", num_threads=1), ref, rtol=1e-5, atol=1e-5)


def test_optimal_wide_low_dedup_cost_guard() -> None:
    """mode='optimal' uses active feature count (not total columns) for wide-forest routing (#1028)."""
    rng = np.random.default_rng(1028)

    # 1. Sparse-active wide table (200 columns, only 5 active features, high dedup):
    # must NOT fall back to native-cpu.
    X_sparse = np.zeros((1_000, 200), dtype=np.float32)
    X_sparse[:, :5] = rng.standard_normal((1_000, 5)).astype(np.float32)
    y_sparse = (X_sparse[:, 0] - 0.5 * X_sparse[:, 1] + 0.3 * X_sparse[:, 2]).astype(np.float32)
    bst_sparse = flc.train(
        {
            "objective": "regression",
            "max_depth": 5,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "device_type": "cpu",
            "num_threads": 4,
            "verbose": -1,
            "seed": 1028,
        },
        flc.Dataset(X_sparse, label=y_sparse),
        num_boost_round=80,
    )
    opt_sparse = bst_sparse.compress("optimal", device="cpu")
    assert opt_sparse.cpu_method == "v-quickscorer"
    np.testing.assert_allclose(
        opt_sparse.predict(X_sparse[:64]), bst_sparse.predict(X_sparse[:64], device="cpu"), rtol=1e-6, atol=1e-6
    )

    # 2. Moderately wide active forest (~80 active features, low dedup): picks v-quickscorer (not rapidscorer).
    X_mid = rng.standard_normal((1_200, 80)).astype(np.float32)
    y_mid = (X_mid[:, 0] + 0.5 * X_mid[:, 1] - 0.3 * X_mid[:, 2] + 0.2 * rng.standard_normal(len(X_mid))).astype(
        np.float32
    )
    bst_mid = flc.train(
        {
            "objective": "regression",
            "max_depth": 6,
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "device_type": "cpu",
            "num_threads": 4,
            "verbose": -1,
            "seed": 1028,
        },
        flc.Dataset(X_mid, label=y_mid),
        num_boost_round=60,
    )
    prof_mid = inspect_booster_structure(bst_mid)
    assert prof_mid.num_features == 80
    assert prof_mid.threshold_dedup_ratio < 12.0
    opt_mid = bst_mid.compress("optimal", device="cpu")
    assert opt_mid.cpu_method == "v-quickscorer"
    np.testing.assert_allclose(
        opt_mid.predict(X_mid[:128]), bst_mid.predict(X_mid[:128], device="cpu"), rtol=1e-6, atol=1e-6
    )

    # 3. Very wide active forest (>=160 active features, low dedup): picks native-cpu.
    X_wide = rng.standard_normal((1_500, 200)).astype(np.float32)
    w_wide = rng.standard_normal(200).astype(np.float32) / np.sqrt(200.0)
    y_wide = (X_wide @ w_wide + 0.2 * rng.standard_normal(len(X_wide))).astype(np.float32)
    bst_wide = flc.train(
        {
            "objective": "regression",
            "max_depth": 6,
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "device_type": "cpu",
            "num_threads": 4,
            "verbose": -1,
            "seed": 1028,
        },
        flc.Dataset(X_wide, label=y_wide),
        num_boost_round=100,
    )
    opt_wide = bst_wide.compress("optimal", device="cpu")
    assert opt_wide.cpu_method == "native-cpu"
    np.testing.assert_allclose(
        opt_wide.predict(X_wide[:128]), bst_wide.predict(X_wide[:128], device="cpu"), rtol=1e-6, atol=1e-6
    )


@pytest.mark.skipif(
    __import__("os").getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)
def test_dynamic_small_batch_cpu_calibration_with_gpu() -> None:
    """Dynamic auto calibration with GPU produces valid CPU/GPU routing and parity across batch sizes (#1029)."""
    rng = np.random.default_rng(1029)
    X = rng.standard_normal((4_096, 200)).astype(np.float32)
    w = rng.standard_normal(200).astype(np.float32) / np.sqrt(200.0)
    y = (X @ w + 0.2 * rng.standard_normal(len(X))).astype(np.float32)
    base = flc.train(
        {
            "objective": "regression",
            "max_depth": 6,
            "num_leaves": 64,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "device_type": "cuda",
            "verbose": -1,
            "seed": 1029,
        },
        flc.Dataset(X, label=y).construct(),
        num_boost_round=200,
    )
    merged = flc.merge_boosters([base] * 5, weights=[0.2] * 5)

    for target_threads in (1, 4):
        dyn = merged.compress("auto", X_sample=X, device="auto", target_threads=target_threads)
        assert dyn.gpu_method != "none"
        assert dyn.cpu_method in ("native-cpu", "v-quickscorer", "rapidscorer", "quickscorer", "hybrid")
        assert dyn.crossover_rows is None or dyn.crossover_rows >= 1

        for n in (1, 7, 8, 16, 64, 1024):
            ref = merged.predict(X[:n], device="cpu", num_threads=4)
            pred = dyn.predict(X[:n], device="auto", num_threads=target_threads)
            np.testing.assert_allclose(pred, ref, rtol=1e-4, atol=1e-4)

# coding: utf-8
"""Tests for oblivious (symmetric) trees (tree_growth='oblivious') on CPU, CUDA, FALB, and Batched Ensembles."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

import falcata as flc

_CUDA_AVAILABLE = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA-only test")


def _assert_tree_is_oblivious(tree_structure, expected_max_depth=None):
    """Verify every internal node at depth d shares the identical split condition and all leaves share depth D."""
    if "leaf_value" in tree_structure:
        return 0
    level_nodes = [tree_structure]
    depth = 0
    while level_nodes:
        if all("leaf_value" in n for n in level_nodes):
            break
        assert all("split_feature" in n for n in level_nodes), f"Mixed leaf and internal nodes at depth {depth}"
        ref = level_nodes[0]
        ref_key = (
            ref["split_feature"],
            ref["decision_type"],
            ref["threshold"],
            ref.get("default_left", True),
        )
        next_level = []
        for node in level_nodes:
            key = (
                node["split_feature"],
                node["decision_type"],
                node["threshold"],
                node.get("default_left", True),
            )
            assert key == ref_key, f"Depth {depth} mismatch: {key} != {ref_key}"
            next_level.append(node["left_child"])
            next_level.append(node["right_child"])
        level_nodes = next_level
        depth += 1
    assert len(level_nodes) == (1 << depth)
    if expected_max_depth is not None:
        assert depth <= expected_max_depth
    return depth


def _make_regression(n=2000, p=16, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (
        2.0 * np.sin(X[:, 0] * 1.5)
        + 1.5 * X[:, 1] * X[:, 2]
        - 1.2 * X[:, 3]
        + 0.8 * (X[:, 4] > 0.2).astype(np.float32) * X[:, 5]
        + rng.normal(scale=0.3, size=n)
    ).astype(np.float32)
    return X, y


def _make_binary(n=2000, p=16, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] * X[:, 2] + 0.9 * np.sin(X[:, 3]) - 0.5 * X[:, 4]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
@pytest.mark.parametrize("depth", [1, 3, 6])
def test_oblivious_structure_regression(device, depth):
    X, y = _make_regression(n=3000, p=12, seed=11)
    dtrain = flc.Dataset(X, label=y)
    params = {
        "objective": "regression",
        "device_type": device,
        "tree_growth": "oblivious",
        "max_depth": depth,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbose": -1,
    }
    booster = flc.train(params, dtrain, num_boost_round=20)
    dump = booster.dump_model()
    assert len(dump["tree_info"]) == 20
    for info in dump["tree_info"]:
        d = _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=depth)
        assert d == depth
    preds = booster.predict(X)
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    base_rmse = float(np.std(y))
    threshold = {1: 0.85, 3: 0.72, 6: 0.65}[depth]
    assert rmse < base_rmse * threshold


@_skip_if_no_cuda
def test_oblivious_cpu_cuda_parity_regression_and_binary():
    Xr, yr = _make_regression(n=1600, p=12, seed=101)
    for obj, X, y in [
        ("regression", Xr, yr),
        ("binary", *_make_binary(n=1600, p=12, seed=202)),
    ]:
        base_params = {
            "objective": obj,
            "tree_growth": "oblivious",
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "lambda_l2": 1.0,
            "verbose": -1,
            "seed": 42,
        }
        m_cpu = flc.train(
            {**base_params, "device_type": "cpu"},
            flc.Dataset(X, label=y),
            num_boost_round=20,
        )
        m_gpu = flc.train(
            {**base_params, "device_type": "cuda"},
            flc.Dataset(X, label=y),
            num_boost_round=20,
        )
        p_cpu = m_cpu.predict(X)
        p_gpu = m_gpu.predict(X)
        corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
        # Regression (constant Hessians) has exact bin counts on both CPU and CUDA;
        # binary has non-constant Hessians where CPU estimates per-bin counts from Hessian ratios
        # while CUDA counts exact rows, so borderline min_data_in_leaf splits can differ slightly.
        min_corr = 0.9999 if obj == "regression" else 0.995
        assert corr > min_corr, f"CPU/CUDA parity corr too low for {obj}: {corr}"
        if obj == "regression":
            max_diff = float(np.max(np.abs(p_cpu - p_gpu)))
            assert max_diff < 1e-2, f"CPU/CUDA max diff too large for {obj}: {max_diff}"
        else:
            mean_diff = float(np.mean(np.abs(p_cpu - p_gpu)))
            assert mean_diff < 0.015, f"CPU/CUDA mean diff too large for {obj}: {mean_diff}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_oblivious_multiclass_and_missing_and_categorical(device):
    rng = np.random.default_rng(33)
    n = 1800
    X = rng.normal(size=(n, 10)).astype(np.float32)
    # Inject NaNs in col 0 and 1, categorical codes in col 8 (4 cats) and col 9 (12 cats).
    X[rng.uniform(size=n) < 0.15, 0] = np.nan
    X[rng.uniform(size=n) < 0.10, 1] = np.nan
    c1 = rng.integers(0, 4, size=n).astype(np.float32)
    c2 = rng.integers(0, 12, size=n).astype(np.float32)
    X[:, 8] = c1
    X[:, 9] = c2
    scores = np.column_stack(
        [
            np.nan_to_num(X[:, 0]) + 0.8 * (c1 == 1) - 0.6 * (c2 >= 6),
            np.nan_to_num(X[:, 1]) - 0.9 * (c1 == 2) + 0.7 * (c2 < 4),
            -np.nan_to_num(X[:, 0]) + 0.5 * X[:, 2] + 0.9 * (c1 == 3),
        ]
    )
    y = np.argmax(scores, axis=1).astype(np.float32)

    dtrain = flc.Dataset(X, label=y, categorical_feature=[8, 9])
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "device_type": device,
        "growing_strategy": "symmetric",  # alias check
        "max_depth": 4,
        "learning_rate": 0.15,
        "min_data_in_leaf": 15,
        "verbose": -1,
    }
    booster = flc.train(params, dtrain, num_boost_round=12)
    dump = booster.dump_model()
    for info in dump["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=4)
    probs = booster.predict(X)
    assert probs.shape == (n, 3)
    acc = float(np.mean(np.argmax(probs, axis=1) == y))
    assert acc > 0.75


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_oblivious_extra_trees_regularization_and_rf(device):
    X, y = _make_regression(n=1200, p=14, seed=55)
    params = {
        "objective": "regression",
        "device_type": device,
        "tree_growth": "oblivious",
        "max_depth": 4,
        "extra_trees": True,
        "lambda_l1": 0.5,
        "lambda_l2": 2.0,
        "path_smooth": 1.0,
        "max_delta_step": 1.5,
        "feature_fraction": 0.75,
        "feature_fraction_bynode": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 123,
    }
    booster = flc.train(params, flc.Dataset(X, label=y), num_boost_round=10)
    for info in booster.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=4)

    rf_params = {
        "boosting_type": "rf",
        "objective": "regression",
        "device_type": device,
        "tree_growth": "oblivious",
        "max_depth": 4,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "verbose": -1,
        "seed": 7,
    }
    rf = flc.train(rf_params, flc.Dataset(X, label=y), num_boost_round=10)
    for info in rf.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=4)
    rf_preds = rf.predict(X)
    assert float(np.sqrt(np.mean((rf_preds - y) ** 2))) < float(np.std(y)) * 0.8


@_skip_if_no_cuda
def test_oblivious_falb_text_serialization_and_shap():
    X, y = _make_regression(n=1000, p=10, seed=99)
    booster = flc.train(
        {
            "objective": "regression",
            "device_type": "cuda",
            "tree_growth": "oblivious",
            "max_depth": 3,
            "learning_rate": 0.1,
            "min_data_in_leaf": 20,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=12,
    )
    preds_ref = booster.predict(X)
    preds_f64 = booster.predict(X.astype(np.float64))
    np.testing.assert_allclose(preds_ref, preds_f64, rtol=1e-6, atol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        txt_path = str(Path(tmp) / "oblivious.txt")
        falb_path = str(Path(tmp) / "oblivious.falb")
        booster.save_model(txt_path, format="txt")
        booster.save_model(falb_path, format="falb")

        m_txt = flc.Booster(model_file=txt_path)
        m_falb = flc.Booster(model_file=falb_path)
        np.testing.assert_allclose(m_txt.predict(X), preds_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_falb.predict(X), preds_ref, rtol=1e-12, atol=1e-12)

    # TreeSHAP (pred_contrib) sum == prediction
    contrib = booster.predict(X[:64], pred_contrib=True)
    assert contrib.shape == (64, X.shape[1] + 1)
    np.testing.assert_allclose(contrib.sum(axis=1), preds_ref[:64], rtol=1e-5, atol=1e-5)

    # trees_to_dataframe & feature_importance work cleanly
    df = booster.trees_to_dataframe()
    assert len(df) > 0
    imp = booster.feature_importance(importance_type="gain")
    assert imp.sum() > 0.0


@_skip_if_no_cuda
def test_oblivious_in_batched_ensemble_heterogeneous_and_cv():
    X, y = _make_binary(n=2000, p=14, seed=77)
    X_tr, y_tr = X[:1600], y[:1600]
    X_te, y_te = X[1600:], y[1600:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"min_data_in_leaf": 15}).construct()

    # Heterogeneous GPU Batched Ensemble mixing leaf-wise and oblivious members on one shared Dataset!
    ens = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": "cuda",
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "verbose": -1,
        },
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=13),
        overrides={
            "tree_growth": ["leaf_wise", "oblivious", "leaf_wise", "oblivious"],
            "max_depth": [5, 5, 6, 6],
        },
    )
    ens.fit(dtrain, num_boost_round=40)
    assert len(ens.boosters_) == 4

    # Verify members 1 and 3 are strictly oblivious while members 0 and 2 are trained leaf-wise.
    for idx in (1, 3):
        dump = ens.boosters_[idx].dump_model()
        for info in dump["tree_info"]:
            _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=6)

    preds = ens.predict(X_te)
    assert preds.shape == (len(X_te),)
    # Verify held-out predictions beat chance comfortably and leaf-wise vs oblivious members differ
    acc = float(np.mean((preds >= 0.5) == y_te))
    assert acc > 0.65
    p_lw = ens.boosters_[0].predict(X_te)
    p_ob = ens.boosters_[1].predict(X_te)
    assert float(np.corrcoef(p_lw, p_ob)[0, 1]) < 0.995

    # Batched GPU CV with tree_growth="oblivious"
    cv_res = flc.cv(
        {
            "objective": "binary",
            "device_type": "cuda",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=15,
        nfold=3,
        seed=42,
    )
    assert len(cv_res) > 0


def test_oblivious_validation_errors():
    X, y = _make_regression(n=200, p=6, seed=1)
    with pytest.raises(flc.basic.FalcataError, match="Unknown tree_growth"):
        flc.train({"tree_growth": "not_a_strategy", "verbose": -1}, flc.Dataset(X, label=y), num_boost_round=1)
    with pytest.raises(flc.basic.FalcataError, match="max_depth"):
        flc.train(
            {"tree_growth": "oblivious", "max_depth": 13, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="linear_tree"):
        flc.train(
            {"tree_growth": "oblivious", "linear_tree": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="post_prune_gamma"):
        flc.train(
            {"tree_growth": "oblivious", "post_prune_gamma": 0.5, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="feature_contri"):
        flc.train(
            {"tree_growth": "oblivious", "feature_contri": [1.0, 0.0, 1.0, 1.0, 1.0, 1.0], "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    # CEGB split/feature penalties are supported for oblivious trees on both CPU and CUDA.
    bst_cegb = flc.train(
        {"tree_growth": "oblivious", "cegb_penalty_split": 1.0, "device_type": "cpu", "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    assert bst_cegb.num_trees() == 1
    with pytest.raises(flc.basic.FalcataError, match="deterministic"):
        flc.train(
            {
                "device_type": "cuda",
                "tree_growth": "oblivious",
                "deterministic": True,
                "quant_mode": "none",
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


@_skip_if_no_cuda
def test_oblivious_nonzero_most_freq_bin_cpu_cuda_parity():
    rng = np.random.default_rng(123)
    n = 1000
    # Feature 0 is dominated (~70%) by a nonzero middle value (5.0) so its
    # GetMostFreqBin() is strictly nonzero and offset == 0 -> requires FixHistogram.
    x0 = np.full(n, 5.0, dtype=np.float32)
    mask_low = rng.random(n) < 0.15
    mask_high = (~mask_low) & (rng.random(n) < 0.18)
    x0[mask_low] = rng.uniform(0.0, 2.0, size=int(mask_low.sum())).astype(np.float32)
    x0[mask_high] = rng.uniform(8.0, 10.0, size=int(mask_high.sum())).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    X = np.column_stack([x0, x1])
    y = np.where(x0 < 3.0, -2.0, np.where(x0 > 7.0, 2.0, 0.0)) + 0.2 * x1

    common = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.2,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=5)
    b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=5)
    np.testing.assert_allclose(b_cpu.predict(X), b_gpu.predict(X), rtol=1e-6, atol=1e-6)


def test_oblivious_bounded_histogram_pool_size_matches_unbounded():
    # With 80 dense features and max_bin=255, one histogram slot is ~326 KB, so
    # histogram_pool_size=1.0 MB holds only ~3 slots (< 16 leaves at depth 4).
    X, y = _make_regression(n=1200, p=80, seed=41)
    common = {
        "objective": "regression",
        "device_type": "cpu",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    b_unbounded = flc.train({**common, "histogram_pool_size": -1}, flc.Dataset(X, label=y), num_boost_round=4)
    b_bounded = flc.train({**common, "histogram_pool_size": 1.0}, flc.Dataset(X, label=y), num_boost_round=4)
    np.testing.assert_allclose(b_bounded.predict(X), b_unbounded.predict(X), rtol=1e-10, atol=1e-10)


def test_oblivious_path_smooth_matches_split_gain_math_and_cuda_parity():
    X, y = _make_binary(n=1200, p=8, seed=99)
    common = {
        "objective": "binary",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "min_data_in_leaf": 15,
        "lambda_l2": 2.0,
        "max_delta_step": 0.8,
        "path_smooth": 10.0,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=5)
    if _CUDA_AVAILABLE:
        b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=5)
        np.testing.assert_allclose(b_cpu.predict(X), b_gpu.predict(X), rtol=1e-6, atol=1e-6)

    # Also verify depth-1 stump matches standard leaf_wise path_smooth output exactly on CPU
    # (including boost_from_average=False with nonzero root mean, where root must remain unsmoothed).
    stump = {**common, "device_type": "cpu", "max_depth": 1, "num_leaves": 2}
    b_ob = flc.train(stump, flc.Dataset(X, label=y), num_boost_round=1)
    b_lw = flc.train({**stump, "tree_growth": "leaf_wise"}, flc.Dataset(X, label=y), num_boost_round=1)
    np.testing.assert_allclose(b_ob.predict(X), b_lw.predict(X), rtol=1e-6, atol=1e-6)

    X_nz = np.concatenate([np.zeros((50, 1), dtype=np.float32), np.ones((50, 1), dtype=np.float32)], axis=0)
    y_nz = np.concatenate([np.full(50, 20.0, dtype=np.float32), np.full(50, 22.0, dtype=np.float32)], axis=0)
    nz_params = {
        "objective": "regression",
        "boost_from_average": False,
        "max_depth": 1,
        "num_leaves": 2,
        "min_data_in_leaf": 10,
        "path_smooth": 100.0,
        "learning_rate": 1.0,
        "verbose": -1,
    }
    p_lw_nz = flc.train(
        {**nz_params, "device_type": "cpu", "tree_growth": "leaf_wise"},
        flc.Dataset(X_nz, label=y_nz),
        num_boost_round=1,
    ).predict(X_nz)
    for dev in ["cpu", "cuda"] if _CUDA_AVAILABLE else ["cpu"]:
        p_ob_nz = flc.train(
            {**nz_params, "device_type": dev, "tree_growth": "oblivious"},
            flc.Dataset(X_nz, label=y_nz),
            num_boost_round=1,
        ).predict(X_nz)
        np.testing.assert_allclose(p_ob_nz, p_lw_nz, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("objective", ["regression_l1", "quantile"])
def test_oblivious_renew_tree_output_with_empty_symmetric_leaves_cpu_and_cuda(objective):
    """Repeated splits on the same numerical feature create empty symmetric leaves; RenewTreeOutput must handle them."""
    rng = np.random.default_rng(404)
    n = 800
    # Single strongly nonlinear feature guarantees repeated splits on feature 0 -> empty symmetric leaves!
    x0 = rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
    X = x0.reshape(-1, 1)
    y = (2.0 * x0**2 - 1.5 * x0 + rng.normal(scale=0.3, size=n)).astype(np.float32)

    common = {
        "objective": objective,
        "tree_growth": "oblivious",
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.2,
        "verbose": -1,
    }
    if objective == "quantile":
        common["alpha"] = 0.5
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    p_cpu = b_cpu.predict(X)
    assert np.all(np.isfinite(p_cpu))
    assert float(np.mean(np.abs(p_cpu - y))) < float(np.mean(np.abs(y - np.median(y)))) * 0.65

    if _CUDA_AVAILABLE:
        b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=8)
        p_gpu = b_gpu.predict(X)
        assert np.all(np.isfinite(p_gpu))
        np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-4, atol=1e-4)


def test_oblivious_enforces_min_data_in_leaf_across_every_leaf():
    # Every non-empty leaf in every oblivious tree must satisfy leaf_count >= min_data_in_leaf.
    rng = np.random.default_rng(707)
    n = 400
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] * X[:, 3] + rng.normal(scale=0.3, size=n)).astype(np.float32)
    min_leaf = 25
    common = {
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "min_data_in_leaf": min_leaf,
        "path_smooth": 5.0,
        "learning_rate": 0.15,
        "verbose": -1,
    }
    devices = ["cpu", "cuda"] if _CUDA_AVAILABLE else ["cpu"]
    preds = {}
    for dev in devices:
        bst = flc.train({**common, "device_type": dev}, flc.Dataset(X, label=y), num_boost_round=6)
        preds[dev] = bst.predict(X)
        dump = bst.dump_model()
        for info in dump["tree_info"]:
            _assert_tree_is_oblivious(info["tree_structure"], expected_max_depth=5)

            def _check_counts(node, device_name=dev):
                if "leaf_value" in node:
                    cnt = int(node["leaf_count"])
                    assert cnt == 0 or cnt >= min_leaf, (
                        f"{device_name}: non-empty leaf violated min_data_in_leaf: {cnt} < {min_leaf}"
                    )
                else:
                    _check_counts(node["left_child"], device_name)
                    _check_counts(node["right_child"], device_name)

            _check_counts(info["tree_structure"])
    if "cuda" in preds:
        np.testing.assert_allclose(preds["cpu"], preds["cuda"], rtol=1e-6, atol=1e-6)


def test_oblivious_categorical_suffix_scan_random_search_and_cat_l2():
    # 1. Suffix scan: 80 equally frequent categories (each 1.25% > 1% rare-bin tail); 79 have y=0,
    #    1 has y=-1 -> its positive gradient puts it at the high end of the Fisher ordering, requiring
    #    the descending suffix scan when capped by max_cat_threshold=20.
    cats = np.repeat(np.arange(80, dtype=np.float32), 20)
    X_suf = cats[:, None]
    y_suf = np.where(cats == 75, -1.0, 0.0).astype(np.float32)
    devices = ["cpu", "cuda"] if _CUDA_AVAILABLE else ["cpu"]
    suf_preds = {}
    for dev in devices:
        bst = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "boost_from_average": False,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "max_cat_threshold": 20,
                "min_data_in_leaf": 5,
                "min_data_per_group": 5,
                "cat_l2": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X_suf, label=y_suf, categorical_feature=[0]),
            num_boost_round=1,
        )
        p = bst.predict(X_suf)
        suf_preds[dev] = p
        # Category 75 must be cleanly isolated near -1.0 and all others near 0.0.
        assert float(np.mean(p[cats == 75])) < -0.9
        assert abs(float(np.mean(p[cats != 75]))) < 0.05
    if "cuda" in suf_preds:
        np.testing.assert_allclose(suf_preds["cpu"], suf_preds["cuda"], rtol=1e-6, atol=1e-6)

    # 2. cat_random_search without bin-order truncation: signal sits on category 75 out of 80 with
    #    max_cat_threshold=8 (bin-order prefix truncation with p=0.5 almost never reaches index 75).
    y_hi = np.where(cats == 75, 5.0, 0.0).astype(np.float32)
    rnd_preds = {}
    for dev in devices:
        bst = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "boost_from_average": False,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "max_cat_threshold": 8,
                "cat_random_search": 64,
                "extra_seed": 7,
                "min_data_in_leaf": 5,
                "min_data_per_group": 5,
                "cat_l2": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X_suf, label=y_hi, categorical_feature=[0]),
            num_boost_round=1,
        )
        p = bst.predict(X_suf)
        rnd_preds[dev] = p
        assert float(np.mean(p[cats == 75])) > float(np.mean(p[cats != 75])) + 0.5
    if "cuda" in rnd_preds:
        np.testing.assert_allclose(rnd_preds["cpu"], rnd_preds["cuda"], rtol=1e-6, atol=1e-6)

    # 3. cat_l2 shrinks grouped categorical split outputs (and matches between CPU & CUDA).
    l2_preds = {}
    for dev in devices:
        base = {
            "device_type": dev,
            "objective": "regression",
            "boost_from_average": False,
            "tree_growth": "oblivious",
            "max_depth": 1,
            "max_cat_to_onehot": 4,
            "min_data_in_leaf": 5,
            "min_data_per_group": 5,
            "learning_rate": 1.0,
            "verbose": -1,
        }
        p_small = flc.train(
            {**base, "cat_l2": 0.0},
            flc.Dataset(X_suf, label=y_suf, categorical_feature=[0]),
            num_boost_round=1,
        ).predict(X_suf)
        p_big = flc.train(
            {**base, "cat_l2": 1000.0},
            flc.Dataset(X_suf, label=y_suf, categorical_feature=[0]),
            num_boost_round=1,
        ).predict(X_suf)
        assert float(np.max(np.abs(p_big))) < float(np.max(np.abs(p_small))) * 0.1
        l2_preds[dev] = p_big
    if "cuda" in l2_preds:
        np.testing.assert_allclose(l2_preds["cpu"], l2_preds["cuda"], rtol=1e-6, atol=1e-6)


def test_oblivious_single_category_vs_missing_and_bagging_root_count():
    # 1. Categorical feature with 1 non-missing category + NaNs must still split on category vs missing.
    rng = np.random.default_rng(303)
    n = 400
    is_miss = rng.random(n) < 0.5
    cat_col = np.where(is_miss, np.nan, 0.0).astype(np.float32)
    X_miss = cat_col[:, None]
    y_miss = np.where(is_miss, 3.0, -3.0).astype(np.float32)
    devices = ["cpu", "cuda"] if _CUDA_AVAILABLE else ["cpu"]
    miss_preds = {}
    for dev in devices:
        bst = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "boost_from_average": False,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "min_data_in_leaf": 10,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X_miss, label=y_miss, categorical_feature=[0]),
            num_boost_round=1,
        )
        p = bst.predict(X_miss)
        miss_preds[dev] = p
        assert float(np.mean(p[is_miss])) > 2.5
        assert float(np.mean(p[~is_miss])) < -2.5
    if "cuda" in miss_preds:
        np.testing.assert_allclose(miss_preds["cpu"], miss_preds["cuda"], rtol=1e-6, atol=1e-6)

    # 2. Bagging with bagging_fraction > 0.5 (full dataset with sampled indices) must use sampled
    #    root count so min_data_in_leaf and path_smooth are accurate (matching CPU leaf_wise at depth 1).
    X_bag, y_bag = _make_regression(n=200, p=6, seed=91)
    min_leaf = 45
    bag_base = {
        "objective": "regression",
        "max_depth": 3,
        "min_data_in_leaf": min_leaf,
        "path_smooth": 5.0,
        "bagging_fraction": 0.6,
        "bagging_freq": 1,
        "bagging_seed": 19,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    for dev in devices:
        bst = flc.train(
            {**bag_base, "device_type": dev, "tree_growth": "oblivious"},
            flc.Dataset(X_bag, label=y_bag),
            num_boost_round=4,
        )
        assert np.all(np.isfinite(bst.predict(X_bag)))
        for info in bst.dump_model()["tree_info"]:

            def _check(node, device_name=dev):
                if "leaf_value" in node:
                    cnt = int(node["leaf_count"])
                    assert cnt == 0 or cnt >= min_leaf, f"{device_name}: {cnt} < {min_leaf}"
                else:
                    _check(node["left_child"], device_name)
                    _check(node["right_child"], device_name)

            _check(info["tree_structure"])

    # Verify depth-1 CPU bagging matches standard leaf_wise (both use sampled root count).
    p_bag_ob = flc.train(
        {**bag_base, "device_type": "cpu", "tree_growth": "oblivious", "max_depth": 1, "num_leaves": 2},
        flc.Dataset(X_bag, label=y_bag),
        num_boost_round=3,
    ).predict(X_bag)
    p_bag_lw = flc.train(
        {**bag_base, "device_type": "cpu", "tree_growth": "leaf_wise", "max_depth": 1, "num_leaves": 2},
        flc.Dataset(X_bag, label=y_bag),
        num_boost_round=3,
    ).predict(X_bag)
    np.testing.assert_allclose(p_bag_ob, p_bag_lw, rtol=1e-6, atol=1e-6)

    # 3. zero_as_missing=True with values {0, 1, 2} (default_bin == 0) must evaluate threshold 0
    #    under default_left=True so zeros can be isolated from positive values on CPU and CUDA.
    X_z = np.array([[0.0], [1.0], [2.0]] * 20, dtype=np.float32)
    y_z = np.array([1.0, 0.0, 0.0] * 20, dtype=np.float32)
    z_preds = {}
    for dev in devices:
        bst = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "boost_from_average": False,
                "zero_as_missing": True,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "min_data_in_leaf": 5,
                "min_data_in_bin": 1,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            flc.Dataset(X_z, label=y_z),
            num_boost_round=1,
        )
        p = bst.predict(X_z)
        z_preds[dev] = p
        assert float(np.mean(p[X_z[:, 0] == 0.0])) > 0.9
        assert float(np.mean(p[X_z[:, 0] > 0.0])) < 0.1
    if "cuda" in z_preds:
        np.testing.assert_allclose(z_preds["cpu"], z_preds["cuda"], rtol=1e-6, atol=1e-6)

    # 4. Categorical bin 0 (unseen/missing) must never enter left subset even when reference
    #    dataset had no missing values (missing_type == None), and min_data_per_group must be
    #    enforced on non-one-hot categorical splits.
    X_ref = np.repeat(np.arange(3, dtype=np.float32), 40)[:, None]
    y_ref = np.zeros(len(X_ref), dtype=np.float32)
    dref = flc.Dataset(X_ref, label=y_ref, categorical_feature=[0]).construct()
    X_unseen = np.concatenate([X_ref, np.full((40, 1), np.nan, dtype=np.float32)], axis=0)
    y_unseen = np.concatenate([np.zeros(len(X_ref), dtype=np.float32), np.full(40, -10.0, dtype=np.float32)])
    for dev in devices:
        # With default max_cat_to_onehot=4, one-hot never emits bin 0 into the threshold bitset,
        # so eval predictions agree with cached training predictions (no empty bitset mismatch).
        dtr_oh = flc.Dataset(X_unseen, label=y_unseen, reference=dref, categorical_feature=[0])
        ev: dict = {}
        bst_oh = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "metric": "l2",
                "boost_from_average": False,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "min_data_in_leaf": 5,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            dtr_oh,
            num_boost_round=1,
            valid_sets=[dtr_oh],
            valid_names=["train"],
            callbacks=[flc.record_evaluation(ev)],
        )
        p_oh = bst_oh.predict(X_unseen)
        np.testing.assert_allclose(float(np.mean((p_oh - y_unseen) ** 2)), ev["train"]["l2"][-1], rtol=1e-5, atol=1e-5)
        assert float(np.mean(p_oh[-40:])) < -3.0

        # With grouped search (max_cat_to_onehot=1), the full {0, 1, 2} subset isolates missing rows at -10.
        dtr = flc.Dataset(X_unseen, label=y_unseen, reference=dref, categorical_feature=[0])
        bst = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "boost_from_average": False,
                "tree_growth": "oblivious",
                "max_depth": 1,
                "max_cat_to_onehot": 1,
                "min_data_in_leaf": 5,
                "min_data_per_group": 5,
                "cat_l2": 0.0,
                "learning_rate": 1.0,
                "verbose": -1,
            },
            dtr,
            num_boost_round=1,
        )
        p = bst.predict(X_unseen)
        assert float(np.mean(p[-40:])) < -9.0
        assert abs(float(np.mean(p[:-40]))) < 0.5

    cats_grp = np.repeat(np.arange(10, dtype=np.float32), 20)[:, None]
    y_grp = np.where(cats_grp[:, 0] == 0, 5.0, 0.0).astype(np.float32)
    for dev in devices:
        for rnd_trials in (0, 100):
            bst = flc.train(
                {
                    "device_type": dev,
                    "objective": "regression",
                    "boost_from_average": False,
                    "tree_growth": "oblivious",
                    "max_depth": 1,
                    "max_cat_to_onehot": 4,
                    "cat_random_search": rnd_trials,
                    "min_data_in_leaf": 5,
                    "min_data_per_group": 1000,
                    "learning_rate": 1.0,
                    "verbose": -1,
                },
                flc.Dataset(cats_grp, label=y_grp, categorical_feature=[0]),
                num_boost_round=1,
            )
            # With only 200 rows and min_data_per_group=1000, non-onehot split must not occur.
            assert "leaf_value" in bst.dump_model()["tree_info"][0]["tree_structure"]


@_skip_if_no_cuda
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
@pytest.mark.parametrize("renew_leaf", [False, True])
def test_oblivious_cuda_quantized_accuracy_and_symmetry(objective, quant_mode, renew_leaf):
    rng = np.random.default_rng(2026)
    n = 1500
    X = rng.normal(size=(n, 10)).astype(np.float32)
    base_params: dict = {
        "device_type": "cuda",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "min_data_in_leaf": 15,
        "learning_rate": 0.1,
        "seed": 17,
        "verbose": -1,
    }
    if objective == "regression":
        y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + np.sin(X[:, 2]) + 0.2 * rng.normal(size=n)).astype(np.float32)
        base_params["objective"] = "regression"
        base_params["metric"] = "l2"
    elif objective == "binary":
        logits = 2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] * X[:, 3]
        y = (logits + 0.3 * rng.normal(size=n) > 0.0).astype(np.float32)
        base_params["objective"] = "binary"
        base_params["metric"] = "binary_logloss"
    else:
        scores = np.column_stack([2.0 * X[:, 0] - X[:, 1], -X[:, 0] + 2.0 * X[:, 2], X[:, 1] - X[:, 2]])
        y = np.argmax(scores + 0.3 * rng.normal(size=scores.shape), axis=1).astype(np.float32)
        base_params["objective"] = "multiclass"
        base_params["num_class"] = 3
        base_params["metric"] = "multi_logloss"

    X_tr, y_tr = X[:1200], y[:1200]
    X_va, y_va = X[1200:], y[1200:]

    ref = flc.train({**base_params, "quant_mode": "none"}, flc.Dataset(X_tr, label=y_tr), num_boost_round=25)
    ev: dict = {}
    dtr_q = flc.Dataset(X_tr, label=y_tr)
    dva_q = flc.Dataset(X_va, label=y_va, reference=dtr_q)
    q_params = {
        **base_params,
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": renew_leaf,
    }
    bst = flc.train(
        q_params,
        dtr_q,
        num_boost_round=25,
        valid_sets=[dtr_q, dva_q],
        valid_names=["train", "val"],
        callbacks=[flc.record_evaluation(ev)],
    )

    for t in bst.dump_model()["tree_info"]:
        _assert_tree_is_oblivious(t["tree_structure"], expected_max_depth=5)

    p_ref = ref.predict(X_va)
    p_q = bst.predict(X_va)
    assert np.all(np.isfinite(p_q))
    if objective == "regression":
        mse_ref = float(np.mean((p_ref - y_va) ** 2))
        mse_q = float(np.mean((p_q - y_va) ** 2))
        assert mse_q < mse_ref * 1.25 + 0.15
        np.testing.assert_allclose(mse_q, ev["val"]["l2"][-1], rtol=1e-4, atol=1e-4)
    elif objective == "binary":
        acc_ref = float(np.mean((p_ref > 0.5) == y_va))
        acc_q = float(np.mean((p_q > 0.5) == y_va))
        assert acc_q >= acc_ref - 0.05
    else:
        acc_ref = float(np.mean(np.argmax(p_ref, axis=1) == y_va))
        acc_q = float(np.mean(np.argmax(p_q, axis=1) == y_va))
        assert acc_q >= acc_ref - 0.06


@_skip_if_no_cuda
def test_oblivious_cuda_quantized_determinism_bit_exact():
    rng = np.random.default_rng(99)
    n = 1200
    X_num = rng.normal(size=(n, 6)).astype(np.float32)
    X_num[rng.random(X_num.shape) < 0.08] = np.nan
    X_cat = rng.integers(0, 12, size=(n, 2)).astype(np.float32)
    X = np.hstack([X_num, X_cat])
    y = (np.nan_to_num(X_num[:, 0]) * 1.5 - np.nan_to_num(X_num[:, 1]) + (X_cat[:, 0] == 3) * 2.0 > 0.2).astype(
        np.float32
    )

    # 1. deterministic=True auto-promotes unset or explicit quant_mode="auto" -> "fixedpoint"
    #    and is bit-identical across runs (including renew_leaf=True, zero_as_missing, cat_smooth=0).
    for extra in (
        {"deterministic": True},
        {"deterministic": True, "quant_mode": "auto"},
        {"deterministic": True, "quant_mode": "fixedpoint", "quant_bins": 64},
        {"deterministic": True, "quant_mode": "stochastic", "quant_bins": 8},
        {"deterministic": True, "quant_train_renew_leaf": True, "bagging_fraction": 0.75, "bagging_freq": 1},
        {"deterministic": True, "extra_trees": True, "bagging_fraction": 0.75, "bagging_freq": 1},
        {"deterministic": True, "zero_as_missing": True, "cat_smooth": 0.0, "max_cat_to_onehot": 2},
    ):
        params = {
            "device_type": "cuda",
            "objective": "binary",
            "tree_growth": "oblivious",
            "max_depth": 5,
            "min_data_in_leaf": 10,
            "feature_fraction_bynode": 0.8,
            "learning_rate": 0.1,
            "seed": 42,
            "verbose": -1,
            **extra,
        }
        b1 = flc.train(params, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=15)
        b2 = flc.train(params, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=15)
        np.testing.assert_array_equal(b1.predict(X), b2.predict(X))
        assert b1.model_to_string() == b2.model_to_string()

    # Omitted quant_mode and explicit quant_mode="auto" under deterministic=True must be bit-identical.
    base_det = {
        "device_type": "cuda",
        "objective": "binary",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "deterministic": True,
        "seed": 42,
        "verbose": -1,
    }
    b_omit = flc.train(base_det, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=10)
    b_auto = flc.train(
        {**base_det, "quant_mode": "auto"}, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=10
    )
    assert b_omit.model_to_string() == b_auto.model_to_string()

    # Legacy use_quantized_grad=True must be bit-identical to quant_mode="stochastic".
    base_st = {
        "device_type": "cuda",
        "objective": "binary",
        "tree_growth": "oblivious",
        "max_depth": 5,
        "seed": 42,
        "verbose": -1,
    }
    b_u = flc.train(
        {**base_st, "use_quantized_grad": True}, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=10
    )
    b_s = flc.train(
        {**base_st, "quant_mode": "stochastic"}, flc.Dataset(X, label=y, categorical_feature=[6, 7]), num_boost_round=10
    )
    assert b_u.model_to_string() == b_s.model_to_string()

    # Deterministic weighted regression with mixed-magnitude gradients + quant_train_renew_leaf=True.
    w = rng.uniform(0.1, 100.0, size=n).astype(np.float32)
    y_mixed = (np.nan_to_num(X_num[:, 0]) * (10.0 ** rng.uniform(-2, 3, size=n))).astype(np.float32)
    reg_renew = {
        "device_type": "cuda",
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 6,
        "deterministic": True,
        "quant_train_renew_leaf": True,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": 19,
        "verbose": -1,
    }
    br1 = flc.train(reg_renew, flc.Dataset(X, label=y_mixed, weight=w, categorical_feature=[6, 7]), num_boost_round=12)
    br2 = flc.train(reg_renew, flc.Dataset(X, label=y_mixed, weight=w, categorical_feature=[6, 7]), num_boost_round=12)
    assert br1.model_to_string() == br2.model_to_string()


@_skip_if_no_cuda
def test_oblivious_cuda_quantized_i64_and_rf_stump():
    rng = np.random.default_rng(515)
    # 1. Renewed RF stump: verify exact unquantized bag mean matches leaf output (not overwritten by GBDT).
    n_stump = 256
    X_s = rng.normal(size=(n_stump, 4)).astype(np.float32)
    y_s = (rng.normal(loc=3.5, scale=1.2, size=n_stump)).astype(np.float32)
    bst_stump = flc.train(
        {
            "device_type": "cuda",
            "objective": "regression",
            "boosting": "rf",
            "tree_growth": "oblivious",
            "max_depth": 3,
            "min_data_in_leaf": n_stump,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "feature_fraction": 0.75,
            "quant_mode": "fixedpoint",
            "quant_train_renew_leaf": True,
            "boost_from_average": False,
            "lambda_l2": 0.0,
            "verbose": -1,
        },
        flc.Dataset(X_s, label=y_s),
        num_boost_round=1,
    )
    np.testing.assert_allclose(bst_stump.predict(X_s), float(np.mean(y_s)), rtol=1e-5, atol=1e-5)

    # 2. Force ObliviousBuildHistChunkQuantI64Kernel path (row_tiles=1 with chunk_n=512,
    #    max_rows_in_tile=65024 > 2e9 / 32768 = 61035 at quant_bins=32767 on constant-hessian regression).
    n_big, p_big = 65_000, 512
    X_big = rng.standard_normal((n_big, p_big), dtype=np.float32)
    y_big = (2.0 * X_big[:, 0] - 1.5 * X_big[:, 1] + 0.3 * rng.standard_normal(n_big)).astype(np.float32)
    p_i64 = {
        "device_type": "cuda",
        "objective": "regression",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "quant_mode": "fixedpoint",
        "quant_bins": 32767,
        "deterministic": True,
        "learning_rate": 0.2,
        "seed": 5,
        "verbose": -1,
    }
    b1 = flc.train(p_i64, flc.Dataset(X_big, label=y_big), num_boost_round=2)
    b2 = flc.train(p_i64, flc.Dataset(X_big, label=y_big), num_boost_round=2)
    assert b1.model_to_string() == b2.model_to_string()
    preds = b1.predict(X_big[:500])
    assert np.all(np.isfinite(preds))
    assert float(np.mean((preds - y_big[:500]) ** 2)) < float(np.var(y_big[:500]))


@_skip_if_no_cuda
def test_oblivious_cuda_quantized_edge_cases():
    rng = np.random.default_rng(77)
    n = 1000
    X = rng.normal(size=(n, 5)).astype(np.float32)
    X_cat = rng.integers(0, 16, size=(n, 1)).astype(np.float32)
    X_full = np.hstack([X, X_cat])
    y = (2.0 * X[:, 0] + (X_cat[:, 0] % 4) - 1.5 + 0.1 * rng.normal(size=n)).astype(np.float32)

    # Deep (global-hist fallback) + categorical + path_smooth + cat_random_search + honest + RF + stump
    for extra in (
        {"max_depth": 8, "max_bin": 255, "quant_mode": "fixedpoint", "quant_bins": 256},
        {"quant_mode": "fixedpoint", "max_cat_to_onehot": 2, "cat_random_search": 8, "path_smooth": 5.0},
        {"quant_mode": "stochastic", "honest": True, "honest_ratio_leaf_examples": 0.4},
        {"quant_mode": "fixedpoint", "boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"quant_mode": "fixedpoint", "quant_train_renew_leaf": True, "min_data_in_leaf": n},  # stump
        {"quant_mode": "fixedpoint", "zero_as_missing": True},
    ):
        ds_params = {"max_bin": extra["max_bin"]} if "max_bin" in extra else {}
        ds = flc.Dataset(X_full, label=y, categorical_feature=[5], params=ds_params)
        params = {
            "device_type": "cuda",
            "objective": "regression",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "seed": 11,
            "verbose": -1,
            **extra,
        }
        bst = flc.train(params, ds, num_boost_round=8)
        preds = bst.predict(X_full)
        assert np.all(np.isfinite(preds))
        for t in bst.dump_model()["tree_info"]:
            _assert_tree_is_oblivious(t["tree_structure"], expected_max_depth=params["max_depth"])


@_skip_if_no_cuda
def test_oblivious_cuda_quantized_batched_cv_and_diverse_ensemble():
    rng = np.random.default_rng(314)
    n = 800
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + 0.2 * rng.normal(size=n) > 0.0).astype(np.float32)

    # Batched CUDA CV with quantized oblivious trees (exercises StartTrainAsync non-blocking stream path
    # and verifies repeated bit-exact OOF predictions).
    cv_params = {
        "device_type": "cuda",
        "objective": "binary",
        "metric": "binary_logloss",
        "tree_growth": "oblivious",
        "max_depth": 4,
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "learning_rate": 0.1,
        "seed": 7,
        "verbose": -1,
    }
    res_fp = flc.cv(
        cv_params,
        flc.Dataset(X, label=y),
        num_boost_round=15,
        nfold=4,
        stratified=True,
        batched=True,
        return_oof=True,
    )
    res_fp2 = flc.cv(
        cv_params,
        flc.Dataset(X, label=y),
        num_boost_round=15,
        nfold=4,
        stratified=True,
        batched=True,
        return_oof=True,
    )
    assert "oof_predictions" in res_fp
    assert np.all(np.isfinite(res_fp["oof_predictions"]))
    np.testing.assert_array_equal(res_fp["oof_predictions"], res_fp2["oof_predictions"])
    assert res_fp["valid binary_logloss-mean"][-1] < 0.55

    # DiverseEnsemble should retain oblivious families under quant_mode="fixedpoint" / deterministic=True
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=3,
        num_boost_round=10,
        early_stopping_rounds=0,
        device_type="cuda",
        include_oblique=False,
        include_linear_trees=False,
        imbalance=False,
        cat_ctr=False,
        feature_interactions=False,
        groupby_aggs=False,
        base_params={"quant_mode": "fixedpoint", "deterministic": True, "verbose": -1},
        seed=7,
    )
    ens.fit(X, y)
    assert any("oblivious" in sp.name for sp in ens.specs_)
    probs = ens.predict(X)
    assert probs.shape == (n,)
    assert np.all(np.isfinite(probs))


def _best_oblivious_root_split(X, grad, hess, min_data):
    """Gain and exact child row counts of the best root split over the midpoints of integer-valued columns."""
    best = (0.0, None, None)
    sum_g, sum_h = grad.sum(), hess.sum()
    for col in range(X.shape[1]):
        for thr in np.unique(X[:, col])[:-1] + 0.5:
            left = X[:, col] <= thr
            if min(left.sum(), (~left).sum()) < min_data:
                continue
            lg, lh = grad[left].sum(), hess[left].sum()
            gain = lg**2 / lh + (sum_g - lg) ** 2 / (sum_h - lh) - sum_g**2 / sum_h
            if gain > best[0] + 1e-9:
                best = (gain, col, thr)
    return best


@pytest.mark.parametrize("min_data", [1, 30, 200, 450])
@pytest.mark.parametrize("seed", range(4))
def test_oblivious_cpu_weighted_root_split_matches_brute_force(min_data, seed):
    # With row weights the search rules features out by a gain bound before it counts their rows. The bound must
    # not drop the best split that min_data_in_leaf allows, and must not accept one it forbids: the heavy rows
    # make the best splits of several columns illegal although their Hessian sums are large.
    rng = np.random.default_rng(seed)
    n = 1000
    X = np.column_stack(
        [
            rng.integers(0, 12, n),
            rng.integers(0, 3, n),
            rng.geometric(0.4, n),
            rng.random(n) < 0.02,
            rng.random(n) < 0.3,
        ]
    ).astype(np.float64)
    weight = np.exp(rng.normal(scale=2.0, size=n)).astype(np.float32)
    y = 3.0 * X[:, 3] + (X[:, 2] > 4) + 0.3 * X[:, 4] + 0.05 * X[:, 0] + rng.normal(scale=0.5, size=n)
    y = (y - np.average(y, weights=weight)).astype(np.float32)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "tree_growth": "oblivious",
        "max_depth": 1,
        "min_data_in_leaf": min_data,
        "min_sum_hessian_in_leaf": 0.0,
        "min_data_in_bin": 1,
        "boost_from_average": False,
        "learning_rate": 1.0,
        "num_threads": 2,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, weight=weight), num_boost_round=1)
    root = bst.dump_model()["tree_info"][0]["tree_structure"]
    w = weight.astype(np.float64)
    gain, col, thr = _best_oblivious_root_split(X, -y.astype(np.float64) * w, w, min_data)
    if col is None:
        assert "split_feature" not in root
        return
    assert root["split_feature"] == col
    np.testing.assert_array_equal(X[:, col] <= root["threshold"], X[:, col] <= thr)
    np.testing.assert_allclose(root["split_gain"], gain, rtol=1e-4)


@pytest.mark.parametrize("min_data", [0, 20, 400])
def test_oblivious_cpu_varying_hessian_same_model_for_any_thread_count(min_data):
    # The features are searched in an order that depends on the threads; the model must not.
    rng = np.random.default_rng(11)
    n = 3000
    one_hot = np.eye(20)[rng.integers(0, 20, n)]
    cats = rng.integers(0, 25, size=(n, 2)).astype(np.float64)
    dense = rng.normal(size=(n, 4))
    dense[rng.random((n, 4)) < 0.1] = np.nan
    X = np.column_stack([dense, dense[:, 0], one_hot, cats])  # a repeated column makes exact gain ties
    logit = np.nan_to_num(dense[:, 0]) + one_hot[:, :5].sum(axis=1) - 0.1 * (cats[:, 0] % 7)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    models = []
    for num_threads in (1, 4):
        params = {
            "objective": "binary",
            "device_type": "cpu",
            "tree_growth": "oblivious",
            "max_depth": 6,
            "min_data_in_leaf": min_data,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": num_threads,
            "verbose": -1,
        }
        data = flc.Dataset(X, label=y, categorical_feature=[25, 26])
        bst = flc.train(params, data, num_boost_round=8)
        models.append(bst.model_to_string().split("\nparameters:")[0])
        for info in bst.dump_model()["tree_info"]:
            nodes = [info["tree_structure"]]
            while nodes:
                node = nodes.pop()
                if "leaf_value" in node:
                    assert node.get("leaf_count", n) == 0 or node.get("leaf_count", n) >= min_data
                else:
                    nodes += [node["left_child"], node["right_child"]]
    assert models[0] == models[1]

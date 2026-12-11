# coding: utf-8
"""Tests for native per-node sparse oblique splits (split_axis='sparse_oblique') on CPU, CUDA, FALB, and Ensembles."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import falcata as flc


def _make_rotated_binary(n=2500, p=8, seed=42):
    """Diagonal hyperplane classification where axis-aligned trees staircase while oblique splits excel."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    z1 = 0.8 * X[:, 0] - 0.7 * X[:, 1] + 0.6 * X[:, 2]
    z2 = -0.6 * X[:, 3] + 0.9 * X[:, 4] + 0.5 * X[:, 5]
    logits = 2.5 * np.tanh(z1) + 2.0 * np.tanh(z2) + 1.2 * z1 * z2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


def _make_rotated_regression(n=2500, p=8, seed=19):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    z1 = X[:, 0] + 0.8 * X[:, 1] - 0.9 * X[:, 2]
    z2 = 0.7 * X[:, 3] - 1.1 * X[:, 4] + 0.5 * X[:, 5]
    y = (2.0 * np.sin(z1) + 1.5 * np.abs(z2) - 0.8 * z1 * z2 + rng.normal(scale=0.15, size=n)).astype(np.float32)
    return X, y


def _count_oblique_nodes(dump):
    total = 0

    def walk(node):
        nonlocal total
        if "leaf_value" in node:
            return
        if node.get("decision_type") == "oblique":
            assert len(node["oblique_features"]) == len(node["oblique_weights"]) == len(node["oblique_imputes"])
            if len(node["oblique_features"]) >= 2:
                total += 1
        walk(node["left_child"])
        walk(node["right_child"])

    for info in dump["tree_info"]:
        walk(info["tree_structure"])
    return total


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_oblique_beats_axis_aligned_on_rotated_geometry(device):
    X, y = _make_rotated_regression(n=2400, p=8, seed=101)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"min_data_in_leaf": 15, "device_type": device}).construct()

    m_axis = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "split_axis": "axis_aligned",
            "num_leaves": 16,
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "verbose": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=30,
    )
    m_ob = flc.train(
        {
            "objective": "regression",
            "device_type": device,
            "split_axis": "sparse_oblique",
            "sparse_oblique_num_projections_exponent": 1.5,
            "sparse_oblique_projection_density_factor": 2.5,
            "sparse_oblique_normalization": "min_max",
            "sparse_oblique_weights": "continuous",
            "num_leaves": 16,
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "verbose": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=30,
    )
    assert _count_oblique_nodes(m_ob.dump_model()) > 20
    rmse_axis = float(np.sqrt(np.mean((m_axis.predict(X_te) - y_te) ** 2)))
    rmse_ob = float(np.sqrt(np.mean((m_ob.predict(X_te) - y_te) ** 2)))
    assert rmse_ob < rmse_axis * 0.92, f"{device}: oblique RMSE {rmse_ob:.4f} did not clearly beat axis {rmse_axis:.4f}"


def test_sparse_oblique_cpu_cuda_parity_and_missing_values():
    X, y = _make_rotated_binary(n=1800, p=8, seed=7)
    rng = np.random.default_rng(7)
    X[rng.uniform(size=X.shape) < 0.08] = np.nan

    base = {
        "objective": "binary",
        "split_axis": "sparse_oblique",
        "sparse_oblique_num_projections_exponent": 1.2,
        "sparse_oblique_normalization": "standard_deviation",
        "sparse_oblique_weights": "binary",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 15,
        "verbose": -1,
        "seed": 42,
    }
    m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=15)
    m_gpu = flc.train({**base, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=15)
    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    assert np.all(np.isfinite(p_cpu))
    assert np.all(np.isfinite(p_gpu))
    corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
    assert corr > 0.99, f"CPU/CUDA oblique parity corr too low: {corr}"


def test_sparse_oblique_text_and_falb_roundtrip_and_post_prune():
    X, y = _make_rotated_regression(n=1500, p=8, seed=55)
    dtrain = flc.Dataset(X, label=y, params={"min_data_in_leaf": 15}).construct()
    booster = flc.train(
        {
            "objective": "regression",
            "device_type": "cuda",
            "split_axis": "sparse_oblique",
            "sparse_oblique_num_projections_exponent": 1.3,
            "num_leaves": 16,
            "learning_rate": 0.1,
            "post_prune_gamma": 0.5,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=12,
    )
    preds_ref = booster.predict(X)
    preds_f64 = booster.predict(X.astype(np.float64))
    np.testing.assert_allclose(preds_ref, preds_f64, rtol=1e-6, atol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        txt_path = str(Path(tmp) / "oblique.txt")
        falb_path = str(Path(tmp) / "oblique.falb")
        booster.save_model(txt_path, format="txt")
        booster.save_model(falb_path, format="falb")

        m_txt = flc.Booster(model_file=txt_path)
        m_falb = flc.Booster(model_file=falb_path)
        np.testing.assert_allclose(m_txt.predict(X), preds_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_falb.predict(X), preds_ref, rtol=1e-12, atol=1e-12)

    # Large matrix triggers auto CUDA predictor cost check; oblique trees must stay on exact CPU path.
    X_big = np.tile(X, (60, 1))
    preds_auto = booster.predict(X_big)
    preds_cpu = booster.predict(X_big, device="cpu")
    np.testing.assert_allclose(preds_auto, preds_cpu, rtol=1e-12, atol=1e-12)
    with pytest.raises(flc.basic.FalcataError, match="sparse oblique"):
        booster.predict(X[:16], device="cuda")


def test_sparse_oblique_in_heterogeneous_batched_ensemble_and_cv():
    X, y = _make_rotated_binary(n=2000, p=8, seed=88)
    X_tr, y_tr = X[:1600], y[:1600]
    X_te, y_te = X[1600:], y[1600:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"min_data_in_leaf": 15}).construct()

    ens = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": "cuda",
            "num_leaves": 16,
            "learning_rate": 0.1,
            "min_data_in_leaf": 15,
            "sparse_oblique_num_projections_exponent": 1.4,
            "verbose": -1,
        },
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=19),
        overrides={
            "split_axis": [
                "axis_aligned",
                "sparse_oblique",
                "axis_aligned",
                "sparse_oblique",
            ]
        },
    )
    ens.fit(dtrain, num_boost_round=30)
    assert len(ens.boosters_) == 4
    assert _count_oblique_nodes(ens.boosters_[0].dump_model()) == 0
    assert _count_oblique_nodes(ens.boosters_[1].dump_model()) > 10
    assert _count_oblique_nodes(ens.boosters_[3].dump_model()) > 10

    preds = ens.predict(X_te)
    acc = float(np.mean((preds >= 0.5) == y_te))
    assert acc > 0.72
    corr_cross = float(np.corrcoef(ens.boosters_[0].predict(X_te), ens.boosters_[1].predict(X_te))[0, 1])
    assert corr_cross < 0.99

    cv_res = flc.cv(
        {
            "objective": "binary",
            "device_type": "cuda",
            "split_axis": "sparse_oblique",
            "num_leaves": 16,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=15,
        nfold=3,
        seed=42,
    )
    assert len(cv_res) > 0


def test_sparse_oblique_validation_errors():
    X, y = _make_rotated_regression(n=200, p=6, seed=1)
    with pytest.raises(flc.basic.FalcataError, match="Unknown split_axis"):
        flc.train(
            {"split_axis": "invalid_axis", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="Unknown sparse_oblique_normalization"):
        flc.train(
            {
                "split_axis": "sparse_oblique",
                "sparse_oblique_normalization": "bogus",
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="linear_tree"):
        flc.train(
            {"split_axis": "sparse_oblique", "linear_tree": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


def test_sparse_oblique_cuda_regression_l1_renews_leaves():
    rng = np.random.default_rng(314)
    n = 1200
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (2.5 * (X[:, 0] + X[:, 1]) > 0.0).astype(np.float32) * 4.0 - 2.0
    common = {
        "objective": "regression_l1",
        "split_axis": "sparse_oblique",
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "learning_rate": 0.2,
        "sparse_oblique_num_projections_exponent": 1.0,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=8)
    p_cpu = b_cpu.predict(X)
    p_gpu = b_gpu.predict(X)
    # Verify CUDA L1 renewal learns the bimodal target rather than collapsing non-root leaves.
    mae_gpu = float(np.mean(np.abs(p_gpu - y)))
    mae_const = float(np.mean(np.abs(np.median(y) - y)))
    assert mae_gpu < 0.35 * mae_const
    assert float(np.corrcoef(p_cpu, p_gpu)[0, 1]) > 0.95


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_oblique_histogram_boundary_split_exact(device):
    # Exact boundary regression from PR #845 review:
    # projections [0.0, 0.006, 1.0, 1.0] place the first two points in bin 0 of a 128-bin histogram.
    # A bin-midpoint threshold (~0.00394) split bin 0 in half and dropped the split under min_data_in_leaf=2.
    X = np.array(
        [
            [0.0, 0.0],
            [0.006, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)
    bst = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_leaf": 2,
            "min_data_in_bin": 1,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    preds = bst.predict(X)
    assert preds[0] < 0.0
    assert preds[1] < 0.0
    assert preds[2] > 0.0
    assert preds[3] > 0.0


def test_sparse_oblique_pred_contrib_rejected():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0.0).astype(np.float32)
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst.predict(X[:10], pred_contrib=True)
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst.predict(sparse.csr_matrix(X[:10]), pred_contrib=True)

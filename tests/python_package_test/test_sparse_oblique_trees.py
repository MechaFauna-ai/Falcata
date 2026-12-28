# coding: utf-8
"""Tests for native per-node sparse oblique splits (split_axis='sparse_oblique') on CPU, CUDA, FALB, and Ensembles."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

_skip_if_no_cuda = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA tests run only when TASK=cuda",
)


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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_sparse_oblique_beats_axis_aligned_on_rotated_geometry(device):
    X, y = _make_rotated_regression(n=2400, p=8, seed=101)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]
    dtrain = flc.Dataset(
        X_tr,
        label=y_tr,
        params={"min_data_in_leaf": 15, "device_type": device, "split_axis": "sparse_oblique"},
    ).construct()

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


@_skip_if_no_cuda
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


@_skip_if_no_cuda
def test_sparse_oblique_text_and_falb_roundtrip_and_post_prune():
    X, y = _make_rotated_regression(n=1500, p=8, seed=55)
    dtrain = flc.Dataset(X, label=y, params={"min_data_in_leaf": 15, "split_axis": "sparse_oblique"}).construct()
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

    # Large matrix triggers auto CUDA predictor cost check; sparse oblique trees now run natively on CUDA.
    X_big = np.tile(X, (60, 1))
    preds_auto = booster.predict(X_big)
    preds_cpu = booster.predict(X_big, device="cpu")
    np.testing.assert_allclose(preds_auto, preds_cpu, rtol=1e-12, atol=1e-12)
    preds_cuda = booster.predict(X[:16], device="cuda", deterministic=True)
    np.testing.assert_array_equal(preds_cuda, booster.predict(X[:16], device="cpu"))


@_skip_if_no_cuda
def test_sparse_oblique_in_heterogeneous_batched_ensemble_and_cv():
    X, y = _make_rotated_binary(n=2000, p=8, seed=88)
    X_tr, y_tr = X[:1600], y[:1600]
    X_te, y_te = X[1600:], y[1600:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"min_data_in_leaf": 15, "split_axis": "sparse_oblique"}).construct()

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
    with pytest.raises(flc.basic.FalcataError, match="zero_as_missing"):
        flc.train(
            {"split_axis": "sparse_oblique", "zero_as_missing": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="missing_sentinel"):
        flc.train(
            {"split_axis": "sparse_oblique", "missing_sentinel": "-1", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="feature_contri"):
        flc.train(
            {"split_axis": "sparse_oblique", "feature_contri": [1.0, 0.0, 1.0, 1.0, 1.0, 1.0], "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="CEGB"):
        flc.train(
            {"split_axis": "sparse_oblique", "cegb_penalty_split": 1.0, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="tree_growth=oblivious"):
        flc.train(
            {"split_axis": "sparse_oblique", "tree_growth": "oblivious", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="missing_value_policy"):
        flc.train(
            {"split_axis": "sparse_oblique", "missing_value_policy": "local_imputation", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="honest=true"):
        flc.train(
            {"split_axis": "sparse_oblique", "honest": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


@_skip_if_no_cuda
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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_sparse_oblique_train_predict_projection_consistency(device):
    # Exact regression from PR #845 review: bin midpoints caused x=10 to route left in training
    # (midpoint ~7.75) and right at prediction time (raw 10.0 > threshold ~8.x).
    X = np.array([[0.0], [10.0], [11.0]], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    dtrain = flc.Dataset(X, label=y)
    evals_result = {}
    bst = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "metric": "l2",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_bin": 1,
            "min_data_in_leaf": 1,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=1,
        valid_sets=[dtrain],
        callbacks=[flc.record_evaluation(evals_result)],
    )
    preds = bst.predict(X)
    np.testing.assert_allclose(preds, np.array([0.0, 0.0, 1.0]), atol=1e-6)
    assert evals_result["training"]["l2"][-1] < 1e-10

    # Multi-feature oblique tree: training/valid scoring and deployed predict() must agree exactly.
    Xm, ym = _make_rotated_regression(n=256, p=6, seed=123)
    dmulti = flc.Dataset(Xm, label=ym)
    evals_multi = {}
    bm = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "metric": "l2",
            "split_axis": "sparse_oblique",
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
        },
        dmulti,
        num_boost_round=5,
        valid_sets=[dmulti],
        callbacks=[flc.record_evaluation(evals_multi)],
    )
    pred_l2 = float(np.mean((bm.predict(Xm) - ym) ** 2))
    assert np.isclose(pred_l2, evals_multi["training"]["l2"][-1], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_sparse_oblique_path_smooth_matches_axis_aligned(device):
    # Exact regression from PR #845 review: path_smooth must use SplitGainMath::ApplyPathSmoothing
    # (count-based interpolation) rather than Hessian-scaled smoothing, and leave root unsmoothed.
    X = np.array([[0.0], [0.0], [11.0], [11.0]], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    w = np.full(4, 100.0, dtype=np.float32)
    common = {
        "device_type": device,
        "objective": "regression",
        "num_leaves": 2,
        "min_data_in_bin": 1,
        "min_data_in_leaf": 2,
        "learning_rate": 1.0,
        "path_smooth": 2.0,
        "verbose": -1,
    }
    b_axis = flc.train(
        {**common, "split_axis": "axis_aligned"},
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=1,
    )
    b_ob = flc.train(
        {**common, "split_axis": "sparse_oblique"},
        flc.Dataset(X, label=y, weight=w),
        num_boost_round=1,
    )
    p_axis = b_axis.predict(X)
    p_ob = b_ob.predict(X)
    np.testing.assert_allclose(p_axis, np.array([0.25, 0.25, 0.75, 0.75]), atol=1e-6)
    np.testing.assert_allclose(p_ob, p_axis, atol=1e-6)


def test_sparse_oblique_requires_raw_dataset():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    dtrain = flc.Dataset(X, label=y, params={"device_type": "cpu", "min_data_in_leaf": 1}).construct()
    with pytest.raises(flc.basic.FalcataError, match="sparse_oblique"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": "regression",
                "split_axis": "sparse_oblique",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=1,
        )


def test_sparse_oblique_rejects_categorical_features():
    rng = np.random.default_rng(17)
    n = 120
    X = np.column_stack([rng.integers(0, 4, size=n).astype(np.float32), rng.normal(size=n).astype(np.float32)])
    y = (X[:, 0] > 1.5).astype(np.float32)
    with pytest.raises(flc.basic.FalcataError, match="categorical"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": "regression",
                "split_axis": "sparse_oblique",
                "num_leaves": 4,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            flc.Dataset(X, label=y, categorical_feature=[0]),
            num_boost_round=1,
        )


def test_sparse_oblique_valid_set_requires_raw_data():
    X = np.array([[0.0, 1.0], [10.0, 1.0], [11.0, 2.0], [12.0, 2.0]], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    dtrain = flc.Dataset(
        X,
        label=y,
        params={"device_type": "cpu", "split_axis": "sparse_oblique", "min_data_in_bin": 1, "min_data_in_leaf": 1},
    ).construct()
    dval_rawless = flc.Dataset(
        X,
        label=y,
        params={"device_type": "cpu", "min_data_in_bin": 1, "min_data_in_leaf": 1},
    ).construct()
    with pytest.raises(flc.basic.FalcataError, match="Cannot enable split_axis=sparse_oblique"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": "regression",
                "metric": "l2",
                "split_axis": "sparse_oblique",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=1,
            valid_sets=[dval_rawless],
        )
    # Also verify direct validation scoring on a trained oblique booster rejects a raw-less Dataset.
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "metric": "l2",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "verbose": -1,
        },
        dtrain,
        num_boost_round=1,
        keep_training_booster=True,
    )
    with pytest.raises(flc.basic.FalcataError, match="raw feature values"):
        bst.add_valid(dval_rawless, "val")


def test_sparse_oblique_rejects_extra_trees_and_dataframe_export():
    rng = np.random.default_rng(71)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1]).astype(np.float32)
    with pytest.raises(flc.basic.FalcataError, match="extra_trees"):
        flc.train(
            {
                "device_type": "cpu",
                "objective": "regression",
                "split_axis": "sparse_oblique",
                "extra_trees": True,
                "num_leaves": 4,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=2,
    )
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst.trees_to_dataframe()
    if os.environ.get("TASK", "") == "cuda":
        det_preds = []
        for _ in range(2):
            bst_det = flc.train(
                {
                    "device_type": "cuda",
                    "objective": "regression",
                    "split_axis": "sparse_oblique",
                    "deterministic": True,
                    "num_leaves": 4,
                    "min_data_in_leaf": 5,
                    "seed": 17,
                    "verbose": -1,
                },
                flc.Dataset(X, label=y, params={"split_axis": "sparse_oblique", "device_type": "cuda"}),
                num_boost_round=3,
            )
            det_preds.append(bst_det.predict(X))
        np.testing.assert_array_equal(det_preds[0], det_preds[1])
    # Large exponent where P**exponent overflows int32 must clamp cleanly to max_num_projections.
    bst_hi_exp = flc.train(
        {
            "device_type": "cpu",
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_num_projections_exponent": 20.0,
            "sparse_oblique_max_num_projections": 32,
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=2,
    )
    assert np.all(np.isfinite(bst_hi_exp.predict(X)))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_sparse_oblique_small_scale_features_split(device):
    # Small-scale inputs (span ~ 3e-13) must not be dropped by an absolute span cutoff.
    X = np.array([[0.0], [1e-13], [2e-13], [3e-13]], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    bst = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    preds = bst.predict(X)
    assert preds[0] < 0.25
    assert preds[1] < 0.25
    assert preds[2] > 0.75
    assert preds[3] > 0.75

    # Float64 timestamp-scale inputs whose differences fall below float32 precision must also split.
    X64 = np.array([[1e9], [1e9 + 1.0], [1e9 + 2.0], [1e9 + 3.0]], dtype=np.float64)
    bst64 = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X64, label=y),
        num_boost_round=1,
    )
    p64 = bst64.predict(X64)
    assert p64[0] < 0.25
    assert p64[1] < 0.25
    assert p64[2] > 0.75
    assert p64[3] > 0.75

    # Large-offset float64 inputs (1e13 + {0,1,2,3}) must also not be dropped by a relative span cutoff.
    X64_off = np.array([[1e13], [1e13 + 1.0], [1e13 + 2.0], [1e13 + 3.0]], dtype=np.float64)
    bst64_off = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X64_off, label=y),
        num_boost_round=1,
    )
    p64_off = bst64_off.predict(X64_off)
    assert p64_off[0] < 0.25
    assert p64_off[1] < 0.25
    assert p64_off[2] > 0.75
    assert p64_off[3] > 0.75

    # Large-offset multi-feature float64 with standard_deviation normalization must not suffer
    # catastrophic cancellation in variance (Welford) so multi-term oblique splits still succeed.
    rng = np.random.default_rng(79)
    u = rng.normal(size=(200, 2)).astype(np.float64)
    X64_std = u + 1e9
    y_std = ((u[:, 0] + u[:, 1]) > 0.0).astype(np.float32)
    bst64_std = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_normalization": "standard_deviation",
            "sparse_oblique_weights": "binary",
            "sparse_oblique_num_projections_exponent": 5.0,
            "sparse_oblique_projection_density_factor": 2.0,
            "sparse_oblique_max_num_projections": 32,
            "num_leaves": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X64_std, label=y_std),
        num_boost_round=1,
    )
    p_std = bst64_std.predict(X64_std)
    assert float(np.mean((p_std > 0.5) == (y_std > 0.5))) > 0.92


@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_sparse_oblique_rejects_quantized_modes(quant_mode):
    rng = np.random.default_rng(73)
    X = rng.normal(size=(100, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1]).astype(np.float32)
    with pytest.raises(flc.basic.FalcataError, match="quant"):
        flc.train(
            {
                "device_type": "cuda",
                "objective": "regression",
                "split_axis": "sparse_oblique",
                "quant_mode": quant_mode,
                "num_leaves": 4,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


def test_sparse_oblique_float64_input_formats_parity():
    # Verify Dataset::raw_data_double_ is populated consistently across dense numpy, CSR, CSC,
    # pandas DataFrame, and pyarrow Table inputs (including float64 timestamp scale + NaNs).
    X = np.array(
        [
            [1e9 + 0.0, 10.0],
            [1e9 + 1.0, np.nan],
            [1e9 + 2.0, 20.0],
            [1e9 + 3.0, 30.0],
            [1e9 + 0.5, 11.0],
            [1e9 + 2.5, 25.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "learning_rate": 1.0,
        "verbose": -1,
    }
    p_np = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1).predict(X)
    assert float(np.mean(p_np[y == 0.0])) < 0.25
    assert float(np.mean(p_np[y == 1.0])) > 0.75

    for data in (sparse.csr_matrix(X), sparse.csc_matrix(X), np.asfortranarray(X)):
        p = flc.train(params, flc.Dataset(data, label=y), num_boost_round=1).predict(X)
        np.testing.assert_allclose(p, p_np, rtol=1e-6, atol=1e-6)

    import importlib  # noqa: PLC0415

    try:
        pd = importlib.import_module("pandas")
        df = pd.DataFrame(X, columns=["ts", "v"])
        p_pd = flc.train(params, flc.Dataset(df, label=y), num_boost_round=1).predict(X)
        np.testing.assert_allclose(p_pd, p_np, rtol=1e-6, atol=1e-6)
    except ImportError:
        pass

    try:
        pa = importlib.import_module("pyarrow")
        tbl = pa.table({"ts": X[:, 0], "v": X[:, 1]})
        p_pa = flc.train(params, flc.Dataset(tbl, label=y), num_boost_round=1).predict(X)
        np.testing.assert_allclose(p_pa, p_np, rtol=1e-6, atol=1e-6)
    except ImportError:
        pass


def test_sparse_oblique_save_binary_rejected(tmp_path):
    X = np.array([[1e9], [1e9 + 1.0], [1e9 + 2.0], [1e9 + 3.0]], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    ds = flc.Dataset(
        X,
        label=y,
        params={"split_axis": "sparse_oblique", "min_data_in_bin": 1},
    ).construct()
    with pytest.raises(flc.basic.FalcataError, match="SaveBinaryFile"):
        ds.save_binary(str(tmp_path / "oblique.bin"))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_sparse_oblique_unlimited_depth_past_64(device):
    n = 68
    X = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
    # With r > 1 + sqrt(2) and boost_from_average=False, greedy leaf-wise splitting peels off
    # the single largest remaining point at every step, producing a depth (n - 1) = 67 > 64 chain.
    y = (2.6 ** np.arange(n, dtype=np.float64)).astype(np.float32)
    params = {
        "objective": "regression",
        "device_type": device,
        "boost_from_average": False,
        "split_axis": "sparse_oblique",
        "sparse_oblique_normalization": "none",
        "sparse_oblique_weights": "binary",
        "sparse_oblique_num_projections_exponent": 2.0,
        "sparse_oblique_seed": 7,
        "num_leaves": n,
        "max_depth": -1,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_gain_to_split": 0.0,
        "lambda_l2": 0.0,
        "learning_rate": 1.0,
        "verbose": -1,
        "num_threads": 2,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    root = bst.dump_model()["tree_info"][0]["tree_structure"]

    def _depth(node):
        if "leaf_index" in node:
            return 0
        return 1 + max(_depth(node["left_child"]), _depth(node["right_child"]))

    assert _depth(root) > 64


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
@pytest.mark.parametrize("inf_val", [np.inf, -np.inf])
def test_sparse_oblique_rejects_infinite_values(device, inf_val):
    X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [inf_val, 4.0]], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    params = {
        "objective": "regression",
        "device_type": device,
        "split_axis": "sparse_oblique",
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "verbose": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="infinite feature values"):
        flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_sparse_oblique_large_negative_values_threshold_no_overflow(device):
    X = np.array([[-1.3e308], [-1.2e308], [-1.1e308], [-1.0e308]], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    params = {
        "objective": "regression",
        "device_type": device,
        "split_axis": "sparse_oblique",
        "sparse_oblique_normalization": "none",
        "sparse_oblique_weights": "binary",
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_gain_to_split": 0.0,
        "lambda_l2": 0.0,
        "learning_rate": 1.0,
        "num_leaves": 2,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    preds = bst.predict(X)
    np.testing.assert_allclose(preds, y, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
@pytest.mark.parametrize("split_mode", ["adaptive", "exact"])
def test_sparse_oblique_adaptive_and_exact_resolve_tight_cluster(device, split_mode):
    # Place 200 tight points near x0 + x1 in [0, 1e-4] plus 20 low and 20 high symmetric outliers
    # at -100 and +100 with y = 0.0. In a 1-split stump (num_leaves=2), a 128-bin uniform histogram
    # collapses the entire [0, 1e-4] cluster into a single bin and cannot resolve the boundary at 5e-5,
    # whereas exact/adaptive splitting resolves it directly in one split.
    rng = np.random.default_rng(701)
    n_tight = 200
    n_out = 20
    z_tight = rng.uniform(0.0, 1e-4, size=n_tight)
    x0_t = 0.5 * z_tight + rng.normal(0.0, 1e-6, size=n_tight)
    x1_t = z_tight - x0_t
    y_t = np.where(x0_t + x1_t > 5e-5, 2.0, -2.0)

    x0_o = np.concatenate([np.full(n_out, -50.0), np.full(n_out, 50.0)])
    x1_o = np.concatenate([np.full(n_out, -50.0), np.full(n_out, 50.0)])
    y_o = np.zeros(2 * n_out)

    X = np.column_stack([np.concatenate([x0_t, x0_o]), np.concatenate([x1_t, x1_o])]).astype(np.float64)
    y = np.concatenate([y_t, y_o]).astype(np.float32)

    params = {
        "device_type": device,
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "sparse_oblique_weights": "binary",
        "sparse_oblique_normalization": "none",
        "sparse_oblique_split_mode": split_mode,
        "sparse_oblique_exact_threshold": 256,
        "num_leaves": 2,
        "min_data_in_leaf": 10,
        "learning_rate": 1.0,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    preds = bst.predict(X[:n_tight])
    rmse = float(np.sqrt(np.mean((preds - y[:n_tight]) ** 2)))
    assert rmse < 0.45

    # Contrast with pure histogram mode, which collapses the tight cluster into one bin.
    bst_hist = flc.train(
        {**params, "sparse_oblique_split_mode": "histogram"},
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    rmse_hist = float(np.sqrt(np.mean((bst_hist.predict(X[:n_tight]) - y[:n_tight]) ** 2)))
    assert rmse_hist > 1.5
    assert rmse < rmse_hist - 1.0


@_skip_if_no_cuda
@pytest.mark.parametrize("n_rows", [180, 400, 700])
def test_sparse_oblique_exact_cpu_cuda_parity_across_node_sizes(n_rows):
    # Exercises all three GPU exact paths: <=256 shared bitonic, 257..512 shared bitonic, and >512 CUB sort.
    rng = np.random.default_rng(800 + n_rows)
    X = rng.normal(size=(n_rows, 6)).astype(np.float64)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] + 0.2 * rng.normal(size=n_rows)).astype(np.float32)
    common = {
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "sparse_oblique_split_mode": "exact",
        "sparse_oblique_weights": "continuous",
        "sparse_oblique_num_projections_exponent": 1.2,
        "num_leaves": 8,
        "min_data_in_leaf": 12,
        "learning_rate": 0.15,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=6)
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), atol=1e-4, rtol=1e-4)

    # Bit-repeatability on CUDA exact path.
    b_gpu2 = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=6)
    np.testing.assert_array_equal(b_gpu.predict(X), b_gpu2.predict(X))


@_skip_if_no_cuda
def test_sparse_oblique_cuda_exact_no_fma_cancellation_drift():
    # Identical columns spanning 0..6 with min_max normalization produce weights +-1/6 in binary mode.
    # Without FMA-free arithmetic on CUDA, NVCC fma.rn.f64 generates phantom non-zero residuals
    # that host -ffp-contract=off inference evaluates as exact 0.0.
    vals = np.repeat(np.arange(7, dtype=np.float64), 30)
    X = np.column_stack([vals, vals])
    # Target depends on row order, NOT on vals (constant conditional mean per value 0..6):
    # only a phantom FMA split within identical columns could ever produce non-zero gain!
    y = np.tile(np.linspace(-1.0, 1.0, 30, dtype=np.float32), 7)
    common = {
        "objective": "regression",
        "split_axis": "sparse_oblique",
        "sparse_oblique_split_mode": "exact",
        "sparse_oblique_weights": "binary",
        "sparse_oblique_normalization": "min_max",
        "num_leaves": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.5,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=2)
    b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=2)
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), atol=1e-12, rtol=1e-12)
    # No spurious split should fire at all (constant predictions equal to mean(y) == 0).
    np.testing.assert_allclose(b_gpu.predict(X), 0.0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
def test_sparse_oblique_mhld_all_objectives_and_wide_screening(device, objective):
    rng = np.random.default_rng(909)
    n = 900
    p = 24  # > sparse_oblique_mhld_max_features=8 to test feature screening
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin1 = 1.2 * X[:, 0] - 1.1 * X[:, 1] + 0.9 * X[:, 2] - 0.8 * X[:, 3]
    lin2 = -0.9 * X[:, 0] + 1.0 * X[:, 2] + 1.1 * X[:, 4]
    if objective == "regression":
        y = (lin1 + 0.3 * rng.normal(size=n)).astype(np.float32)
    elif objective == "binary":
        y = (lin1 > 0.0).astype(np.float32)
    else:
        scores = np.column_stack([lin1, lin2, -0.5 * (lin1 + lin2)])
        y = np.argmax(scores, axis=1).astype(np.float32)

    params = {
        "device_type": device,
        "objective": objective,
        "split_axis": "sparse_oblique",
        "sparse_oblique_weights": "mhld",
        "sparse_oblique_split_mode": "adaptive",
        "sparse_oblique_exact_threshold": 256,
        "sparse_oblique_mhld_max_features": 8,
        "sparse_oblique_mhld_reg": 1e-3,
        "num_leaves": 12,
        "min_data_in_leaf": 15,
        "learning_rate": 0.15,
        "verbose": -1,
    }
    if objective == "multiclass":
        params["num_class"] = 3
    bst = flc.train(params, flc.Dataset(X[:700], label=y[:700]), num_boost_round=15)
    preds = bst.predict(X[700:])
    if objective == "regression":
        rmse = float(np.sqrt(np.mean((preds - y[700:]) ** 2)))
        assert rmse < 0.9
    elif objective == "binary":
        acc = float(np.mean((preds > 0.5) == y[700:]))
        assert acc > 0.88
    else:
        acc = float(np.mean(np.argmax(preds, axis=1) == y[700:]))
        assert acc > 0.85


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_sparse_oblique_mhld_wide_single_feature_offset_tiny_scale_and_nan(device):
    rng = np.random.default_rng(1013)

    # 1. Wide dataset (P=127 > 64 axis sample cap) with a single predictive column (#4).
    #    MHLD must preserve single-feature supervised directions rather than discarding nnz == 1.
    X_wide = rng.integers(0, 2, size=(256, 127)).astype(np.float32)
    y_wide = X_wide[:, 4].astype(np.float32)
    bst_wide = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_weights": "mhld",
            "sparse_oblique_split_mode": "exact",
            "sparse_oblique_mhld_max_features": 8,
            "num_leaves": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X_wide, label=y_wide),
        num_boost_round=1,
    )
    mse_wide = float(np.mean((bst_wide.predict(X_wide) - y_wide) ** 2))
    assert mse_wide < 1e-6

    # 2. Large common offset (1e10) with normalization="none" must not suffer covariance cancellation.
    X_base = rng.normal(size=(300, 2)).astype(np.float64)
    y_diag = np.where(X_base[:, 0] + X_base[:, 1] > 0.0, 1.0, -1.0).astype(np.float32)
    X_off = X_base + 1e10
    bst_off = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_weights": "mhld",
            "sparse_oblique_normalization": "none",
            "sparse_oblique_split_mode": "exact",
            "num_leaves": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X_off, label=y_diag),
        num_boost_round=1,
    )
    mse_off = float(np.mean((bst_off.predict(X_off) - y_diag) ** 2))
    assert mse_off < 0.08

    # 3. Tiny-scale features (1e-7) with normalization="none" must keep relative ridge & pivot scaling.
    X_tiny = X_base * 1e-7
    bst_tiny = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_weights": "mhld",
            "sparse_oblique_normalization": "none",
            "sparse_oblique_split_mode": "exact",
            "num_leaves": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X_tiny, label=y_diag),
        num_boost_round=1,
    )
    mse_tiny = float(np.mean((bst_tiny.predict(X_tiny) - y_diag) ** 2))
    assert mse_tiny < 0.08

    # 4. NaN values + bagging + feature_fraction_bynode + MHLD must run cleanly without NaN predictions.
    X_nan = rng.normal(size=(400, 8)).astype(np.float32)
    y_nan = (X_nan[:, 0] - X_nan[:, 1] + 0.5 * X_nan[:, 2]).astype(np.float32)
    X_nan[rng.random(X_nan.shape) < 0.15] = np.nan
    bst_nan = flc.train(
        {
            "device_type": device,
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "sparse_oblique_mhld": True,
            "sparse_oblique_split_mode": "adaptive",
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "feature_fraction_bynode": 0.75,
            "num_leaves": 8,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
        },
        flc.Dataset(X_nan, label=y_nan),
        num_boost_round=5,
    )
    preds_nan = bst_nan.predict(X_nan)
    assert np.all(np.isfinite(preds_nan))


@_skip_if_no_cuda
def test_sparse_oblique_mhld_cpu_cuda_parity_and_validation():
    rng = np.random.default_rng(955)
    X = rng.normal(size=(500, 10)).astype(np.float32)
    y = ((X[:, 0] - X[:, 1] + 0.7 * X[:, 2] - 0.5 * X[:, 3]) > 0.0).astype(np.float32)
    common = {
        "objective": "binary",
        "split_axis": "sparse_oblique",
        "sparse_oblique_weights": "continuous",
        "sparse_oblique_mhld": True,
        "sparse_oblique_split_mode": "adaptive",
        "sparse_oblique_exact_threshold": 256,
        "sparse_oblique_mhld_max_features": 6,
        "num_leaves": 8,
        "min_data_in_leaf": 15,
        "learning_rate": 0.15,
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=8)
    b_gpu = flc.train({**common, "device_type": "cuda"}, flc.Dataset(X, label=y), num_boost_round=8)
    assert float(np.corrcoef(b_cpu.predict(X), b_gpu.predict(X))[0, 1]) > 0.99

    # Bit-exact determinism on CUDA exact + MHLD.
    exact_mhld = {
        **common,
        "device_type": "cuda",
        "sparse_oblique_weights": "mhld",
        "sparse_oblique_split_mode": "exact",
    }
    b_det1 = flc.train(exact_mhld, flc.Dataset(X, label=y), num_boost_round=5)
    b_det2 = flc.train(exact_mhld, flc.Dataset(X, label=y), num_boost_round=5)
    np.testing.assert_array_equal(b_det1.predict(X), b_det2.predict(X))

    # Edge case: 1-row dataset with min_data_in_leaf=0 must not crash.
    X1 = np.array([[1.0, 2.0]], dtype=np.float32)
    y1 = np.array([0.5], dtype=np.float32)
    for dev in ["cpu", "cuda"]:
        b1 = flc.train(
            {
                "device_type": dev,
                "objective": "regression",
                "split_axis": "sparse_oblique",
                "sparse_oblique_weights": "mhld",
                "sparse_oblique_split_mode": "exact",
                "min_data_in_leaf": 0,
                "min_data_in_bin": 1,
                "verbose": -1,
            },
            flc.Dataset(X1, label=y1),
            num_boost_round=1,
        )
        assert np.all(np.isfinite(b1.predict(X1)))

    # Parameter validation checks.
    with pytest.raises(flc.basic.FalcataError, match="Unknown sparse_oblique_split_mode"):
        flc.train(
            {"split_axis": "sparse_oblique", "sparse_oblique_split_mode": "bogus", "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    for bad_params, msg in [
        ({"sparse_oblique_mhld_max_features": 1}, "sparse_oblique_mhld_max_features"),
        ({"sparse_oblique_mhld_max_features": 33}, "sparse_oblique_mhld_max_features"),
        ({"sparse_oblique_exact_threshold": 1}, "sparse_oblique_exact_threshold"),
    ]:
        with pytest.raises(flc.basic.FalcataError, match=msg):
            flc.train(
                {"split_axis": "sparse_oblique", **bad_params, "verbose": -1},
                flc.Dataset(X, label=y),
                num_boost_round=1,
            )


def _oblique_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 5))
    y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
    params = {"objective": "binary", "split_axis": "sparse_oblique", "num_leaves": 7, "device_type": "cpu"}
    return flc.train({**params, "num_threads": 2, "verbose": -1}, flc.Dataset(X, label=y), 15), X


def test_sparse_oblique_text_model_is_refused_by_readers_without_oblique_support():
    # LightGBM ignores lines it does not know but requires split_feature, so oblique trees must not write one (#1153)
    booster, X = _oblique_model()
    # with a tree_sizes line LightGBM parses in parallel, and the error would end the process instead of raising
    assert "\ntree_sizes=" not in booster.model_to_string()
    assert "\noblique_tree_sizes=" in booster.model_to_string()
    trees = booster.model_to_string().split("\nend of trees")[0].split("\nTree=")[1:]
    assert any("num_oblique=" in t for t in trees)
    for tree in trees:
        assert ("\nsplit_feature=" in tree) == ("\nnum_oblique=" not in tree)

    lightgbm = pytest.importorskip("lightgbm")
    with pytest.raises(lightgbm.basic.LightGBMError, match="split_feature"):
        lightgbm.Booster(model_str=booster.model_to_string())


def test_sparse_oblique_text_model_from_before_1_5_still_loads():
    booster, X = _oblique_model()
    text = booster.model_to_string()
    # the old writer used split_feature= in every tree; without tree_sizes= the blocks are found by scanning
    old = "\n".join(line for line in text.split("\n") if not line.startswith("oblique_tree_sizes="))
    old = old.replace("\noblique_split_feature=", "\nsplit_feature=")
    assert old.count("\nsplit_feature=") == booster.num_trees()
    loaded = flc.Booster(model_str=old)
    np.testing.assert_array_equal(loaded.predict(X), booster.predict(X))
    assert loaded.model_to_string().count("\noblique_split_feature=") == text.count("\noblique_split_feature=")

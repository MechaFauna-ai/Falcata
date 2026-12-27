"""Tests for Feature 8: p >> n ultra-wide omics (mtry-only CPU+CUDA, weighted/group sampling, streaming)."""

import os

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_wide_omics(n: int = 350, p: int = 4000, n_planted: int = 8, seed: int = 42, add_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    weights = np.array([2.0, -1.8, 1.6, -1.5, 1.4, -1.3, 1.2, -1.1][:n_planted], dtype=np.float32)
    y = (X[:, :n_planted] @ weights + rng.normal(scale=0.5, size=n)).astype(np.float32)
    if add_nans:
        mask = rng.random(X.shape) < 0.05
        X[mask] = np.nan
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
def test_wide_p_gt_n_recovery_and_nans(device, boosting):
    """Wide p >> n (4,000 features, 350 samples) recovers planted features with mtry-only histograms."""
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
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    if boosting == "rf":
        params.update({"bagging_fraction": 0.632, "bagging_freq": 1})

    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    bst = flc.train(params, dtr, num_boost_round=120)
    preds = bst.predict(X_te, device="cpu")
    corr = float(np.corrcoef(y_te, preds)[0, 1])
    assert corr > 0.55

    imp = bst.feature_importance(importance_type="gain")
    top20 = set(np.argsort(imp)[-20:].tolist())
    recovered = len(top20.intersection(set(range(6))))
    assert recovered >= 5

    if device == "cpu":
        # Verify mtry-only bynode_only CPU fast path matches reference force_row_wise exactly.
        bst_ref = flc.train({**params, "force_row_wise": True}, dtr, num_boost_round=20)
        bst_fast = flc.train(params, dtr, num_boost_round=20)
        np.testing.assert_allclose(bst_fast.predict(X_te), bst_ref.predict(X_te), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_split_select_weights_and_always_split_variables(device):
    """split_select_weights=0 blocks a feature; always_split_variables forces inclusion at tiny mtry."""
    X, y = _make_wide_omics(n=300, p=2048, n_planted=4, seed=77)

    # Zero weight on strongest planted feature 0 must prevent it from ever being split on.
    w = [1.0] * 2048
    w[0] = 0.0
    params_w = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.05,
        "split_select_weights": w,
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst_w = flc.train(params_w, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=25)
    splits_w = bst_w.feature_importance(importance_type="split")
    assert splits_w[0] == 0
    assert splits_w[1] > 0

    # always_split_variables=[0] with tiny feature_fraction_bynode guarantees feature 0 is always tested & used.
    params_a = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.002,
        "always_split_variables": [0],
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst_a = flc.train(params_a, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=15)
    splits_a = bst_a.feature_importance(importance_type="split")
    assert splits_a[0] >= 5


@pytest.mark.parametrize("device", DEVICES)
def test_feature_groups_blockforest_sampling(device):
    """feature_groups + feature_group_weights elevate a small clinical group buried in wide omics."""
    X, y = _make_wide_omics(n=300, p=2048, n_planted=4, seed=99)
    # Group 0: 8 clinical features (containing planted 0..3); Group 1: 2040 omics noise features.
    groups = [0] * 8 + [1] * 2040
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.05,
        "feature_groups": groups,
        "feature_group_weights": [5.0, 1.0],
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=30)
    gain = bst.feature_importance(importance_type="gain")
    clin_share = float(np.sum(gain[:8]) / max(1e-12, float(np.sum(gain))))
    assert clin_share > 0.70


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_wide_resident_vs_out_of_core_streaming_exact_parity():
    """Chunked out-of-core GPU column streaming must produce bit-identical trees to GPU-resident slab."""
    X, y = _make_wide_omics(n=400, p=3000, n_planted=6, seed=2026)
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.02,
        "wide_bynode_histograms": True,
        "device_type": "cuda",
        "verbose": -1,
        "seed": 123,
    }
    old_env = os.environ.get("FALCATA_WIDE_GPU_COL_BUDGET_MB")
    try:
        # Resident mode (large budget -> single GPU slab)
        os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = "1024"
        b_res = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "cuda"}), num_boost_round=15)
        p_res = b_res.predict(X, device="cpu")

        # Out-of-core streaming mode (0 MB budget -> stream only sampled mtry columns per node)
        os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = "0"
        b_str = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "cuda"}), num_boost_round=15)
        p_str = b_str.predict(X, device="cpu")
    finally:
        if old_env is None:
            os.environ.pop("FALCATA_WIDE_GPU_COL_BUDGET_MB", None)
        else:
            os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = old_env

    np.testing.assert_allclose(p_res, p_str, rtol=0.0, atol=0.0)


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA not available")
def test_cuda_rejects_node_sampling_it_cannot_apply():
    """Node sampling options raise when the learner would otherwise ignore them (here: a categorical feature)."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 5, 300), rng.normal(size=(300, 4))])
    y = X[:, 1] + 0.1 * rng.normal(size=300)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "split_select_weights": [1.0, 1.0, 0.0, 1.0, 1.0],
        "verbose": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="split_select_weights"):
        flc.train(params, flc.Dataset(X, label=y, categorical_feature=[0], params={"device_type": "cuda"}), 2)

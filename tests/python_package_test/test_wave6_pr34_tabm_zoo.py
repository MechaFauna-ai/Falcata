# coding: utf-8
"""Tests for Wave 6 PR 34: Native C++/CUDA Multi-Config TabM-mini Zoo in DiverseEnsemble."""

import os
import pickle

import numpy as np
import pytest

from falcata.diverse_ensemble import DiverseEnsemble, _neural_configs_native

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))]


def test_neural_configs_native_catalog_boundaries():
    std = _neural_configs_native("regression", "standard", n_rows=2000, n_num=10, n_cat=0, is_cuda=True)
    assert [c["name"] for c in std] == ["tabm_neural"]

    max_reg_gpu = _neural_configs_native("regression", "max", n_rows=2000, n_num=10, n_cat=0, is_cuda=True)
    assert [c["name"] for c in max_reg_gpu] == ["tabm_neural", "tabm_regularized", "tabm_wide"]
    assert max_reg_gpu[1]["dropout"] > max_reg_gpu[0]["dropout"] > max_reg_gpu[2]["dropout"]
    assert max_reg_gpu[2]["hidden_dim"] == 256

    max_bin_wide_gpu = _neural_configs_native("binary", "max", n_rows=60000, n_num=170, n_cat=0, is_cuda=True)
    assert [c["name"] for c in max_bin_wide_gpu] == ["tabm_neural", "tabm_regularized"]

    max_cpu_small = _neural_configs_native("binary", "max", n_rows=800, n_num=8, n_cat=0, is_cuda=False)
    assert [c["name"] for c in max_cpu_small] == ["tabm_neural", "tabm_regularized"]

    max_cpu_large = _neural_configs_native("binary", "max", n_rows=5000, n_num=8, n_cat=0, is_cuda=False)
    assert [c["name"] for c in max_cpu_large] == ["tabm_neural"]

    # Explicit override of k_members/hidden_dim/max_epochs preserves single custom config.
    custom = _neural_configs_native(
        "regression", "max", n_rows=2000, n_num=10, n_cat=0, is_cuda=True, default_k_members=12
    )
    assert [c["name"] for c in custom] == ["tabm_neural"]
    assert custom[0]["k_members"] == 12


@pytest.mark.parametrize("device_type", DEVICES)
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_tabm_zoo_end_to_end_pickle_and_reselect(device_type, task):
    rng = np.random.default_rng(3401)
    n = 320
    X = rng.standard_normal((n, 6)).astype(np.float32)
    X[rng.uniform(size=X.shape) < 0.08] = np.nan
    s = np.sin(1.4 * np.nan_to_num(X[:, 0])) + 1.2 * np.nan_to_num(X[:, 1]) - 0.8 * np.nan_to_num(X[:, 2]) ** 2
    if task == "regression":
        y = (s + 0.1 * rng.standard_normal(n)).astype(np.float32)
        sel = "nn_ridge"
        nc = None
    elif task == "binary":
        y = (s > np.median(s)).astype(np.float32)
        sel = "pr_auc_blend"
        nc = None
    else:
        y = np.digitize(s, bins=np.quantile(s, [1 / 3, 2 / 3])).astype(np.int32)
        sel = "nn_logistic"
        nc = 3

    de = DiverseEnsemble(
        task=task,
        num_class=nc,
        preset="max",
        nfold=3,
        num_boost_round=20,
        early_stopping_rounds=5,
        selector=sel,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=True,
        meta_learner="auto" if task != "multiclass" else "linear",
        successive_halving=False,
        n_repeats=1,
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)

    nt_names = [sp.name for sp in de.specs_ if sp.params.get("model_type") == "neural_tabular"]
    expected_min = 3 if device_type == "cuda" else 2
    assert len(nt_names) >= expected_min
    assert "tabm_neural" in nt_names
    assert "tabm_regularized" in nt_names
    if device_type == "cuda":
        assert "tabm_wide" in nt_names

    p = de.predict(X[:25])
    assert np.all(np.isfinite(p))
    if task == "multiclass":
        assert p.shape == (25, 3)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)

    # Pickle roundtrip preserves multi-config zoo predictions identically.
    restored = pickle.loads(pickle.dumps(de))
    np.testing.assert_allclose(p, restored.predict(X[:25]), rtol=1e-12, atol=1e-12)

    # Re-selecting in probability space (binary) or margin space works seamlessly across zoo configs.
    if task == "binary":
        de.select(method="prob_mean")
        p_prob = de.predict(X[:25])
        assert np.all(np.isfinite(p_prob))
        assert np.all((p_prob >= 0.0) & (p_prob <= 1.0))
        de.select(method="nn_logistic")
        p_raw = de.predict(X[:25])
        assert np.all(np.isfinite(p_raw))


def test_tabm_zoo_legacy_pickle_compat_and_time_limit():
    rng = np.random.default_rng(3402)
    X = rng.standard_normal((240, 5)).astype(np.float32)
    y = (1.5 * X[:, 0] - X[:, 1] + 0.1 * rng.standard_normal(240)).astype(np.float32)
    de = DiverseEnsemble(
        task="regression",
        preset="max",
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=True,
        meta_learner="linear",
        successive_halving=False,
        n_repeats=1,
        time_limit=30.0,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)
    p_orig = de.predict(X[:20])
    assert np.all(np.isfinite(p_orig))

    # Simulate pre-PR34 legacy pickle state (single neural_model_ without zoo attributes) and verify exact parity.
    de_single = DiverseEnsemble(
        task="regression",
        preset="standard",
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=True,
        meta_learner="linear",
        successive_halving=False,
        n_repeats=1,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)
    p_single = de_single.predict(X[:20])
    st = de_single.__getstate__()
    for k in ("neural_zoo_models_", "_neural_spec_indices_", "_neural_selected_entries_", "_l2_neural_entries"):
        st.pop(k, None)
    restored = DiverseEnsemble.__new__(DiverseEnsemble)
    restored.__setstate__(st)
    assert len(restored.neural_zoo_models_) == 1
    np.testing.assert_allclose(restored.predict(X[:20]), p_single, rtol=1e-12, atol=1e-12)


def test_tabm_zoo_device_override_multiclass_neural_only_and_compress_parity():
    rng = np.random.default_rng(3403)
    X = rng.standard_normal((240, 5)).astype(np.float32)
    y_reg = (np.sin(X[:, 0]) + 0.8 * X[:, 1]).astype(np.float32)
    y_mc = np.digitize(y_reg, bins=np.quantile(y_reg, [1 / 3, 2 / 3])).astype(np.int32)

    # base_params={"device_type": "cpu"} must override default device_type="cuda" for neural catalog & models.
    de_cpu = DiverseEnsemble(
        task="regression",
        preset="max",
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=True,
        meta_learner="linear",
        successive_halving=False,
        n_repeats=1,
        base_params={"num_threads": 2, "device_type": "cpu"},
        seed=42,
    ).fit(X, y_reg)
    nt_names_cpu = [sp.name for sp in de_cpu.specs_ if sp.params.get("model_type") == "neural_tabular"]
    assert nt_names_cpu == ["tabm_neural", "tabm_regularized"]
    assert all(m.device_type == "cpu" for ms in de_cpu.neural_zoo_models_ for m in ms)

    # Multi-neural compress('auto') parity & native CompositeBoosting export when mean selector weights all configs.
    de_cpu.select(method="mean")
    assert len(de_cpu._get_selected_neural_entries()) == 2
    p_mean = de_cpu.predict(X[:20])
    comp = de_cpu.compress("auto")
    np.testing.assert_allclose(comp.predict(X[:20]), p_mean, rtol=1e-6, atol=1e-6)
    bst_zoo = de_cpu.to_booster()
    assert bst_zoo.is_composite is True
    assert bst_zoo.composite_kind == "hybrid_additive"
    np.testing.assert_allclose(bst_zoo.predict(X[:20]), p_mean, rtol=1e-6, atol=1e-6)

    # Multiclass neural-only (specs=[]) must compile and predict cleanly without merge_boosters([]) crash.
    de_mc_only = DiverseEnsemble(
        task="multiclass",
        num_class=3,
        specs=[],
        preset="max",
        nfold=2,
        selector="nn_logistic",
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=True,
        meta_learner="linear",
        successive_halving=False,
        n_repeats=1,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y_mc)
    p_mc = de_mc_only.predict(X[:15])
    assert p_mc.shape == (15, 3)
    assert np.all(np.isfinite(p_mc))
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(de_mc_only.compress("auto").predict(X[:15]), p_mc, rtol=1e-6, atol=1e-6)

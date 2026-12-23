# coding: utf-8
"""Tests for Wave 6 PR 33: GPU/CPU supervised MHLD sparse oblique and GBDT-PL families in DiverseEnsemble."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.diverse_ensemble import (
    DiverseEnsemble,
    ModelSpec,
    _linear_diverse_specs,
    _sparse_oblique_specs_native,
    _spec_archetype_id,
)

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))]


def test_sparse_oblique_and_gbdt_pl_catalogs_and_archetype():
    assert _sparse_oblique_specs_native("binary", "standard", has_categoricals=True, n_orig_num=10, n_rows=1000) == []
    assert _sparse_oblique_specs_native("binary", "fast", has_categoricals=False, n_orig_num=10, n_rows=1000) == []
    std_specs = _sparse_oblique_specs_native("binary", "standard", has_categoricals=False, n_orig_num=10, n_rows=1000)
    assert [s.name for s in std_specs] == ["gbdt_sparse_oblique_mhld"]
    assert std_specs[0].archetype == 11
    assert _spec_archetype_id(ModelSpec("custom_so", {"split_axis": "sparse_oblique"}), {}) == 11

    max_specs = _sparse_oblique_specs_native("regression", "max", has_categoricals=False, n_orig_num=10, n_rows=1000)
    assert [s.name for s in max_specs] == ["gbdt_sparse_oblique_mhld", "gbdt_mhld_pure"]

    lin_reg_max = _linear_diverse_specs(
        task="regression", preset="max", n_orig_num=10, n_rows=1000, na_rate=0.0, force=False
    )
    assert any(s.name == "gbdt_pl_d4" and s.params.get("linear_split_gain") is True for s in lin_reg_max)
    lin_bin_max = _linear_diverse_specs(
        task="binary", preset="max", n_orig_num=10, n_rows=1000, na_rate=0.0, force=False
    )
    assert not any(s.name == "gbdt_pl_d4" for s in lin_bin_max)


@pytest.mark.parametrize("device_type", DEVICES)
@pytest.mark.parametrize("task", ["binary", "regression", "multiclass"])
def test_sparse_oblique_mhld_end_to_end_merge_and_export(device_type, task):
    rng = np.random.default_rng(3301)
    n = 360
    X = rng.standard_normal((n, 8)).astype(np.float32)
    X[rng.uniform(size=X.shape) < 0.05] = np.nan
    rot = 1.5 * np.nan_to_num(X[:, 0]) - 1.3 * np.nan_to_num(X[:, 1]) + 0.9 * np.nan_to_num(X[:, 2])
    if task == "binary":
        y = (rot > 0.0).astype(np.float32)
        sel = "auc_blend"
        nc = None
    elif task == "regression":
        y = (rot + 0.2 * rng.standard_normal(n)).astype(np.float32)
        sel = "nn_ridge"
        nc = None
    else:
        y = np.digitize(rot, bins=[-0.6, 0.6]).astype(np.int32)
        sel = "nn_logistic"
        nc = 3

    specs = [
        ModelSpec("gbdt_base", {"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08}, num_boost_round=25),
        ModelSpec(
            "gbdt_so_mhld",
            {
                "split_axis": "sparse_oblique",
                "sparse_oblique_weights": "continuous",
                "sparse_oblique_mhld": True,
                "sparse_oblique_split_mode": "adaptive",
                "sparse_oblique_max_num_projections": 32,
                "max_depth": 4,
                "num_leaves": 15,
                "learning_rate": 0.08,
            },
            num_boost_round=25,
        ),
    ]
    de = DiverseEnsemble(
        task=task,
        num_class=nc,
        specs=specs,
        nfold=3,
        selector=sel,
        include_oblique=True,
        feature_interactions=False,
        groupby_aggs=False,
        include_linear_trees=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)

    p_de = de.predict(X[:30])
    assert np.all(np.isfinite(p_de))
    bst = de.to_booster()
    p_bst = bst.predict(X[:30])
    np.testing.assert_allclose(p_de, p_bst, rtol=1e-6, atol=1e-6)
    reloaded = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(p_de, reloaded.predict(X[:30]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p_de, pickle.loads(pickle.dumps(de)).predict(X[:30]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device_type", DEVICES)
def test_gbdt_pl_regression_and_monotone_guard(device_type):
    rng = np.random.default_rng(3302)
    n = 360
    X = rng.standard_normal((n, 6)).astype(np.float32)
    y = (2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] + 0.1 * rng.standard_normal(n)).astype(np.float32)

    specs = [
        ModelSpec("gbdt_base", {"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08}, num_boost_round=25),
        ModelSpec(
            "gbdt_pl_d4",
            {
                "linear_tree": True,
                "linear_split_gain": True,
                "linear_pl_max_features": 4,
                "linear_lambda": 5.0,
                "max_depth": 4,
                "num_leaves": 15,
                "min_data_in_leaf": 20,
                "learning_rate": 0.08,
            },
            num_boost_round=25,
        ),
    ]
    de = DiverseEnsemble(
        task="regression",
        specs=specs,
        nfold=3,
        selector="nn_ridge",
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)
    p = de.predict(X[:25])
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p, pickle.loads(pickle.dumps(de)).predict(X[:25]), rtol=1e-12, atol=1e-12)

    # monotone_constraints must cleanly filter out both linear_split_gain and sparse_oblique in auto mode.
    de_mono = DiverseEnsemble(
        task="regression",
        preset="automl",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_sparse_oblique="auto",
        device_type=device_type,
        base_params={"num_threads": 2, "monotone_constraints": [1, -1, 0, 0, 0, 0]},
        seed=42,
    ).fit(X, y)
    assert not any(sp.params.get("linear_split_gain") for sp in de_mono.specs_)
    assert not any(sp.params.get("split_axis") == "sparse_oblique" for sp in de_mono.specs_)
    assert np.all(np.isfinite(de_mono.predict(X[:15])))

    # lambda_l1 > 0 must filter gbdt_pl_d4 while retaining compatible gbdt_linear_d4.
    de_l1 = DiverseEnsemble(
        task="regression",
        preset="automl",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        device_type=device_type,
        base_params={"num_threads": 2, "lambda_l1": 0.1},
        seed=42,
    ).fit(X, y)
    assert any(sp.name == "gbdt_linear_d4" for sp in de_l1.specs_)
    assert not any(sp.params.get("linear_split_gain") for sp in de_l1.specs_)
    assert np.all(np.isfinite(de_l1.predict(X[:15])))


def test_sparse_oblique_auto_mode_inf_deterministic_and_legacy_pickle():
    with pytest.raises(ValueError, match="include_sparse_oblique"):
        DiverseEnsemble(include_sparse_oblique="invalid")
    with pytest.raises(ValueError, match="incompatible with compression"):
        DiverseEnsemble(include_sparse_oblique=True, compression="quickscorer")

    rng = np.random.default_rng(3303)
    X = rng.standard_normal((240, 6)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] > 0).astype(np.float32)

    # Auto mode on preset="max" with small_n_scaling=False still enables MHLD sparse oblique;
    # preset="standard" keeps it off by default so standard stays 100% CUDA-predictable/compressible.
    de_std = DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=5,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)
    assert not any(sp.name == "gbdt_sparse_oblique_mhld" for sp in de_std.specs_)

    de_auto = DiverseEnsemble(
        task="binary",
        preset="max",
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=5,
        small_n_scaling=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        successive_halving=False,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)
    assert any(sp.name == "gbdt_sparse_oblique_mhld" for sp in de_auto.specs_)
    assert any(sp.name == "gbdt_mhld_pure" for sp in de_auto.specs_)

    # ±inf feature values must be skipped cleanly in auto mode and rejected explicitly for True.
    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    de_inf = DiverseEnsemble(
        task="binary",
        preset="max",
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=5,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        successive_halving=False,
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X_inf, y)
    assert not any(sp.name == "gbdt_sparse_oblique_mhld" for sp in de_inf.specs_)
    with pytest.raises(ValueError, match="infinite"):
        DiverseEnsemble(
            task="binary",
            preset="standard",
            include_sparse_oblique=True,
            nfold=2,
            num_boost_round=5,
            device_type="cpu",
            base_params={"num_threads": 2},
        ).fit(X_inf, y)

    # Categoricals + split_axis alias + log1p+sparse_oblique must raise cleanly.
    df = pd.DataFrame(
        {
            "x0": rng.standard_normal(120).astype(np.float32),
            "x1": rng.standard_normal(120).astype(np.float32),
            "c0": pd.Categorical(rng.choice(["a", "b", "c"], size=120)),
        }
    )
    y_df = (df["x0"].to_numpy() > 0).astype(np.float32)
    with pytest.raises(ValueError, match="numeric-only"):
        DiverseEnsemble(
            task="binary",
            specs=[ModelSpec("so_bad", {"split_axis": "oblique"}, num_boost_round=5)],
            nfold=2,
            device_type="cpu",
            base_params={"num_threads": 2},
        ).fit(df, y_df)
    with pytest.raises(ValueError, match="log1p"):
        DiverseEnsemble(
            task="regression",
            specs=[
                ModelSpec("so_log_bad", {"split_axis": "sparse-oblique"}, num_boost_round=5, target_transform="log1p")
            ],
            nfold=2,
            device_type="cpu",
            base_params={"num_threads": 2},
        ).fit(X[:120], np.exp(X[:120, 0]))

    # Legacy pickle state without include_sparse_oblique restores cleanly to False.
    st = de_std.__getstate__()
    st.pop("include_sparse_oblique", None)
    restored = DiverseEnsemble.__new__(DiverseEnsemble)
    restored.__setstate__(st)
    assert restored.include_sparse_oblique is False
    np.testing.assert_allclose(restored.predict(X[:20]), de_std.predict(X[:20]), rtol=1e-12, atol=1e-12)

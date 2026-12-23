# coding: utf-8
"""Tests for Wave 6 PR 35: Native schema-aligned nested fold-clean CatCTR in CatCTRPool & DiverseEnsemble."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.diverse_ensemble import DiverseEnsemble

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))]


def test_cat_ctr_pool_transform_nested_fold_zero_leakage_and_schema_parity():
    rng = np.random.default_rng(3501)
    n = 300
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"a_{v}" for v in rng.integers(0, 20, size=n)]),
            "c1": pd.Categorical([f"b_{v}" for v in rng.integers(0, 25, size=n)]),
            "x0": rng.standard_normal(n).astype(np.float32),
        }
    )
    y = ((df["c0"].cat.codes.to_numpy() % 5 == 0) | (df["x0"].to_numpy() > 1.2)).astype(np.float64)
    fids = (np.arange(n) % 5).astype(np.uint8)

    pool = flc.CatCTRPool(max_order=2, max_pairs=10, priors=(1.0, 10.0), seed=42)
    outer_ctr = pool.fit_transform(df, y, categorical_cols=["c0", "c1"], fold_ids=fids, copy_orig=False)

    # Mutating ALL target_fold=2 labels (including NaN) must leave nested fold 2 output bit-identical.
    y_mut = y.copy()
    y_mut[fids == 2] = np.nan
    nested_a = pool.transform_nested_fold(df, y, fold_ids=fids, target_fold=2, inner_nfold=4, seed=42, copy_orig=False)
    nested_b = pool.transform_nested_fold(
        df, y_mut, fold_ids=fids, target_fold=2, inner_nfold=4, seed=42, copy_orig=False
    )

    assert list(nested_a.columns) == list(outer_ctr.columns)
    assert nested_a.shape == outer_ctr.shape
    np.testing.assert_array_equal(nested_a.to_numpy(), nested_b.to_numpy())
    assert np.all(np.isfinite(nested_a.to_numpy()))

    # NumPy copy_orig=True returns exact [raw | ctr] width.
    X_np = np.column_stack([df["c0"].cat.codes.to_numpy(), df["c1"].cat.codes.to_numpy(), df["x0"].to_numpy()]).astype(
        np.float32
    )
    pool_np = flc.CatCTRPool(max_order=2, max_pairs=10, priors=(1.0, 10.0), seed=42)
    pool_np.fit_transform(X_np, y, categorical_cols=[0, 1], fold_ids=fids, copy_orig=False)
    aug = pool_np.transform_nested_fold(X_np, y, fold_ids=fids, target_fold=0, inner_nfold=4, copy_orig=True)
    assert aug.shape == (n, X_np.shape[1] + pool_np.num_ctr_features_)
    np.testing.assert_array_equal(aug[:, : X_np.shape[1]], X_np)


@pytest.mark.parametrize("device_type", DEVICES)
def test_diverse_ensemble_nested_cat_ctr_end_to_end_export_and_compress(device_type):
    rng = np.random.default_rng(3502)
    n = 480
    # High-cardinality categoricals (>= 64 levels) auto-trigger cat_ctr_nested="auto".
    c0_codes = rng.integers(0, 80, size=n)
    c1_codes = rng.integers(0, 70, size=n)
    x0 = rng.standard_normal(n).astype(np.float32)
    signal = ((c0_codes % 7 == 0) & (c1_codes % 5 == 0)).astype(np.float32) + 0.5 * (x0 > 1.0)
    y = (signal + 0.25 * rng.standard_normal(n) > 0.7).astype(np.float32)
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"u_{v}" for v in c0_codes]),
            "c1": pd.Categorical([f"v_{v}" for v in c1_codes]),
            "x0": x0,
        }
    )

    de = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=25,
        early_stopping_rounds=8,
        selector="pr_auc_blend",
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(df, y)

    assert de.cat_ctr_applied_ is True
    assert de.cat_ctr_nested_applied_ is True
    p_de = de.predict(df.iloc[:30])
    assert np.all(np.isfinite(p_de))

    # Single-Booster export and lossless compression must preserve exact predictions with pool_full!
    bst = de.to_booster()
    np.testing.assert_allclose(p_de, bst.predict(df.iloc[:30]), rtol=1e-6, atol=1e-6)
    comp = de.compress("auto")
    np.testing.assert_allclose(p_de, comp.predict(df.iloc[:30]), rtol=1e-6, atol=1e-6)
    reloaded = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(p_de, reloaded.predict(df.iloc[:30]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p_de, pickle.loads(pickle.dumps(de)).predict(df.iloc[:30]), rtol=1e-12, atol=1e-12)

    # Low-cardinality categoricals (< 64 levels) keep cat_ctr_nested_applied_=False in auto mode.
    df_low = pd.DataFrame(
        {
            "c0": pd.Categorical([f"a_{v}" for v in rng.integers(0, 20, size=n)]),
            "c1": pd.Categorical([f"b_{v}" for v in rng.integers(0, 12, size=n)]),
            "x0": x0,
        }
    )
    de_low = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(df_low, y)
    assert de_low.cat_ctr_applied_ is True
    assert de_low.cat_ctr_nested_applied_ is False

    # Invalid cat_ctr_nested & int overflow in transform_nested_fold raise cleanly; legacy pickle restores to False.
    with pytest.raises(ValueError, match="cat_ctr_nested"):
        DiverseEnsemble(cat_ctr_nested="invalid")
    with pytest.raises(ValueError, match="target_fold"):
        de.cat_ctr_pool_.transform_nested_fold(df, y, fold_ids=np.zeros(n, dtype=np.uint8), target_fold=2**32 + 1)
    with pytest.raises(ValueError, match="inner_nfold"):
        de.cat_ctr_pool_.transform_nested_fold(
            df, y, fold_ids=np.zeros(n, dtype=np.uint8), target_fold=0, inner_nfold=2**32 + 4
        )
    st = de_low.__getstate__()
    st.pop("cat_ctr_nested", None)
    st.pop("cat_ctr_nested_applied_", None)
    restored = DiverseEnsemble.__new__(DiverseEnsemble)
    restored.__setstate__(st)
    assert restored.cat_ctr_nested is False
    assert restored.cat_ctr_nested_applied_ is False


def test_nested_cat_ctr_by_family_oblique_multiclass_and_mixed_regression():
    rng = np.random.default_rng(3503)
    n = 300
    c0 = rng.integers(0, 30, size=n)
    c1 = rng.integers(0, 25, size=n)
    x0 = rng.standard_normal(n).astype(np.float32)
    x1 = rng.standard_normal(n).astype(np.float32)
    df_cat = pd.DataFrame({"c0": pd.Categorical([f"a_{v}" for v in c0]), "c1": pd.Categorical([f"b_{v}" for v in c1])})
    df_mix = pd.DataFrame({"c0": df_cat["c0"], "c1": df_cat["c1"], "x0": x0, "x1": x1})
    y_reg = np.abs(2.0 * (c0 % 5) + x0 - 0.5 * x1 + 0.3 * rng.standard_normal(n)).astype(np.float32) + 0.5
    y_mc = np.digitize(y_reg, bins=np.quantile(y_reg, [1 / 3, 2 / 3])).astype(np.int32)

    # 1. Pure-categorical table with ObliquePool + nested CatCTR must recompute oblique projections cleanly.
    de_ob = DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        cat_ctr=True,
        cat_ctr_nested=True,
        include_oblique=True,
        oblique_projections=8,
        include_linear_trees=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(df_cat, y_reg)
    assert de_ob.cat_ctr_nested_applied_ is True
    assert np.all(np.isfinite(de_ob.predict(df_cat.iloc[:20])))

    # 2. by_family with per-spec objective override + mixed log1p/huber/linear_tree families.
    specs_mix = [
        flc.ModelSpec("gbdt_l2", {"objective": "regression", "max_depth": 4, "num_leaves": 15}, num_boost_round=15),
        flc.ModelSpec("gbdt_huber", {"objective": "huber", "max_depth": 4, "num_leaves": 15}, num_boost_round=15),
        flc.ModelSpec("gbdt_log", {"max_depth": 4, "num_leaves": 15}, num_boost_round=15, target_transform="log1p"),
        flc.ModelSpec("gbdt_lin", {"linear_tree": True, "max_depth": 3, "num_leaves": 7}, num_boost_round=15),
    ]
    de_mix = DiverseEnsemble(
        task="regression",
        specs=specs_mix,
        nfold=3,
        batch_mode="by_family",
        cat_ctr=True,
        cat_ctr_nested=True,
        include_oblique=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(df_mix, y_reg)
    assert de_mix.cat_ctr_nested_applied_ is True
    assert np.all(np.isfinite(de_mix.predict(df_mix.iloc[:20])))

    # 3. Multiclass with cat_ctr_nested=True works end-to-end.
    de_mc = DiverseEnsemble(
        task="multiclass",
        num_class=3,
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=5,
        cat_ctr=True,
        cat_ctr_nested=True,
        include_oblique=False,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        device_type="cpu",
        base_params={"num_threads": 2},
        seed=42,
    ).fit(df_mix, y_mc)
    assert de_mc.cat_ctr_nested_applied_ is True
    p_mc = de_mc.predict(df_mix.iloc[:15])
    assert p_mc.shape == (15, 3)
    assert np.all(np.isfinite(p_mc))
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-6)

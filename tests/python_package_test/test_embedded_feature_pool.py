# coding: utf-8
"""Tests for native C++/CUDA EmbeddedFeaturePool (pairwise numeric interactions + OOF group-by aggs)."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc


def test_feature_pool_interactions_groupby_oof_unseen_nan_and_roundtrip():
    rng = np.random.default_rng(17)
    n = 500
    grp = rng.integers(0, 6, size=n).astype(np.float64)
    # x0 strongly depends on grp (high between-group R^2 -> selected for group-by!).
    x0 = 5.0 * grp + rng.normal(scale=1.0, size=n)
    x1 = rng.uniform(1.0, 5.0, size=n)
    x2 = rng.uniform(1.0, 5.0, size=n)
    # Target driven strongly by x1 * x2 (product interaction beats main effects!).
    y = 3.0 * (x1 * x2) + 0.5 * (x0 - 5.0 * grp) + rng.normal(scale=0.3, size=n)
    X = np.column_stack([grp, x0, x1, x2])
    fids = (np.arange(n) % 5).astype(np.uint8)

    pool = flc.FeaturePool(max_interactions=8, max_groupby_pairs=4, groupby_prior=5.0, min_interaction_gain=0.01)
    X_aug = pool.fit_transform(X, y, numeric_cols=[1, 2, 3], categorical_cols=[0], fold_ids=fids, copy_orig=True)
    assert pool.is_fitted_ is True
    assert pool.num_input_features_ == 4
    assert pool.num_interactions_ >= 1
    assert pool.num_groupby_ >= 1
    assert pool.num_generated_features_ == pool.num_interactions_ + 3 * pool.num_groupby_
    assert X_aug.shape == (n, 4 + pool.num_generated_features_)
    assert np.all(np.isfinite(X_aug[:, 4:]))

    # Fold-clean OOF group-by: mutating x0 in fold 0 must NOT change fold-0 group-by mean or std!
    X_mut = X.copy()
    X_mut[fids == 0, 1] += 5.0
    pool_mut = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    gb_a = pool_mut.fit_transform(X, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    gb_b = pool_mut.fit_transform(X_mut, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    # Columns 0 and 1 are group mean and group std -> strictly invariant to fold-0 values!
    assert gb_a.shape == (n, 3)
    assert gb_b.shape == (n, 3)
    np.testing.assert_allclose(gb_a[fids == 0, :2], gb_b[fids == 0, :2], rtol=1e-5, atol=1e-5)

    # Shifted large-mean variance stability (1e9 + delta): must NOT suffer catastrophic cancellation!
    X_shift = np.column_stack([grp, 1e9 + x0])
    pool_sh = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    gb_sh = pool_sh.fit_transform(X_shift, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    assert gb_sh.shape == (n, 3)
    np.testing.assert_allclose(gb_sh[:, 1], gb_a[:, 1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gb_sh[:, 2], gb_a[:, 2], rtol=1e-4, atol=1e-4)
    gb_sh_inf = pool_sh.transform(X_shift[:20], copy_orig=False)
    pool_ref = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    pool_ref.fit_transform(X[:, :2], y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    gb_ref_inf = pool_ref.transform(X[:20, :2], copy_orig=False)
    np.testing.assert_allclose(gb_sh_inf[:, 1:], gb_ref_inf[:, 1:], rtol=1e-4, atol=1e-4)

    # Unseen category + NaN + Inf + huge magnitude safety at transform time.
    X_edge = np.array(
        [
            [999.0, 10.0, 2.0, 3.0],  # unseen cat -> global mean/std
            [0.0, np.nan, 2.0, 3.0],  # NaN numeric -> NaN z-score, finite group mean/std
            [1.0, 5.0, 1e12, 1e12],  # huge product -> clamped finite <= 1e15
            [np.nan, 5.0, np.nan, 3.0],  # NaN cat & num
        ],
        dtype=np.float64,
    )
    out_edge = pool.transform(X_edge, copy_orig=False)
    assert out_edge.shape == (4, pool.num_generated_features_)
    assert not np.any(np.isinf(out_edge))
    assert np.all(np.abs(out_edge[np.isfinite(out_edge)]) <= 1e15 + 1e-3)

    # Text and pickle roundtrip parity.
    txt = pool.to_string()
    assert "feature_pool:" in txt
    assert "end of feature_pool" in txt
    p2 = flc.FeaturePool.from_string(txt)
    np.testing.assert_allclose(
        p2.transform(X[:20], copy_orig=False), pool.transform(X[:20], copy_orig=False), rtol=1e-6, atol=1e-6
    )
    p3 = pickle.loads(pickle.dumps(pool))
    np.testing.assert_allclose(
        p3.transform(X[:20], copy_orig=False), pool.transform(X[:20], copy_orig=False), rtol=1e-6, atol=1e-6
    )

    # Pure noise with strict gain threshold -> returns cleanly with is_fitted_ == False.
    pool_none = flc.FeaturePool(max_interactions=8, max_groupby_pairs=0, min_interaction_gain=0.95)
    out_none = pool_none.fit_transform(X, rng.normal(size=n), numeric_cols=[1, 2, 3], copy_orig=True)
    assert pool_none.is_fitted_ is False
    assert out_none.shape == X.shape


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_full_3stage_embedded_pipeline_parity(device_type, tmp_path):
    """Test full 3-stage native pipeline: CatCTRPool -> FeaturePool -> ObliquePool -> Trees on CPU & CUDA."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(55)
    n = 500
    c0 = rng.integers(0, 18, size=n)  # card=18 triggers CatCTRPool
    c1 = rng.integers(0, 6, size=n)  # strong group-by signal
    x0 = 4.0 * c1 + rng.normal(scale=0.8, size=n)
    x1 = rng.uniform(1.0, 6.0, size=n)
    x2 = rng.uniform(1.0, 6.0, size=n)
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"k{v}" for v in c0], categories=[f"k{i}" for i in range(18)]),
            "c1": pd.Categorical([f"g{v}" for v in c1], categories=[f"g{i}" for i in range(6)]),
            "x0": x0.astype(np.float32),
            "x1": x1.astype(np.float32),
            "x2": x2.astype(np.float32),
        }
    )
    y = (2.5 * (x1 * x2) + 1.5 * (x0 - 4.0 * c1) + 2.0 * (c0 % 3 == 0) + rng.normal(scale=0.5, size=n)).astype(
        np.float32
    )
    X_tr, X_te = df.iloc[:400].copy(), df.iloc[400:].copy()
    y_tr = y[:400]

    is_cpu = device_type == "cpu"
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        cat_ctr="auto",
        feature_interactions=True,
        groupby_aggs=True,
        include_oblique=True,
        include_linear_trees=False,
        skewed_target=False,
        num_boost_round=35,
        early_stopping_rounds=10,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    assert ens.feature_pool_applied_ is True
    assert ens.feature_pool_ is not None
    assert ens.oblique_pool_ is not None

    bst = ens.to_booster()
    assert bst.has_cat_ctr_pool is True
    assert bst.has_feature_pool is True
    assert bst.has_oblique_pool is True
    fp_info = bst.feature_pool_info()
    assert fp_info is not None
    assert fp_info[1] == ens.feature_pool_.num_generated_features_

    # Reordered categories + unseen category + missing value in test frame!
    X_te_mod = X_te.copy()
    vals = X_te_mod["c1"].astype(object).to_numpy(copy=True)
    vals[0] = "unseen_g"
    vals[1] = np.nan
    X_te_mod["c1"] = pd.Categorical(vals, categories=[f"g{i}" for i in reversed(range(6))] + ["unseen_g"])
    X_te_mod.iloc[2, 2] = np.nan

    preds_cpu = bst.predict(X_te_mod, device="cpu")
    assert np.all(np.isfinite(preds_cpu))
    np.testing.assert_allclose(ens.predict(X_te_mod), preds_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        preds_gpu = bst.predict(X_te_mod, device="cuda")
        np.testing.assert_allclose(preds_gpu, preds_cpu, rtol=1e-4, atol=1e-4)

    # Independent check against transform_features() + weighted family boosters.
    X_aug = ens.transform_features(X_te_mod)
    assert ens.selection_ is not None
    manual = np.full(len(X_te_mod), ens.selection_.intercept, dtype=np.float64)
    for fi, wf in enumerate(ens.selection_.weights):
        if wf != 0.0:
            is_avg = ens.specs_[fi].params.get("boosting") == "rf"
            fold_preds = np.mean(
                [
                    fb.predict(X_aug, raw_score=True, num_iteration=fb.best_iteration)
                    / (fb.current_iteration() if is_avg else 1.0)
                    for fb in ens.family_boosters_[fi]
                ],
                axis=0,
            )
            manual += float(wf) * fold_preds
    np.testing.assert_allclose(preds_cpu, manual, rtol=1e-4, atol=1e-4)

    # Text & .falb roundtrip + CPU/CUDA parity after reload + compress("auto") parity!
    falb_path = str(tmp_path / f"fp3_{device_type}.falb")
    txt_path = str(tmp_path / f"fp3_{device_type}.txt")
    bst.save_model(falb_path)
    bst.save_model(txt_path)
    bst_falb = flc.Booster(model_file=falb_path)
    bst_txt = flc.Booster(model_file=txt_path)
    assert bst_falb.has_feature_pool is True
    assert bst_txt.has_feature_pool is True
    np.testing.assert_allclose(bst_falb.predict(X_te_mod, device="cpu"), preds_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(bst_txt.predict(X_te_mod, device="cpu"), preds_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_falb.predict(X_te_mod, device="cuda"), preds_cpu, rtol=1e-4, atol=1e-4)

    ens.compress("auto")
    np.testing.assert_allclose(ens.predict(X_te_mod), preds_cpu, rtol=1e-4, atol=1e-4)

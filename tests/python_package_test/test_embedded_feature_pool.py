# coding: utf-8
"""Tests for native C++/CUDA EmbeddedFeaturePool (pairwise numeric interactions + OOF group-by aggs)."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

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
    assert pool.num_generated_features_ == pool.num_interactions_ + 5 * pool.num_groupby_
    assert X_aug.shape == (n, 4 + pool.num_generated_features_)
    assert np.all(np.isfinite(X_aug[:, 4:]))

    # Fold-clean OOF group-by: mutating x0 in fold 0 must NOT change fold-0 group-by mean or std!
    X_mut = X.copy()
    X_mut[fids == 0, 1] += 5.0
    pool_mut = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    gb_a = pool_mut.fit_transform(X, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    gb_b = pool_mut.fit_transform(X_mut, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    # Columns 0..4 are [mean, std, z_score, x - mean, x / (|mean| + 1e-3)]; mean & std are fold-0 invariant!
    assert gb_a.shape == (n, 5)
    assert gb_b.shape == (n, 5)
    np.testing.assert_allclose(gb_a[fids == 0, :2], gb_b[fids == 0, :2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gb_a[:, 3], X[:, 1] - gb_a[:, 0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gb_a[:, 4], X[:, 1] / (np.abs(gb_a[:, 0]) + gb_a[:, 1] + 1e-3), rtol=1e-5, atol=1e-4)

    # Shifted large-mean variance stability (1e9 + delta): must NOT suffer catastrophic cancellation!
    X_shift = np.column_stack([grp, 1e9 + x0])
    pool_sh = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    gb_sh = pool_sh.fit_transform(X_shift, y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    assert gb_sh.shape == (n, 5)
    np.testing.assert_allclose(gb_sh[:, 1], gb_a[:, 1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gb_sh[:, 2], gb_a[:, 2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gb_sh[:, 3], gb_a[:, 3], rtol=1e-4, atol=1e-4)
    gb_sh_inf = pool_sh.transform(X_shift[:20], copy_orig=False)
    pool_ref = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    pool_ref.fit_transform(X[:, :2], y, numeric_cols=[1], categorical_cols=[0], fold_ids=fids, copy_orig=False)
    gb_ref_inf = pool_ref.transform(X[:20, :2], copy_orig=False)
    np.testing.assert_allclose(gb_sh_inf[:, 1:4], gb_ref_inf[:, 1:4], rtol=1e-4, atol=1e-4)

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


def test_feature_pool_review_regressions_unsupervised_loo_csc_vocab_and_guards():
    rng = np.random.default_rng(77)
    n = 300
    grp = rng.integers(0, 5, size=n).astype(np.float64)
    # 8 numeric columns (> 6) so supervised shortlist leakage would change group-by selection!
    nums = rng.normal(size=(n, 8))
    nums[:, 7] = 6.0 * grp + rng.normal(scale=0.5, size=n)  # last column has strongest group-by R^2
    X_many = np.column_stack([grp, nums])
    y_a = 10.0 * nums[:, 0] + rng.normal(scale=0.1, size=n)
    y_b = 10.0 * nums[:, 7] + rng.normal(scale=0.1, size=n)
    fids = (np.arange(n) % 5).astype(np.uint8)

    p_gb_a = flc.FeaturePool(max_interactions=0, max_groupby_pairs=2, groupby_prior=5.0)
    p_gb_b = flc.FeaturePool(max_interactions=0, max_groupby_pairs=2, groupby_prior=5.0)
    out_a = p_gb_a.fit_transform(
        X_many, y_a, numeric_cols=list(range(1, 9)), categorical_cols=[0], fold_ids=fids, copy_orig=False
    )
    out_b = p_gb_b.fit_transform(
        X_many, y_b, numeric_cols=list(range(1, 9)), categorical_cols=[0], fold_ids=fids, copy_orig=False
    )
    np.testing.assert_array_equal(out_a, out_b)

    # Strict LOO invariance including global prior downdate: changing row 0's numeric value must not
    # alter row 0's LOO group mean or std!
    X_loo = np.column_stack([grp, 5.0 * grp + rng.normal(scale=0.6, size=n)])
    X_loo_mut = X_loo.copy()
    X_loo_mut[0, 1] += 10.0
    p_loo_a = flc.FeaturePool(max_interactions=0, max_groupby_pairs=1, groupby_prior=5.0)
    p_loo_b = flc.FeaturePool(max_interactions=0, max_groupby_pairs=1, groupby_prior=5.0)
    loo_a = p_loo_a.fit_transform(X_loo, None, numeric_cols=[1], categorical_cols=[0], fold_ids=None, copy_orig=False)
    loo_b = p_loo_b.fit_transform(
        X_loo_mut, None, numeric_cols=[1], categorical_cols=[0], fold_ids=None, copy_orig=False
    )
    np.testing.assert_allclose(loo_a[0, :2], loo_b[0, :2], rtol=1e-6, atol=1e-6)

    # Translation invariance of scalar and multiclass interaction scoring (offset +1e10).
    xa = rng.uniform(1.0, 5.0, size=n)
    xb = rng.uniform(1.0, 5.0, size=n)
    X_int = np.column_stack([xa, xb])
    y_prod = 3.0 * xa * xb + rng.normal(scale=0.1, size=n)
    p_int1 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.01)
    p_int2 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.01)
    f64_fit = p_int1.fit_transform(X_int, y_prod, numeric_cols=[0, 1], copy_orig=False, dtype=np.float64)
    p_int2.fit_transform(X_int, y_prod + 1e10, numeric_cols=[0, 1], copy_orig=False, dtype=np.float64)
    assert p_int1.num_interactions_ >= 1
    assert p_int2.num_interactions_ == p_int1.num_interactions_
    # Exact float64 fit_transform vs transform precision parity on interaction-only pool + text roundtrip!
    np.testing.assert_array_equal(f64_fit, p_int1.transform(X_int, copy_orig=False, dtype=np.float64))
    p_int_re = flc.FeaturePool.from_string(p_int1.to_string())
    np.testing.assert_array_equal(f64_fit, p_int_re.transform(X_int, copy_orig=False, dtype=np.float64))

    y_mc = np.where(xa * xb > 12.0, 2, np.where(xa * xb > 6.0, 1, 0)).astype(np.int32)
    p_mc1 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.01)
    p_mc2 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.01)
    p_mc1.fit_transform(X_int, y_mc, numeric_cols=[0, 1], num_classes=3, copy_orig=False)
    p_mc2.fit_transform(X_int + 1e5, y_mc, numeric_cols=[0, 1], num_classes=3, copy_orig=False)
    assert p_mc1.num_interactions_ >= 1
    assert p_mc2.num_interactions_ >= 1

    # Standalone to_string/from_string preserves pandas categorical vocabulary on reordered categories!
    df_cat = pd.DataFrame(
        {
            "g": pd.Categorical([f"c{int(v)}" for v in grp], categories=[f"c{i}" for i in range(5)]),
            "x": (5.0 * grp + rng.normal(scale=0.5, size=n)).astype(np.float64),
        }
    )
    p_df = flc.FeaturePool(max_interactions=0, max_groupby_pairs=1, groupby_prior=5.0)
    p_df.fit_transform(df_cat, None, copy_orig=False)
    p_df_re = flc.FeaturePool.from_string(p_df.to_string())
    df_reordered = df_cat.iloc[:15].copy()
    df_reordered["g"] = pd.Categorical(
        df_reordered["g"].astype(object), categories=[f"c{i}" for i in reversed(range(5))]
    )
    np.testing.assert_allclose(
        p_df.transform(df_reordered, copy_orig=False).to_numpy(),
        p_df_re.transform(df_reordered, copy_orig=False).to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    # CSC tiny-operand preservation ([1e-36, 1e37]) matches Dense & CSR on a product-interaction Booster!
    X_aug_int = p_int1.fit_transform(X_int, y_prod, numeric_cols=[0, 1], copy_orig=True, dtype=np.float64)
    bst_int = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1},
        flc.Dataset(X_aug_int, label=y_prod),
        num_boost_round=10,
    )
    bst_int.set_feature_pool(p_int1)
    X_tiny = np.array([[1e-36, 1e37], [2.0, 3.0]], dtype=np.float64)
    p_dense = bst_int.predict(X_tiny)
    p_csr = bst_int.predict(sparse.csr_matrix(X_tiny))
    p_csc = bst_int.predict(sparse.csc_matrix(X_tiny))
    np.testing.assert_allclose(p_csr, p_dense, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(p_csc, p_dense, rtol=1e-6, atol=1e-6)

    # Type-safety & init_model guards (set_feature_pool rejects CatCTRPool/Booster; train/cv reject embedded FP).
    with pytest.raises(TypeError, match="FeaturePool"):
        bst_int.set_feature_pool(bst_int)
    ctr_pool = flc.CatCTRPool()
    ctr_pool.fit_transform(X_loo, y_a, categorical_cols=[0])
    with pytest.raises(TypeError, match="FeaturePool"):
        bst_int.set_feature_pool(ctr_pool)
    with pytest.raises(flc.basic.FalcataError, match="FeaturePool"):
        flc.train(
            {"objective": "regression", "verbose": -1},
            flc.Dataset(X_aug_int, label=y_prod),
            num_boost_round=2,
            init_model=bst_int,
        )
    with pytest.raises(flc.basic.FalcataError, match="FeaturePool"):
        flc.cv(
            {"objective": "regression", "verbose": -1},
            flc.Dataset(X_aug_int, label=y_prod),
            num_boost_round=2,
            nfold=3,
            stratified=False,
            init_model=bst_int,
        )
    with pytest.raises(ValueError, match="max_interactions"):
        flc.FeaturePool(max_interactions=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fold_ids"):
        flc.FeaturePool().fit_transform(X_int, y_prod, fold_ids=np.full(n, 0.5))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_multiclass_diverse_ensemble_3stage_embedded_pipeline(device_type):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(91)
    n = 360
    c0 = rng.integers(0, 18, size=n)
    c1 = rng.integers(0, 5, size=n)
    x0 = 4.0 * c1 + rng.normal(scale=0.7, size=n)
    x1 = rng.uniform(1.0, 5.0, size=n)
    x2 = rng.uniform(1.0, 5.0, size=n)
    score = x1 * x2 + 0.5 * (x0 - 4.0 * c1) + 2.0 * (c0 % 3)
    qs = np.quantile(score, [1 / 3, 2 / 3])
    y = np.digitize(score, qs).astype(np.int32)
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"k{v}" for v in c0], categories=[f"k{i}" for i in range(18)]),
            "c1": pd.Categorical([f"g{v}" for v in c1], categories=[f"g{i}" for i in range(5)]),
            "x0": x0.astype(np.float32),
            "x1": x1.astype(np.float32),
            "x2": x2.astype(np.float32),
        }
    )
    ens = flc.DiverseEnsemble(
        task="multiclass",
        num_class=3,
        preset="fast",
        nfold=3,
        num_boost_round=15,
        early_stopping_rounds=0,
        cat_ctr=True,
        feature_interactions=True,
        groupby_aggs=True,
        include_oblique=True,
        oblique_projections=8,
        device_type=device_type,
        seed=13,
    ).fit(df.iloc[:300], y[:300])
    bst = ens.to_booster()
    assert bst.has_cat_ctr_pool is True
    assert bst.has_feature_pool is True
    assert bst.has_oblique_pool is True
    p_cpu = bst.predict(df.iloc[300:], device="cpu")
    assert p_cpu.shape == (60, 3)
    np.testing.assert_allclose(p_cpu.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(ens.predict(df.iloc[300:]), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        p_gpu = bst.predict(df.iloc[300:], device="cuda")
        np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_feature_pool_v2_nonlinear_ops_pseudo_cat_and_v1_compat(device_type, tmp_path):
    """Verify PR 14 v2: histogram non-linear screening, ops 4..6, pseudo-cat quantile groupby, and v1 compat."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1414)
    n = 600
    # 1) Non-linear U-shaped product signal where linear Pearson |r| is ~0 (symmetric around 0).
    u0 = rng.uniform(-3.0, 3.0, size=n)
    u1 = rng.uniform(-3.0, 3.0, size=n)
    u2 = rng.normal(size=n)
    y_nl = (((u0 * u1) ** 2) > 2.5).astype(np.float64)
    X_nl = np.column_stack([u0, u1, u2]).astype(np.float64)
    p_nl = flc.FeaturePool(max_interactions=4, max_groupby_pairs=0, min_interaction_gain=0.05)
    p_nl.fit_transform(X_nl, y_nl, numeric_cols=[0, 1, 2], copy_orig=False)
    assert p_nl.is_fitted_ is True
    assert p_nl.num_interactions_ >= 1

    # 2) Explicit verification of v2 ops 4 (signed_ratio), 5 (norm_diff), 6 (log_ratio) on CPU & CUDA!
    v2_ops_txt = (
        "feature_pool:\n"
        "version=2\n"
        "num_input_features=2\n"
        "num_interactions=3\n"
        "num_groupby=0\n"
        "groupby_prior=5\n"
        "inter_col0=0 0 0\n"
        "inter_col1=1 1 1\n"
        "inter_op=4 5 6\n"
        "gb_cat_col=\n"
        "gb_num_col=\n"
        "gb_global_mean=\n"
        "gb_global_std=\n"
        "gb_table_offsets=0\n"
        "gb_table_keys=\n"
        "gb_table_mean=\n"
        "gb_table_std=\n"
        "gb_bin_offsets=0\n"
        "gb_bin_edges=\n"
        "end of feature_pool\n"
    )
    p_ops = flc.FeaturePool.from_string(v2_ops_txt)
    assert p_ops.num_interactions_ == 3
    X_ops = np.array([[4.0, -2.0], [4.0, 0.0], [-3.0, 5.0], [np.nan, 2.0]], dtype=np.float32)
    out_ops = p_ops.transform(X_ops, copy_orig=False, dtype=np.float32)
    # Row 0: a=4, b=-2 -> signed_ratio = 4/(-2.001), norm_diff = 6/(6.001), log_ratio = log1p(4) - (-log1p(2))
    np.testing.assert_allclose(out_ops[0, 0], 4.0 / -2.001, rtol=1e-5)
    np.testing.assert_allclose(out_ops[0, 1], 6.0 / 6.001, rtol=1e-5)
    np.testing.assert_allclose(out_ops[0, 2], np.log1p(4.0) + np.log1p(2.0), rtol=1e-5)
    # Row 1: b=0.0 -> denom = +1e-3 -> 4000.0
    np.testing.assert_allclose(out_ops[1, 0], 4000.0, rtol=1e-4)
    assert np.all(np.isnan(out_ops[3]))

    # Train Booster with v2 ops pool attached and check CPU/CUDA parity!
    X_op_tr = rng.normal(size=(240, 2)).astype(np.float32)
    X_op_aug = p_ops.transform(X_op_tr, copy_orig=True, dtype=np.float32)
    y_op = (X_op_aug[:, 2] + 2.0 * X_op_aug[:, 3] - X_op_aug[:, 4]).astype(np.float32)
    bst_ops = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_op_aug, label=y_op),
        num_boost_round=15,
    )
    bst_ops.set_feature_pool(p_ops)
    pred_ops_cpu = bst_ops.predict(X_ops, device="cpu")
    if device_type == "cuda":
        np.testing.assert_allclose(bst_ops.predict(X_ops, device="cuda"), pred_ops_cpu, rtol=1e-4, atol=1e-4)

    # 3) All-numeric pseudo-categorical quantile group-by (0 categorical cols!) + OOF + .falb + CPU/CUDA parity!
    x0 = rng.uniform(-4.0, 4.0, size=n)
    x1 = 3.0 * np.sin(x0) + rng.normal(scale=0.3, size=n)
    x2 = 2.0 * x0 + rng.normal(scale=0.5, size=n)
    x3 = rng.normal(size=n)
    X_allnum = np.column_stack([x0, x1, x2, x3]).astype(np.float32)
    fids = (np.arange(n) % 5).astype(np.uint8)
    p_pseudo = flc.FeaturePool(max_interactions=0, max_groupby_pairs=4, groupby_prior=5.0)
    X_ps_aug = p_pseudo.fit_transform(
        X_allnum, None, numeric_cols=[0, 1, 2, 3], categorical_cols=[], fold_ids=fids, copy_orig=True
    )
    assert p_pseudo.is_fitted_ is True
    assert p_pseudo.num_groupby_ >= 1
    assert p_pseudo.num_generated_features_ == 5 * p_pseudo.num_groupby_
    txt_ps = p_pseudo.to_string()
    assert "version=2" in txt_ps
    assert "gb_bin_edges=" in txt_ps

    # Verify NaN input rows transform cleanly without Inf/crash and persist through .falb & CPU/CUDA.
    X_ps_te = X_allnum[:30].copy()
    X_ps_te[0, 0] = np.nan
    X_ps_te[1, 1] = np.nan
    y_ps = (2.0 * x1 - x2 + rng.normal(scale=0.2, size=n)).astype(np.float32)
    bst_ps = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_ps_aug, label=y_ps),
        num_boost_round=15,
    )
    bst_ps.set_feature_pool(p_pseudo)
    falb_ps = str(tmp_path / f"pseudo_v2_{device_type}.falb")
    bst_ps.save_model(falb_ps)
    bst_ps_re = flc.Booster(model_file=falb_ps)
    pred_ps_cpu = bst_ps.predict(X_ps_te, device="cpu")
    np.testing.assert_allclose(bst_ps_re.predict(X_ps_te, device="cpu"), pred_ps_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_ps_re.predict(X_ps_te, device="cuda"), pred_ps_cpu, rtol=1e-4, atol=1e-4)

    # 4) Backward-compatible version=1 FeaturePool deserialization (3 features/groupby, CPU & CUDA parity).
    v1_txt = (
        "feature_pool:\n"
        "version=1\n"
        "num_input_features=2\n"
        "num_interactions=1\n"
        "num_groupby=1\n"
        "groupby_prior=5\n"
        "inter_col0=0\n"
        "inter_col1=1\n"
        "inter_op=2\n"
        "gb_cat_col=0\n"
        "gb_num_col=1\n"
        "gb_global_mean=1.5\n"
        "gb_global_std=0.5\n"
        "gb_table_offsets=0 2\n"
        "gb_table_keys=1 2\n"
        "gb_table_mean=1.0 2.0\n"
        "gb_table_std=0.25 0.5\n"
        "end of feature_pool\n"
    )
    p_v1 = flc.FeaturePool.from_string(v1_txt)
    assert p_v1.num_interactions_ == 1
    assert p_v1.num_groupby_ == 1
    assert p_v1.num_generated_features_ == 4  # 1 interaction + 3 v1 groupby features
    X_v1 = np.array([[0.0, 1.5], [1.0, 3.0], [9.0, 2.0]], dtype=np.float32)
    out_v1 = p_v1.transform(X_v1, copy_orig=False, dtype=np.float32)
    assert out_v1.shape == (3, 4)
    np.testing.assert_allclose(out_v1[0], [0.0, 1.0, 0.25, (1.5 - 1.0) / (0.25 + 1e-6)], rtol=1e-5)
    np.testing.assert_allclose(out_v1[1], [3.0, 2.0, 0.5, (3.0 - 2.0) / (0.5 + 1e-6)], rtol=1e-5)
    np.testing.assert_allclose(out_v1[2], [18.0, 1.5, 0.5, (2.0 - 1.5) / (0.5 + 1e-6)], rtol=1e-5)
    # Re-serializing a loaded v1 pool keeps version=1!
    assert "version=1\n" in p_v1.to_string()
    X_v1_tr = np.column_stack([rng.integers(0, 2, size=120), rng.normal(size=120)]).astype(np.float32)
    X_v1_aug = p_v1.transform(X_v1_tr, copy_orig=True, dtype=np.float32)
    bst_v1 = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_v1_aug, label=X_v1_aug[:, 2] + X_v1_aug[:, 5]),
        num_boost_round=10,
    )
    bst_v1.set_feature_pool(p_v1)
    p_v1_cpu = bst_v1.predict(X_v1, device="cpu")
    if device_type == "cuda":
        np.testing.assert_allclose(bst_v1.predict(X_v1, device="cuda"), p_v1_cpu, rtol=1e-4, atol=1e-4)


def test_feature_pool_v2_review_fixes_fold_clean_f32_parity_canon_and_validation(tmp_path):
    """Regression tests for PR 14 Claude+Codex review fixes."""
    rng = np.random.default_rng(1499)
    n = 400
    fids = (np.arange(n) % 4).astype(np.uint8)

    # 1) Pseudo-cat OOF fold cleanliness: mutating fold-0 rows (other than row 0) must NOT change row 0's
    #    pseudo-categorical OOF group mean or std!
    x0 = rng.uniform(-5.0, 5.0, size=n)
    x1 = 4.0 * x0 + rng.normal(scale=0.5, size=n)
    x2 = rng.normal(size=n)
    X_ps = np.column_stack([x0, x1, x2]).astype(np.float64)
    X_ps_mut = X_ps.copy()
    mask_f0_other = (fids == 0) & (np.arange(n) != 0)
    X_ps_mut[mask_f0_other, 0] += 50.0
    X_ps_mut[mask_f0_other, 1] += 200.0
    p_a = flc.FeaturePool(max_interactions=0, max_groupby_pairs=2, groupby_prior=5.0)
    p_b = flc.FeaturePool(max_interactions=0, max_groupby_pairs=2, groupby_prior=5.0)
    out_a = p_a.fit_transform(X_ps, None, numeric_cols=[0, 1, 2], categorical_cols=[], fold_ids=fids, copy_orig=False)
    out_b = p_b.fit_transform(
        X_ps_mut, None, numeric_cols=[0, 1, 2], categorical_cols=[], fold_ids=fids, copy_orig=False
    )
    assert p_a.num_groupby_ >= 1
    assert p_b.num_groupby_ == p_a.num_groupby_
    # Row 0 is in fold 0; its OOF mean/std depend strictly on folds 1..3 -> bit-identical!
    np.testing.assert_allclose(out_a[0, :2], out_b[0, :2], rtol=1e-6, atol=1e-6)

    # 2) Float64-fit / float32-predict exact bin parity right at threshold + 1e-9!
    X_f64_edge = np.array([[0.125, 1.0], [0.125000001, 1.0], [0.124999999, 1.0]], dtype=np.float64)
    v2_bin_txt = (
        "feature_pool:\nversion=2\nnum_input_features=2\nnum_interactions=0\nnum_groupby=1\n"
        "groupby_prior=5\ninter_col0=\ninter_col1=\ninter_op=\n"
        "gb_cat_col=0\ngb_num_col=1\ngb_global_mean=0.0\ngb_global_std=1.0\n"
        "gb_table_offsets=0 2\ngb_table_keys=1 2\ngb_table_mean=10.0 99.0\ngb_table_std=0.5 0.5\n"
        "gb_bin_offsets=0 1\ngb_bin_edges=0.125\nend of feature_pool\n"
    )
    p_bin = flc.FeaturePool.from_string(v2_bin_txt)
    t_f64 = p_bin.transform(X_f64_edge, copy_orig=False, dtype=np.float32)
    t_f32 = p_bin.transform(X_f64_edge.astype(np.float32), copy_orig=False, dtype=np.float32)
    np.testing.assert_array_equal(t_f64, t_f32)

    # 3) Interaction that collapses to constant under float32 canonicalization must NOT be selected!
    noise = rng.normal(scale=0.1, size=n)
    y_sig = rng.normal(scale=1.0, size=n)
    X_cancel = np.column_stack([1e9 + noise, 1e9 - noise + 0.01 * y_sig]).astype(np.float64)
    p_can = flc.FeaturePool(max_interactions=4, max_groupby_pairs=0, min_interaction_gain=0.05)
    p_can.fit_transform(X_cancel, y_sig, numeric_cols=[0, 1], copy_orig=False)
    # Sum = 2e9 + 0.01*y collapses to exact float32 2e9 (zero variance) -> must not be chosen as sum!
    if p_can.is_fitted_:
        out_can = p_can.transform(X_cancel, copy_orig=False, dtype=np.float32)
        for j in range(out_can.shape[1]):
            assert float(np.std(out_can[:, j])) > 0.0

    # 4) Malformed v2 with empty gb_bin_offsets= when num_groupby > 0 must be rejected!
    bad_v2 = v2_bin_txt.replace("gb_bin_offsets=0 1\ngb_bin_edges=0.125\n", "gb_bin_offsets=\ngb_bin_edges=\n")
    with pytest.raises(flc.basic.FalcataError, match="gb_bin_offsets"):
        flc.FeaturePool.from_string(bad_v2)

    # 5) v1 FeaturePool embedded inside Booster round-trips cleanly through .falb!
    v1_txt = (
        "feature_pool:\nversion=1\nnum_input_features=2\nnum_interactions=1\nnum_groupby=1\n"
        "groupby_prior=5\ninter_col0=0\ninter_col1=1\ninter_op=2\n"
        "gb_cat_col=0\ngb_num_col=1\ngb_global_mean=1.5\ngb_global_std=0.5\n"
        "gb_table_offsets=0 2\ngb_table_keys=1 2\ngb_table_mean=1.0 2.0\ngb_table_std=0.25 0.5\n"
        "end of feature_pool\n"
    )
    p_v1 = flc.FeaturePool.from_string(v1_txt)
    X_v1_tr = np.column_stack([rng.integers(0, 2, size=120), rng.normal(size=120)]).astype(np.float32)
    X_v1_aug = p_v1.transform(X_v1_tr, copy_orig=True, dtype=np.float32)
    bst_v1 = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_v1_aug, label=X_v1_aug[:, 2] + X_v1_aug[:, 5]),
        num_boost_round=8,
    )
    bst_v1.set_feature_pool(p_v1)
    falb_v1 = str(tmp_path / "v1_compat.falb")
    bst_v1.save_model(falb_v1)
    bst_v1_re = flc.Booster(model_file=falb_v1)
    assert bst_v1_re.feature_pool_info() == (2, 4)
    np.testing.assert_allclose(bst_v1_re.predict(X_v1_tr[:15]), bst_v1.predict(X_v1_tr[:15]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_feature_pool_fused_cuda_all_blocks_and_layouts_parity(dtype, order):
    """Fused single-kernel CUDA FeaturePool matches CPU across all 6 blocks, dtypes, and C/F layouts."""
    if os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(9351)
    n_tr = 700
    c0 = rng.integers(0, 12, size=n_tr).astype(np.float64)
    c1 = rng.integers(0, 7, size=n_tr).astype(np.float64)
    # 8 binary 0/1 columns (triggers binary row_stats + SVD binary terms)
    bins = (rng.random((n_tr, 8)) < 0.35).astype(np.float64)
    # 8 continuous numeric columns (triggers interactions + groupby + continuous row_stats + NA SVD terms)
    nums = rng.normal(size=(n_tr, 8))
    nums[:, 0] = 4.0 * c0 + rng.normal(scale=0.6, size=n_tr)
    nums[:, 1] = rng.uniform(1.0, 5.0, size=n_tr)
    nums[:, 2] = rng.uniform(1.0, 5.0, size=n_tr)
    # Inject some missingness so SVD NA terms are populated
    nums[rng.random(n_tr) < 0.15, 3] = np.nan
    nums[rng.random(n_tr) < 0.15, 4] = np.nan
    X_tr = np.column_stack([c0, c1, bins, nums]).astype(dtype)
    y_tr = (2.5 * nums[:, 1] * nums[:, 2] + 1.5 * (nums[:, 0] - 4.0 * c0) + rng.normal(scale=0.3, size=n_tr)).astype(
        np.float64
    )
    fids = (np.arange(n_tr) % 5).astype(np.uint8)

    pool = flc.FeaturePool(
        max_interactions=6,
        max_groupby_pairs=4,
        groupby_prior=5.0,
        min_interaction_gain=0.02,
        max_freq_cols=2,
        min_freq_cardinality=2,
        enable_row_stats=True,
        svd_rank=16,
        svd_seed=935,
    )
    X_aug = pool.fit_transform(
        X_tr, y_tr, numeric_cols=list(range(2, 18)), categorical_cols=[0, 1], fold_ids=fids, copy_orig=True
    )
    assert pool.num_interactions_ >= 1
    assert pool.num_groupby_ >= 1
    assert pool.num_freq_ >= 1
    assert pool.num_row_stats_ == 10
    assert pool.svd_rank_ > 0

    bst = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug.astype(np.float32), label=y_tr.astype(np.float32)),
        num_boost_round=12,
    )
    bst.set_feature_pool(pool)

    # Test single-row (nrow=1), partial-warp (nrow=37), and large-batch (nrow=5000, engages F-order RowKernel).
    for nrow_te in (1, 37, 5000):
        idx = rng.integers(0, n_tr, size=nrow_te)
        X_te = X_tr[idx].copy()
        if nrow_te >= 4:
            X_te[0, :] = np.nan  # all-NaN row (RowStats NaN branch + SVD NA terms)
            X_te[1, 0] = 999.0  # unseen category
            X_te[2, 2:10] = 0.0  # all-zero binary block
            X_te[3, 10:18] = 0.0
        X_te = np.array(X_te, dtype=dtype, order=order)
        p_cpu = bst.predict(X_te, device="cpu")
        p_gpu = bst.predict(X_te, device="cuda")
        np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-4, atol=1e-4)


def test_feature_pool_nested_per_fold_consensus_rejects_single_fold_spike():
    """Nested per-fold OOF consensus retains genuine interactions and rejects single-fold spikes."""
    rng = np.random.default_rng(9352)
    n = 1000
    fids = (np.arange(n) % 5).astype(np.uint8)
    # x0, x1: genuine global interaction across all 5 folds;
    # x2, x3: pure noise everywhere EXCEPT a massive linear correlation spike isolated to fold 0.
    x0 = rng.uniform(1.0, 5.0, size=n)
    x1 = rng.uniform(1.0, 5.0, size=n)
    x2 = rng.uniform(-2.0, 2.0, size=n)
    x3 = rng.uniform(-2.0, 2.0, size=n)
    y_clean = 3.0 * (x0 * x1) + rng.normal(scale=0.5, size=n)
    y_spiked = y_clean.copy()
    mask0 = fids == 0
    # Inject an isolated fold-0 spike driven solely by x2 * x3 (never generalizes to folds 1..4).
    y_spiked[mask0] = 40.0 * (x2[mask0] * x3[mask0])

    # Pair (x2, x3) alone: nested per-fold OOF screening (fold_ids=fids) cleanly rejects fold-0 spike (0/5 pass)!
    X_spike_only = np.column_stack([x2, x3])
    p_nested_rej = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.10)
    p_nested_rej.fit_transform(X_spike_only, y_spiked, numeric_cols=[0, 1], fold_ids=fids, copy_orig=False)
    assert p_nested_rej.num_interactions_ == 0

    # Genuine global interaction (x0, x1) passes all 5 held-out folds under nested consensus!
    X_all = np.column_stack([x0, x1, x2, x3])
    p_nested_keep = flc.FeaturePool(max_interactions=4, max_groupby_pairs=0, min_interaction_gain=0.05)
    p_nested_keep.fit_transform(X_all, y_clean, numeric_cols=[0, 1, 2, 3], fold_ids=fids, copy_orig=False)
    assert p_nested_keep.num_interactions_ >= 1
    txt_keep = p_nested_keep.to_string()
    c0_line = next(line for line in txt_keep.splitlines() if line.startswith("inter_col0="))
    c1_line = next(line for line in txt_keep.splitlines() if line.startswith("inter_col1="))
    pairs_kept = set(zip(c0_line.split("=")[1].split(), c1_line.split("=")[1].split(), strict=True))
    assert ("0", "1") in pairs_kept or ("1", "0") in pairs_kept

    # Multiclass nested consensus + high fold count (F=25) works cleanly.
    qs = np.quantile(y_clean, [1 / 3, 2 / 3])
    y_mc = np.digitize(y_clean, qs).astype(np.int32)
    fids_25 = (np.arange(n) % 25).astype(np.uint8)
    p_mc = flc.FeaturePool(max_interactions=4, max_groupby_pairs=0, min_interaction_gain=0.05)
    p_mc.fit_transform(X_all, y_mc, numeric_cols=[0, 1, 2, 3], num_classes=3, fold_ids=fids_25, copy_orig=False)
    assert p_mc.num_interactions_ >= 1


def test_feature_pool_review_regressions_pr935():
    """Regression tests for PR #935 Claude Opus 5.5 + Codex review findings."""
    # 1) Small balanced folds (< 30 rows/fold) must stay in OOF mode and reject fold-0-only interactions!
    rng = np.random.default_rng(9354)
    x_a = rng.choice([-1.0, 1.0], size=56)
    x_b = rng.choice([-1.0, 1.0], size=56)
    fids_small = np.repeat([0, 1], 28).astype(np.uint8)
    y_f0_only = np.where(fids_small == 0, x_a * x_b, 0.0)
    p_small = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.05)
    p_small.fit_transform(np.column_stack([x_a, x_b]), y_f0_only, numeric_cols=[0, 1], fold_ids=fids_small)
    assert p_small.num_interactions_ == 0

    # 2) Fold-specific +1e10 offset must NOT cause catastrophic cancellation in K-fold OLS!
    x_tile = np.tile([-1.0, 1.0], 15)
    fids_off = np.repeat([0, 1], 30).astype(np.uint8)
    X_off = np.column_stack([np.r_[x_tile, 1e10 + x_tile], np.r_[x_tile + 2.0, 2.0 - x_tile]])
    y_off = X_off[:, 0].copy()  # perfect linear constituent -> zero interaction gain possible!
    p_off = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.1)
    p_off.fit_transform(X_off, y_off, numeric_cols=[0, 1], fold_ids=fids_off)
    assert p_off.num_interactions_ == 0

    # 3) Regression histogram K-fold scoring is translation-invariant at +1e10 offset!
    X_tr = rng.normal(size=(2048, 2))
    fids_5 = (np.arange(len(X_tr)) % 5).astype(np.uint8)
    y_shift = 1e10 + 1e-4 * (X_tr.prod(axis=1) > 0).astype(np.float64)
    p_sh1 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.35)
    p_sh2 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.35)
    p_sh1.fit_transform(X_tr, y_shift, numeric_cols=[0, 1], fold_ids=fids_5)
    p_sh2.fit_transform(X_tr, y_shift - 1e10, numeric_cols=[0, 1], fold_ids=fids_5)
    assert p_sh1.num_interactions_ == p_sh2.num_interactions_ == 1

    # 4) Arbitrary label renaming across >10 folds (11 folds, swap labels 1 <-> 10) is strictly invariant!
    n11 = 11 * 80
    fids_11 = np.repeat(np.arange(11, dtype=np.uint8), 80)
    X_11 = rng.uniform(-2.0, 2.0, size=(n11, 2))
    y_11 = np.where(fids_11 < 6, 3.0 * X_11[:, 0] * X_11[:, 1], 0.0)
    fids_11_swapped = fids_11.copy()
    fids_11_swapped[fids_11 == 1] = 10
    fids_11_swapped[fids_11 == 10] = 1
    p_11a = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.1)
    p_11b = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.1)
    p_11a.fit_transform(X_11, y_11, numeric_cols=[0, 1], fold_ids=fids_11)
    p_11b.fit_transform(X_11, y_11, numeric_cols=[0, 1], fold_ids=fids_11_swapped)
    assert p_11a.num_interactions_ == p_11b.num_interactions_ == 1
    assert p_11a.to_string() == p_11b.to_string()

    # 5) All-NaN candidate with min_interaction_gain=0.0 must NEVER be selected!
    X_disjoint = np.full((200, 2), np.nan, dtype=np.float64)
    X_disjoint[:100, 0] = rng.normal(size=100)
    X_disjoint[100:, 1] = rng.normal(size=100)
    p_nan = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.0)
    p_nan.fit_transform(
        X_disjoint, np.ones(200, dtype=np.float64), numeric_cols=[0, 1], fold_ids=(np.arange(200) % 5).astype(np.uint8)
    )
    assert p_nan.num_interactions_ == 0

    # 6) Target validation checks EVERY row unconditionally (even beyond kMaxScoreRows=50,000)!
    X_big = rng.normal(size=(60_000, 2)).astype(np.float32)
    y_bad = np.zeros(60_000, dtype=np.float64)
    y_bad[59_999] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite"):
        flc.FeaturePool(max_interactions=1, max_groupby_pairs=0, svd_seed=2).fit_transform(
            X_big, y_bad, numeric_cols=[0, 1]
        )

    # 7) Balanced hash split at exactly n=128 finite observations detects XOR signal via 2-bin histogram!
    u0 = rng.uniform(-3.0, 3.0, size=128)
    u1 = rng.uniform(-3.0, 3.0, size=128)
    y_128 = ((u0 * u1) > 0.0).astype(np.float64)
    p_128 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.15)
    p_128.fit_transform(np.column_stack([u0, u1]), y_128, numeric_cols=[0, 1])
    assert p_128.num_interactions_ >= 1


def test_feature_pool_seeded_subsampling_avoids_periodic_stride_aliasing():
    """Seeded uniform Floyd subsampling defeats period-2 stride aliasing on nrow > 50,000."""
    rng = np.random.default_rng(9353)
    n = 100_000  # > kMaxScoreRows=50,000; old step = 100000 // 50000 = 2 only saw even rows!
    x0 = rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
    x1 = rng.uniform(-3.0, 3.0, size=n).astype(np.float32)
    y = np.zeros(n, dtype=np.float64)
    # Put all interaction signal strictly on odd rows; even rows are pure independent noise.
    y[0::2] = rng.normal(scale=0.5, size=n // 2)
    y[1::2] = 4.0 * (x0[1::2].astype(np.float64) * x1[1::2].astype(np.float64))
    X = np.column_stack([x0, x1])

    p1 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.15)
    p1.fit_transform(X, y, numeric_cols=[0, 1], copy_orig=False)
    assert p1.num_interactions_ >= 1

    # Exact determinism and independence from svd_seed when SVD is disabled.
    p2 = flc.FeaturePool(max_interactions=2, max_groupby_pairs=0, min_interaction_gain=0.15, svd_seed=9999)
    p2.fit_transform(X, y, numeric_cols=[0, 1], copy_orig=False)
    assert p1.to_string() == p2.to_string()

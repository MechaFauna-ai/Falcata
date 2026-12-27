# coding: utf-8
"""Tests for CatBoost-style native 1-way & 2-way CatCTRPool and DiverseEnsemble integration."""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import falcata as flc


def _make_high_card_categorical_df(n: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    c0 = rng.integers(0, 80, size=n)
    c1 = rng.integers(0, 40, size=n)
    c2 = rng.integers(0, 12, size=n)
    num0 = rng.normal(size=n).astype(np.float32)
    # Strong 2-way interaction (c0, c1) + 1-way c0 signal
    pair_signal = ((c0 * 13 + c1 * 7) % 19 == 0).astype(np.float64) * 3.5
    c0_signal = (c0 < 10).astype(np.float64) * 1.5
    logit = -2.2 + pair_signal + c0_signal + 0.4 * num0 + rng.normal(0.0, 0.4, size=n)
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(np.float32)
    df = pd.DataFrame(
        {
            "cat_hi": pd.Categorical([f"r_{v}" for v in c0]),
            "cat_mid": pd.Categorical([f"m_{v}" for v in c1]),
            "cat_lo": pd.Categorical([f"l_{v}" for v in c2]),
            "num0": num0,
        }
    )
    return df, y


def test_cat_ctr_pool_fit_transform_and_roundtrip(tmp_path: Path):
    df, y = _make_high_card_categorical_df(n=600, seed=7)
    df_tr, y_tr = df.iloc[:450].copy(), y[:450]
    df_te = df.iloc[450:].copy()

    pool = flc.CatCTRPool(max_order=2, max_pairs=10, priors=(1.0, 10.0), seed=11)
    fold_ids = np.arange(len(df_tr), dtype=np.uint8) % 5
    X_tr_ctr = pool.fit_transform(df_tr, y_tr, fold_ids=fold_ids)

    assert isinstance(X_tr_ctr, pd.DataFrame)
    # 3 1-way + 3 2-way = 6 specs * (1 freq + 2 priors) = 18 CTR cols
    assert pool.num_raw_features_ == 4
    assert pool.num_specs_ == 6
    assert pool.num_ctr_features_ == 18
    assert X_tr_ctr.shape == (450, 4 + 18)
    assert str(X_tr_ctr["cat_hi"].dtype) == "category"

    X_te_ctr = pool.transform(df_te)
    assert X_te_ctr.shape == (150, 4 + 18)
    assert np.all(np.isfinite(X_te_ctr.iloc[:, 4:].to_numpy()))

    # Save/load and pickle round-trip match bit-for-bit on numpy inputs.
    save_path = tmp_path / "ctr_pool.txt"
    pool.save(save_path)
    pool_reloaded = flc.CatCTRPool.load(save_path)
    pool_pickled = pickle.loads(pickle.dumps(pool))
    np.testing.assert_allclose(
        pool.transform(df_te, copy_orig=False).to_numpy(),
        pool_pickled.transform(df_te, copy_orig=False).to_numpy(),
        atol=1e-7,
    )
    X_te_num = np.column_stack(
        [
            df_te["cat_hi"].cat.codes.to_numpy(dtype=np.float32),
            df_te["cat_mid"].cat.codes.to_numpy(dtype=np.float32),
            df_te["cat_lo"].cat.codes.to_numpy(dtype=np.float32),
            df_te["num0"].to_numpy(dtype=np.float32),
        ]
    )
    np.testing.assert_allclose(
        pool.transform(X_te_num, copy_orig=False),
        pool_reloaded.transform(X_te_num, copy_orig=False),
        atol=1e-7,
    )


def test_booster_embedded_cat_ctr_txt_falb_and_oblique_composition(tmp_path: Path):
    df, y = _make_high_card_categorical_df(n=800, seed=13)
    df_tr, y_tr = df.iloc[:600].copy(), y[:600]
    df_te = df.iloc[600:].copy()

    # 1. CatCTRPool alone embedded inside Booster
    ctr_pool = flc.CatCTRPool(max_order=2, max_pairs=10, priors=(1.0, 10.0), seed=3)
    X_tr_ctr = ctr_pool.fit_transform(df_tr, y_tr, fold_ids=np.arange(len(df_tr), dtype=np.uint8) % 5)
    ds = flc.Dataset(X_tr_ctr, label=y_tr)
    bst = flc.train({"objective": "binary", "num_leaves": 15, "verbose": -1, "device_type": "cpu"}, ds, 20)

    X_te_ctr = ctr_pool.transform(df_te)
    ref_preds = bst.predict(X_te_ctr)

    bst.set_cat_ctr_pool(ctr_pool)
    assert bst.has_cat_ctr_pool
    assert bst.cat_ctr_pool_info() == (4, 18)
    raw_preds_df = bst.predict(df_te)
    np.testing.assert_allclose(raw_preds_df, ref_preds, atol=1e-6)

    # Round-trip through .txt and .falb
    txt_path = tmp_path / "cat_ctr_model.txt"
    falb_path = tmp_path / "cat_ctr_model.falb"
    bst.save_model(str(txt_path))
    bst.save_model(str(falb_path))
    bst_txt = flc.Booster(model_file=str(txt_path))
    bst_falb = flc.Booster(model_file=str(falb_path))
    assert bst_txt.has_cat_ctr_pool
    assert bst_falb.has_cat_ctr_pool
    np.testing.assert_allclose(bst_txt.predict(df_te), ref_preds, atol=1e-6)
    np.testing.assert_allclose(bst_falb.predict(df_te), ref_preds, atol=1e-6)

    # 2. Compose CatCTRPool + ObliquePool on the SAME Booster!
    num_cols = [c for c in X_tr_ctr.columns if str(X_tr_ctr[c].dtype) != "category"]
    ob_pool = flc.ObliquePool(num_projections=16, density=3.0, seed=5)
    X_num_tr = np.ascontiguousarray(X_tr_ctr[num_cols].to_numpy(dtype=np.float32))
    z_tr = ob_pool.fit_transform(X_num_tr)[:, X_num_tr.shape[1] :]
    X_tr_both = pd.concat(
        [X_tr_ctr, pd.DataFrame(z_tr, index=X_tr_ctr.index, columns=[f"__ob_{i}" for i in range(16)])],
        axis=1,
    )
    ds_both = flc.Dataset(X_tr_both, label=y_tr)
    bst_both = flc.train({"objective": "binary", "num_leaves": 15, "verbose": -1, "device_type": "cpu"}, ds_both, 20)

    X_num_te = np.ascontiguousarray(X_te_ctr[num_cols].to_numpy(dtype=np.float32))
    z_te = ob_pool.transform(X_num_te)[:, X_num_te.shape[1] :]
    X_te_both = pd.concat(
        [X_te_ctr, pd.DataFrame(z_te, index=X_te_ctr.index, columns=[f"__ob_{i}" for i in range(16)])],
        axis=1,
    )
    ref_both = bst_both.predict(X_te_both)

    col_pos = {c: i for i, c in enumerate(X_tr_ctr.columns)}
    bst_both.set_oblique_pool(
        ob_pool,
        num_raw_features=X_tr_ctr.shape[1],
        raw_col_indices=[col_pos[c] for c in num_cols],
    )
    bst_both.set_cat_ctr_pool(ctr_pool)
    assert bst_both.has_cat_ctr_pool
    assert bst_both.has_oblique_pool
    np.testing.assert_allclose(bst_both.predict(df_te), ref_both, atol=1e-5)

    # Persist composed model through .falb and reload
    both_falb = tmp_path / "both_model.falb"
    bst_both.save_model(str(both_falb))
    bst_both_reloaded = flc.Booster(model_file=str(both_falb))
    assert bst_both_reloaded.has_cat_ctr_pool
    assert bst_both_reloaded.has_oblique_pool
    np.testing.assert_allclose(bst_both_reloaded.predict(df_te), ref_both, atol=1e-5)

    # CUDA predict parity when running under TASK=cuda
    if os.environ.get("TASK", "") == "cuda":
        cuda_preds_ctr = bst.predict(df_te, device="cuda")
        cuda_preds_both = bst_both_reloaded.predict(df_te, device="cuda")
        np.testing.assert_allclose(cuda_preds_ctr, ref_preds, atol=1e-5)
        np.testing.assert_allclose(cuda_preds_both, ref_both, atol=1e-5)


def test_diverse_ensemble_cat_ctr_auto_and_export(tmp_path: Path):
    df, y = _make_high_card_categorical_df(n=1000, seed=21)
    df_tr, y_tr = df.iloc[:800].copy(), y[:800]
    df_te = df.iloc[800:].copy()

    device = "cuda" if os.environ.get("TASK", "") == "cuda" else "cpu"
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=15,
        cat_ctr="auto",
        device_type=device,
        seed=42,
    ).fit(df_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    bst = ens.to_booster()
    assert bst.has_cat_ctr_pool

    p_ens = ens.predict(df_te)
    p_bst = bst.predict(df_te)
    np.testing.assert_allclose(p_ens, p_bst, atol=1e-6)
    assert np.all((p_ens >= 0.0) & (p_ens <= 1.0))

    # Save & reload compiled booster and verify raw-DataFrame prediction matches
    model_path = tmp_path / "de_cat_ctr.falb"
    bst.save_model(str(model_path))
    reloaded = flc.Booster(model_file=str(model_path))
    assert reloaded.has_cat_ctr_pool
    np.testing.assert_allclose(reloaded.predict(df_te), p_ens, atol=1e-6)
    if device == "cuda":
        np.testing.assert_allclose(reloaded.predict(df_te, device="cuda"), p_ens, atol=1e-5)


def test_cat_ctr_large_int64_ids_weights_csr_and_strict_attachment():
    rng = np.random.default_rng(123)
    n = 300
    # Category IDs >= 2^24 that would lose precision if cast to float32
    base_id = 20_000_000
    c0 = base_id + rng.integers(0, 6, size=n, dtype=np.int64)
    c1 = base_id + 100 + rng.integers(0, 4, size=n, dtype=np.int64)
    num = rng.normal(size=n)
    X_int = np.column_stack([c0, c1, np.round(num * 10).astype(np.int64)]).astype(np.int64)
    y = ((c0 == base_id + 1) | (c0 == base_id + 2)).astype(np.float32)
    sw = rng.uniform(0.5, 2.5, size=n)

    pool = flc.CatCTRPool(max_order=2, max_pairs=5, priors=(2.0,), n_perms=1, seed=9)
    X_tr_ctr = pool.fit_transform(
        X_int[:240], y[:240], categorical_cols=[0, 1], sample_weight=sw[:240], dtype=np.float64
    )
    X_te_ctr = pool.transform(X_int[240:], dtype=np.float64)
    # Distinct large IDs >= 2^24 (base_id+1 vs base_id+0) must map to distinct CTR statistics!
    pos_rows = X_int[240:, 0] == (base_id + 1)
    neg_rows = X_int[240:, 0] == (base_id + 0)
    assert np.any(pos_rows)
    assert np.any(neg_rows)
    assert float(np.mean(X_te_ctr[pos_rows, 4])) > float(np.mean(X_te_ctr[neg_rows, 4])) + 0.3

    ds = flc.Dataset(X_tr_ctr, label=y[:240], weight=sw[:240], categorical_feature=[0, 1])
    bst = flc.train({"objective": "binary", "num_leaves": 15, "verbose": -1, "device_type": "cpu"}, ds, 15)
    ref = bst.predict(X_te_ctr)

    bst.set_cat_ctr_pool(pool)
    X_te_f64 = X_int[240:].astype(np.float64)
    # Dense, single-row, and CSR prediction paths must all match exact float64 reference.
    np.testing.assert_allclose(bst.predict(X_te_f64), ref, atol=1e-6)
    np.testing.assert_allclose(bst.predict(X_te_f64[:1]), ref[:1], atol=1e-6)
    np.testing.assert_allclose(bst.predict(sparse.csr_matrix(X_te_f64)), ref, atol=1e-6)

    # Strict attachment invariant: pool whose augmented width != model num_feature must be rejected.
    wrong_pool = flc.CatCTRPool(max_order=1, max_pairs=0, priors=(1.0,), seed=1)
    wrong_pool.fit_transform(X_int[:240], y[:240], categorical_cols=[0, 1])
    with pytest.raises(flc.basic.FalcataError, match="augmented features"):
        bst.set_cat_ctr_pool(wrong_pool)

    # n_perms validation
    with pytest.raises(ValueError, match="n_perms"):
        flc.CatCTRPool(n_perms=0)

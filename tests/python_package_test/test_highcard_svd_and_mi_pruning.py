"""Tests for PR 24: Embedded Sparse Truncated SVD (FeaturePool v4), 2-fold OOF MI/gain sparse pruning,
per-column min_freq_cardinality, and high-cardinality multi-prior auto CatCTR."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.diverse_ensemble import DiverseEnsemble, _sparse_feature_mask_ex_native
from falcata.feature_pool import FeaturePool

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_sparse_highcard_data(n_rows: int = 800, seed: int = 123):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_rows, 3))

    # 12 numeric columns with structured missingness (20%..80% NA correlated with z)
    X_num = rng.normal(size=(n_rows, 12)).astype(np.float64)
    for j in range(12):
        na_prob = 1.0 / (1.0 + np.exp(-(0.8 * z[:, j % 3] - 0.5 + 0.1 * j)))
        mask = rng.random(n_rows) < na_prob
        X_num[mask, j] = np.nan

    # 16 binary 0/1 indicator columns correlated with z
    X_bin = np.zeros((n_rows, 16), dtype=np.float64)
    for j in range(16):
        p = 1.0 / (1.0 + np.exp(-(1.2 * z[:, j % 3] - 0.3)))
        X_bin[:, j] = (rng.random(n_rows) < p).astype(np.float64)

    # 4 categorical columns (cardinalities 24, 32, 40, 50)
    X_cat = np.zeros((n_rows, 4), dtype=np.float64)
    cards = (24, 32, 40, 50)
    for ci, card in enumerate(cards):
        base = np.floor((z[:, ci % 3] + 3.0) / 6.0 * (card - 1)).clip(0, card - 1).astype(np.int32)
        noise = rng.integers(0, card, size=n_rows)
        X_cat[:, ci] = np.where(rng.random(n_rows) < 0.7, base, noise).astype(np.float64)
        # 10% missing categories
        X_cat[rng.random(n_rows) < 0.1, ci] = np.nan

    X = np.hstack([X_num, X_bin, X_cat])
    num_cols = list(range(28))
    cat_cols = [28, 29, 30, 31]
    logits = 1.1 * z[:, 0] - 0.9 * z[:, 1] + 0.7 * z[:, 2] + rng.normal(0.0, 0.3, size=n_rows)
    y = (logits > 0.0).astype(np.float64)
    return X, y, num_cols, cat_cols


def test_feature_pool_v4_sparse_svd_roundtrip_and_determinism(tmp_path):
    X, y, num_cols, cat_cols = _make_sparse_highcard_data(n_rows=600, seed=7)
    X_tr, X_te = X[:450], X[450:]
    y_tr = y[:450]
    fids = (np.arange(len(X_tr)) % 5).astype(np.uint8)

    fp1 = FeaturePool(
        max_interactions=4,
        max_groupby_pairs=2,
        max_freq_cols=4,
        min_freq_cardinality=10,
        enable_row_stats=True,
        svd_rank=8,
        svd_seed=99,
    )
    X_tr_1 = fp1.fit_transform(
        X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=False, dtype=np.float32
    )
    assert fp1.is_fitted_
    assert fp1.svd_rank_ == 8
    assert fp1.num_generated_features_ == X_tr_1.shape[1]
    assert np.all(np.isfinite(X_tr_1[:, -8:]))

    # Determinism: same seed produces identical SVD components on test rows
    fp2 = FeaturePool(
        max_interactions=4,
        max_groupby_pairs=2,
        max_freq_cols=4,
        min_freq_cardinality=10,
        enable_row_stats=True,
        svd_rank=8,
        svd_seed=99,
    )
    fp2.fit_transform(
        X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=False, dtype=np.float32
    )
    Z_te_1 = fp1.transform(X_te, copy_orig=False, dtype=np.float32)
    Z_te_2 = fp2.transform(X_te, copy_orig=False, dtype=np.float32)
    np.testing.assert_allclose(Z_te_1, Z_te_2, rtol=1e-6, atol=1e-6)

    # Fit-time SVD columns match transform() on training rows (SVD is unsupervised, not fold-OOF)
    Z_tr_infer = fp1.transform(X_tr, copy_orig=False, dtype=np.float32)
    np.testing.assert_allclose(X_tr_1[:, -8:], Z_tr_infer[:, -8:], rtol=1e-5, atol=1e-5)

    # Text serialization uses version=4 and round-trips bit-accurately
    s = fp1.to_string()
    assert "version=4" in s
    fp_re = FeaturePool.from_string(s)
    assert fp_re.svd_rank_ == 8
    assert fp_re.num_generated_features_ == fp1.num_generated_features_
    Z_te_re = fp_re.transform(X_te, copy_orig=False, dtype=np.float32)
    np.testing.assert_allclose(Z_te_1, Z_te_re, rtol=1e-6, atol=1e-6)

    # Pickle round-trip
    fp_pkl = pickle.loads(pickle.dumps(fp1))
    assert fp_pkl.svd_rank_ == 8
    np.testing.assert_allclose(Z_te_1, fp_pkl.transform(X_te, copy_orig=False, dtype=np.float32), rtol=1e-6, atol=1e-6)

    # Backward-compatible version emission when svd_rank=0
    fp_v2 = FeaturePool(max_interactions=4, max_groupby_pairs=2, max_freq_cols=0, enable_row_stats=False, svd_rank=0)
    fp_v2.fit_transform(
        X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=False, dtype=np.float32
    )
    if fp_v2.is_fitted_:
        assert "version=2" in fp_v2.to_string()


def test_feature_pool_min_freq_cardinality():
    rng = np.random.default_rng(42)
    n_rows = 400
    # 3 low-card cats (card 3, 5, 8) and 2 high-card cats (card 24, 30)
    X = np.column_stack(
        [
            rng.integers(0, 3, size=n_rows),
            rng.integers(0, 5, size=n_rows),
            rng.integers(0, 8, size=n_rows),
            rng.integers(0, 24, size=n_rows),
            rng.integers(0, 30, size=n_rows),
        ]
    ).astype(np.float64)
    y = rng.integers(0, 2, size=n_rows).astype(np.float64)
    fids = (np.arange(n_rows) % 5).astype(np.uint8)

    fp_strict = FeaturePool(
        max_interactions=0,
        max_groupby_pairs=0,
        max_freq_cols=10,
        min_freq_cardinality=16,
        enable_row_stats=False,
        svd_rank=0,
    )
    fp_strict.fit_transform(X, y, numeric_cols=[], categorical_cols=[0, 1, 2, 3, 4], fold_ids=fids, copy_orig=False)
    assert fp_strict.num_freq_ == 2

    fp_all = FeaturePool(
        max_interactions=0,
        max_groupby_pairs=0,
        max_freq_cols=10,
        min_freq_cardinality=2,
        enable_row_stats=False,
        svd_rank=0,
    )
    fp_all.fit_transform(X, y, numeric_cols=[], categorical_cols=[0, 1, 2, 3, 4], fold_ids=fids, copy_orig=False)
    assert fp_all.num_freq_ == 5


@pytest.mark.parametrize("device_type", DEVICES)
def test_booster_embedded_v4_feature_pool_text_and_falb_parity(device_type, tmp_path):
    X, y, num_cols, cat_cols = _make_sparse_highcard_data(n_rows=500, seed=19)
    X_tr, X_te = X[:380], X[380:]
    y_tr = y[:380]
    fids = (np.arange(len(X_tr)) % 5).astype(np.uint8)

    fp = FeaturePool(
        max_interactions=4,
        max_groupby_pairs=2,
        max_freq_cols=4,
        min_freq_cardinality=12,
        enable_row_stats=2,
        svd_rank=8,
        svd_seed=77,
    )
    X_tr_aug = fp.fit_transform(
        X_tr, y_tr, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=True, dtype=np.float32
    )
    X_te_aug = fp.transform(X_te, copy_orig=True, dtype=np.float32)
    assert fp.svd_rank_ == 8

    dtrain = flc.Dataset(X_tr_aug, label=y_tr, categorical_feature=cat_cols)
    bst = flc.train(
        {
            "objective": "binary",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "device_type": device_type,
            "verbose": -1,
            "seed": 42,
        },
        dtrain,
        num_boost_round=20,
    )
    pred_pre = bst.predict(X_te_aug)

    bst.set_feature_pool(fp)
    pred_embedded_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(pred_embedded_cpu, pred_pre, rtol=1e-5, atol=1e-5)

    if device_type == "cuda":
        pred_embedded_gpu = bst.predict(X_te, device="cuda")
        np.testing.assert_allclose(pred_embedded_gpu, pred_embedded_cpu, rtol=1e-4, atol=1e-4)

    # Text save/load parity
    txt_path = tmp_path / "model_v4.txt"
    bst.save_model(str(txt_path))
    bst_txt = flc.Booster(model_file=str(txt_path))
    assert bst_txt.has_feature_pool
    np.testing.assert_allclose(bst_txt.predict(X_te, device="cpu"), pred_embedded_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_txt.predict(X_te, device="cuda"), pred_embedded_cpu, rtol=1e-4, atol=1e-4)

    # Binary .falb save/load parity
    falb_path = tmp_path / "model_v4.falb"
    bst.save_model(str(falb_path))
    bst_bin = flc.Booster(model_file=str(falb_path))
    assert bst_bin.has_feature_pool
    np.testing.assert_allclose(bst_bin.predict(X_te, device="cpu"), pred_embedded_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_bin.predict(X_te, device="cuda"), pred_embedded_cpu, rtol=1e-4, atol=1e-4)


def test_sparse_feature_mask_ex_prunes_noise_keeps_signal():
    rng = np.random.default_rng(101)
    n_rows = 1200
    y = rng.integers(0, 2, size=n_rows).astype(np.float32)

    X = np.empty((n_rows, 10), dtype=np.float32)
    # 0, 1: dense signal features
    X[:, 0] = rng.normal(size=n_rows) + 0.8 * y
    X[:, 1] = rng.normal(size=n_rows) - 0.8 * y
    # 2: 97% missing (always pruned by max_missing_rate=0.95)
    X[:, 2] = np.nan
    X[:36, 2] = rng.normal(size=36)
    # 3: constant feature (always pruned)
    X[:, 3] = 5.0
    # 4: 75% missing STRONG signal numeric feature (missingness + values predict y -> MUST KEEP)
    X[:, 4] = np.nan
    present = rng.random(n_rows) < (0.08 + 0.34 * y)
    X[present, 4] = rng.normal(loc=2.0 * y[present], scale=0.5)
    # 5, 6, 7: 75% missing PURE NOISE numeric features (-> MUST PRUNE via OOF gain)
    for j in (5, 6, 7):
        X[:, j] = np.nan
        pm = rng.random(n_rows) < 0.25
        X[pm, j] = rng.normal(size=int(pm.sum()))
    # 8: 75% missing STRONG signal categorical feature (-> MUST KEEP)
    X[:, 8] = np.nan
    pcat = rng.random(n_rows) < 0.25
    X[pcat, 8] = np.where(
        y[pcat] > 0.5, rng.integers(0, 4, size=int(pcat.sum())), rng.integers(4, 8, size=int(pcat.sum()))
    )
    # 9: 75% missing PURE NOISE categorical feature (-> MUST PRUNE)
    X[:, 9] = np.nan
    pcat_n = rng.random(n_rows) < 0.25
    X[pcat_n, 9] = rng.integers(0, 12, size=int(pcat_n.sum()))

    ds = flc.Dataset(X, label=y, categorical_feature=[8, 9], params={"verbose": -1}).construct()
    mask, n_pruned, ratio = _sparse_feature_mask_ex_native(
        ds,
        max_missing_rate=0.95,
        gain_missing_threshold=0.60,
        min_oof_gain=1e-4,
        labels=y,
        num_classes=1,
        min_keep_features=2,
        feature_limit=10,
    )
    assert mask[0] == 1
    assert mask[1] == 1
    assert mask[2] == 0
    assert mask[3] == 0
    assert mask[4] == 1  # 75% missing signal numeric KEPT
    assert mask[5] == 0
    assert mask[6] == 0
    assert mask[7] == 0  # 75% missing noise numeric PRUNED
    assert mask[8] == 1  # 75% missing signal cat KEPT
    assert mask[9] == 0  # 75% missing noise cat PRUNED
    assert n_pruned >= 5
    assert 0.4 < ratio < 0.9

    # Multiclass 3-class gain screening
    y_mc = rng.integers(0, 3, size=n_rows).astype(np.float32)
    X_mc = np.full((n_rows, 5), np.nan, dtype=np.float32)
    X_mc[:, 0] = rng.normal(size=n_rows)
    X_mc[:, 1] = rng.normal(size=n_rows)
    # col 2: 75% missing strong multiclass signal
    pm_sig = rng.random(n_rows) < 0.25
    X_mc[pm_sig, 2] = y_mc[pm_sig] * 3.0 + rng.normal(0.0, 0.2, size=int(pm_sig.sum()))
    # col 3, 4: 75% missing pure noise
    for j in (3, 4):
        pm_n = rng.random(n_rows) < 0.25
        X_mc[pm_n, j] = rng.normal(size=int(pm_n.sum()))
    ds_mc = flc.Dataset(X_mc, label=y_mc, params={"verbose": -1}).construct()
    mask_mc, n_pruned_mc, _ = _sparse_feature_mask_ex_native(
        ds_mc,
        max_missing_rate=0.95,
        gain_missing_threshold=0.60,
        min_oof_gain=1e-3,
        labels=y_mc,
        num_classes=3,
        min_keep_features=2,
    )
    assert mask_mc[0] == 1
    assert mask_mc[1] == 1
    assert mask_mc[2] == 1
    assert mask_mc[3] == 0
    assert mask_mc[4] == 0
    assert n_pruned_mc == 2


@pytest.mark.parametrize("device_type", DEVICES)
def test_diverse_ensemble_pr24_highcard_svd_multiprior_and_pruning(device_type):
    rng = np.random.default_rng(2026)
    n_rows = 2800
    z = rng.normal(size=(n_rows, 2))

    data = {}
    # 10 dense numeric cols
    for j in range(10):
        data[f"num_{j}"] = z[:, j % 2] * (0.4 if j < 4 else 0.05) + rng.normal(size=n_rows)
    # 18 sparse 75%-missing pure-noise cols (so OOF gain pruning fires!)
    for j in range(18):
        col = np.full(n_rows, np.nan, dtype=np.float32)
        pm = rng.random(n_rows) < 0.22
        col[pm] = rng.normal(size=int(pm.sum())).astype(np.float32)
        data[f"sp_noise_{j}"] = col
    # 3 high-cardinality categorical cols (card=160, 40, 24) + 10 low-card cats (card=4..7) -> 13 cats (>= 12 triggers auto SVD)
    hc_codes = np.clip(((z[:, 0] + 3.0) / 6.0 * 159).astype(int), 0, 159)
    hc_codes = np.where(rng.random(n_rows) < 0.65, hc_codes, rng.integers(0, 160, size=n_rows))
    data["hc_0"] = pd.Categorical([f"v{c}" for c in hc_codes])
    data["hc_1"] = pd.Categorical([f"m{c}" for c in rng.integers(0, 40, size=n_rows)])
    data["hc_2"] = pd.Categorical([f"k{c}" for c in rng.integers(0, 24, size=n_rows)])
    for j in range(10):
        data[f"lc_{j}"] = pd.Categorical([f"a{j}_{c}" for c in rng.integers(0, 4 + (j % 4), size=n_rows)])

    df = pd.DataFrame(data)
    logits = 1.0 * z[:, 0] - 0.8 * z[:, 1] + rng.normal(0.0, 0.5, size=n_rows)
    y = (logits > 0.0).astype(np.int32)

    df_tr, df_te = df.iloc[:2600].reset_index(drop=True), df.iloc[2600:].reset_index(drop=True)
    y_tr = y[:2600]

    ens = DiverseEnsemble(
        task="binary",
        preset="standard",
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=10,
        include_oblique=False,
        auto_max_bin=False,
        batch_mode=("by_family" if device_type == "cpu" else "all_at_once"),
        device_type=device_type,
        seed=42,
        sparse_svd="auto",
        sparse_svd_rank=8,
        sparse_pruning="auto",
        cat_ctr_priors="auto",
        freq_encoding="auto",
    )
    ens.fit(df_tr, y_tr)

    # Multi-prior CatCTR (1.0, 10.0, 50.0) triggered for max_card >= 128 & n_rows >= 2000?
    # Note: df_tr has 1800 rows (< 2000), so let's verify standard priors here and >=2000 below;
    # here verify SVD, min_freq_cardinality, sparse MI pruning, and to_booster() parity!
    assert ens.feature_pool_ is not None
    assert ens.sparse_svd_rank_ == 8
    # Only the 3 high/medium-card cats (card >= 16) should get freq encoded, NOT lc_0 (4) or lc_1 (6)!
    assert ens.feature_pool_.num_freq_ == 3
    assert ens.sparse_pruning_applied_
    assert ens.sparse_features_pruned_ >= 10

    p_ens = ens.predict(df_te)
    assert p_ens.shape == (len(df_te),)
    assert np.all(np.isfinite(p_ens))

    bst = ens.to_booster()
    assert bst.has_feature_pool
    p_bst = bst.predict(df_te, device=device_type)
    np.testing.assert_allclose(p_bst, p_ens, rtol=1e-4, atol=1e-4)

    # Verify native C++ high-card multi-prior auto CatCTR resolves (1, 10, 50) when n_rows >= 2000 & max_cat_card >= 128
    ens_big = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=2,
        num_boost_round=15,
        early_stopping_rounds=10,
        device_type=device_type,
        seed=42,
        sparse_svd=False,
        sparse_pruning=False,
    )
    ens_big.fit(df, y)
    assert ens_big.cat_ctr_pool_ is not None
    ctr_txt = ens_big.cat_ctr_pool_.to_string()
    assert "priors=1 10 50" in ctr_txt or "priors=1.0 10.0 50.0" in ctr_txt or "num_priors=3" in ctr_txt


def test_pr24_parameter_validation():
    with pytest.raises(ValueError, match="min_freq_cardinality"):
        FeaturePool(min_freq_cardinality=1)
    with pytest.raises(ValueError, match="min_freq_cardinality"):
        FeaturePool(min_freq_cardinality=True)
    with pytest.raises(ValueError, match="svd_rank"):
        FeaturePool(svd_rank=-1)
    with pytest.raises(ValueError, match="svd_rank"):
        FeaturePool(svd_rank=33)
    with pytest.raises(ValueError, match="svd_rank"):
        FeaturePool(svd_rank=True)
    with pytest.raises(ValueError, match="svd_max_terms"):
        FeaturePool(svd_max_terms=8)
    with pytest.raises(ValueError, match="sparse_svd"):
        DiverseEnsemble(sparse_svd="invalid")
    with pytest.raises(ValueError, match="sparse_svd_rank"):
        DiverseEnsemble(sparse_svd_rank=40)
    with pytest.raises(ValueError, match="sparse_gain_threshold"):
        DiverseEnsemble(sparse_gain_threshold=-0.1)
    with pytest.raises(ValueError, match="sparse_min_oof_gain"):
        DiverseEnsemble(sparse_min_oof_gain=-1e-3)
    with pytest.raises(ValueError, match="min_freq_cardinality"):
        FeaturePool(min_freq_cardinality=2**32)
    with pytest.raises(ValueError, match="svd_seed"):
        FeaturePool(svd_seed=2**64)
    # numpy.bool_ is normalized cleanly
    ens_npb = DiverseEnsemble(sparse_svd=np.bool_(True))
    assert ens_npb.sparse_svd is True


def test_pr24_review_regressions():
    # 1) Thread-count determinism: 1 thread vs 4 threads must produce identical SVD projections
    X, y, num_cols, cat_cols = _make_sparse_highcard_data(n_rows=1400, seed=55)
    fids = (np.arange(len(X)) % 3).astype(np.uint8)
    fp_t1 = FeaturePool(max_interactions=0, max_groupby_pairs=0, svd_rank=8, svd_seed=17, num_threads=1)
    fp_t4 = FeaturePool(max_interactions=0, max_groupby_pairs=0, svd_rank=8, svd_seed=17, num_threads=4)
    z1 = fp_t1.fit_transform(X, y, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=False)
    z4 = fp_t4.fit_transform(X, y, numeric_cols=num_cols, categorical_cols=cat_cols, fold_ids=fids, copy_orig=False)
    np.testing.assert_allclose(z1, z4, rtol=1e-6, atol=1e-6)

    # 2) Binary-only table with small svd_max_terms=32 gets full budget (not cap_terms/4)
    rng = np.random.default_rng(77)
    X_bin = (rng.random((400, 64)) < 0.3).astype(np.float64)
    fp_bin = FeaturePool(max_interactions=0, max_groupby_pairs=0, svd_rank=4, svd_max_terms=32, svd_seed=11)
    fp_bin.fit_transform(X_bin, None, numeric_cols=list(range(64)), categorical_cols=[], copy_orig=False)
    assert fp_bin.svd_rank_ == 4

    # 3) Alternating binary labels must NOT break 2-fold OOF gain screening
    n = 600
    y_alt = (np.arange(n) % 2).astype(np.float32)
    X_alt = np.full((n, 4), np.nan, dtype=np.float32)
    X_alt[:, 0] = rng.normal(size=n)
    X_alt[:, 1] = rng.normal(size=n)
    pm = rng.random(n) < 0.30
    X_alt[pm, 2] = y_alt[pm] * 4.0 + rng.normal(0.0, 0.2, size=int(pm.sum()))
    X_alt[pm, 3] = rng.normal(size=int(pm.sum()))
    ds_alt = flc.Dataset(X_alt, label=y_alt, params={"verbose": -1}).construct()
    mask_alt, _, _ = _sparse_feature_mask_ex_native(
        ds_alt, max_missing_rate=0.95, gain_missing_threshold=0.50, min_oof_gain=1e-4, labels=y_alt, num_classes=1
    )
    assert mask_alt[2] == 1  # predictive sparse col retained even with alternating labels
    assert mask_alt[3] == 0  # pure noise sparse col pruned

    # 4) min_keep_features restoration prefers moderately-sparse screened column over >=95% missing column
    X_mk = np.full((n, 2), np.nan, dtype=np.float32)
    X_mk[:15, 0] = rng.normal(size=15)  # 97.5% missing (ultra-sparse)
    X_mk[:250, 1] = rng.normal(size=250)  # 58.3% missing (screened, zero gain)
    ds_mk = flc.Dataset(X_mk, label=y_alt, params={"verbose": -1}).construct()
    mask_mk, _, _ = _sparse_feature_mask_ex_native(
        ds_mk,
        max_missing_rate=0.95,
        gain_missing_threshold=0.40,
        min_oof_gain=1e-2,
        labels=y_alt,
        num_classes=1,
        min_keep_features=1,
    )
    assert mask_mk[1] == 1
    assert mask_mk[0] == 0

    # 5) Mismatched label length raises ValueError instead of silently skipping
    with pytest.raises(ValueError, match="labels length"):
        _sparse_feature_mask_ex_native(ds_mk, labels=y_alt[:10])

    # 6) Malformed v4 FeaturePool with out-of-bounds intermediate svd_cat_offsets is rejected cleanly
    bad_v4 = (
        "version=4\n"
        "num_input_features=4\n"
        "num_interactions=0\n"
        "num_groupby=0\n"
        "num_freq=0\n"
        "num_row_stats=0\n"
        "inter_a=\ninter_b=\ninter_op=\n"
        "gb_cat=\ngb_num=\ngb_global_mean=\ngb_global_std=\ngb_table_offsets=0\n"
        "gb_table_keys=\ngb_table_mean=\ngb_table_std=\n"
        "gb_bin_offsets=0\ngb_bin_edges=\n"
        "freq_cols=\nfreq_offsets=0\nfreq_keys=\nfreq_vals=\n"
        "row_bin_cols=\nrow_bin_idf=\nrow_num_cols=\nrow_num_mean=\nrow_num_inv_std=\n"
        "svd_rank=1\n"
        "svd_num_terms=2\n"
        "svd_na_cols=\n"
        "svd_bin_cols=\n"
        "svd_cat_cols=0 1\n"
        "svd_cat_offsets=0 999999 2\n"
        "svd_cat_keys=1 2\n"
        "svd_cat_term_ids=0 1\n"
        "svd_weights=1.0 1.0\n"
        "svd_V=0.5 0.5\n"
    )
    with pytest.raises(FalcataError, match="svd_cat_offsets"):
        FeaturePool.from_string(bad_v4)

    # 7) Negative DiverseEnsemble seed does not raise ValueError inside FeaturePool(svd_seed=...)
    ens_neg = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=2,
        num_boost_round=5,
        early_stopping_rounds=0,
        include_oblique=False,
        device_type="cpu",
        seed=-1,
        sparse_svd=False,
    )
    ens_neg.fit(X[:200], y[:200])
    assert ens_neg.predict(X[:10]).shape == (10,)

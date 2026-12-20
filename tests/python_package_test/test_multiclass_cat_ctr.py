# coding: utf-8
"""Tests for native C++/CUDA multiclass CatCTRPool and DiverseEnsemble multiclass CTR integration."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc


def test_multiclass_cat_ctr_oof_leak_free_weights_and_posteriors():
    rng = np.random.default_rng(11)
    n = 400
    n_classes = 4
    c0 = rng.integers(0, 8, size=n).astype(np.float64)
    c1 = rng.integers(0, 6, size=n).astype(np.float64)
    x0 = rng.normal(size=n)
    X = np.column_stack([c0, c1, x0])
    y = ((c0.astype(np.int64) + 2 * c1.astype(np.int64)) % n_classes).astype(np.float64)
    fids = (np.arange(n) % 4).astype(np.uint8)
    priors = (2.0, 10.0)

    pool = flc.CatCTRPool(max_order=2, max_pairs=10, priors=priors)
    X_tr = pool.fit_transform(X, y, categorical_cols=[0, 1], fold_ids=fids, copy_orig=False, num_classes=n_classes)
    assert pool.num_targets_ == n_classes
    assert pool.num_specs_ == 3  # c0, c1, (c0, c1)
    feats_per_spec = 1 + n_classes * len(priors)
    assert pool.num_ctr_features_ == 3 * feats_per_spec
    assert X_tr.shape == (n, 3 * feats_per_spec)
    assert np.all(np.isfinite(X_tr))

    # For each spec and each prior, the C per-class posteriors must sum to 1.0.
    for s in range(pool.num_specs_):
        base = s * feats_per_spec
        for p_idx in range(len(priors)):
            cls_cols = [base + 1 + c * len(priors) + p_idx for c in range(n_classes)]
            np.testing.assert_allclose(np.sum(X_tr[:, cls_cols], axis=1), 1.0, rtol=1e-5, atol=1e-5)

    # Strict fold-clean OOF: mutating y in fold 0 must NOT alter fold-0 CTR features.
    y_mut = y.copy()
    y_mut[fids == 0] = (y_mut[fids == 0] + 1) % n_classes
    pool_mut = flc.CatCTRPool(max_order=2, max_pairs=10, priors=priors)
    X_tr_mut = pool_mut.fit_transform(
        X, y_mut, categorical_cols=[0, 1], fold_ids=fids, copy_orig=False, num_classes=n_classes
    )
    np.testing.assert_allclose(X_tr[fids == 0], X_tr_mut[fids == 0], rtol=1e-6, atol=1e-6)

    # Weighted OOF edge cases: (a) zero complementary fold weight must NOT leak fold-0's label;
    # (b) extreme weights [1e16, 1, 1] must not suffer catastrophic cancellation (sum must stay 1.0).
    X_tiny = np.zeros((3, 1), dtype=np.float64)
    p_z1 = flc.CatCTRPool(max_order=1, priors=(10.0,))
    out_z1 = p_z1.fit_transform(
        X_tiny[:2],
        np.array([0.0, 2.0]),
        categorical_cols=[0],
        sample_weight=np.array([1.0, 0.0]),
        fold_ids=np.array([0, 1], dtype=np.uint8),
        copy_orig=False,
        num_classes=3,
    )
    out_z2 = p_z1.fit_transform(
        X_tiny[:2],
        np.array([1.0, 2.0]),
        categorical_cols=[0],
        sample_weight=np.array([1.0, 0.0]),
        fold_ids=np.array([0, 1], dtype=np.uint8),
        copy_orig=False,
        num_classes=3,
    )
    # Row 0 has zero complementary weight -> uniform fallback (1/3, 1/3, 1/3), invariant to row 0's label!
    np.testing.assert_allclose(out_z1[0, 1:], np.full(3, 1.0 / 3.0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_z1[0], out_z2[0], rtol=1e-6, atol=1e-6)

    out_ext = p_z1.fit_transform(
        X_tiny,
        np.array([0.0, 1.0, 1.0]),
        categorical_cols=[0],
        sample_weight=np.array([1e16, 1.0, 1.0]),
        fold_ids=np.array([0, 1, 1], dtype=np.uint8),
        copy_orig=False,
        num_classes=3,
    )
    # Row 0's complement is strictly class 1 with weight 2 -> posterior = (0, 1, 0) summing to 1.0!
    np.testing.assert_allclose(np.sum(out_ext[0, 1:]), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_ext[0, 1:], np.array([0.0, 1.0, 0.0]), rtol=1e-5, atol=1e-5)

    # Full-data transform + unseen category fallback across ALL specs + text/pickle roundtrip.
    X_unseen = np.array([[999.0, 888.0, 0.0], [np.nan, -1.0, 1.0]], dtype=np.float64)
    out_unseen = pool.transform(X_unseen, copy_orig=False)
    global_priors = np.bincount(y.astype(np.int64), minlength=n_classes) / float(n)
    for s in range(pool.num_specs_):
        base = s * feats_per_spec
        assert out_unseen[0, base] == 0.0
        for c in range(n_classes):
            for p_idx in range(len(priors)):
                np.testing.assert_allclose(
                    out_unseen[0, base + 1 + c * len(priors) + p_idx], global_priors[c], rtol=1e-5, atol=1e-5
                )

    txt = pool.to_string()
    assert "version=2" in txt
    assert f"num_targets={n_classes}" in txt
    pool_reloaded = flc.CatCTRPool.from_string(txt)
    assert pool_reloaded.num_targets_ == n_classes
    np.testing.assert_allclose(pool_reloaded.transform(X), pool.transform(X), rtol=1e-6, atol=1e-6)
    pool_pkl = pickle.loads(pickle.dumps(pool))
    np.testing.assert_allclose(pool_pkl.transform(X), pool.transform(X), rtol=1e-6, atol=1e-6)


def test_multiclass_cat_ctr_ots_causality_v1_v2_serialization_and_validation():
    rng = np.random.default_rng(23)
    n = 240
    n_classes = 5
    X = np.column_stack([rng.integers(0, 7, size=n), rng.integers(0, 5, size=n), rng.normal(size=n)]).astype(np.float32)
    y = rng.integers(0, n_classes, size=n).astype(np.float64)
    sw = rng.uniform(0.5, 2.0, size=n)

    # Ordered Target Statistics (fold_ids=None) + auto policy (priors='auto' -> 1 prior, max_order='auto').
    pool = flc.CatCTRPool(max_order="auto", max_pairs="auto", priors="auto", n_perms=2, seed=7)
    X_ots = pool.fit_transform(X, y, categorical_cols=[0, 1], sample_weight=sw, copy_orig=False, num_classes=n_classes)
    assert pool.num_targets_ == n_classes
    assert pool.num_ctr_features_ == 3 * (1 + n_classes)
    assert np.all(np.isfinite(X_ots))
    # OTS posteriors must sum to 1.0 for every spec.
    fps = 1 + n_classes
    for s in range(pool.num_specs_):
        np.testing.assert_allclose(np.sum(X_ots[:, s * fps + 1 : (s + 1) * fps], axis=1), 1.0, rtol=1e-5, atol=1e-5)

    # Strict OTS causality for multiclass: changing row 0's label must NOT change row 0's own posterior!
    X_c = np.array([[0.0], [1.0]], dtype=np.float64)
    p_c = flc.CatCTRPool(max_order=1, priors=(5.0,), n_perms=1, seed=0)
    o1 = p_c.fit_transform(X_c, np.array([0.0, 2.0]), categorical_cols=[0], copy_orig=False, num_classes=3)
    o2 = p_c.fit_transform(X_c, np.array([1.0, 2.0]), categorical_cols=[0], copy_orig=False, num_classes=3)
    # Identify which row came first in the permutation: its posterior must be exact uniform [1/3, 1/3, 1/3] in both.
    first_row = 0 if np.allclose(o1[0, 1:], 1.0 / 3.0) else 1
    assert first_row in (0, 1)
    if first_row == 0:
        np.testing.assert_allclose(o1[0, 1:], o2[0, 1:], rtol=1e-6, atol=1e-6)

    # Auto policy for C > 6 uses 1-way only and does NOT retain an oversized backing buffer.
    X_wide = rng.integers(0, 6, size=(120, 6)).astype(np.float32)
    y_8 = rng.integers(0, 8, size=120).astype(np.float64)
    pool8 = flc.CatCTRPool(max_order="auto", max_pairs="auto", priors="auto")
    out8 = pool8.fit_transform(X_wide, y_8, categorical_cols=list(range(6)), copy_orig=False, num_classes=8)
    assert pool8.num_specs_ == 6
    assert out8.base is None  # compacted copy, not a view over an oversized allocation

    # Upper bound C=64 accepted, C=65 rejected.
    y_64 = (np.arange(120) % 64).astype(np.float64)
    pool64 = flc.CatCTRPool(max_order=1, priors="auto")
    out64 = pool64.fit_transform(X_wide[:, :1], y_64, categorical_cols=[0], copy_orig=False, num_classes=64)
    assert out64.shape == (120, 65)
    with pytest.raises(ValueError, match="num_classes"):
        pool64.fit_transform(X_wide[:, :1], y_64, categorical_cols=[0], num_classes=65)

    # Exact integer label validation: reject fractional, negative near-zero (-1e-7), and out-of-range labels.
    with pytest.raises(flc.basic.FalcataError, match="multiclass"):
        pool.fit_transform(X, y + 0.5, categorical_cols=[0, 1], num_classes=n_classes)
    with pytest.raises(flc.basic.FalcataError, match="multiclass"):
        pool.fit_transform(X, np.where(np.arange(n) == 0, -1e-7, y), categorical_cols=[0, 1], num_classes=n_classes)
    with pytest.raises(flc.basic.FalcataError, match="multiclass"):
        pool.fit_transform(X, np.where(np.arange(n) == 0, 1.0000005, y), categorical_cols=[0, 1], num_classes=n_classes)
    with pytest.raises(flc.basic.FalcataError, match="multiclass"):
        pool.fit_transform(X, np.where(np.arange(n) == 0, n_classes, y), categorical_cols=[0, 1], num_classes=n_classes)
    with pytest.raises(ValueError, match="num_classes"):
        pool.fit_transform(X, y, categorical_cols=[0, 1], num_classes=0)

    # V1 exact precision round-trip (non-terminating binary fraction 1/3) & malformed v1/v2 rejection.
    p_v1 = flc.CatCTRPool(max_order=1, priors=(1.0,))
    p_v1.fit_transform(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 0.0, 0.0]), categorical_cols=[0])
    txt_v1 = p_v1.to_string()
    assert "version=1\n" in txt_v1
    assert flc.CatCTRPool.from_string(txt_v1).to_string() == txt_v1
    # Contradictory v1/v2 metadata must fail loudly.
    with pytest.raises(flc.basic.FalcataError, match="v1"):
        flc.CatCTRPool.from_string(txt_v1.replace("priors=", "num_targets=2\npriors="))
    txt_v2 = pool8.to_string()
    with pytest.raises(flc.basic.FalcataError, match="v2"):
        flc.CatCTRPool.from_string(txt_v2.replace("\npriors=", "\nglobal_prior=0.5\npriors="))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_multiclass_diverse_ensemble_embedded_cat_ctr_parity(device_type, tmp_path):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(77)
    n = 480
    n_classes = 4
    c0 = rng.integers(0, 20, size=n)
    c1 = rng.integers(0, 12, size=n)
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    df = pd.DataFrame(
        {
            "cat0": pd.Categorical([f"a{v}" for v in c0], categories=[f"a{i}" for i in range(20)]),
            "cat1": pd.Categorical([f"b{v}" for v in c1], categories=[f"b{i}" for i in range(12)]),
            "x0": x0,
            "x1": x1,
        }
    )
    df.loc[[0, 405], "cat0"] = np.nan
    logits = np.column_stack(
        [
            1.4 * (c0 % 4 == 0) + 0.8 * x0,
            1.4 * (c0 % 4 == 1) - 0.8 * x1,
            1.4 * ((c0 + c1) % 4 == 2) + 0.6 * x0 * x1,
            1.4 * (c1 % 4 == 3) - 0.5 * x0,
        ]
    ) + rng.normal(scale=0.35, size=(n, n_classes))
    y = np.argmax(logits, axis=1).astype(np.int32)
    X_tr, X_te = df.iloc[:380].copy(), df.iloc[380:].copy()
    y_tr = y[:380]

    is_cpu = device_type == "cpu"
    ens = flc.DiverseEnsemble(
        task="multiclass",
        num_class=n_classes,
        preset="fast",
        nfold=3,
        cat_ctr="auto",
        include_oblique=True,
        num_boost_round=35,
        early_stopping_rounds=10,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    assert ens.cat_ctr_pool_.num_targets_ == n_classes

    bst = ens.to_booster()
    assert bst.has_cat_ctr_pool is True
    preds_cpu = bst.predict(X_te, device="cpu")
    assert preds_cpu.shape == (len(X_te), n_classes)
    np.testing.assert_allclose(np.sum(preds_cpu, axis=1), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ens.predict(X_te), preds_cpu, rtol=1e-5, atol=1e-5)

    # Reordered categories + genuinely unseen category + missing value!
    X_te_mod = X_te.copy()
    vals = X_te_mod["cat0"].astype(object).to_numpy(copy=True)
    vals[1] = "unseen_a"
    X_te_mod["cat0"] = pd.Categorical(vals, categories=[f"a{i}" for i in reversed(range(20))] + ["unseen_a"])
    preds_mod_cpu = bst.predict(X_te_mod, device="cpu")

    # Explicit CPU vs CUDA inference parity when CUDA is enabled!
    if device_type == "cuda":
        preds_mod_gpu = bst.predict(X_te_mod, device="cuda")
        np.testing.assert_allclose(preds_mod_gpu, preds_mod_cpu, rtol=1e-5, atol=1e-5)

    # Independent check against explicit transform_features() + weighted family boosters.
    X_aug = ens.transform_features(X_te_mod)
    assert ens.selection_ is not None
    assert ens.class_intercepts_ is not None
    manual_logits = np.broadcast_to(ens.class_intercepts_, (len(X_te_mod), n_classes)).astype(np.float64).copy()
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
            manual_logits += float(wf) * fold_preds
    shifted = manual_logits - np.max(manual_logits, axis=1, keepdims=True)
    manual_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    np.testing.assert_allclose(preds_mod_cpu, manual_probs, rtol=1e-4, atol=1e-4)

    falb_path = str(tmp_path / f"mc_ctr_{device_type}.falb")
    txt_path = str(tmp_path / f"mc_ctr_{device_type}.txt")
    bst.save_model(falb_path)
    bst.save_model(txt_path)
    bst_falb = flc.Booster(model_file=falb_path)
    bst_txt = flc.Booster(model_file=txt_path)
    np.testing.assert_allclose(bst_falb.predict(X_te_mod, device="cpu"), preds_mod_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst_txt.predict(X_te_mod, device="cpu"), preds_mod_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_falb.predict(X_te_mod, device="cuda"), preds_mod_cpu, rtol=1e-5, atol=1e-5)

    # compress("auto") parity check.
    ens.compress("auto")
    np.testing.assert_allclose(ens.predict(X_te_mod), preds_mod_cpu, rtol=1e-4, atol=1e-4)

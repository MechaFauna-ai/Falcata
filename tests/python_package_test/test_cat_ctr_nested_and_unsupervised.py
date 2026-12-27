# coding: utf-8
"""Tests for nested per-fold CatCTRPool inside FLC_EnsembleTrainFoldMembersEx,
unsupervised MI/joint-entropy pair selection, and warp-cooperative CUDA CTR lookup.
"""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.cat_ctr import CatCTRPool
from falcata.ensemble import train_fold_members

CUDA_AVAILABLE = os.environ.get("TASK", "") == "cuda"


def _parse_ctr_pairs_from_pool_str(pool_str: str):
    """Extract sorted list of 2-way (col0, col1) specs from CatCTRPool.to_string()."""
    col0 = []
    col1 = []
    for line in pool_str.splitlines():
        s = line.strip()
        if s.startswith("spec_col0="):
            col0 = [int(x) for x in s.split("=", 1)[1].split()]
        elif s.startswith("spec_col1="):
            col1 = [int(x) for x in s.split("=", 1)[1].split()]
    return sorted((c0, c1) for c0, c1 in zip(col0, col1, strict=True) if c1 >= 0)


def test_unsupervised_pair_selection_strictly_label_invariant():
    """pair_selection='unsupervised' must select the exact same pairs regardless of y."""
    rng = np.random.default_rng(1234)
    n = 1200
    # 8 categorical columns (> max_pairs=4 candidate pairs = 28) with varying entropy/structure:
    # - cols 0, 1: moderately correlated non-redundant pair (shared latent group + sub-category)
    # - col 2: exact bijection/duplicate of col 0 (zero h_extra with col 0 -> must not be picked as (0, 2))
    # - col 3: near-ID column (card > 0.5 * n -> heavily penalized by support_frac & id_pen)
    # - cols 4..7: independent categoricals of varied cardinalities
    grp = rng.integers(0, 8, size=n)
    c0 = grp * 2 + rng.integers(0, 2, size=n)  # 16 values
    c1 = grp * 3 + rng.integers(0, 3, size=n)  # 24 values (correlated with c0, non-redundant)
    c2 = (c0 * 7 + 3) % 16  # exact bijection of c0
    c3 = np.arange(n) % int(0.8 * n)  # ID-like high-cardinality
    c4 = rng.integers(0, 4, size=n)
    c5 = rng.integers(0, 5, size=n)
    c6 = rng.integers(0, 6, size=n)
    c7 = rng.integers(0, 3, size=n)
    X = np.column_stack([c0, c1, c2, c3, c4, c5, c6, c7]).astype(np.float64)

    y_a = rng.normal(size=n)
    y_b = -100.0 * rng.permutation(y_a) + 50.0
    y_bin = (rng.random(n) > 0.5).astype(np.float64)

    pool_a = CatCTRPool(max_order=2, max_pairs=4, pair_selection="unsupervised", priors=(1.0, 10.0), seed=7)
    pool_a.fit_transform(X, y_a, categorical_cols=list(range(8)))
    pairs_a = _parse_ctr_pairs_from_pool_str(pool_a.to_string())

    pool_b = CatCTRPool(max_order=2, max_pairs=4, pair_selection="unsupervised", priors=(1.0, 10.0), seed=7)
    pool_b.fit_transform(X, y_b, categorical_cols=list(range(8)))
    pairs_b = _parse_ctr_pairs_from_pool_str(pool_b.to_string())

    pool_bin = CatCTRPool(max_order=2, max_pairs=4, pair_selection="unsupervised", priors=(1.0, 10.0), seed=7)
    pool_bin.fit_transform(X, y_bin, categorical_cols=list(range(8)))
    pairs_bin = _parse_ctr_pairs_from_pool_str(pool_bin.to_string())

    assert len(pairs_a) == 4
    assert pairs_a == pairs_b == pairs_bin
    # Exact duplicate (0, 2) must never be selected; ID-like col 3 must not be selected.
    assert (0, 2) not in pairs_a
    assert all(3 not in pair for pair in pairs_a)
    # Correlated non-redundant pair (0, 1) or its bijection (1, 2) must be top-ranked.
    assert (0, 1) in pairs_a or (1, 2) in pairs_a


def test_unsupervised_pair_selection_multiclass_and_ordered_perms():
    """pair_selection='unsupervised' works on multiclass, sample_weight, and fit_ordered_perms."""
    rng = np.random.default_rng(77)
    n = 800
    X = np.column_stack([rng.integers(0, 6 + i, size=n) for i in range(6)]).astype(np.float64)
    y1 = rng.integers(0, 4, size=n).astype(np.float64)
    # Arbitrary independent multiclass target (not merely a class-ID permutation, which supervised
    # sum-of-squared-class-gains is also invariant to).
    y2 = rng.integers(0, 4, size=n).astype(np.float64)
    sw = np.where(rng.random(n) < 0.1, 0.0, rng.uniform(0.5, 2.0, size=n))

    p1 = CatCTRPool(max_order=2, max_pairs=3, pair_selection="unsupervised", priors=(5.0,), seed=11)
    m1 = p1.fit_ordered_perms(X, y1, n_perms=2, categorical_cols=list(range(6)), sample_weight=sw, num_classes=4)
    p2 = CatCTRPool(max_order=2, max_pairs=3, pair_selection="unsupervised", priors=(5.0,), seed=11)
    m2 = p2.fit_ordered_perms(X, y2, n_perms=2, categorical_cols=list(range(6)), sample_weight=sw, num_classes=4)

    assert len(m1) == 2
    assert len(m2) == 2
    assert _parse_ctr_pairs_from_pool_str(p1.to_string()) == _parse_ctr_pairs_from_pool_str(p2.to_string())

    if CUDA_AVAILABLE:
        pc = CatCTRPool(max_order=2, max_pairs=3, pair_selection="unsupervised", priors=(5.0,), seed=11)
        mc = pc.fit_ordered_perms(
            X, y1, n_perms=2, categorical_cols=list(range(6)), sample_weight=sw, num_classes=4, device="cuda"
        )
        assert _parse_ctr_pairs_from_pool_str(pc.to_string()) == _parse_ctr_pairs_from_pool_str(p1.to_string())
        np.testing.assert_allclose(mc[0], m1[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("inner_nfold", [0, 3])
@pytest.mark.parametrize("pair_selection", ["supervised", "unsupervised"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_nested_cat_ctr_strict_zero_leakage_invariance(inner_nfold, pair_selection, task):
    """Mutating outer fold 0's labels must change 0 bits of fold 0's Booster and fold 0's OOF predictions."""
    rng = np.random.default_rng(4242)
    n = 600
    nfold = 4
    fold_ids = np.arange(n, dtype=np.uint8) % nfold

    # 6 categorical cols + 2 numeric cols (15 candidate pairs > max_pairs=4)
    cats = np.column_stack([rng.integers(0, 8 + i, size=n) for i in range(6)])
    nums = rng.normal(size=(n, 2))
    X_raw = np.hstack([cats, nums]).astype(np.float64)

    if task == "regression":
        y_base = (
            1.5 * (cats[:, 0] == 0)
            - 1.2 * (cats[:, 1] == 1)
            + 0.8 * ((cats[:, 0] % 3) == (cats[:, 2] % 3))
            + 0.4 * nums[:, 0]
            + rng.normal(scale=0.3, size=n)
        )
        y_mut = y_base.copy()
        y_mut[fold_ids == 0] = y_base[fold_ids == 0] * -10.0 + 500.0
        base_params = {
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "num_threads": 2,
            "deterministic": True,
            "seed": 13,
            "verbose": -1,
        }
        num_classes = 1
    elif task == "binary":
        logits = 1.2 * (cats[:, 0] < 4) - 1.0 * (cats[:, 1] < 4) + 0.5 * nums[:, 0]
        y_base = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
        y_mut = y_base.copy()
        y_mut[fold_ids == 0] = 1.0 - y_base[fold_ids == 0]
        base_params = {
            "objective": "binary",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "num_threads": 2,
            "deterministic": True,
            "seed": 13,
            "verbose": -1,
        }
        num_classes = 1
    else:
        y_base = ((cats[:, 0] + cats[:, 1] + (nums[:, 0] > 0).astype(int)) % 4).astype(np.float64)
        y_mut = y_base.copy()
        y_mut[fold_ids == 0] = (y_base[fold_ids == 0] + 2) % 4
        base_params = {
            "objective": "multiclass",
            "num_class": 4,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "num_threads": 2,
            "deterministic": True,
            "seed": 13,
            "verbose": -1,
        }
        num_classes = 4

    ds_base = flc.Dataset(X_raw, label=y_base, params={"verbose": -1})
    ds_mut = flc.Dataset(X_raw, label=y_mut, params={"verbose": -1})

    nested_cfg = {
        "raw_data": X_raw,
        "cat_cols": list(range(6)),
        "max_order": 2,
        "max_pairs": 4,
        "pair_selection": pair_selection,
        "priors": (1.0, 10.0),
        "inner_nfold": inner_nfold,
        "n_perms": 1,
        "seed": 99,
        "device": "cpu",
    }

    res_base = train_fold_members(
        train_set=ds_base,
        base_params=base_params,
        member_overrides=[{} for _ in range(nfold)],
        member_fold_ids=list(range(nfold)),
        member_max_iterations=[12] * nfold,
        member_early_stopping_rounds=[0] * nfold,
        member_oof_groups=[0] * nfold,
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=12,
        early_stopping_rounds=0,
        num_classes=num_classes,
        return_oof=True,
        nested_cat_ctr=nested_cfg,
    )
    res_mut = train_fold_members(
        train_set=ds_mut,
        base_params=base_params,
        member_overrides=[{} for _ in range(nfold)],
        member_fold_ids=list(range(nfold)),
        member_max_iterations=[12] * nfold,
        member_early_stopping_rounds=[0] * nfold,
        member_oof_groups=[0] * nfold,
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=12,
        early_stopping_rounds=0,
        num_classes=num_classes,
        return_oof=True,
        nested_cat_ctr=nested_cfg,
    )

    # STRICT ZERO LEAKAGE: Fold 0's Booster and Fold 0's OOF predictions are bit-for-bit identical!
    assert res_base["boosters"][0].model_to_string() == res_mut["boosters"][0].model_to_string()
    np.testing.assert_array_equal(
        res_base["oof_predictions"][fold_ids == 0],
        res_mut["oof_predictions"][fold_ids == 0],
    )
    # Sanity check: Fold 1 DOES train on fold 0 rows, so fold 1's model MUST differ!
    assert res_base["boosters"][1].model_to_string() != res_mut["boosters"][1].model_to_string()

    # Every fold Booster must have an embedded CatCTRPool and predict natively on raw inputs.
    X_test = X_raw[:40].copy()
    for f in range(nfold):
        bst = res_base["boosters"][f]
        assert bst.has_cat_ctr_pool is True
        info = bst.cat_ctr_pool_info()
        assert info is not None
        n_raw, n_ctr = info
        assert n_raw == X_raw.shape[1]
        assert n_ctr > 0
        pred_cpu = bst.predict(X_test, raw_score=True, device="cpu")
        assert np.all(np.isfinite(pred_cpu))
        if f == 0:
            # Raw-input predict on fold 0 validation rows matches OOF predictions exactly!
            va_pred = bst.predict(X_raw[fold_ids == 0], raw_score=True, device="cpu")
            oof_f0 = res_base["oof_predictions"][fold_ids == 0, 0]
            np.testing.assert_allclose(va_pred, oof_f0, atol=1e-6, rtol=1e-6)
        if CUDA_AVAILABLE:
            pred_gpu = bst.predict(X_test, raw_score=True, device="cuda")
            assert bst.cuda_predict_stats is not None
            np.testing.assert_allclose(pred_gpu, pred_cpu, atol=1e-5, rtol=1e-5)


def test_nested_cat_ctr_feature_masks_weights_init_score_and_validation():
    """Verify nested CatCTR respects feature masks, sample weights, init_score, float32, and error checks."""
    rng = np.random.default_rng(2026)
    n = 300
    nfold = 3
    fold_ids = np.arange(n, dtype=np.uint8) % nfold
    X_raw = np.column_stack(
        [
            rng.integers(0, 6, size=n),
            rng.integers(0, 5, size=n),
            rng.integers(0, 7, size=n),
            rng.normal(size=(n, 2)),
        ]
    ).astype(np.float32)
    y = (X_raw[:, 0] == 0).astype(np.float64) * 2.0 + X_raw[:, 3] + rng.normal(scale=0.2, size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    init_score = rng.normal(scale=0.1, size=n)

    ds = flc.Dataset(X_raw, label=y, weight=w, init_score=init_score, params={"verbose": -1})
    # Mask out raw col 0 for all members -> neither raw col 0 nor any CTR spec touching col 0 may be split on.
    masks = np.ones((nfold, X_raw.shape[1]), dtype=np.uint8)
    masks[:, 0] = 0

    res = train_fold_members(
        train_set=ds,
        base_params={
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "num_threads": 2,
            "verbose": -1,
        },
        member_overrides=[{} for _ in range(nfold)],
        member_fold_ids=list(range(nfold)),
        member_max_iterations=[10] * nfold,
        member_early_stopping_rounds=[0] * nfold,
        member_oof_groups=[0] * nfold,
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=10,
        early_stopping_rounds=0,
        member_feature_masks=masks,
        return_oof=True,
        nested_cat_ctr={
            "raw_data": X_raw,
            "cat_cols": [0, 1, 2],
            "max_order": 2,
            "max_pairs": 3,
            "pair_selection": "unsupervised",
            "priors": (1.0, 10.0),
            "inner_nfold": 3,
            "seed": 5,
        },
    )
    assert np.all(np.isfinite(res["oof_predictions"]))
    # Mutating raw col 0 on test input must NOT change predictions because col 0 and its CTR specs were masked out!
    X_te_a = X_raw[:30].copy()
    X_te_b = X_te_a.copy()
    X_te_b[:, 0] = (X_te_b[:, 0] + 1) % 6
    for bst in res["boosters"]:
        np.testing.assert_allclose(bst.predict(X_te_a), bst.predict(X_te_b), atol=1e-12, rtol=0.0)

    # Validation checks
    with pytest.raises(ValueError, match="pair_selection"):
        CatCTRPool(pair_selection="bogus")
    with pytest.raises(ValueError, match="Unknown nested_cat_ctr"):
        train_fold_members(
            train_set=ds,
            base_params={"objective": "regression", "verbose": -1},
            member_overrides=[{}],
            member_fold_ids=[0],
            member_max_iterations=[5],
            member_early_stopping_rounds=[0],
            member_oof_groups=[0],
            num_oof_groups=1,
            fold_ids=fold_ids,
            num_boost_round=5,
            early_stopping_rounds=0,
            nested_cat_ctr={"raw_data": X_raw, "cat_cols": [0], "bad_key": 1},
        )
    with pytest.raises(flc.basic.FalcataError, match="fold_id >= 0"):
        train_fold_members(
            train_set=ds,
            base_params={"objective": "regression", "verbose": -1},
            member_overrides=[{}],
            member_fold_ids=[-1],
            member_max_iterations=[5],
            member_early_stopping_rounds=[0],
            member_oof_groups=[0],
            num_oof_groups=1,
            fold_ids=fold_ids,
            num_boost_round=5,
            early_stopping_rounds=0,
            return_oof=False,
            nested_cat_ctr={"raw_data": X_raw, "cat_cols": [0]},
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA build & GPU")
def test_cuda_large_num_targets_booster_predict_and_nested_cuda():
    """End-to-end CUDA predict parity for large num_targets=32 (warp-cooperative kernel) and CUDA nested OTS."""
    rng = np.random.default_rng(31415)
    n = 1024
    num_classes = 32
    cats = np.column_stack([rng.integers(0, 12, size=n) for _ in range(4)])
    nums = rng.normal(size=(n, 2))
    X_raw = np.hstack([cats, nums]).astype(np.float32)
    y = ((cats[:, 0] * 3 + cats[:, 1] + (nums[:, 0] > 0).astype(int)) % num_classes).astype(np.float64)
    fold_ids = np.arange(n, dtype=np.uint8) % 3

    ds = flc.Dataset(X_raw, label=y, params={"verbose": -1})
    res = train_fold_members(
        train_set=ds,
        base_params={
            "objective": "multiclass",
            "num_class": num_classes,
            "device_type": "cuda",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        member_overrides=[{} for _ in range(3)],
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[5, 5, 5],
        member_early_stopping_rounds=[0, 0, 0],
        member_oof_groups=[0, 0, 0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=5,
        early_stopping_rounds=0,
        num_classes=num_classes,
        return_oof=True,
        nested_cat_ctr={
            "raw_data": X_raw,
            "cat_cols": [0, 1, 2, 3],
            "max_order": 2,
            "max_pairs": 4,
            "pair_selection": "unsupervised",
            "priors": (1.0, 10.0),
            "inner_nfold": 0,
            "n_perms": 1,
            "seed": 17,
            "device": "cuda",
        },
    )
    assert res["oof_predictions"].shape == (n, 1, num_classes)
    assert np.all(np.isfinite(res["oof_predictions"]))
    X_test = X_raw[:128].copy()
    for bst in res["boosters"]:
        p_cpu = bst.predict(X_test, raw_score=True, device="cpu")
        p_gpu = bst.predict(X_test, raw_score=True, device="cuda")
        assert bst.cuda_predict_stats is not None
        np.testing.assert_allclose(p_gpu, p_cpu, atol=1e-4, rtol=1e-4)


def test_unsupervised_auto_order_priors_extremes_floyd_and_pickle():
    """Cover auto-order/priors label invariance, zero-gain filtering, extreme weights/priors,
    Floyd subsampling (>50k rows), dynamic property mutation, and legacy pickle __setstate__."""
    rng = np.random.default_rng(555)
    # 1) Auto max_order & auto priors strictly label-independent in unsupervised mode
    #    (balanced binary vs 1% rare binary with 10 numeric cols).
    n = 600
    cats = np.column_stack([rng.integers(0, 8, size=n) for _ in range(3)])
    nums = rng.normal(size=(n, 10))
    X = np.hstack([cats, nums]).astype(np.float64)
    y_bal = rng.integers(0, 2, size=n).astype(np.float64)
    y_rare = np.zeros(n, dtype=np.float64)
    y_rare[:6] = 1.0

    p_bal = CatCTRPool(max_order="auto", max_pairs=1, pair_selection="unsupervised", priors="auto", seed=3)
    out_bal = p_bal.fit_transform(X, y_bal, categorical_cols=[0, 1, 2], copy_orig=False)
    p_rare = CatCTRPool(max_order="auto", max_pairs=1, pair_selection="unsupervised", priors="auto", seed=3)
    out_rare = p_rare.fit_transform(X, y_rare, categorical_cols=[0, 1, 2], copy_orig=False)
    assert out_bal.shape == out_rare.shape
    assert _parse_ctr_pairs_from_pool_str(p_bal.to_string()) == _parse_ctr_pairs_from_pool_str(p_rare.to_string())

    # 2) All-identical columns -> zero-score pairs dropped even when max_pairs=1.
    c_dup = rng.integers(0, 6, size=200)
    X_dup = np.column_stack([c_dup, c_dup, c_dup]).astype(np.float64)
    p_dup = CatCTRPool(max_order=2, max_pairs=1, pair_selection="unsupervised", priors=(1.0,), seed=1)
    p_dup.fit_transform(X_dup, rng.normal(size=200), categorical_cols=[0, 1, 2])
    assert _parse_ctr_pairs_from_pool_str(p_dup.to_string()) == []

    # 3) Extreme weights (1e-310 vs 1e22) -> no NaN in entropy, duplicate pair (0, 1) still rejected.
    c_a = rng.integers(0, 6, size=300)
    c_b = rng.integers(0, 6, size=300)
    X_ext = np.column_stack([c_a, c_a, c_b]).astype(np.float64)
    w_ext = np.full(300, 1e22, dtype=np.float64)
    w_ext[0] = 1e-310
    p_ext = CatCTRPool(max_order=2, max_pairs=1, pair_selection="unsupervised", priors=(1.0,), seed=2)
    p_ext.fit_transform(X_ext, rng.normal(size=300), categorical_cols=[0, 1, 2], sample_weight=w_ext)
    pairs_ext = _parse_ctr_pairs_from_pool_str(p_ext.to_string())
    assert pairs_ext != [(0, 1)]
    assert len(pairs_ext) == 1

    # 4) Extreme finite smoothing prior (1e308) -> finite posteriors equal to global mean.
    y_sm = np.array([2.0, 3.0, 4.0] * 100, dtype=np.float64)
    p_huge = CatCTRPool(max_order=1, priors=(1e308,), seed=0)
    out_huge = p_huge.fit_transform(X_ext, y_sm, categorical_cols=[0], copy_orig=False)
    assert np.all(np.isfinite(out_huge))
    np.testing.assert_allclose(out_huge[:, 1], 3.0, atol=1e-5)
    out_te = p_huge.transform(np.array([[999.0, 0.0, 0.0]]), copy_orig=False)
    assert np.all(np.isfinite(out_te))
    np.testing.assert_allclose(out_te[0, 1], 3.0, atol=1e-5)

    # 5) Floyd uniform subsampling branch (nrow = 55,000 > kMaxScoreRows = 50,000) deterministic & label-invariant.
    n_big = 55000
    X_big = np.column_stack([rng.integers(0, 5 + i, size=n_big) for i in range(4)]).astype(np.float32)
    y_big1 = rng.normal(size=n_big)
    y_big2 = rng.normal(size=n_big) * 10.0 - 5.0
    pb1 = CatCTRPool(max_order=2, max_pairs=2, pair_selection="unsupervised", priors=(1.0,), seed=17)
    pb1.fit_transform(X_big, y_big1, categorical_cols=[0, 1, 2, 3])
    pb2 = CatCTRPool(max_order=2, max_pairs=2, pair_selection="unsupervised", priors=(1.0,), seed=17)
    pb2.fit_transform(X_big, y_big2, categorical_cols=[0, 1, 2, 3])
    assert _parse_ctr_pairs_from_pool_str(pb1.to_string()) == _parse_ctr_pairs_from_pool_str(pb2.to_string())
    assert len(_parse_ctr_pairs_from_pool_str(pb1.to_string())) == 2

    # 6) Dynamic pair_selection mutation & legacy pickle backward compatibility.
    pm = CatCTRPool(max_order=2, max_pairs=2, pair_selection="supervised", priors=(1.0,), seed=9)
    pm.pair_selection = "unsupervised"
    assert pm.pair_selection == "unsupervised"
    pm.fit_transform(X, y_bal, categorical_cols=[0, 1, 2])
    pairs_m1 = _parse_ctr_pairs_from_pool_str(pm.to_string())
    pm.fit_transform(X, y_rare, categorical_cols=[0, 1, 2])
    assert _parse_ctr_pairs_from_pool_str(pm.to_string()) == pairs_m1

    state = pm.__getstate__()
    state.pop("_pair_selection", None)
    state.pop("pair_selection", None)
    legacy = CatCTRPool.__new__(CatCTRPool)
    legacy.__setstate__(state)
    assert legacy.pair_selection == "supervised"
    roundtrip = pickle.loads(pickle.dumps(pm))
    assert roundtrip.pair_selection == "unsupervised"


def test_nested_cat_ctr_pandas_linear_tree_singleton_and_effects():
    """Cover pandas DataFrame categorical round-trip, parent Dataset categorical_feature/linear_tree
    preservation, singleton-class inner stratification, weight/init_score effects, early stopping,
    and strict Python integer validation."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(7777)
    n = 240
    nfold = 3
    fold_ids = np.arange(n, dtype=np.uint8) % nfold

    # 1) Pandas DataFrame with non-zero-based numeric categories [10..15]:
    #    Booster.predict(df) must match OOF on fold 0!
    df = pd.DataFrame(
        {
            "c0": pd.Categorical(rng.choice([10, 11, 12, 13, 14, 15], size=n)),
            "c1": pd.Categorical(rng.choice(["a", "b", "c", "d"], size=n)),
            "x0": rng.normal(size=n),
        }
    )
    y = (
        (df["c0"].astype(int).to_numpy() > 12).astype(np.float64) * 2.0
        + df["x0"].to_numpy()
        + rng.normal(scale=0.1, size=n)
    )
    ds_df = flc.Dataset(df, label=y, params={"verbose": -1})
    res_df = train_fold_members(
        train_set=ds_df,
        base_params={
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "num_threads": 2,
            "deterministic": True,
            "seed": 5,
            "verbose": -1,
        },
        member_overrides=[{} for _ in range(nfold)],
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[10, 10, 10],
        member_early_stopping_rounds=[0, 0, 0],
        member_oof_groups=[0, 0, 0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=10,
        early_stopping_rounds=0,
        return_oof=True,
        nested_cat_ctr={"raw_data": df, "priors": (1.0, 10.0), "inner_nfold": 3, "seed": 4},
    )
    pred_f0 = res_df["boosters"][0].predict(df.iloc[fold_ids == 0], raw_score=True)
    np.testing.assert_allclose(pred_f0, res_df["oof_predictions"][fold_ids == 0, 0], atol=1e-6, rtol=1e-6)

    # 2) Parent Dataset linear_tree=True + member linear_tree=True + categorical_feature preserved.
    X_arr = np.column_stack([rng.integers(0, 5, size=n), rng.integers(0, 4, size=n), rng.normal(size=(n, 2))]).astype(
        np.float64
    )
    ds_lin = flc.Dataset(X_arr, label=y, categorical_feature=[0, 1], params={"linear_tree": True, "verbose": -1})
    res_lin = train_fold_members(
        train_set=ds_lin,
        base_params={
            "objective": "regression",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_data_in_leaf": 15,
            "num_threads": 2,
            "verbose": -1,
        },
        member_overrides=[{"linear_tree": True} for _ in range(nfold)],
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[6, 6, 6],
        member_early_stopping_rounds=[0, 0, 0],
        member_oof_groups=[0, 0, 0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=6,
        early_stopping_rounds=0,
        return_oof=True,
        nested_cat_ctr={"raw_data": X_arr, "cat_cols": [0, 1], "priors": (5.0,), "inner_nfold": 0, "seed": 2},
    )
    assert np.all(np.isfinite(res_lin["oof_predictions"]))
    assert "is_linear=1" in res_lin["boosters"][0].model_to_string()

    # 3) Singleton-class inner stratification (18 rows, 12 classes -> inner_nfold=3 must NOT collapse to OTS!).
    n_s = 18
    X_s = np.column_stack([np.arange(n_s) % 3, np.arange(n_s) % 4, rng.normal(size=n_s)]).astype(np.float64)
    y_s = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], dtype=np.float64)
    fids_s = np.array([0] * 6 + [1] * 6 + [2] * 6, dtype=np.uint8)
    ds_s = flc.Dataset(X_s, label=y_s, params={"verbose": -1})
    mc_params = {
        "objective": "multiclass",
        "num_class": 12,
        "learning_rate": 0.1,
        "num_leaves": 4,
        "min_data_in_leaf": 2,
        "min_data_in_bin": 1,
        "num_threads": 1,
        "deterministic": True,
        "seed": 1,
        "verbose": -1,
    }
    res_ots = train_fold_members(
        train_set=ds_s,
        base_params=mc_params,
        member_overrides=[{}],
        member_fold_ids=[0],
        member_max_iterations=[4],
        member_early_stopping_rounds=[0],
        member_oof_groups=[0],
        num_oof_groups=1,
        fold_ids=fids_s,
        num_boost_round=4,
        early_stopping_rounds=0,
        num_classes=12,
        return_oof=True,
        nested_cat_ctr={"raw_data": X_s, "cat_cols": [0, 1], "priors": (5.0,), "inner_nfold": 0, "seed": 7},
    )
    res_oof = train_fold_members(
        train_set=ds_s,
        base_params=mc_params,
        member_overrides=[{}],
        member_fold_ids=[0],
        member_max_iterations=[4],
        member_early_stopping_rounds=[0],
        member_oof_groups=[0],
        num_oof_groups=1,
        fold_ids=fids_s,
        num_boost_round=4,
        early_stopping_rounds=0,
        num_classes=12,
        return_oof=True,
        nested_cat_ctr={"raw_data": X_s, "cat_cols": [0, 1], "priors": (5.0,), "inner_nfold": 3, "seed": 7},
    )
    assert not np.allclose(res_ots["oof_predictions"][fids_s == 0], res_oof["oof_predictions"][fids_s == 0])

    # 4) Verify sample_weight and init_score genuinely affect nested outputs.
    w_skew = np.where(y > np.median(y), 10.0, 0.1)
    init_shift = np.full(n, 5.0, dtype=np.float64)
    base_reg = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "num_threads": 2,
        "deterministic": True,
        "seed": 3,
        "verbose": -1,
    }
    ds_plain = flc.Dataset(X_arr, label=y, params={"verbose": -1})
    ds_w = flc.Dataset(X_arr, label=y, weight=w_skew, params={"verbose": -1})
    ds_is = flc.Dataset(X_arr, label=y, init_score=init_shift, params={"verbose": -1})
    ncfg = {"raw_data": X_arr, "cat_cols": [0, 1], "priors": (1.0, 10.0), "inner_nfold": 3, "seed": 11}
    r_plain = train_fold_members(
        train_set=ds_plain,
        base_params=base_reg,
        member_overrides=[{}],
        member_fold_ids=[0],
        member_max_iterations=[8],
        member_early_stopping_rounds=[0],
        member_oof_groups=[0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=8,
        early_stopping_rounds=0,
        return_oof=True,
        nested_cat_ctr=ncfg,
    )
    r_w = train_fold_members(
        train_set=ds_w,
        base_params=base_reg,
        member_overrides=[{}],
        member_fold_ids=[0],
        member_max_iterations=[8],
        member_early_stopping_rounds=[0],
        member_oof_groups=[0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=8,
        early_stopping_rounds=0,
        return_oof=True,
        nested_cat_ctr=ncfg,
    )
    r_is = train_fold_members(
        train_set=ds_is,
        base_params=base_reg,
        member_overrides=[{}],
        member_fold_ids=[0],
        member_max_iterations=[8],
        member_early_stopping_rounds=[0],
        member_oof_groups=[0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=8,
        early_stopping_rounds=0,
        return_oof=True,
        nested_cat_ctr=ncfg,
    )
    assert not np.allclose(r_plain["oof_predictions"][fold_ids == 0], r_w["oof_predictions"][fold_ids == 0])
    # OOF margin with constant init_score=5.0 equals raw Booster prediction + 5.0!
    pred_is = r_is["boosters"][0].predict(X_arr[fold_ids == 0], raw_score=True)
    np.testing.assert_allclose(pred_is + 5.0, r_is["oof_predictions"][fold_ids == 0, 0], atol=1e-6, rtol=1e-6)

    # 5) Early stopping with nested CatCTR works cleanly.
    r_es = train_fold_members(
        train_set=ds_plain,
        base_params=base_reg,
        member_overrides=[{} for _ in range(nfold)],
        member_fold_ids=[0, 1, 2],
        member_max_iterations=[30, 30, 30],
        member_early_stopping_rounds=[3, 3, 3],
        member_oof_groups=[0, 0, 0],
        num_oof_groups=1,
        fold_ids=fold_ids,
        num_boost_round=30,
        early_stopping_rounds=3,
        return_oof=True,
        nested_cat_ctr=ncfg,
    )
    assert all(bi >= 1 for bi in r_es["best_iterations"])

    # 6) Strict Python integer validation rejects floats, bools, negative seeds, int32 overflow.
    for bad_cfg in [
        {"raw_data": X_arr, "cat_cols": [0.9]},
        {"raw_data": X_arr, "cat_cols": [0], "n_perms": (1 << 32) + 1},
        {"raw_data": X_arr, "cat_cols": [0], "seed": -1},
        {"raw_data": X_arr, "cat_cols": [0], "inner_nfold": True},
    ]:
        with pytest.raises(ValueError, match="must be"):
            train_fold_members(
                train_set=ds_plain,
                base_params=base_reg,
                member_overrides=[{}],
                member_fold_ids=[0],
                member_max_iterations=[4],
                member_early_stopping_rounds=[0],
                member_oof_groups=[0],
                num_oof_groups=1,
                fold_ids=fold_ids,
                num_boost_round=4,
                early_stopping_rounds=0,
                nested_cat_ctr=bad_cfg,
            )

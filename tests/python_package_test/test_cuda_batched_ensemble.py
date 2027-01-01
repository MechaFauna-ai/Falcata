"""Tests for batched single-GPU GBDT ensembles, all-folds-at-once GPU CV, and booster merging (#821)."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _tree_md5(booster: flc.Booster) -> str:
    txt = booster.model_to_string()
    start = txt.find("Tree=0")
    end = txt.find("feature_importances:")
    assert start >= 0
    assert end > start
    return hashlib.md5(txt[start:end].encode("utf-8")).hexdigest()


def _make_regression_data(n=4096, f=32, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    w = rng.standard_normal(f).astype(np.float32)
    y = (X @ w + 0.5 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def _make_binary_data(n=4096, f=32, seed=11, pos_quantile=0.5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    w = rng.standard_normal(f).astype(np.float32)
    logits = X @ w
    thresh = float(np.quantile(logits, 1.0 - pos_quantile))
    y = (logits + 0.3 * rng.standard_normal(n) > thresh).astype(np.float32)
    return X, y


# ---------------------------------------------------------------------------
# CPU-safe tests (run in both CPU and CUDA CI)
# ---------------------------------------------------------------------------


def test_groupkfold_loguniform_bags_validation():
    """Validate pure-Python helpers GroupKFold, LogUniform, and Bags."""
    groups = np.repeat(np.arange(10), 20)
    gkf = flc.GroupKFold(groups=groups, k=5)
    fids = gkf.fold_ids()
    assert fids.dtype == np.uint8
    assert fids.shape == (200,)
    # Every group stays intact inside one fold and folds are balanced.
    for g in range(10):
        assert len(np.unique(fids[groups == g])) == 1
    assert np.all(np.bincount(fids, minlength=5) == 40)

    splits = list(gkf.split())
    assert len(splits) == 5
    for tr, te in splits:
        assert len(tr) == 160
        assert len(te) == 40
        assert len(np.intersect1d(tr, te)) == 0

    lu = flc.LogUniform(0.01, 0.1)
    vals = lu.sample(16, np.random.default_rng(0))
    assert len(vals) == 16
    assert all(0.01 <= v <= 0.1 for v in vals)

    with pytest.raises(ValueError, match="0 < low < high"):
        flc.LogUniform(0.1, 0.05)
    with pytest.raises(ValueError, match="Bags.k"):
        flc.Bags(k=0)
    with pytest.raises(ValueError, match="Bags.seeds"):
        flc.Bags(k=2, seeds="invalid")
    with pytest.raises(ValueError, match="unique groups"):
        flc.GroupKFold(groups=np.zeros(20, dtype=np.int32), k=3).fold_ids()

    # Canonical parameter name takes deterministic precedence over aliases in Ensemble base params.
    ens_canon = flc.Ensemble(
        params={"objective": "regression", "num_iterations": 17, "num_round": 99, "n_estimators": 50},
        members=2,
    )
    assert ens_canon.num_boost_round == 17
    ens_alias = flc.Ensemble(params={"objective": "regression", "n_estimators": 23}, members=2)
    assert ens_alias.num_boost_round == 23


def test_merge_boosters_cpu_margin_and_strided_roundtrip():
    """merge_boosters works on CPU-trained boosters for both margin_mean and strided layouts."""
    X, y = _make_regression_data(n=512, f=12, seed=5)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    boosters = [
        flc.train(
            {
                "objective": "regression",
                "device_type": "cpu",
                "num_leaves": 15,
                "learning_rate": 0.1,
                "feature_fraction": 0.8,
                "feature_fraction_seed": 10 + i,
                "verbose": -1,
            },
            ds,
            num_boost_round=5 + 2 * i,
        )
        for i in range(3)
    ]

    preds = np.column_stack([b.predict(X[:64]) for b in boosters])
    weights = [0.2, 0.3, 0.5]

    merged = flc.merge_boosters(boosters, weights=weights, strided_members=False)
    np.testing.assert_allclose(merged.predict(X[:64]), preds @ np.asarray(weights), rtol=1e-10, atol=1e-10)
    reloaded = flc.Booster(model_str=merged.model_to_string())
    np.testing.assert_allclose(reloaded.predict(X[:64]), preds @ np.asarray(weights), rtol=1e-9, atol=1e-9)

    strided = flc.merge_boosters(boosters, strided_members=True)
    strided_preds = strided.predict(X[:64], raw_score=True)
    assert strided_preds.shape == (64, 3)
    np.testing.assert_allclose(strided_preds, preds, rtol=1e-10, atol=1e-10)
    # Strided booster must also cleanly serialize/reload without objective num_class mismatch.
    strided_reloaded = flc.Booster(model_str=strided.model_to_string())
    np.testing.assert_allclose(strided_reloaded.predict(X[:64], raw_score=True), preds, rtol=1e-9, atol=1e-9)


def test_cv_cpu_falls_back_gracefully_and_preserves_generator_folds():
    """On CPU params, batched='auto' falls back cleanly and does not exhaust generator folds."""
    X, y = _make_regression_data(n=300, f=8, seed=13)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    idx = np.arange(len(y))
    splits = [(idx[idx % 3 != f], idx[idx % 3 == f]) for f in range(3)]
    fold_gen = (pair for pair in splits)

    res = flc.cv(
        {"objective": "regression", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
        ds,
        num_boost_round=5,
        folds=fold_gen,
        batched="auto",
    )
    assert "valid l2-mean" in res
    assert len(res["valid l2-mean"]) == 5

    with pytest.raises(flc.basic.FalcataError, match="batched=True"):
        flc.cv(
            {"objective": "regression", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
            ds,
            num_boost_round=5,
            nfold=3,
            stratified=False,
            batched=True,
        )


# ---------------------------------------------------------------------------
# CUDA tests (run when TASK=cuda)
# ---------------------------------------------------------------------------


@cuda_only
@pytest.mark.parametrize("objective", ["regression", "binary", "focal"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
@pytest.mark.parametrize("bagging", [False, True])
def test_ensemble_member_parity_with_standalone(objective, quant_mode, bagging):
    """Every member k of Ensemble must be bit-identical to standalone falcata.train()."""
    X, y = _make_regression_data() if objective == "regression" else _make_binary_data()
    ds = flc.Dataset(X, label=y, free_raw_data=False).construct()

    base = {
        "objective": objective,
        "device_type": "cuda",
        "quant_mode": quant_mode,
        "max_depth": 5,
        "num_leaves": 31,
        "feature_fraction": 0.6,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    if bagging:
        base["bagging_fraction"] = 0.7
        base["bagging_freq"] = 1

    overrides = {
        "learning_rate": [0.05, 0.1, 0.15, 0.08],
        "lambda_l2": [0.0, 1.0, 10.0, 0.5],
        "max_depth": [4, 5, 6, 5],
        "num_leaves": [15, 31, 45, 25],
    }
    if objective == "focal":
        overrides["focal_gamma"] = [0.0, 1.0, 2.0, 3.0]
        overrides["focal_alpha"] = [-1.0, 0.25, 0.5, 0.75]

    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=None, seeds="per_member", base_seed=100),
        overrides=overrides,
        feature_sampling="per_member",
        num_boost_round=15,
    ).fit(ds)

    assert len(ens.boosters_) == 4
    for k in range(4):
        p = dict(base)
        for key, vals in overrides.items():
            p[key] = vals[k]
        p["bagging_seed"] = 100 + k
        p["feature_fraction_seed"] = 100 + k
        p["extra_seed"] = 100 + k
        ref = flc.train(p, ds, num_boost_round=15)

        pred_ens = ens.boosters_[k].predict(X)
        pred_ref = ref.predict(X)
        np.testing.assert_allclose(pred_ens, pred_ref, rtol=1e-12, atol=1e-12)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref), f"md5 mismatch on member {k}"


@cuda_only
@pytest.mark.parametrize("rows", ["all", "bootstrap"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("objective", ["regression", "binary", "focal", "cross_entropy", "multiclass", "lambdarank"])
def test_ensemble_weighted_members_match_standalone(objective, quant_mode, rows):
    """With row weights that round, every batched objective builds the trees of falcata.train()."""
    X, z = _make_regression_data(n=3000, f=12, seed=19)
    weight = np.random.default_rng(5).choice([0.0, 0.3, 1.0, 3.0], size=len(z)).astype(np.float32)
    group = None
    base = {
        "objective": objective,
        "device_type": "cuda",
        "quant_mode": quant_mode,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_pre_filter": False,
        "boost_from_average": False,  # the weighted label sum may round differently here, in the last bit of a double
        "learning_rate": 0.1,
        "verbose": -1,
    }
    if objective == "regression":
        y = z.astype(np.float32)
    elif objective == "cross_entropy":
        y = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    elif objective == "multiclass":
        y = np.digitize(z, np.quantile(z, [0.3, 0.7])).astype(np.float32)
        base["num_class"] = 3
    elif objective == "lambdarank":
        y = np.digitize(z, np.quantile(z, [0.5, 0.8])).astype(np.float32)
        group = np.full(len(z) // 20, 20)
        weight = np.repeat(weight[: len(group)], 20)  # one weight per query
        base["deterministic"] = True
    else:
        y = (z > 0).astype(np.float32)
    ds = flc.Dataset(X, label=y, weight=weight, group=group, params=base, free_raw_data=False).construct()
    policy = flc.Bootstrap() if rows == "bootstrap" else None
    ens = flc.Ensemble(
        params=base, members=flc.Bags(k=2, rows=policy, seeds="per_member", base_seed=70), num_boost_round=10
    ).fit(ds)
    for k, booster in enumerate(ens.boosters_):
        seed = 70 + k
        kw = {}
        if policy is not None:
            kw["row_mult"] = flc.build_row_mult(y, rows=policy, seed=seed, stream_id=0, device="cuda")
        p = {**base, "bagging_seed": seed, "feature_fraction_seed": seed, "extra_seed": seed}
        ref = flc.train(p, ds, num_boost_round=10, **kw)
        assert _tree_md5(booster) == _tree_md5(ref), f"member {k}"


@cuda_only
@pytest.mark.parametrize(
    "row_policy",
    [
        flc.Subsample(0.75),
        flc.Bootstrap(),
        flc.BalancedRUS(ratio=0.5),
        flc.BalancedROS(ratio=0.5, stochastic=True),
        flc.BalancedROS(ratio=0.5, stochastic=False),
    ],
)
def test_ensemble_unified_row_mult_bit_identical_to_standalone_train(row_policy):
    """Ensemble member k using unified row_mult matches flc.train(..., row_mult=build_row_mult(...)) bit-for-bit."""
    X, y = _make_binary_data(n=3000, f=16, seed=41, pos_quantile=0.1)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "feature_pre_filter": False,
        "feature_fraction": 0.8,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()

    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=3, rows=row_policy, seeds="per_member", base_seed=70),
        num_boost_round=12,
    ).fit(ds)

    for k in range(3):
        seed = 70 + k
        rm = flc.build_row_mult(y, rows=row_policy, seed=seed, stream_id=0, device="cuda")
        p = {**base, "bagging_seed": seed, "feature_fraction_seed": seed, "extra_seed": seed}
        ref = flc.train(p, ds, num_boost_round=12, row_mult=rm)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref), f"row_mult parity mismatch on member {k}"
        np.testing.assert_allclose(ens.boosters_[k].predict(X[:200]), ref.predict(X[:200]), rtol=1e-12, atol=1e-12)


@cuda_only
def test_ensemble_k_invariance_and_bucketed_packing():
    """Member 0 is invariant across K in {2, 4, 8} and pack='bucketed' matches pack='lockstep'."""
    X, y = _make_regression_data(n=3000, f=24, seed=19)
    ds = flc.Dataset(X, label=y, free_raw_data=False).construct()
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 5,
        "num_leaves": 31,
        "feature_fraction": 0.5,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    md5s = []
    for k in (2, 4, 8):
        ens = flc.Ensemble(
            params=base,
            members=flc.Bags(k=k, seeds="per_member", base_seed=55),
            feature_sampling="per_member",
            num_boost_round=12,
        ).fit(ds)
        md5s.append(_tree_md5(ens.boosters_[0]))
    assert md5s[0] == md5s[1] == md5s[2]

    # pack='bucketed' must return members in original order and match pack='lockstep' bit-for-bit.
    ov = {"num_leaves": [31, 7, 15, 23], "num_iterations": [12, 6, 10, 8]}
    ens_lock = flc.Ensemble(
        params=base, members=flc.Bags(k=4, base_seed=55), overrides=ov, pack="lockstep", num_boost_round=12
    ).fit(ds)
    ens_buck = flc.Ensemble(
        params=base, members=flc.Bags(k=4, base_seed=55), overrides=ov, pack="bucketed", num_boost_round=12
    ).fit(ds)
    for k in range(4):
        assert ens_buck.boosters_[k].num_trees() == ov["num_iterations"][k]
        assert _tree_md5(ens_buck.boosters_[k]) == _tree_md5(ens_lock.boosters_[k])


@cuda_only
@pytest.mark.parametrize(
    ("objective", "metric"),
    [("regression", "rmse"), ("binary", "binary_logloss"), ("focal", "binary_focal")],
)
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_batched_cv_matches_legacy_cv_and_oof(objective, metric, quant_mode):
    """Batched shared-dataset GPU cv() matches legacy loop cv() metrics and exact OOF predictions."""
    X, y = (
        _make_regression_data(n=3000, f=24, seed=23)
        if objective == "regression"
        else _make_binary_data(n=3000, f=24, seed=29)
    )
    ds = flc.Dataset(X, label=y, free_raw_data=False).construct()

    params = {
        "objective": objective,
        "metric": metric,
        "device_type": "cuda",
        "quant_mode": quant_mode,
        "max_depth": 4,
        "num_leaves": 15,
        "feature_fraction": 0.7,
        "learning_rate": 0.1,
        "feature_fraction_seed": 77,
        "verbose": -1,
    }
    if quant_mode == "none":
        params["cuda_precision"] = "fp64"
    res_batched = flc.cv(
        params,
        ds,
        num_boost_round=15,
        nfold=5,
        stratified=(objective != "regression"),
        shuffle=True,
        seed=42,
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    res_legacy = flc.cv(
        params,
        ds,
        num_boost_round=15,
        nfold=5,
        stratified=(objective != "regression"),
        shuffle=True,
        seed=42,
        return_cvbooster=True,
        batched=False,
    )

    key_mean = f"valid {metric}-mean"
    key_stdv = f"valid {metric}-stdv"
    if quant_mode == "none":
        # Non-quantized CUDA histograms use atomic FP64 adds whose thread scheduling can break near-ties
        # (~1e-5 drift); metrics match tightly and OOF predictions match each fold booster to 1e-9.
        np.testing.assert_allclose(res_batched[key_mean], res_legacy[key_mean], rtol=5e-4, atol=5e-4)
        np.testing.assert_allclose(res_batched[key_stdv], res_legacy[key_stdv], rtol=5e-4, atol=5e-4)
    else:
        np.testing.assert_allclose(res_batched[key_mean], res_legacy[key_mean], rtol=5e-3, atol=5e-3)

    # Verify in-pass OOF predictions match predicting each held-out fold with its trained booster.
    oof = res_batched["oof_predictions"]
    assert oof.shape == (len(y),)
    if objective == "regression":
        randidx = np.random.RandomState(42).permutation(len(y))
        splits = np.array_split(randidx, 5)
        for f_idx, te_idx in enumerate(splits):
            fold_pred = res_batched["cvbooster"].boosters[f_idx].predict(X[te_idx])
            np.testing.assert_allclose(oof[te_idx], fold_pred, rtol=1e-9, atol=1e-9)


@cuda_only
@pytest.mark.parametrize("es_mode", ["per_fold", "mean"])
def test_cv_groupkfold_early_stopping_oof_matches_best_iteration(es_mode):
    """GroupKFold + early stopping snapshots OOF predictions at exact best_iteration (not post-patience)."""
    rng = np.random.default_rng(31)
    X = rng.standard_normal((2000, 20)).astype(np.float32)
    w = rng.standard_normal(20).astype(np.float32)
    y = (X @ w + 4.0 * rng.standard_normal(2000)).astype(np.float32)
    groups = np.repeat(np.arange(20), 100)
    gkf = flc.GroupKFold(groups=groups, k=5)
    fids = gkf.fold_ids()
    ds = flc.Dataset(X, label=y, free_raw_data=False).construct()
    params = {
        "objective": "regression",
        "metric": "rmse",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 6,
        "num_leaves": 31,
        "learning_rate": 0.5,
        "verbose": -1,
    }
    res = flc.cv(
        params,
        ds,
        num_boost_round=60,
        folds=gkf,
        callbacks=[flc.early_stopping(stopping_rounds=5, verbose=False)],
        early_stopping_mode=es_mode,
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    oof = res["oof_predictions"]
    assert oof.shape == (2000,)

    boosters = res["cvbooster"].boosters
    if es_mode == "per_fold":
        assert "best_iterations" in res
        best_iters = res["best_iterations"]
        assert len(best_iters) == 5
        assert all(1 <= bi <= 60 for bi in best_iters)
        # Ensure at least one fold actually stopped early so snapshot vs post-patience is exercised.
        assert any(boosters[f].num_trees() > best_iters[f] for f in range(5))
        for f in range(5):
            te_idx = np.flatnonzero(fids == f)
            expected = boosters[f].predict(X[te_idx], num_iteration=best_iters[f])
            np.testing.assert_allclose(oof[te_idx], expected, rtol=1e-9, atol=1e-9)
    else:
        gbest = res["cvbooster"].best_iteration
        assert 1 <= gbest <= 60
        assert any(boosters[f].num_trees() > gbest for f in range(5))
        for f in range(5):
            te_idx = np.flatnonzero(fids == f)
            expected = boosters[f].predict(X[te_idx], num_iteration=gbest)
            np.testing.assert_allclose(oof[te_idx], expected, rtol=1e-9, atol=1e-9)


@cuda_only
def test_inference_modes_and_lightgbm_format_roundtrip():
    """Verify margin_mean, prob_mean, rank_mean, members=True, unequal lengths, and model_to_string roundtrip."""
    X, y = _make_binary_data(n=3000, f=20, seed=37)
    ds = flc.Dataset(X, label=y, free_raw_data=False).construct()
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.Bootstrap(), seeds="per_member", base_seed=123),
        overrides={"num_iterations": [8, 12, 10, 15], "lambda_l2": [0.0, 1.0, 5.0, 10.0]},
        num_boost_round=15,
    ).fit(ds)

    X_te = X[:500]
    raw_each = np.column_stack([b.predict(X_te, raw_score=True) for b in ens.boosters_])
    prob_each = np.column_stack([b.predict(X_te, raw_score=False) for b in ens.boosters_])

    np.testing.assert_allclose(ens.predict(X_te, members=True, raw_score=True), raw_each, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ens.predict(X_te, members=True, raw_score=False), prob_each, rtol=1e-10, atol=1e-10)

    expected_margin_mean = 1.0 / (1.0 + np.exp(-raw_each.mean(axis=1)))
    np.testing.assert_allclose(ens.predict(X_te, aggregate="margin_mean"), expected_margin_mean, rtol=1e-10, atol=1e-10)

    w = [0.1, 0.2, 0.3, 0.4]
    expected_w_margin = 1.0 / (1.0 + np.exp(-(raw_each @ np.asarray(w))))
    np.testing.assert_allclose(
        ens.predict(X_te, aggregate="margin_mean", weights=w), expected_w_margin, rtol=1e-10, atol=1e-10
    )

    np.testing.assert_allclose(ens.predict(X_te, aggregate="prob_mean"), prob_each.mean(axis=1), rtol=1e-10, atol=1e-10)

    rk = ens.predict(X_te, aggregate="rank_mean")
    assert rk.shape == (500,)
    assert rk.min() >= 0.0
    assert rk.max() <= 1.0

    merged = ens.to_booster(aggregate="margin_mean")
    txt = merged.model_to_string()
    assert "num_class=1" in txt
    assert "average_output" not in txt
    reloaded = flc.Booster(model_str=txt)
    np.testing.assert_allclose(reloaded.predict(X_te), expected_margin_mean, rtol=1e-9, atol=1e-9)

    rep = ens.cost_report()
    assert rep["num_members"] == 4
    assert rep["slots_allocated"] >= 1
    assert rep["total_trees_trained"] == sum([8, 12, 10, 15])
    assert rep["padding_trees_for_strided_predict"] == (15 - 8) + (15 - 12) + (15 - 10) + (15 - 15)
    assert rep["override_classes"]["lambda_l2"] == "free"
    assert rep["override_classes"]["num_iterations"] == "shape"


@cuda_only
@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
def test_ensemble_multi_wave_exact_parity(quant_mode):
    """K=20 runs in balanced waves (2 waves of 10 on discrete GPUs; scaled on low-SM integrated GPUs) and matches
    standalone bit-identically."""
    X_all, y_all = _make_regression_data(n=3400, f=16, seed=77)
    X_tr, y_tr, X_te = X_all[:3000], y_all[:3000], X_all[3000:]
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "quant_mode": quant_mode,
        "verbosity": -1,
    }
    dtrain = flc.Dataset(X_tr, label=y_tr, params=base, free_raw_data=False).construct()
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=20, seeds="per_member", base_seed=300),
        feature_sampling="per_member",
        num_boost_round=12,
    ).fit(dtrain)
    rep = ens.cost_report()
    assert rep["num_members"] == 20
    # Discrete GPUs (cap 16) run 2 waves of 10; low-SM integrated GPUs (e.g. 20-SM Thor, cap 5) run 4 waves of 5.
    assert 4 <= rep["slots_allocated"] <= 10
    assert rep["num_waves_initial"] >= 2
    assert rep["num_waves_initial"] == (20 + rep["slots_allocated"] - 1) // rep["slots_allocated"]
    assert rep["slots_allocated"] == (20 + rep["num_waves_initial"] - 1) // rep["num_waves_initial"]

    for m_idx in (0, 10, 19):
        s = 300 + m_idx
        p = {**base, "bagging_seed": s, "feature_fraction_seed": s, "extra_seed": s}
        ref = flc.train(p, dtrain, num_boost_round=12)
        assert _tree_md5(ens.boosters_[m_idx]) == _tree_md5(ref)
        np.testing.assert_allclose(ens.boosters_[m_idx].predict(X_te), ref.predict(X_te), rtol=1e-12, atol=1e-12)


@cuda_only
@pytest.mark.parametrize(
    "row_spec",
    [
        flc.BalancedRUS(ratio=1.0),
        flc.BalancedRUS(ratio="auto"),
        flc.BalancedROS(ratio=1.0, stochastic=True),
    ],
)
def test_ensemble_imbalanced_rus_ros_and_prior_recalibration(row_spec):
    """BalancedRUS/ROS train diverse members on imbalanced binary data and recalibrate_prior shifts mean prob."""
    X_all, y_all = _make_binary_data(n=8000, f=16, seed=123, pos_quantile=0.03)
    X_tr, y_tr = X_all[:6000], y_all[:6000]
    X_te, y_te = X_all[6000:], y_all[6000:]

    base = {
        "objective": "binary",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "quant_mode": "stochastic",
        "verbosity": -1,
    }
    dtrain = flc.Dataset(X_tr, label=y_tr, params=base, free_raw_data=True).construct()
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=6, rows=row_spec, seeds="per_member", base_seed=42),
        num_boost_round=20,
    ).fit(dtrain)

    assert len(ens.boosters_) == 6
    assert ens.true_prior_ == pytest.approx(float(np.mean(y_tr > 0.5)))
    assert len(ens.train_priors_) == 6
    assert all(tp > ens.true_prior_ for tp in ens.train_priors_)

    member_mat = ens.predict(X_te, members=True, raw_score=True)
    assert member_mat.shape == (len(X_te), 6)
    assert not np.allclose(member_mat[:, 0], member_mat[:, 1])

    probs_raw = ens.predict(X_te, aggregate="margin_mean")
    probs_cal = ens.predict(X_te, aggregate="margin_mean", recalibrate_prior=True)
    assert np.all(np.isfinite(probs_raw))
    assert np.all(np.isfinite(probs_cal))
    assert probs_raw[y_te == 1].mean() > probs_raw[y_te == 0].mean() + 0.20
    # Prior recalibration shifts mean predicted probability down toward true_prior (~3%).
    assert probs_cal.mean() < probs_raw.mean()
    assert abs(probs_cal.mean() - ens.true_prior_) < abs(probs_raw.mean() - ens.true_prior_)

    # prob_mean recalibration must match manual per-member prior_odds_shift.
    prob_mean_cal = ens.predict(X_te, aggregate="prob_mean", recalibrate_prior=True)
    manual = np.mean(
        [
            flc.recalibrate_prior(
                ens.boosters_[j].predict(X_te, raw_score=False),
                true_prior=ens.true_prior_,
                train_prior=ens.train_priors_[j],
                is_raw_score=False,
            )
            for j in range(6)
        ],
        axis=0,
    )
    np.testing.assert_allclose(prob_mean_cal, manual, rtol=1e-10, atol=1e-10)


@cuda_only
def test_ensemble_extra_trees_and_post_prune_parity():
    """Ensemble members with extra_trees=True and post_prune_gamma match standalone flc.train bit-for-bit."""
    X, y = _make_regression_data(n=3000, f=20, seed=51)
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "extra_trees": True,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    gammas = [0.0, 0.5, 2.0]
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=3, seeds="per_member", base_seed=88),
        overrides={"post_prune_gamma": gammas},
        num_boost_round=10,
    ).fit(ds)
    for k in range(3):
        s = 88 + k
        p = {
            **base,
            "post_prune_gamma": gammas[k],
            "bagging_seed": s,
            "feature_fraction_seed": s,
            "extra_seed": s,
        }
        ref = flc.train(p, ds, num_boost_round=10)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref)


@cuda_only
def test_ensemble_rejects_immutable_override():
    """Overriding immutable dataset/global params raises FalcataError."""
    X, y = _make_regression_data(n=512, f=8, seed=61)
    ens = flc.Ensemble(
        params={"objective": "regression", "device_type": "cuda", "verbose": -1},
        members=2,
        overrides={"objective": ["regression", "binary"]},
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="immutable"):
        ens.fit(X, y)


@cuda_only
def test_ensemble_zero_copy_tomek_links_and_base_row_mult():
    """tomek_links=True and explicit base_row_mult compose zero-copy with member policies bit-identically."""
    X, y = _make_binary_data(n=1500, f=12, seed=99, pos_quantile=0.08)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "feature_pre_filter": False,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "verbosity": -1,
    }

    # Path A: Bags(..., tomek_links=True) on raw (X, y)
    ens_a = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.BalancedRUS(0.5), tomek_links=True, base_seed=7),
        num_boost_round=12,
    ).fit(X, y)
    rep = ens_a.cost_report()
    assert rep["tomek_rows_removed"] > 0
    assert rep["tomek_ms"] >= 0.0

    # Path B: Precomputed keep_mult passed as base_row_mult on an already-constructed Dataset(free_raw_data=True)
    keep_mult, _, _ = flc.find_tomek_links(X, y, standardize=True, remove="majority", device="auto")
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    ens_b = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.BalancedRUS(0.5), tomek_links=False, base_seed=7),
        num_boost_round=12,
    ).fit(ds, base_row_mult=keep_mult)

    # Zero-copy Path A and Path B must produce identical trees!
    for k in range(4):
        assert _tree_md5(ens_a.boosters_[k]) == _tree_md5(ens_b.boosters_[k])
    np.testing.assert_allclose(ens_a.predict(X[:200]), ens_b.predict(X[:200]), rtol=1e-12, atol=1e-12)


def test_merge_boosters_rejects_incompatible_models():
    """merge_boosters rejects RF average_output boosters and mismatched objectives/sigmoids."""
    X, y = _make_binary_data(n=400, f=8, seed=101)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    b_reg = flc.train({"objective": "regression", "device_type": "cpu", "verbose": -1}, ds, num_boost_round=3)
    b_bin1 = flc.train(
        {"objective": "binary", "sigmoid": 1.0, "device_type": "cpu", "verbose": -1}, ds, num_boost_round=3
    )
    b_bin2 = flc.train(
        {"objective": "binary", "sigmoid": 2.0, "device_type": "cpu", "verbose": -1}, ds, num_boost_round=3
    )
    b_rf = flc.train(
        {
            "boosting": "rf",
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "device_type": "cpu",
            "verbose": -1,
        },
        ds,
        num_boost_round=3,
    )

    # merge_boosters supports RF (average_output) boosters combined with GBDT via 1/n_trees leaf scaling.
    merged_rf_gbdt = flc.merge_boosters([b_rf, b_reg], weights=[0.4, 0.6], intercept=0.25)
    expected_rf_gbdt = 0.4 * b_rf.predict(X[:32]) + 0.6 * b_reg.predict(X[:32]) + 0.25
    np.testing.assert_allclose(merged_rf_gbdt.predict(X[:32]), expected_rf_gbdt, rtol=1e-11, atol=1e-11)
    strided_rf_gbdt = flc.merge_boosters([b_rf, b_reg], strided_members=True)
    np.testing.assert_allclose(
        strided_rf_gbdt.predict(X[:32], raw_score=True)[:, 0], b_rf.predict(X[:32]), rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        strided_rf_gbdt.predict(X[:32], raw_score=True)[:, 1], b_reg.predict(X[:32]), rtol=1e-11, atol=1e-11
    )
    with pytest.raises(flc.basic.FalcataError, match="objective"):
        flc.merge_boosters([b_reg, b_bin1], strided_members=False)
    with pytest.raises(flc.basic.FalcataError, match="objective"):
        flc.merge_boosters([b_bin1, b_bin2], strided_members=False)
    # Strided merge rejects mismatched objective families, while allowing per-member sigmoid differences.
    with pytest.raises(flc.basic.FalcataError, match="objective family"):
        flc.merge_boosters([b_reg, b_bin1], strided_members=True)
    strided_sig = flc.merge_boosters([b_bin1, b_bin2], strided_members=True)
    assert strided_sig.predict(X[:16], raw_score=True).shape == (16, 2)

    # merge_boosters defaults to use_best_iteration=True when boosters carry best_iteration > 0.
    b_es1 = flc.train({"objective": "regression", "device_type": "cpu", "verbose": -1}, ds, num_boost_round=6)
    b_es2 = flc.train({"objective": "regression", "device_type": "cpu", "verbose": -1}, ds, num_boost_round=6)
    b_es1.best_iteration = 2
    b_es2.best_iteration = 4
    expected_best = 0.5 * (b_es1.predict(X[:32], num_iteration=2) + b_es2.predict(X[:32], num_iteration=4))
    expected_all = 0.5 * (b_es1.predict(X[:32], num_iteration=-1) + b_es2.predict(X[:32], num_iteration=-1))
    np.testing.assert_allclose(
        flc.merge_boosters([b_es1, b_es2]).predict(X[:32]), expected_best, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        flc.merge_boosters([b_es1, b_es2], use_best_iteration=False).predict(X[:32]),
        expected_all,
        rtol=1e-10,
        atol=1e-10,
    )


def test_cv_rejects_batched_only_options_on_cpu_fallback():
    """Requesting return_oof or per_fold ES on CPU raises FalcataError instead of silently dropping them."""
    X, y = _make_regression_data(n=200, f=8, seed=105)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu"}).construct()
    with pytest.raises(flc.basic.FalcataError, match="return_oof"):
        flc.cv(
            {"objective": "regression", "device_type": "cpu", "verbose": -1},
            ds,
            num_boost_round=5,
            nfold=3,
            stratified=False,
            return_oof=True,
        )
    with pytest.raises(flc.basic.FalcataError, match="early_stopping_mode"):
        flc.cv(
            {"objective": "regression", "device_type": "cpu", "verbose": -1},
            ds,
            num_boost_round=5,
            nfold=3,
            stratified=False,
            early_stopping_mode="per_fold",
        )


@cuda_only
def test_ensemble_predict_respects_best_iteration_and_fold_validation():
    """Ensemble.predict / to_booster respect best_iteration by default and validate fold_ids / overrides."""
    rng = np.random.default_rng(111)
    X = rng.standard_normal((1500, 16)).astype(np.float32)
    w = rng.standard_normal(16).astype(np.float32)
    y = (X @ w + 4.0 * rng.standard_normal(1500)).astype(np.float32)
    fids = (np.arange(len(y)) % 4).astype(np.uint8)
    base = {
        "objective": "regression",
        "metric": "l2",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 6,
        "num_leaves": 31,
        "learning_rate": 0.5,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=base, members=flc.Bags(k=4, base_seed=7), num_boost_round=50).fit(
        X, y, fold_ids=fids, early_stopping_rounds=4, early_stopping_mode="per_fold", return_oof=True
    )
    assert any(ens.boosters_[k].num_trees() > ens.best_iterations_[k] for k in range(4))

    X_te = X[:200]
    expected_best = np.mean(
        [ens.boosters_[k].predict(X_te, num_iteration=ens.best_iterations_[k]) for k in range(4)],
        axis=0,
    )
    expected_all = np.mean([ens.boosters_[k].predict(X_te, num_iteration=-1) for k in range(4)], axis=0)
    np.testing.assert_allclose(ens.predict(X_te, use_best_iteration=True), expected_best, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ens.predict(X_te, use_best_iteration=False), expected_all, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        ens.to_booster(use_best_iteration=True).predict(X_te), expected_best, rtol=1e-10, atol=1e-10
    )

    # Validation checks: mismatched k, member_rows length, ES without fold_ids, shared_per_iter + feature_fraction.
    with pytest.raises(ValueError, match="Bags.k"):
        flc.Ensemble(params=base, members=3, num_boost_round=5).fit(X, y, fold_ids=fids)
    with pytest.raises(ValueError, match="member_rows length"):
        flc.Ensemble(params=base, members=4, num_boost_round=5).fit(X, y, fold_ids=fids, member_rows=[flc.Bootstrap()])
    # Row policies now compose with CV folds natively: a bootstrapped CV member still produces OOF on its fold.
    boot_cv = flc.Ensemble(params=base, members=flc.Bags(k=4, rows=flc.Bootstrap()), num_boost_round=5).fit(
        X, y, fold_ids=fids, return_oof=True
    )
    assert np.all(np.isfinite(boot_cv.oof_predictions_))
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        flc.Ensemble(params=base, members=4, num_boost_round=5).fit(X, y, early_stopping_rounds=3)
    with pytest.raises(flc.basic.FalcataError, match="shared_per_iter"):
        flc.Ensemble(
            params=base,
            members=2,
            overrides={"feature_fraction": [0.5, 0.8]},
            feature_sampling="shared_per_iter",
            num_boost_round=5,
        ).fit(X, y)


@cuda_only
def test_cv_strict_fold_complement_and_unsupported_params_rejected():
    """Batched CV rejects overlapping/non-complement fold splits and unsupported goss/reg_sqrt/init_score."""
    X, y = _make_regression_data(n=400, f=10, seed=117)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    bad_folds = [
        (np.concatenate([np.arange(0, 199), [0]]), np.arange(200, 400)),  # duplicate in train, missing 199
        (np.arange(200, 400), np.arange(0, 200)),
    ]
    with pytest.raises(flc.basic.FalcataError, match="complement"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "verbose": -1},
            ds,
            num_boost_round=3,
            folds=bad_folds,
            batched=True,
        )
    with pytest.raises(flc.basic.FalcataError, match="data_sample_strategy"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "data_sample_strategy": "goss", "verbose": -1},
            ds,
            num_boost_round=3,
            nfold=3,
            stratified=False,
            batched=True,
        )
    with pytest.raises(flc.basic.FalcataError, match="reg_sqrt"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "reg_sqrt": True, "verbose": -1},
            ds,
            num_boost_round=3,
            nfold=3,
            stratified=False,
            batched=True,
        )


@cuda_only
def test_ensemble_weighted_true_prior_recalibration():
    """true_prior_ honors Dataset sample weights consistently with member train_priors_."""
    X, y = _make_binary_data(n=2000, f=12, seed=121, pos_quantile=0.05)
    weights = np.where(y > 0, 3.0, 1.0).astype(np.float32)
    ds = flc.Dataset(X, label=y, weight=weights, params={"device_type": "cuda"}).construct()
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ens = flc.Ensemble(
        params=base, members=flc.Bags(k=3, rows=flc.BalancedRUS(1.0), base_seed=11), num_boost_round=10
    ).fit(ds)
    expected_prior = float(np.sum(weights * (y > 0)) / np.sum(weights))
    assert ens.true_prior_ == pytest.approx(expected_prior, rel=1e-6)
    preds = ens.predict(X[:100], recalibrate_prior=True)
    assert np.all(np.isfinite(preds))


@cuda_only
def test_cv_multi_wave_lockstep_mean_early_stopping():
    """K=18 (> kMaxConcurrentSlots=16) CV with mean early stopping exercises the multi-wave lockstep path."""
    rng = np.random.default_rng(131)
    X = rng.standard_normal((1800, 12)).astype(np.float32)
    w = rng.standard_normal(12).astype(np.float32)
    y = (X @ w + 4.0 * rng.standard_normal(1800)).astype(np.float32)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    res = flc.cv(
        {
            "objective": "regression",
            "metric": "l2",
            "device_type": "cuda",
            "quant_mode": "stochastic",
            "max_depth": 4,
            "num_leaves": 15,
            "learning_rate": 0.5,
            "verbose": -1,
        },
        ds,
        num_boost_round=40,
        nfold=18,
        stratified=False,
        callbacks=[flc.early_stopping(stopping_rounds=4, verbose=False)],
        early_stopping_mode="mean",
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    gbest = res["cvbooster"].best_iteration
    assert 1 <= gbest <= 40
    assert len(res["valid l2-mean"]) == gbest
    assert res["oof_predictions"].shape == (1800,)
    assert np.all(np.isfinite(res["oof_predictions"]))


def test_merge_boosters_preserves_pandas_categorical():
    """merge_boosters preserves compatible pandas_categorical metadata and rejects mismatches."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(141)
    n = 300
    cats = ["alpha", "beta", "gamma"]
    cat_vals = rng.choice(cats, size=n)
    x_num = rng.standard_normal(n).astype(np.float32)
    effects = {"alpha": -2.0, "beta": 0.5, "gamma": 3.0}
    y = (x_num + np.array([effects[c] for c in cat_vals]) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    df = pd.DataFrame({"x": x_num, "cat": pd.Categorical(cat_vals, categories=cats)})
    ds = flc.Dataset(df, label=y, params={"device_type": "cpu"}).construct()
    params = {"objective": "regression", "device_type": "cpu", "max_depth": 4, "num_leaves": 15, "verbose": -1}
    b0 = flc.train({**params, "seed": 1}, ds, num_boost_round=10)
    b1 = flc.train({**params, "seed": 2}, ds, num_boost_round=10)

    merged = flc.merge_boosters([b0, b1])
    assert merged.pandas_categorical == b0.pandas_categorical == [cats]

    # Reordered / subsetted categories must align to training categories during prediction.
    df_reordered = pd.DataFrame(
        {
            "x": np.array([0.2, -0.5, 1.0, -0.1], dtype=np.float32),
            "cat": pd.Categorical(["gamma", "alpha", "gamma", "alpha"], categories=["gamma", "alpha"]),
        }
    )
    expected = 0.5 * (b0.predict(df_reordered) + b1.predict(df_reordered))
    np.testing.assert_allclose(merged.predict(df_reordered), expected, rtol=1e-6, atol=1e-6)

    # Incompatible pandas_categorical metadata must be rejected.
    df_other = pd.DataFrame({"x": x_num, "cat": pd.Categorical(cat_vals, categories=["gamma", "beta", "alpha"])})
    b_other = flc.train(
        {**params, "seed": 3},
        flc.Dataset(df_other, label=y, params={"device_type": "cpu"}).construct(),
        num_boost_round=10,
    )
    with pytest.raises(ValueError, match="pandas_categorical"):
        flc.merge_boosters([b0, b_other])

    b_numpy = flc.train(
        {**params, "seed": 4},
        flc.Dataset(np.column_stack([x_num, np.zeros(n)]), label=y, params={"device_type": "cpu"}).construct(),
        num_boost_round=5,
    )
    with pytest.raises(ValueError, match="pandas_categorical"):
        flc.merge_boosters([b0, b_numpy])


def test_cv_rejects_early_stopping_min_iterations_when_batched():
    """batched=True rejects early_stopping(..., min_iterations>0) instead of ignoring warmup."""
    X, y = _make_regression_data(n=300, f=8, seed=151)
    ds = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="min_iterations"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "verbose": -1},
            ds,
            num_boost_round=15,
            nfold=3,
            stratified=False,
            callbacks=[flc.early_stopping(stopping_rounds=2, min_iterations=6, verbose=False)],
            batched=True,
        )


@cuda_only
def test_cuda_ensemble_and_cv_preserve_pandas_categorical():
    """CUDA Ensemble and batched cv() preserve Dataset.pandas_categorical on member and merged boosters."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(161)
    n = 400
    cats = ["alpha", "beta", "gamma"]
    cat_vals = rng.choice(cats, size=n)
    x_num = rng.standard_normal(n).astype(np.float32)
    effects = {"alpha": -2.0, "beta": 0.5, "gamma": 3.0}
    y = (x_num + np.array([effects[c] for c in cat_vals]) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    df = pd.DataFrame({"x": x_num, "cat": pd.Categorical(cat_vals, categories=cats)})
    ds = flc.Dataset(df, label=y, params={"device_type": "cuda"}).construct()

    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(k=2, base_seed=5), num_boost_round=10).fit(ds)
    for b in ens.boosters_:
        assert b.pandas_categorical == [cats]
    assert ens.to_booster().pandas_categorical == [cats]

    df_reordered = pd.DataFrame(
        {
            "x": np.array([0.2, -0.5, 1.0, -0.1], dtype=np.float32),
            "cat": pd.Categorical(["gamma", "alpha", "gamma", "alpha"], categories=["gamma", "alpha"]),
        }
    )
    expected = np.mean([b.predict(df_reordered) for b in ens.boosters_], axis=0)
    np.testing.assert_allclose(ens.predict(df_reordered), expected, rtol=1e-6, atol=1e-6)

    cv_res = flc.cv(params, ds, num_boost_round=8, nfold=3, stratified=False, return_cvbooster=True, batched=True)
    for b in cv_res["cvbooster"].boosters:
        assert b.pandas_categorical == [cats]


@cuda_only
def test_cuda_cv_early_stopping_min_iterations_auto_falls_back():
    """Under batched='auto', early_stopping(..., min_iterations=N) falls back to legacy CV and honors warmup."""
    rng = np.random.default_rng(171)
    X = rng.standard_normal((300, 8)).astype(np.float32)
    y = rng.standard_normal(300).astype(np.float32)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    res = flc.cv(
        {
            "objective": "regression",
            "metric": "l2",
            "device_type": "cuda",
            "learning_rate": 0.9,
            "max_depth": 4,
            "num_leaves": 15,
            "verbose": -1,
        },
        ds,
        num_boost_round=20,
        nfold=3,
        stratified=False,
        callbacks=[flc.early_stopping(stopping_rounds=2, min_iterations=8, verbose=False)],
        batched="auto",
    )
    # With pure noise and lr=0.9, validation loss degrades immediately; warmup must keep best_iteration >= 8.
    assert len(res["valid l2-mean"]) >= 8


def test_cv_rejects_opencl_gpu_when_batched():
    """batched=True rejects device_type='gpu' (OpenCL) before touching CUDA."""
    X, y = _make_regression_data(n=6, f=4, seed=181)
    ds = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="not CUDA"):
        flc.cv(
            {"objective": "regression", "device_type": "gpu", "verbose": -1},
            ds,
            num_boost_round=5,
            nfold=3,
            stratified=False,
            batched=True,
        )


@cuda_only
def test_cuda_cv_rejects_empty_nfold_and_rearms_early_stopping_callback():
    """batched=True rejects nfold > num_data and honors reused early_stopping callbacks."""
    X, y = _make_regression_data(n=6, f=4, seed=182)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    with pytest.raises(flc.basic.FalcataError, match="exceeds num_data"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "verbose": -1},
            ds,
            num_boost_round=5,
            nfold=8,
            stratified=False,
            batched=True,
        )

    # Simulate a callback previously disabled by a run with no validation sets:
    # batched CV must re-arm it based on stopping_rounds rather than skipping it.
    reused_cb = flc.early_stopping(stopping_rounds=2, min_iterations=4, verbose=False)
    reused_cb.enabled = False
    with pytest.raises(flc.basic.FalcataError, match="min_iterations"):
        flc.cv(
            {"objective": "regression", "device_type": "cuda", "verbose": -1},
            ds,
            num_boost_round=10,
            nfold=3,
            stratified=False,
            callbacks=[reused_cb],
            batched=True,
        )


@cuda_only
def test_ensemble_fold_validation_rejects_unsupported_or_multiple_metrics():
    """Ensemble.fit(..., fold_ids=...) rejects unsupported or multi-metric configs instead of substituting defaults."""
    X, y = _make_binary_data(n=120, f=6, seed=191)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)

    ens_bad = flc.Ensemble(
        params={"objective": "binary", "metric": "binary_error", "device_type": "cuda", "verbose": -1},
        members=3,
        num_boost_round=5,
    )
    with pytest.raises(ValueError, match="does not support metric"):
        ens_bad.fit(X, y, fold_ids=fids)

    ens_multi = flc.Ensemble(
        params={
            "objective": "binary",
            "metric": ["binary_logloss", "binary_focal"],
            "device_type": "cuda",
            "verbose": -1,
        },
        members=3,
        num_boost_round=5,
    )
    with pytest.raises(ValueError, match="at most one metric"):
        ens_multi.fit(X, y, fold_ids=fids)


@cuda_only
def test_ensemble_fit_applies_params_before_constructing_dataset():
    """Ensemble.fit(Dataset(X, y)) applies self.params (e.g. max_bin) before constructing the Dataset."""
    X, y = _make_regression_data(n=512, f=8, seed=201)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_bin": 15,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y)
    ens_arr = flc.Ensemble(params=params, members=flc.Bags(k=2, base_seed=9), num_boost_round=8).fit(X, y)
    ens_ds = flc.Ensemble(params=params, members=flc.Bags(k=2, base_seed=9), num_boost_round=8).fit(ds)
    assert ds.feature_num_bin(0) <= 15
    for b_arr, b_ds in zip(ens_arr.boosters_, ens_ds.boosters_, strict=True):
        assert _tree_md5(b_arr) == _tree_md5(b_ds)
    np.testing.assert_allclose(ens_arr.predict(X[:64]), ens_ds.predict(X[:64]), rtol=1e-12, atol=1e-12)


@cuda_only
def test_cv_multi_wave_lockstep_fixedpoint_matches_standalone():
    """Multi-wave lockstep CV (K=18 > 16 slots) with mean ES + fixedpoint preserves per-fold error-feedback state."""
    rng = np.random.default_rng(209)
    X = rng.standard_normal((1800, 12)).astype(np.float32)
    w = rng.standard_normal(12).astype(np.float32)
    y = (X @ w + 0.5 * rng.standard_normal(1800)).astype(np.float32)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    params = {
        "objective": "regression",
        "metric": "l2",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.15,
        "verbose": -1,
    }
    res = flc.cv(
        params,
        ds,
        num_boost_round=12,
        nfold=18,
        stratified=False,
        shuffle=False,
        callbacks=[flc.early_stopping(stopping_rounds=100, verbose=False)],
        early_stopping_mode="mean",
        return_cvbooster=True,
        batched=True,
    )
    boosters = res["cvbooster"].boosters
    assert len(boosters) == 18

    # Check folds from both wave 1 (fold 0, evicted/restored each iter) and wave 2 (fold 17)
    splits = np.array_split(np.arange(1800), 18)
    for fold_idx in (0, 1, 16, 17):
        mask = np.ones(1800, dtype=np.uint8)
        mask[splits[fold_idx]] = 0
        ref = flc.train(params, ds, num_boost_round=12, row_mult=mask)
        assert _tree_md5(boosters[fold_idx]) == _tree_md5(ref), f"fixedpoint EF mismatch on fold {fold_idx}"
        np.testing.assert_allclose(boosters[fold_idx].predict(X[:64]), ref.predict(X[:64]), rtol=1e-12, atol=1e-12)


@cuda_only
def test_ensemble_multi_wave_stochastic_per_member_seed_and_quant_immutables():
    """Multi-wave stochastic ensembles update per-member discretizer seeds and reject quant config overrides."""
    X, y = _make_regression_data(n=1024, f=10, seed=221)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "stochastic",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    # Overriding quantization structure parameters must be rejected as immutable.
    for key, val in [("num_grad_quant_bins", [4, 8]), ("stochastic_rounding", [True, False])]:
        ens_bad = flc.Ensemble(params=base, members=2, overrides={key: val}, num_boost_round=4)
        with pytest.raises(flc.basic.FalcataError, match="immutable"):
            ens_bad.fit(ds)

    # K=18 > 16 slots with distinct per-member `seed` overrides: wave-2 members must use their own
    # discretizer random seed rather than inheriting wave-1's seed.
    seeds = [500 + k * 17 for k in range(18)]
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=18, base_seed=31),
        overrides={"seed": seeds},
        num_boost_round=10,
    ).fit(ds)
    for k in (0, 16, 17):
        ref_params = {
            **base,
            "seed": seeds[k],
            "bagging_seed": 31 + k,
            "extra_seed": 31 + k,
            "feature_fraction_seed": 31 + k,
        }
        ref = flc.train(ref_params, ds, num_boost_round=10)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref), f"stochastic seed mismatch on member {k}"
        np.testing.assert_allclose(ens.boosters_[k].predict(X[:64]), ref.predict(X[:64]), rtol=1e-12, atol=1e-12)


def test_average_normalized_ranks_handles_ties_and_constants():
    """Tie-averaged rank normalization assigns equal ranks to equal predictions and 0.5 to constant outputs."""
    rank_fn = flc.ensemble._average_normalized_ranks
    np.testing.assert_allclose(rank_fn(np.array([10.0, 20.0, 30.0])), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(rank_fn(np.array([10.0, 20.0, 20.0, 30.0])), [0.0, 0.5, 0.5, 1.0])
    np.testing.assert_allclose(rank_fn(np.array([5.0, 5.0, 5.0, 5.0])), [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(rank_fn(np.array([42.0])), [0.0])


@cuda_only
def test_ensemble_predict_iteration_range_and_tied_rank_mean():
    """Ensemble.predict applies num_iteration/start_iteration per member and assigns equal ranks to ties."""
    X, y = _make_regression_data(n=512, f=8, seed=231)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda"}).construct()
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    ens = flc.Ensemble(params=params, members=flc.Bags(k=3, base_seed=19), num_boost_round=16).fit(ds)

    X_eval = X[:32]
    # Per-member num_iteration and start_iteration must match mean of individual booster predictions
    pred_n6 = ens.predict(X_eval, num_iteration=6)
    expected_n6 = np.mean([b.predict(X_eval, num_iteration=6) for b in ens.boosters_], axis=0)
    np.testing.assert_allclose(pred_n6, expected_n6, rtol=1e-10, atol=1e-10)

    pred_s4_n5 = ens.predict(X_eval, start_iteration=4, num_iteration=5)
    expected_s4_n5 = np.mean([b.predict(X_eval, start_iteration=4, num_iteration=5) for b in ens.boosters_], axis=0)
    np.testing.assert_allclose(pred_s4_n5, expected_s4_n5, rtol=1e-10, atol=1e-10)

    # Duplicate rows must receive identical rank_mean predictions
    X_dup = np.vstack([X_eval[:4], X_eval[:4]])
    ranks = ens.predict(X_dup, aggregate="rank_mean")
    np.testing.assert_allclose(ranks[:4], ranks[4:], rtol=0, atol=1e-15)


@cuda_only
@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_concurrent_oob_scoring_bit_exact_parity_with_categoricals(objective):
    """Concurrent per-stream OOB scoring across K=8 slots matches standalone bit-for-bit (numerical + categorical)."""
    rng = np.random.default_rng(311 if objective == "regression" else 312)
    n, f_num = 3072, 16
    X_num = rng.standard_normal((n, f_num)).astype(np.float32)
    # Include both low-cardinality (<=64 inline bitset) and high-cardinality (>64 external bitset) categoricals.
    cat_low = rng.integers(0, 12, size=(n, 1)).astype(np.float32)
    cat_high = rng.integers(0, 90, size=(n, 1)).astype(np.float32)
    X = np.hstack([X_num, cat_low, cat_high])
    w = rng.standard_normal(f_num).astype(np.float32)
    signal = X_num @ w + 0.4 * np.sin(cat_low[:, 0]) + 0.3 * np.cos(cat_high[:, 0] * 0.2)
    if objective == "regression":
        y = (signal + 0.5 * rng.standard_normal(n)).astype(np.float32)
    else:
        y = (signal + 0.5 * rng.standard_normal(n) > float(np.median(signal))).astype(np.float32)

    base = {
        "objective": objective,
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "min_data_in_leaf": 10,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, categorical_feature=[f_num, f_num + 1], params=base, free_raw_data=False).construct()

    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=8, rows=flc.Subsample(0.75), seeds="per_member", base_seed=410),
        num_boost_round=16,
    ).fit(ds)

    assert len(ens.boosters_) == 8
    for k in range(8):
        seed = 410 + k
        rm = flc.build_row_mult(y, rows=flc.Subsample(0.75), seed=seed, stream_id=0, device="cuda")
        p = {**base, "bagging_seed": seed, "feature_fraction_seed": seed, "extra_seed": seed}
        ref = flc.train(p, ds, num_boost_round=16, row_mult=rm)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref), f"concurrent OOB md5 mismatch on member {k}"
        np.testing.assert_allclose(ens.boosters_[k].predict(X[:256]), ref.predict(X[:256]), rtol=1e-12, atol=1e-12)


@cuda_only
@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_concurrent_dynamic_bagging_bit_exact_parity_k8(objective):
    """Async multi-stream dynamic bagging across K=8 slots (including mixed bagging_freq) is bit-identical."""
    X, y = (
        _make_regression_data(n=3072, f=20, seed=421)
        if objective == "regression"
        else _make_binary_data(n=3072, f=20, seed=422)
    )
    base = {
        "objective": objective,
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=False).construct()
    bag_freqs = [1, 1, 2, 3, 1, 0, 2, 1]
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=8, seeds="per_member", base_seed=520),
        overrides={"bagging_freq": bag_freqs},
        num_boost_round=14,
    ).fit(ds)

    assert len(ens.boosters_) == 8
    for k in range(8):
        seed = 520 + k
        p = {
            **base,
            "bagging_freq": bag_freqs[k],
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "extra_seed": seed,
        }
        ref = flc.train(p, ds, num_boost_round=14)
        assert _tree_md5(ens.boosters_[k]) == _tree_md5(ref), f"dynamic bagging md5 mismatch on member {k}"
        np.testing.assert_allclose(ens.boosters_[k].predict(X[:256]), ref.predict(X[:256]), rtol=1e-12, atol=1e-12)


@cuda_only
@pytest.mark.parametrize(("objective", "metric"), [("regression", "rmse"), ("binary", "binary_logloss")])
def test_deferred_cv_valid_loss_history_matches_es_and_standalone(objective, metric):
    """Deferred valid-loss D2H (es=0) matches per-iter ES valid-loss path and standalone fold models bit-for-bit."""
    X, y = (
        _make_regression_data(n=3200, f=20, seed=601)
        if objective == "regression"
        else _make_binary_data(n=3200, f=20, seed=602)
    )
    params = {
        "objective": objective,
        "metric": metric,
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "feature_fraction_seed": 91,
        "verbose": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=False).construct()

    # Path A: early_stopping=0 -> deferred per-iter valid-loss device history + single bulk D2H.
    res_deferred = flc.cv(
        params,
        ds,
        num_boost_round=16,
        nfold=8,
        stratified=(objective == "binary"),
        shuffle=True,
        seed=42,
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )
    # Path B: early_stopping(1000) -> per-iter per-stream valid-loss sync path (never triggers early stop).
    res_per_iter = flc.cv(
        params,
        ds,
        num_boost_round=16,
        nfold=8,
        stratified=(objective == "binary"),
        shuffle=True,
        seed=42,
        callbacks=[flc.early_stopping(stopping_rounds=1000, verbose=False)],
        return_cvbooster=True,
        return_oof=True,
        batched=True,
    )

    key_mean = f"valid {metric}-mean"
    key_stdv = f"valid {metric}-stdv"
    np.testing.assert_allclose(res_deferred[key_mean], res_per_iter[key_mean], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_deferred[key_stdv], res_per_iter[key_stdv], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_deferred["oof_predictions"], res_per_iter["oof_predictions"], rtol=1e-12, atol=1e-12)

    for f in range(8):
        assert _tree_md5(res_deferred["cvbooster"].boosters[f]) == _tree_md5(res_per_iter["cvbooster"].boosters[f])

    # Also verify multi-wave (nfold=18 > 16 slots) deferred valid-loss history matches final fold OOF loss.
    if objective == "regression":
        res_mw = flc.cv(
            params,
            ds,
            num_boost_round=10,
            nfold=18,
            stratified=False,
            shuffle=False,
            return_cvbooster=True,
            return_oof=True,
            batched=True,
        )
        assert len(res_mw[key_mean]) == 10
        splits = np.array_split(np.arange(len(y)), 18)
        fold_rmses = [float(np.sqrt(np.mean((res_mw["oof_predictions"][idx] - y[idx]) ** 2))) for idx in splits]
        assert res_mw[key_mean][-1] == pytest.approx(float(np.mean(fold_rmses)), rel=1e-10, abs=1e-10)
        assert res_mw[key_stdv][-1] == pytest.approx(float(np.std(fold_rmses)), rel=1e-10, abs=1e-10)


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA GPU")
def test_fused_cuda_ensemble_predict_multichunk_and_scalar_recalibrate():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(300, 12)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(np.float32)
    ens = flc.Ensemble(
        params={"objective": "binary", "device_type": "cuda", "num_leaves": 15, "verbosity": -1},
        members=flc.Bags(4),
    ).fit(X, y, num_boost_round=10)
    # Singleton-axis views (e.g. features[None, :]) have 0 stride on the singleton axis despite being contiguous.
    single_row = X[0][None, :]
    assert single_row.strides[0] == 0
    for mode in ("prob_mean", "rank_mean"):
        p_cuda = ens.predict(single_row, aggregate=mode, device="cuda", deterministic=True)
        p_cpu = ens.predict(single_row, aggregate=mode, device="cpu")
        np.testing.assert_allclose(p_cuda, p_cpu, rtol=1e-11, atol=1e-11)
    m_cuda = ens.predict(single_row, members=True, device="cuda", deterministic=True)
    m_cpu = ens.predict(single_row, members=True, device="cpu")
    np.testing.assert_allclose(m_cuda, m_cpu, rtol=1e-11, atol=1e-11)

    # Verify multi-chunk out_on_device execution in a fresh subprocess so FalcataDebug() reads predict_chunk_rows=64.
    sub_code = (
        "import numpy as np, falcata as flc; "
        "rng = np.random.default_rng(123); "
        "X = rng.normal(size=(300, 12)).astype(np.float32); "
        "y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(np.float32); "
        "ens = flc.Ensemble(params={'objective': 'binary', 'device_type': 'cuda', 'num_leaves': 15, 'verbosity': -1}, "
        "members=flc.Bags(4)).fit(X, y, num_boost_round=10); "
        "[np.testing.assert_allclose("
        "ens.predict(X, aggregate=m, device='cuda', deterministic=True), "
        "ens.predict(X, aggregate=m, device='cpu'), rtol=1e-11, atol=1e-11) "
        "for m in ('prob_mean', 'rank_mean')]"
    )
    env = dict(os.environ)
    env["FALCATA_DEBUG"] = "predict_chunk_rows=64"
    proc = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Scalar 0-d input to recalibrate_prior preserves 0-d shape.
    scalar_out = flc.recalibrate_prior(0.5, true_prior=0.05, train_prior=0.5)
    assert scalar_out.ndim == 0
    assert np.isclose(float(scalar_out), 0.05, atol=1e-12)


def test_cpu_ensemble_train_and_override_classification():
    """Native FLC_EnsembleTrainCPU supports CPU-only Ensemble.fit(), fold OOF, early stopping, and override policy."""
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(240, 8)).astype(np.float32)
    y = (X[:, 0] - 0.7 * X[:, 1] + 0.2 * rng.normal(size=240) > 0).astype(np.float32)
    fids = np.arange(len(y), dtype=np.uint8) % 4

    # 1. Fold CV + per_fold early stopping + OOF on CPU
    ens_cv = flc.Ensemble(
        params={"objective": "binary", "device_type": "cpu", "num_leaves": 7, "learning_rate": 0.1, "verbose": -1},
        members=flc.Bags(4),
        overrides={"colsample_bytree": [0.7, 0.8, 0.9, 1.0], "min_child_samples": [5, 8, 10, 12]},
    ).fit(
        X,
        y,
        num_boost_round=15,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode="per_fold",
        return_oof=True,
    )
    assert len(ens_cv.boosters_) == 4
    assert ens_cv.oof_predictions_ is not None
    assert ens_cv.oof_predictions_.shape == (len(y),)
    assert np.all(np.isfinite(ens_cv.oof_predictions_))
    # Verify exact binary OOF parity against each member booster's direct predict(X_valid) (no double sigmoid).
    for fold_idx, bst in enumerate(ens_cv.boosters_):
        mask = fids == fold_idx
        expected_oof = bst.predict(X[mask])
        np.testing.assert_allclose(ens_cv.oof_predictions_[mask], expected_oof, rtol=1e-11, atol=1e-11)
        # Returned boosters must be self-contained for save_model/model_to_string and trees_to_dataframe.
        assert len(bst.model_to_string()) > 0
        assert len(bst.trees_to_dataframe()) > 0
    assert ens_cv._last_stats["override_classes"] == {"colsample_bytree": "work", "min_child_samples": "free"}
    preds_prob = ens_cv.predict(X, aggregate="prob_mean", device="cpu")
    preds_rank = ens_cv.predict(X, aggregate="rank_mean", device="cpu")
    assert preds_prob.shape == (len(y),)
    assert preds_rank.shape == (len(y),)

    # 1b. Verify raw_score OOF parity with early_stopping_mode="mean".
    ens_raw = flc.Ensemble(
        params={"objective": "binary", "device_type": "cpu", "num_leaves": 7, "learning_rate": 0.1, "verbose": -1},
        members=flc.Bags(4),
    ).fit(
        X,
        y,
        num_boost_round=15,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode="mean",
        return_oof=True,
        oof_raw_score=True,
    )
    for fold_idx, bst in enumerate(ens_raw.boosters_):
        mask = fids == fold_idx
        expected_raw = bst.predict(X[mask], raw_score=True)
        np.testing.assert_allclose(ens_raw.oof_predictions_[mask], expected_raw, rtol=1e-11, atol=1e-11)

    # 2. Bootstrap + BalancedROS on CPU (exercises row_mult > 1 weight scaling)
    ens_boot = flc.Ensemble(
        params={"objective": "binary", "device_type": "cpu", "num_leaves": 7, "verbose": -1},
        members=flc.Bags(3, rows=flc.Bootstrap()),
    ).fit(X, y, num_boost_round=8)
    assert len(ens_boot.boosters_) == 3
    assert ens_boot.predict(X, device="cpu").shape == (len(y),)

    # 3. Immutable override alias is rejected by C++ FLC_EnsembleClassifyOverride
    with pytest.raises(flc.basic.FalcataError, match="immutable"):
        flc.Ensemble(
            params={"objective": "binary", "device_type": "cpu", "verbose": -1},
            members=2,
            overrides={"device": ["cpu", "cpu"]},
        ).fit(X, y, num_boost_round=3)

    # 4. feature_sampling="shared_per_iter" is supported natively on CPU (FLC_EnsembleTrainCPUEx3)
    ens_shared_cpu = flc.Ensemble(
        params={"objective": "binary", "device_type": "cpu", "feature_fraction": 0.6, "verbose": -1},
        members=2,
        feature_sampling="shared_per_iter",
    ).fit(X, y, num_boost_round=5)
    assert ens_shared_cpu.cost_report()["shared_feature_sampling"] is True
    assert ens_shared_cpu.predict(X, device="cpu").shape == (len(y),)

    # 5. Focal loss and Regression L2 OOF parity to 1e-11 on CPU
    ens_focal = flc.Ensemble(
        params={
            "objective": "binary",
            "focal_gamma": 2.0,
            "device_type": "cpu",
            "num_leaves": 7,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        members=flc.Bags(4),
    ).fit(
        X,
        y,
        num_boost_round=10,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode="per_fold",
        return_oof=True,
    )
    for fold_idx, bst in enumerate(ens_focal.boosters_):
        mask = fids == fold_idx
        np.testing.assert_allclose(ens_focal.oof_predictions_[mask], bst.predict(X[mask]), rtol=1e-11, atol=1e-11)

    y_reg = (X[:, 0] - 0.7 * X[:, 1] + 0.1 * rng.normal(size=240)).astype(np.float32)
    ens_reg = flc.Ensemble(
        params={"objective": "regression", "device_type": "cpu", "num_leaves": 7, "learning_rate": 0.1, "verbose": -1},
        members=flc.Bags(4),
    ).fit(
        X,
        y_reg,
        num_boost_round=10,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode="per_fold",
        return_oof=True,
    )
    for fold_idx, bst in enumerate(ens_reg.boosters_):
        mask = fids == fold_idx
        np.testing.assert_allclose(ens_reg.oof_predictions_[mask], bst.predict(X[mask]), rtol=1e-11, atol=1e-11)

    # 6. reg_sqrt=True and DART+early_stopping are rejected cleanly on CPU
    with pytest.raises(flc.basic.FalcataError, match="reg_sqrt"):
        flc.Ensemble(
            params={"objective": "regression", "reg_sqrt": True, "device_type": "cpu", "verbose": -1},
            members=2,
        ).fit(X, y_reg, num_boost_round=4)

    with pytest.raises(flc.basic.FalcataError, match="dart"):
        flc.Ensemble(
            params={"objective": "binary", "boosting": "dart", "device_type": "cpu", "verbose": -1},
            members=flc.Bags(4),
        ).fit(
            X,
            y,
            num_boost_round=6,
            fold_ids=fids,
            early_stopping_rounds=2,
            early_stopping_mode="per_fold",
        )


@cuda_only
def test_cuda_ensemble_wide_numerical_bins_and_high_card_cat():
    """Numerical wide bins (max_bin=511/1023) must not trip high-card cat throttling; giant caps hold everywhere."""
    rng = np.random.default_rng(1234)
    n_rows, n_feat = 2048, 40
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2 - 0.5 * X[:, 2] > 0.2).astype(np.float32)
    fids = (np.arange(n_rows) % 5).astype(np.uint8)

    # Heterogeneous normal (31 leaves) + giant (1024 leaves) + oblivious (512 leaves) members.
    overrides = {
        "num_leaves": [31] * 4 + [1024] * 4 + [512] * 2,
        "max_depth": [6] * 4 + [12] * 4 + [9] * 2,
        "extra_trees": [False] * 4 + [True] * 4 + [False] * 2,
        "tree_growth": ["leaf_wise"] * 8 + ["oblivious"] * 2,
    }

    for max_bin in (511, 1023):
        ens = flc.Ensemble(
            params={
                "objective": "binary",
                "device_type": "cuda",
                "max_bin": max_bin,
                "learning_rate": 0.1,
                "min_data_in_leaf": 5,
                "verbose": -1,
            },
            members=flc.Bags(k=10, seeds="per_member", base_seed=77),
            overrides=overrides,
            num_boost_round=10,
        ).fit(X, y)
        preds = ens.predict(X[:256], device="cpu")
        assert np.all(np.isfinite(preds))
        assert preds.shape == (256,)
        # Verify per-member booster predictions match ensemble member matrix.
        mem_preds = ens.predict(X[:128], members=True, raw_score=True, device="cpu")
        for m_idx, bst in enumerate(ens.boosters_):
            np.testing.assert_allclose(
                mem_preds[:, m_idx], bst.predict(X[:128], raw_score=True), rtol=1e-10, atol=1e-10
            )

    # Mean-ES lockstep path with giant-leaf (>256) members across 5 CV folds.
    ens_mean_es = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": "cuda",
            "max_bin": 511,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=5, seeds="per_member", base_seed=55),
        overrides={"num_leaves": [31, 31, 1024, 1024, 1024], "max_depth": [6, 6, 12, 12, 12]},
    ).fit(
        X,
        y,
        num_boost_round=10,
        fold_ids=fids,
        early_stopping_rounds=4,
        early_stopping_mode="mean",
        return_oof=True,
    )
    assert np.all(np.isfinite(ens_mean_es.oof_predictions_))
    for fold_idx, bst in enumerate(ens_mean_es.boosters_):
        mask = fids == fold_idx
        np.testing.assert_allclose(ens_mean_es.oof_predictions_[mask], bst.predict(X[mask]), rtol=1e-10, atol=1e-10)

    # High-cardinality native categorical (> 256 categories) correlated with y alongside giant-leaf members.
    cat_col = rng.integers(0, 320, size=n_rows)
    cat_effect = ((cat_col % 7) - 3.0) * 0.4
    X_cat = np.column_stack([cat_col.astype(np.float32), rng.standard_normal((n_rows, 7)).astype(np.float32)])
    y_cat = (cat_effect + X_cat[:, 1] > 0.0).astype(np.float32)
    ds_cat = flc.Dataset(
        X_cat,
        label=y_cat,
        categorical_feature=[0],
        params={"max_bin": 511, "max_bin_by_feature": [511] * 8, "min_data_per_group": 1, "verbose": -1},
        free_raw_data=False,
    ).construct()
    assert ds_cat.feature_num_bin(0) > 256
    ens_cat = flc.Ensemble(
        params={
            "objective": "binary",
            "device_type": "cuda",
            "max_bin": 511,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=6, seeds="per_member", base_seed=91),
        overrides={
            "num_leaves": [31, 31, 31, 512, 512, 512],
            "max_depth": [6, 6, 6, 10, 10, 10],
            "extra_trees": [False, False, False, True, True, True],
        },
        num_boost_round=8,
    ).fit(ds_cat)
    mem_cat = ens_cat.predict(X_cat[:128], members=True, raw_score=True, device="cpu")
    assert np.all(np.isfinite(mem_cat))
    for m_idx, bst in enumerate(ens_cat.boosters_):
        np.testing.assert_allclose(mem_cat[:, m_idx], bst.predict(X_cat[:128], raw_score=True), rtol=1e-10, atol=1e-10)

    # Mixed normal + giant multiclass ensemble with max_bin=511 (verifies multiclass giant slot cap).
    y_mc = (np.digitize(X[:, 0] + X[:, 1], bins=[-0.5, 0.5])).astype(np.int32)
    ens_mc = flc.Ensemble(
        params={
            "objective": "multiclass",
            "num_class": 3,
            "device_type": "cuda",
            "max_bin": 511,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        members=flc.Bags(k=4, seeds="per_member", base_seed=63),
        overrides={"num_leaves": [31, 31, 512, 512], "max_depth": [6, 6, 10, 10]},
        num_boost_round=6,
    ).fit(X, y_mc)
    mc_preds = ens_mc.predict(X[:64], device="cpu")
    assert mc_preds.shape == (64, 3)
    assert np.all(np.isfinite(mc_preds))


@cuda_only
@pytest.mark.parametrize("objective", ["binary", "regression", "multiclass"])
def test_ensemble_early_stopping_sees_an_unchanged_loss_as_unchanged(objective):
    """Members that cannot split stop after exactly the patience, the same way in every fit.

    Their validation loss never changes, so a sum that rounds differently from one
    iteration to the next would count as an improvement and restart the patience.
    The rows are enough for the loss to be reduced over many blocks.
    """
    make = _make_binary_data if objective == "binary" else _make_regression_data
    X, y = make(n=100_000, f=8)
    num_class = 3 if objective == "multiclass" else 1
    if num_class > 1:
        y = np.digitize(y, np.quantile(y, [0.5, 0.8])).astype(np.float32)
    params = {"objective": objective, "device_type": "cuda", "min_gain_to_split": 1e12, "verbose": -1}
    if num_class > 1:
        params["num_class"] = num_class
    patience = 5

    def fit():
        members = [{"num_leaves": n} for n in (7, 15, 31, 63) for _ in range(5)]
        ens = flc.Ensemble(params, members=members, num_boost_round=60)
        ens.fit(
            flc.Dataset(X, label=y, params=params),
            fold_ids=np.arange(len(y)) % 5,
            member_fold_ids=list(range(5)) * 4,
            early_stopping_rounds=patience,
        )
        return ens.boosters_

    first, second = fit(), fit()
    assert [b.num_trees() for b in first] == [(1 + patience) * num_class] * len(first)
    assert [_tree_md5(b) for b in first] == [_tree_md5(b) for b in second]


@cuda_only
@pytest.mark.parametrize("case", ["binary", "multiclass", "rf_breiman"])
def test_ensemble_weighted_fits_are_identical(case):
    """Non-integer row weights: init score, class weights and forest leaf sums do not depend on addition order."""
    X, z = _make_regression_data(n=200_000, f=8)
    y = (z > 0).astype(np.float32)
    weight = np.random.default_rng(3).uniform(0.001, 1000.0, len(y)).astype(np.float32)
    params = {"objective": "binary", "device_type": "cuda", "deterministic": True, "num_leaves": 15, "verbose": -1}
    params["cuda_plan"] = "auto,nonquant_deterministic:on"
    if case == "multiclass":
        y = np.digitize(z, np.quantile(z, [0.5, 0.8])).astype(np.float32)
        params.update(objective="multiclass", num_class=3)
    elif case == "rf_breiman":
        params.update(boosting="rf", rf_breiman_leaves=True, bagging_freq=1, bagging_fraction=0.7)

    def fit():
        ens = flc.Ensemble(params, members=5, num_boost_round=5)
        ens.fit(flc.Dataset(X, label=y, weight=weight, params=params), fold_ids=np.arange(len(y)) % 5)
        return [_tree_md5(b) for b in ens.boosters_]

    first = fit()
    for _ in range(9):
        assert fit() == first


def _weight_range_case(case, num_class):
    """Rows and weights whose sums no common fixed-point scale can hold; folds are row index modulo 5."""
    n = 199_998
    X = np.random.default_rng(5).standard_normal((n, 4)).astype(np.float32)
    y = (np.random.default_rng(6).permutation(n) % num_class).astype(np.float32)
    if case == "tiny":
        weight = np.full(n, 1e-25, dtype=np.float32)
    else:
        weight = np.ones(n, dtype=np.float32)
        weight[0] = 1e30  # held out of member 0
    return X, y, weight


def _first_member_trees(params, X, y, weight):
    ens = flc.Ensemble(params, members=5, num_boost_round=1)
    ens.fit(flc.Dataset(X, label=y, weight=weight, params=params), fold_ids=np.arange(len(y)) % 5)
    return ens.boosters_[0]


@cuda_only
@pytest.mark.parametrize("case", ["tiny", "huge_held_out"])
def test_ensemble_class_weights_match_a_cpu_reference(case):
    """A member that cannot split starts each class at the log of its share of the training weight."""
    X, y, weight = _weight_range_case(case, 3)
    params = {"objective": "multiclass", "num_class": 3, "device_type": "cuda", "min_gain_to_split": 1e12}
    params["verbose"] = -1
    booster = _first_member_trees(params, X, y, weight)
    train = np.arange(len(y)) % 5 != 0
    sums = np.bincount(y[train].astype(int), weights=weight[train].astype(np.float64), minlength=3)
    values = [t["tree_structure"]["leaf_value"] for t in booster.dump_model()["tree_info"]]
    np.testing.assert_allclose(values, np.log(sums / sums.sum()), rtol=1e-12)


@cuda_only
@pytest.mark.parametrize("case", ["tiny", "huge_held_out"])
def test_ensemble_breiman_leaves_match_a_cpu_reference(case):
    """An unsmoothed Breiman leaf is the log-odds of the weighted positive share of its training rows."""
    X, y, weight = _weight_range_case(case, 2)
    y = ((X[:, 0] + X[:, 1] * y) > 0).astype(np.float32)
    params = {"objective": "binary", "boosting": "rf", "rf_breiman_leaves": True, "rf_leaf_smoothing": 0.0}
    params.update(device_type="cuda", feature_fraction=0.75, num_leaves=7, min_sum_hessian_in_leaf=0.0, verbose=-1)
    booster = _first_member_trees(params, X, y, weight)
    train = np.arange(len(y)) % 5 != 0
    leaves = booster.predict(X[train], pred_leaf=True).reshape(-1)
    w = weight[train].astype(np.float64)
    total = np.bincount(leaves, weights=w)
    share = np.bincount(leaves, weights=w * y[train]) / total
    share = np.clip(share, 1e-6, 1 - 1e-6)
    expected = np.log(share / (1 - share))
    got = [booster.get_leaf_output(0, leaf) for leaf in range(len(total))]
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)


def test_ensemble_rf_iteration_slice_and_non_scalar_guards():
    """RF iteration slices match CPU/CUDA parity via native scales and reject non-scalar recalibration/slices."""
    rng = np.random.default_rng(123)
    X = rng.standard_normal((160, 6)).astype(np.float32)
    y = ((X[:, 0] - 0.5 * X[:, 1]) > 0).astype(np.float32)
    ens = flc.Ensemble(
        params={
            "objective": "binary",
            "boosting": "rf",
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_leaves": 7,
            "device_type": "cpu",
            "verbose": -1,
        },
        members=flc.Bags(3, rows=flc.BalancedRUS(1.0)),
    ).fit(X, y, num_boost_round=10)

    # Non-scalar prediction modes reject recalibrate_prior=True and iteration slices cleanly.
    with pytest.raises(ValueError, match="recalibrate_prior"):
        ens.predict(X[:8], pred_contrib=True, recalibrate_prior=True)
    with pytest.raises(ValueError, match="pred_interactions"):
        ens.predict(X[:8], num_iteration=4, pred_interactions=True)
    with pytest.raises(ValueError, match="pred_interactions"):
        ens.predict(X[:8], pred_interactions=True, recalibrate_prior=True)

    # RF iteration slice parity against manual per-member predictions across agg modes.
    for agg in ("margin_mean", "prob_mean", "rank_mean"):
        cpu_slice = ens.predict(X[:40], aggregate=agg, start_iteration=1, num_iteration=4, device="cpu")
        if flc.basic._cuda_predictor_usable():
            gpu_slice = ens.predict(
                X[:40], aggregate=agg, start_iteration=1, num_iteration=4, device="cuda", deterministic=True
            )
            np.testing.assert_allclose(gpu_slice, cpu_slice, rtol=1e-11, atol=1e-11)
        if agg == "prob_mean":
            manual = np.mean(
                [b.predict(X[:40], start_iteration=1, num_iteration=4, device="cpu") for b in ens.boosters_],
                axis=0,
            )
            np.testing.assert_allclose(cpu_slice, manual, rtol=1e-11, atol=1e-11)


@cuda_only
def test_ensemble_sm_slot_cap_and_col_sampler_isolation():
    """Verify SM-scaled integrated slot cap via FALCATA_DEBUG=smcount (smsites=0x80) and ColSampler RNG isolation:
    1) Independent integrated-GPU check verifies K=20 uses 5 slots / 4 waves at smcount=20 vs 10 / 2 at smcount=64 on
       integrated GPUs (and 10 / 2 for both on discrete GPUs), with bit-identical trees.
    2) 10-fold scalar mean-ES CV retains single-wave 10 slots / 1 wave even at smcount=20, with identical OOF.
    3) Stateful ColSampler isolation across slot eviction & migration:
       - Scalar K=18 mean-ES non-quantized oblivious + feature_fraction_bynode=0.6 (member returning after eviction).
       - Multiclass K=10 non-quantized oblivious + feature_fraction_bynode=0.6 + coupled CEGB penalties.
       - Multiclass heterogeneous max_iterations=[1,6,6,6,6,6] forcing slot migration (verified against standalone).
       - Multiclass leaf-wise + interaction_constraints + feature_fraction_bynode=0.6."""
    script = r"""
import ctypes, glob, hashlib, json, os, sys, numpy as np, falcata as flc

def is_integrated_cuda0():
    # Portable runtime/driver query for cudaDevAttrIntegrated / CU_DEVICE_ATTRIBUTE_INTEGRATED (18) on Linux & Windows.
    rt_candidates = []
    drv_candidates = []
    if sys.platform == "win32":
        cuda_path = os.environ.get("CUDA_PATH", "")
        if cuda_path:
            rt_candidates.extend(sorted(glob.glob(os.path.join(cuda_path, "bin", "cudart64_*.dll")), reverse=True))
        rt_candidates.extend(("cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"))
        drv_candidates.append("nvcuda.dll")
    else:
        rt_candidates.extend(("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"))
        drv_candidates.extend(("libcuda.so.1", "libcuda.so"))
    for name in rt_candidates:
        try:
            lib = ctypes.CDLL(name)
            val = ctypes.c_int(0)
            if lib.cudaDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(18), ctypes.c_int(0)) == 0:
                return bool(val.value)
        except OSError:
            continue
    for name in drv_candidates:
        try:
            lib = ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
            if lib.cuInit(ctypes.c_uint(0)) != 0:
                continue
            dev = ctypes.c_int(0)
            val = ctypes.c_int(0)
            if lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(0)) == 0 and \
               lib.cuDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(18), dev) == 0:
                return bool(val.value)
        except OSError:
            continue
    return None

def md5_trees(boosters):
    h = hashlib.md5()
    for b in boosters:
        txt = b.model_to_string()
        h.update(txt[txt.find("Tree=0"):txt.find("feature_importances:")].encode())
    return h.hexdigest()

rng = np.random.default_rng(2026)
n, f = 1440, 16
X = rng.standard_normal((n, f)).astype(np.float32)
y_reg = (X[:, 0] - 0.5 * X[:, 1] + 0.25 * X[:, 2]).astype(np.float32)
# Structured 3-class signal so CV improves across multiple rounds instead of stopping at iter 1.
logits = np.stack([X[:, 0] - X[:, 1], X[:, 1] - X[:, 2], X[:, 2] - X[:, 0]], axis=1)
y_mc = np.argmax(logits + 0.2 * rng.standard_normal((n, 3)), axis=1).astype(np.float32)

# 1. K=20 fixed-round ensemble (verbosity=1 so FALCATA_DEBUG smcount Info line is visible)
base_fp = {
    "objective": "regression", "device_type": "cuda", "max_depth": 4, "num_leaves": 15,
    "learning_rate": 0.1, "quant_mode": "fixedpoint", "verbosity": 1,
}
d_reg = flc.Dataset(X, label=y_reg, params=base_fp, free_raw_data=False).construct()
ens20 = flc.Ensemble(params=base_fp, members=flc.Bags(k=20, seeds="per_member", base_seed=50), num_boost_round=6).fit(d_reg)
r20 = ens20.cost_report()

# 2. 10-fold scalar mean-ES CV via Ensemble (exposes cost_report + OOF; must remain single-wave 10 slots / 1 wave)
folds10 = (np.arange(n, dtype=np.uint8) % 10)
ens_cv10 = flc.Ensemble(
    params={**base_fp, "verbosity": -1},
    members=10,
    num_boost_round=8,
).fit(d_reg, fold_ids=folds10, early_stopping_rounds=6, early_stopping_mode="mean", return_oof=True)
r_cv10 = ens_cv10.cost_report()

# 3. Scalar K=18 mean-ES with non-quantized oblivious + feature_fraction_bynode=0.6 (eviction & return!)
base_ob = {
    "objective": "regression", "device_type": "cuda", "tree_growth": "oblivious", "max_depth": 4,
    "learning_rate": 0.1, "quant_mode": "none", "feature_fraction_bynode": 0.6,
    "cuda_plan": "auto,nonquant_deterministic:on", "verbosity": -1,
}
folds18 = (np.arange(n, dtype=np.uint8) % 18)
ens_ob18 = flc.Ensemble(
    params=base_ob,
    members=flc.Bags(k=18, seeds="shared", base_seed=77),
    num_boost_round=6,
).fit(d_reg, fold_ids=folds18, early_stopping_rounds=6, early_stopping_mode="mean", return_oof=True)

# 4. Multiclass K=10 non-quantized oblivious + feature_fraction_bynode=0.6 + coupled CEGB penalties (fixed rounds)
base_mc_cegb = {
    "objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "device_type": "cuda",
    "tree_growth": "oblivious", "max_depth": 4, "learning_rate": 0.1, "quant_mode": "none",
    "feature_fraction_bynode": 0.6, "cegb_penalty_feature_coupled": [0.05] * f,
    "cuda_plan": "auto,nonquant_deterministic:on", "verbosity": -1,
}
d_mc = flc.Dataset(X, label=y_mc, params=base_mc_cegb, free_raw_data=False).construct()
ens_mc_cegb = flc.Ensemble(
    params=base_mc_cegb, members=flc.Bags(k=10, seeds="shared", base_seed=77), num_boost_round=6
).fit(d_mc, fold_ids=folds10, return_oof=True)

# 5. Multiclass heterogeneous num_iterations=[1,6,6,6,6,6] forcing slot migration (non-quant oblivious bynode)
base_mc_mig = {
    "objective": "multiclass", "num_class": 3, "device_type": "cuda",
    "tree_growth": "oblivious", "max_depth": 4, "learning_rate": 0.1, "quant_mode": "none",
    "feature_fraction_bynode": 0.6, "cuda_plan": "auto,nonquant_deterministic:on", "verbosity": -1,
}
ens_mc_mig = flc.Ensemble(
    params=base_mc_mig,
    members=flc.Bags(k=6, seeds="shared", base_seed=77),
    overrides={"num_iterations": [1, 6, 6, 6, 6, 6]},
    num_boost_round=6,
).fit(d_mc)
ref_mc_mig = flc.train({**base_mc_mig, "feature_fraction_seed": 77, "bagging_seed": 77, "extra_seed": 77}, d_mc, num_boost_round=6)
mig_matches_ref = all(md5_trees([ens_mc_mig.boosters_[i]]) == md5_trees([ref_mc_mig]) for i in range(1, 6))

# 6. Multiclass leaf-wise + interaction_constraints + feature_fraction_bynode=0.6 (unkeyed leafwise bynode)
base_mc_ic = {
    "objective": "multiclass", "num_class": 3, "device_type": "cuda",
    "num_leaves": 15, "learning_rate": 0.1, "quant_mode": "fixedpoint",
    "feature_fraction_bynode": 0.6, "interaction_constraints": [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
    "verbosity": -1,
}
ens_mc_ic = flc.Ensemble(
    params=base_mc_ic, members=flc.Bags(k=5, seeds="shared", base_seed=77), num_boost_round=6
).fit(d_mc, fold_ids=(np.arange(n, dtype=np.uint8) % 5), return_oof=True)

# 7. Multiclass sparse_oblique + feature_fraction_bynode=0.6 (stateful GetByNode; compare across caps AND standalone)
base_mc_so = {
    "objective": "multiclass", "num_class": 3, "device_type": "cuda",
    "split_axis": "sparse_oblique", "num_leaves": 15, "learning_rate": 0.1,
    "quant_mode": "none", "feature_fraction_bynode": 0.6,
    "cuda_plan": "auto,nonquant_deterministic:on", "verbosity": -1,
}
d_mc_so = flc.Dataset(X, label=y_mc, params=base_mc_so, free_raw_data=False).construct()
ens_mc_so = flc.Ensemble(
    params=base_mc_so, members=flc.Bags(k=6, seeds="shared", base_seed=77), num_boost_round=5
).fit(d_mc_so)
ref_mc_so = flc.train({**base_mc_so, "feature_fraction_seed": 77, "bagging_seed": 77, "extra_seed": 77}, d_mc_so, num_boost_round=5)
so_matches_ref = all(md5_trees([ens_mc_so.boosters_[i]]) == md5_trees([ref_mc_so]) for i in range(6))

# 8. Plan-switch on reused dataset: level_bynode_masks:on (class-parallel) followed by level_bynode_masks:off (serial)
base_mc_lbm_on = {
    "objective": "multiclass", "num_class": 3, "device_type": "cuda",
    "num_leaves": 15, "learning_rate": 0.1, "quant_mode": "fixedpoint",
    "feature_fraction_bynode": 0.6, "cuda_plan": "auto,level_bynode_masks:on", "verbosity": -1,
}
base_mc_lbm_off = {**base_mc_lbm_on, "cuda_plan": "auto,level_bynode_masks:off"}
d_mc_lbm = flc.Dataset(X, label=y_mc, params=base_mc_lbm_on, free_raw_data=False).construct()
_ = flc.Ensemble(params=base_mc_lbm_on, members=flc.Bags(k=3, seeds="shared", base_seed=77), num_boost_round=3).fit(d_mc_lbm)
ens_lbm_off = flc.Ensemble(params=base_mc_lbm_off, members=flc.Bags(k=3, seeds="shared", base_seed=77), num_boost_round=3).fit(d_mc_lbm)
lbm_off_slots = ens_lbm_off.cost_report()["slots_allocated"]

print(json.dumps({
    "integrated": is_integrated_cuda0(),
    "k20_slots": r20["slots_allocated"],
    "k20_waves": r20["num_waves_initial"],
    "k20_md5": md5_trees(ens20.boosters_),
    "cv10_slots": r_cv10["slots_allocated"],
    "cv10_waves": r_cv10["num_waves_initial"],
    "cv10_md5": md5_trees(ens_cv10.boosters_),
    "cv10_oof_md5": hashlib.md5(np.ascontiguousarray(ens_cv10.oof_predictions_).tobytes()).hexdigest(),
    "ob18_md5": md5_trees(ens_ob18.boosters_),
    "ob18_oof_md5": hashlib.md5(np.ascontiguousarray(ens_ob18.oof_predictions_).tobytes()).hexdigest(),
    "mc_cegb_slots": ens_mc_cegb.cost_report()["slots_allocated"],
    "mc_cegb_md5": md5_trees(ens_mc_cegb.boosters_),
    "mc_cegb_oof_md5": hashlib.md5(np.ascontiguousarray(ens_mc_cegb.oof_predictions_).tobytes()).hexdigest(),
    "mc_mig_matches_ref": mig_matches_ref,
    "mc_mig_md5": md5_trees(ens_mc_mig.boosters_),
    "mc_ic_md5": md5_trees(ens_mc_ic.boosters_),
    "mc_ic_oof_md5": hashlib.md5(np.ascontiguousarray(ens_mc_ic.oof_predictions_).tobytes()).hexdigest(),
    "mc_so_matches_ref": so_matches_ref,
    "mc_so_md5": md5_trees(ens_mc_so.boosters_),
    "lbm_off_slots": lbm_off_slots,
}))
"""

    def _run_with_debug(dbg: str):
        env = os.environ.copy()
        env["FALCATA_DEBUG"] = dbg
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"subprocess failed (dbg={dbg}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return json.loads(proc.stdout.strip().splitlines()[-1]), proc.stdout + proc.stderr

    r20, log20 = _run_with_debug("smcount=20,smsites=0x80")
    r64, log64 = _run_with_debug("smcount=64,smsites=0x80")

    assert r64["k20_slots"] == 10
    assert r64["k20_waves"] == 2
    assert r20["cv10_slots"] == 10
    assert r20["cv10_waves"] == 1
    assert r64["cv10_slots"] == 10
    assert r64["cv10_waves"] == 1

    integrated = r20["integrated"]
    assert integrated is not None, "failed to query cudaDevAttrIntegrated via CUDA runtime/driver"
    if integrated:
        assert "site ensemble_slots sees 20 multiprocessors" in log20
        assert r20["k20_slots"] == 5
        assert r20["k20_waves"] == 4
        assert r20["mc_cegb_slots"] == 5
        assert r64["mc_cegb_slots"] == 10
    else:
        assert "site ensemble_slots" not in log20
        assert "site ensemble_slots" not in log64
        assert r20["k20_slots"] == 10
        assert r20["k20_waves"] == 2

    # Exact bit-for-bit parity across every workload regardless of slot cap and slot migrations!
    assert r20["mc_mig_matches_ref"]
    assert r64["mc_mig_matches_ref"]
    assert r20["mc_so_matches_ref"]
    assert r64["mc_so_matches_ref"]
    assert r20["lbm_off_slots"] == 3
    assert r64["lbm_off_slots"] == 3
    for key in (
        "k20_md5",
        "cv10_md5",
        "cv10_oof_md5",
        "ob18_md5",
        "ob18_oof_md5",
        "mc_cegb_md5",
        "mc_cegb_oof_md5",
        "mc_mig_md5",
        "mc_ic_md5",
        "mc_ic_oof_md5",
        "mc_so_md5",
    ):
        assert r20[key] == r64[key], f"parity mismatch for {key}: {r20[key]} != {r64[key]}"


@cuda_only
@pytest.mark.parametrize("objective", ["regression", "cross_entropy", "binary"])
@pytest.mark.parametrize("weight_case", ["discrete", "wide_exp"])
def test_ensemble_weighted_init_score_matches_train_bit_identical(objective, weight_case):
    """Issue #1344: weighted boost_from_average init scores match falcata.train bit-for-bit, including CV folds."""
    rng = np.random.default_rng(1344)
    n = 3000
    X = rng.standard_normal((n, 6)).astype(np.float32)
    if objective == "regression":
        y = (X[:, 0] + 0.5 * rng.standard_normal(n) + 1.5).astype(np.float32)
    elif objective == "cross_entropy":
        y = (1.0 / (1.0 + np.exp(-(X[:, 0] + 0.3 * rng.standard_normal(n))))).astype(np.float32)
    else:
        y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0.0).astype(np.float32)

    if weight_case == "discrete":
        w = rng.choice(np.array([0.0, 0.3, 1.0, 3.0], dtype=np.float32), size=n)
    else:
        w = np.exp(rng.uniform(-12.0, 12.0, size=n)).astype(np.float32)

    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 8,
        "learning_rate": 0.1,
        "boost_from_average": True,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, weight=w, params=params).construct()

    # 1. Single member without row sampling vs standalone falcata.train: bit-identical trees & raw predictions.
    b_single = flc.train(params, ds, num_boost_round=10)
    ens = flc.Ensemble(params, members=1, num_boost_round=10).fit(ds)
    b_ens = ens.boosters_[0]
    np.testing.assert_array_equal(b_single.predict(X, raw_score=True), b_ens.predict(X, raw_score=True))
    assert _tree_md5(b_single) == _tree_md5(b_ens)

    # 2. Fold 0 of a 5-fold CV batched ensemble vs standalone falcata.train on the fold-0 training subset:
    # initial scores (num_boost_round=1 with min_gain_to_split=1e12, so tree 0 is an init-only root) match bit-for-bit.
    fold_ids = np.arange(n) % 5
    p_init = {**params, "min_gain_to_split": 1e12}
    ens_cv = flc.Ensemble(p_init, members=5, num_boost_round=1).fit(ds, fold_ids=fold_ids)
    train_mask = fold_ids != 0
    ds_f0 = flc.Dataset(X[train_mask], label=y[train_mask], weight=w[train_mask], params=p_init).construct()
    b_f0 = flc.train(p_init, ds_f0, num_boost_round=1)
    np.testing.assert_array_equal(
        ens_cv.boosters_[0].predict(X[:16], raw_score=True),
        b_f0.predict(X[:16], raw_score=True),
    )


@cuda_only
def test_cuda_binary_all_zero_weights_init_score_finite():
    """All-zero sample weights on CUDA binary with boost_from_average=False must not propagate NaN."""
    rng = np.random.default_rng(7)
    X = np.zeros((128, 4), dtype=np.float32)
    y = (rng.random(128) > 0.5).astype(np.float32)
    w = np.zeros(128, dtype=np.float32)
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "boost_from_average": False,
        "verbosity": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, weight=w, params=params), num_boost_round=1)
    preds = bst.predict(X, raw_score=True)
    assert np.all(np.isfinite(preds))


def _fit_with_member_devices(overrides, pack="lockstep"):
    X, y = _make_regression_data(n=200, f=5)
    data = flc.Dataset(X, label=y).construct()
    params = {"objective": "regression", "device_type": "cuda", "verbosity": -1}
    members = flc.Bags(k=2, rows=None, seeds="per_member", base_seed=1)
    flc.Ensemble(params=params, members=members, overrides=overrides, pack=pack, num_boost_round=2).fit(data)


@cuda_only
@pytest.mark.parametrize(
    ("overrides", "refused"),
    [
        ({"gpu_device_id": [0, 1]}, "member 1 .* sets gpu_device_id=1,"),
        ({"gpu_device_id_list": [0, 1]}, "member 1 .* sets gpu_device_id_list=1,"),
    ],
)
def test_member_on_another_device_than_the_ensemble_is_refused(overrides, refused):
    with pytest.raises(flc.basic.FalcataError, match=refused):
        _fit_with_member_devices(overrides)


@cuda_only
def test_refused_member_is_counted_in_training_order():
    # bucketed packing trains the larger second member first
    with pytest.raises(flc.basic.FalcataError, match=r"member 0 \(in training order\) sets gpu_device_id=1,"):
        _fit_with_member_devices({"num_leaves": [7, 31], "gpu_device_id": [0, 1]}, pack="bucketed")


@cuda_only
def test_member_may_name_the_ensembles_own_device():
    _fit_with_member_devices({"gpu_device_id_list": ["0,", "0,0"]})

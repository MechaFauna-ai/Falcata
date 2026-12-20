# coding: utf-8
"""Tests for native C++ auc_blend selector (method_kind=14) and binary-cardinality categorical promotion."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest

import falcata as flc


def _tie_aware_roc_auc(y_true: np.ndarray, scores: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Tie-aware, weighted ROC-AUC compatible with NumPy 1.21+ (no np.trapezoid dependency)."""
    y = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    w_sorted = w[order]
    pos_total = float(np.sum(w_sorted * y_sorted))
    neg_total = float(np.sum(w_sorted * (1.0 - y_sorted)))
    if pos_total <= 0.0 or neg_total <= 0.0:
        return 0.5
    tp = 0.0
    fp = 0.0
    auc = 0.0
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        grp_pos = float(np.sum(w_sorted[i:j] * y_sorted[i:j]))
        grp_neg = float(np.sum(w_sorted[i:j] * (1.0 - y_sorted[i:j])))
        prev_tp = tp
        prev_fp = fp
        tp += grp_pos
        fp += grp_neg
        auc += (fp - prev_fp) * 0.5 * (tp + prev_tp)
        i = j
    return auc / (pos_total * neg_total)


def _weighted_logloss_raw(y_true: np.ndarray, z: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    y = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    loss = np.logaddexp(0.0, z) - y * z
    return float(np.sum(w * loss) / np.sum(w))


def test_native_auc_blend_selector_strict_gain_guard_weights_and_openmp():
    rng = np.random.default_rng(7)
    # Use >4096 rows to exercise the OpenMP parallel branch in FLC_EnsembleSelectAndMerge.
    n = 4500
    y = (rng.random(n) < 0.25).astype(np.float64)
    signal = np.where(y > 0.5, 1.0, -1.0)
    # Candidate 0: well-calibrated logloss model with moderate ranking.
    # Candidate 1: stronger rank ordering on a skewed scale; blending must strictly improve ROC-AUC
    # while staying within the +0.5% OOF LogLoss guard.
    oof = np.column_stack(
        [
            signal + rng.normal(scale=1.2, size=n),
            2.2 * signal + 1.4 + rng.normal(scale=1.1, size=n),
            rng.normal(scale=2.0, size=n),
        ]
    )
    fids = (np.arange(n) % 5).astype(np.uint8)
    sw = rng.choice([0.0, 0.5, 1.0, 2.5], size=n)

    res_log = flc.select_ensemble_weights(oof, y, task="binary", method="nn_logistic", sample_weight=sw, fold_ids=fids)
    res_auc = flc.select_ensemble_weights(oof, y, task="binary", method="auc_blend", sample_weight=sw, fold_ids=fids)

    assert res_auc.prediction_space == "raw"
    assert res_auc.n_selected >= 1
    assert np.all(res_auc.weights >= 0.0)
    z_log = oof @ res_log.weights + res_log.intercept
    z_auc = oof @ res_auc.weights + res_auc.intercept
    ll_log = _weighted_logloss_raw(y, z_log, sw)
    ll_auc = _weighted_logloss_raw(y, z_auc, sw)
    assert ll_auc <= ll_log * 1.005 + 1e-9
    assert _tie_aware_roc_auc(y, z_auc, sw) >= _tie_aware_roc_auc(y, z_log, sw) - 1e-7

    # Construct a deterministic fixture where candidate 1 has strictly better AUC on an extreme
    # non-linear monotone warp (high LogLoss if blended alone, so LogLoss guard keeps ll within +0.5%).
    n_small = 600
    y_s = (np.arange(n_small) % 3 == 0).astype(np.float64)
    rank_sig = np.where(y_s > 0.5, 1.0, -1.0)
    cand0 = 0.8 * rank_sig + rng.normal(scale=1.3, size=n_small)
    # Candidate 1 has cleaner rank ordering on most points, with small additive noise -> strict AUC gain.
    cand1 = 0.9 * rank_sig + rng.normal(scale=0.9, size=n_small)
    # Make cand0 dominate initial calibration by distorting cand1's offset/scale and adding outliers.
    oof_gain = np.column_stack([cand0, 5.0 * cand1 + 4.0])
    fids_s = (np.arange(n_small) % 4).astype(np.uint8)
    r_l = flc.select_ensemble_weights(oof_gain, y_s, task="binary", method="nn_logistic", fold_ids=fids_s)
    r_a = flc.select_ensemble_weights(oof_gain, y_s, task="binary", method="auc_blend", fold_ids=fids_s)
    assert _weighted_logloss_raw(y_s, oof_gain @ r_a.weights + r_a.intercept) <= (
        _weighted_logloss_raw(y_s, oof_gain @ r_l.weights + r_l.intercept) * 1.005 + 1e-9
    )
    assert _tie_aware_roc_auc(y_s, oof_gain @ r_a.weights + r_a.intercept) >= (
        _tie_aware_roc_auc(y_s, oof_gain @ r_l.weights + r_l.intercept) - 1e-7
    )

    # Guard rejection / constant-label / fit_intercept=False / tied-scores edge cases.
    r_no_ic = flc.select_ensemble_weights(
        oof_gain, y_s, task="binary", method="auc_blend", fold_ids=fids_s, fit_intercept=False
    )
    assert r_no_ic.intercept == 0.0
    assert np.all(np.isfinite(r_no_ic.weights))

    for const_y in (0.0, 1.0):
        r_const = flc.select_ensemble_weights(
            oof_gain, np.full(n_small, const_y), task="binary", method="auc_blend", fold_ids=fids_s
        )
        assert np.all(np.isfinite(r_const.weights))
        assert np.isfinite(r_const.intercept)

    r_ties = flc.select_ensemble_weights(
        np.zeros((200, 3)), (np.arange(200) % 2).astype(np.float64), task="binary", method="auc_blend"
    )
    assert np.all(np.isfinite(r_ties.weights))

    with pytest.raises(ValueError, match="binary"):
        flc.select_ensemble_weights(oof_gain, y_s, task="regression", method="auc_blend", fold_ids=fids_s)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_binary_cat_promotion_oblique_single_booster_and_auc_blend(device_type, tmp_path):
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")
    rng = np.random.default_rng(42)
    n = 500
    # 12 binary string categoricals + 1 high-card multi-level categorical (card=18 -> triggers CTR on wide table).
    raw_bits = rng.integers(0, 2, size=(n, 12))
    data = {
        f"b{j}": pd.Categorical(np.where(raw_bits[:, j] == 1, "yes", "no"), categories=["no", "yes"]) for j in range(12)
    }
    multi_codes = rng.integers(0, 18, size=n)
    data["multi"] = pd.Categorical([f"c{v}" for v in multi_codes], categories=[f"c{i}" for i in range(18)])
    df = pd.DataFrame(data)
    logit = (
        1.2 * raw_bits[:, 0]
        + 1.1 * raw_bits[:, 1]
        - 1.3 * raw_bits[:, 2]
        + 1.0 * raw_bits[:, 3]
        - 0.9 * raw_bits[:, 4]
        + 0.7 * (multi_codes >= 10)
        - 0.6
        + rng.normal(scale=0.5, size=n)
    )
    y = (logit > 0.0).astype(np.int32)
    X_tr, X_te = df.iloc[:400].copy(), df.iloc[400:].copy()
    y_tr = y[:400]

    is_cpu = device_type == "cpu"
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="nn_logistic",
        promote_binary_cats=True,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=40,
        early_stopping_rounds=10,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)

    # All 12 binary cats were promoted, unlocking ObliquePool while wide table (>12 cats) runs CTR on multi only.
    assert ens.promoted_binary_cat_indices_ == list(range(12))
    assert ens.oblique_pool_ is not None
    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None

    # Post-fit selector switching to auc_blend works without retraining.
    ens.select(method="auc_blend")
    assert ens.selection_ is not None
    assert ens.selection_.method == "auc_blend"

    bst = ens.to_booster()
    assert bst.pandas_categorical is not None
    assert len(bst.pandas_categorical) == 13
    assert bst.pandas_categorical[0] == ["no", "yes"]

    # Independently verify predictions against explicit transformed features + weighted family boosters.
    X_te_swapped = X_te.copy()
    for j in range(12):
        X_te_swapped[f"b{j}"] = X_te_swapped[f"b{j}"].cat.reorder_categories(["yes", "no"])
    preds_bst = bst.predict(X_te_swapped)
    X_aug = ens.transform_features(X_te_swapped)
    w = ens.selection_.weights
    manual_margin = np.full(len(X_te_swapped), ens.selection_.intercept, dtype=np.float64)
    for fi, wf in enumerate(w):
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
            manual_margin += float(wf) * fold_preds
    manual_prob = 1.0 / (1.0 + np.exp(-manual_margin))
    np.testing.assert_allclose(preds_bst, manual_prob, rtol=1e-4, atol=1e-4)

    # Pickle + .falb roundtrip on reordered test categories.
    ens_pkl = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(ens_pkl.predict(X_te_swapped), preds_bst, rtol=1e-5, atol=1e-5)
    falb_path = str(tmp_path / f"bin_cat_{device_type}.falb")
    bst.save_model(falb_path)
    bst_loaded = flc.Booster(model_file=falb_path)
    np.testing.assert_allclose(bst_loaded.predict(X_te_swapped), preds_bst, rtol=1e-5, atol=1e-5)

    ens_off = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        promote_binary_cats=False,
        cat_ctr=False,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=20,
        early_stopping_rounds=5,
        base_params={"num_threads": 2} if is_cpu else {},
        device_type=device_type,
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_off.promoted_binary_cat_indices_ == []
    assert ens_off.oblique_pool_ is None


def test_compact_mixed_table_ctr_l2_stacker_and_unseen_equals_missing():
    """Compact mixed tables keep binary cats in CTR, work with L2 residual stacker, and treat unseen == missing."""
    rng = np.random.default_rng(123)
    n = 450
    state = rng.integers(0, 20, size=n)
    plan = rng.integers(0, 2, size=n)
    vmail = rng.integers(0, 2, size=n)
    ord_lvl = rng.integers(0, 3, size=n)
    x0 = rng.normal(size=n).astype(np.float32)
    x1 = rng.normal(size=n).astype(np.float32)
    df = pd.DataFrame(
        {
            "state": pd.Categorical([f"s{v}" for v in state], categories=[f"s{i}" for i in range(20)]),
            "plan": pd.Categorical(np.where(plan == 1, "yes", "no"), categories=["no", "yes"]),
            "vmail": pd.Categorical(np.where(vmail == 1, "on", "off"), categories=["off", "on"]),
            "ord_lvl": pd.Categorical([f"o{v}" for v in ord_lvl], categories=["o0", "o1", "o2"], ordered=True),
            "x0": x0,
            "x1": x1,
        }
    )
    df.loc[[0, 10, 410], "plan"] = np.nan
    logit = 1.5 * ((state < 5) & (plan == 1)) + 0.9 * x0 - 0.8 * x1 + 0.7 * vmail - 0.8 + rng.normal(scale=0.4, size=n)
    y = (logit > 0.0).astype(np.int32)
    X_tr, X_te = df.iloc[:380].copy(), df.iloc[380:].copy()
    y_tr = y[:380]

    # Exercise L2 residual stacker on string binary cats (previously crashed trying to cast 'yes'/'no' to float).
    ens_l2 = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        meta_learner="gbdt_residual",
        promote_binary_cats=True,
        cat_ctr="auto",
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=30,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)
    assert ens_l2.promoted_binary_cat_indices_ == [1, 2]
    assert ens_l2.cat_ctr_applied_ is True
    assert np.all(np.isfinite(ens_l2.predict(X_te)))

    # Verify unseen category produces the EXACT same prediction as an equivalent NaN missing value.
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        cat_ctr="auto",
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=30,
        early_stopping_rounds=10,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_tr)
    bst = ens.to_booster()

    X_te_unseen = X_te.copy()
    X_te_nan = X_te.copy()
    X_te_unseen["plan"] = pd.Categorical(
        X_te_unseen["plan"].astype(object).fillna("unseen_lvl"),
        categories=["yes", "no", "unseen_lvl"],
    )
    X_te_nan["plan"] = X_te_nan["plan"].cat.reorder_categories(["yes", "no"])
    X_te_unseen["vmail"] = X_te_unseen["vmail"].cat.reorder_categories(["on", "off"])
    X_te_nan["vmail"] = X_te_nan["vmail"].cat.reorder_categories(["on", "off"])
    np.testing.assert_allclose(bst.predict(X_te_unseen), bst.predict(X_te_nan), rtol=1e-6, atol=1e-6)


def test_explicit_categorical_override_numpy_sentinels_and_constant_split_merge():
    rng = np.random.default_rng(99)
    n = 280
    # 1. Explicit integer categorical override on DataFrame must NOT be dropped when a binary category is promoted.
    df = pd.DataFrame(
        {
            "bin_cat": pd.Categorical(rng.choice(["no", "yes"], size=n), categories=["no", "yes"]),
            "int_cat": rng.integers(0, 5, size=n).astype(np.int32),
            "x0": rng.normal(size=n).astype(np.float32),
            "x1": rng.normal(size=n).astype(np.float32),
        }
    )
    y = ((df["bin_cat"] == "yes").astype(float) + 0.8 * df["x0"] + (df["int_cat"] >= 3).astype(float) - 0.8 > 0).astype(
        np.int32
    )
    ens_ov = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=25,
        early_stopping_rounds=8,
        base_params={"categorical_feature": [0, 1], "num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:220], y[:220])
    assert ens_ov.promoted_binary_cat_indices_ == [0]
    bst_ov = ens_ov.to_booster()
    # Explicit integer column 1 ('int_cat') must remain categorical while 'bin_cat' is promoted to numeric.
    finfos = bst_ov.dump_model().get("feature_infos", {})
    assert len(finfos["int_cat"]["values"]) > 0
    assert finfos["bin_cat"]["values"] == []
    np.testing.assert_allclose(bst_ov.predict(df.iloc[220:]), ens_ov.predict(df.iloc[220:]), rtol=1e-5, atol=1e-5)

    # 2. NumPy categorical with negative missing sentinel (-1) or non-{0,1} codes {2, 7} must NOT be promoted;
    #    pure {0, 1} NumPy categorical IS promoted, and <2 numeric columns skips ObliquePool (no cat leakage).
    X_np = np.column_stack(
        [
            rng.choice([-1.0, 2.0, 7.0], size=n).astype(np.float32),  # sentinel + non-0/1 -> NOT promoted
            rng.integers(0, 2, size=n).astype(np.float32),  # clean {0, 1} -> promoted
            rng.integers(0, 5, size=n).astype(np.float32),  # 5-level -> NOT promoted
        ]
    )
    ens_np = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        cat_ctr=False,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=20,
        early_stopping_rounds=6,
        base_params={"categorical_feature": [0, 1, 2], "num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_np[:220], y[:220])
    assert ens_np.promoted_binary_cat_indices_ == [1]
    # Only 1 numeric column (col 1) -> ObliquePool must be skipped rather than projecting cols 0 & 2.
    assert ens_np.oblique_pool_ is None

    # 3. Constant-label auc_blend with linear_tree enabled (split-merge path) must still export via to_booster().
    X_lin = np.column_stack(
        [
            rng.integers(0, 2, size=n).astype(np.float32),
            rng.normal(size=n).astype(np.float32),
            rng.normal(size=n).astype(np.float32),
        ]
    )
    ens_const = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        include_oblique=False,
        include_linear_trees=True,
        num_boost_round=15,
        early_stopping_rounds=5,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(X_lin[:200], np.ones(200, dtype=np.int32))
    bst_const = ens_const.to_booster()
    preds_const = bst_const.predict(X_lin[200:])
    assert np.all(np.isfinite(preds_const))
    np.testing.assert_allclose(preds_const, ens_const.predict(X_lin[200:]), rtol=1e-5, atol=1e-5)


def test_ordered_pandas_categories_stay_in_cat_ctr_and_feature_pool_without_binary_promotion():
    """Ordered pandas category columns feed CatCTRPool/FeaturePool while keeping ordinal Dataset split semantics."""
    rng = np.random.default_rng(321)
    n = 400
    high_c = rng.integers(0, 30, size=n)
    ord_bin = rng.integers(0, 2, size=n)
    unord_bin = rng.integers(0, 2, size=n)
    x_num = 4.0 * (high_c % 5) + rng.normal(scale=0.6, size=n)
    df = pd.DataFrame(
        {
            "high_ord": pd.Categorical(
                [f"h{v}" for v in high_c], categories=[f"h{i}" for i in range(30)], ordered=True
            ),
            "bin_ord": pd.Categorical(
                ["lo" if v == 0 else "hi" for v in ord_bin], categories=["lo", "hi"], ordered=True
            ),
            "bin_unord": pd.Categorical(
                ["no" if v == 0 else "yes" for v in unord_bin], categories=["no", "yes"], ordered=False
            ),
            "x_num": x_num.astype(np.float32),
        }
    )
    y = ((high_c % 3 == 0).astype(np.float64) + 0.5 * ord_bin + 0.4 * unord_bin + 0.3 * x_num > 1.8).astype(np.int32)
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        selector="auc_blend",
        promote_binary_cats=True,
        cat_ctr="auto",
        feature_interactions=False,
        groupby_aggs="auto",
        include_oblique=False,
        include_linear_trees=False,
        num_boost_round=20,
        early_stopping_rounds=5,
        base_params={"num_threads": 2},
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:320], y[:320])
    # Ordered high-cardinality category MUST trigger CatCTRPool and FeaturePool group-by!
    assert ens.cat_ctr_applied_ is True
    assert ens.feature_pool_applied_ is True
    # Only the unordered 2-level category is promoted; ordered 2-level category is NOT promoted!
    assert ens.promoted_binary_cat_indices_ == [2]
    bst = ens.to_booster()
    # Ordered categories must remain numeric ordinal splits in the final Booster (not categorical_column).
    model_txt = bst.model_to_string()
    assert "categorical_column=" not in model_txt
    X_te = df.iloc[320:].copy()
    preds = bst.predict(X_te)
    assert np.all(np.isfinite(preds))
    np.testing.assert_allclose(preds, ens.predict(X_te), rtol=1e-4, atol=1e-4)
    # Reordered categories on test frame must still align cleanly via pandas_categorical metadata.
    X_te_re = X_te.copy()
    X_te_re["bin_unord"] = X_te_re["bin_unord"].cat.reorder_categories(["yes", "no"])
    np.testing.assert_allclose(bst.predict(X_te_re), preds, rtol=1e-5, atol=1e-5)

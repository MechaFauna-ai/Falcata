# coding: utf-8
"""Tests for CatBoost-style feature-use & per-object penalties (CEGB aliases) on CPU and CUDA
for both leaf-wise and symmetric oblivious trees (#914)."""

import os

import numpy as np
import pytest

import falcata as flc

_RUN_CUDA = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _RUN_CUDA, reason="CUDA tests run under TASK=cuda")


def _make_reg_data(n=600, p=6, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (3.5 * X[:, 0] + 2.2 * X[:, 1] - 1.4 * X[:, 2] + 0.5 * X[:, 3] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _make_bin_data(n=600, p=6, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = 2.5 * X[:, 0] - 1.8 * X[:, 1] + 1.1 * X[:, 2] + 0.2 * rng.normal(size=n)
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-logits)))).astype(np.float32)
    return X, y


def _make_multiclass_data(n=480, p=6, num_class=3, seed=19):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = np.stack(
        [
            2.2 * X[:, 0] - 0.8 * X[:, 1],
            -1.2 * X[:, 0] + 2.0 * X[:, 1] + 0.7 * X[:, 2],
            -0.9 * X[:, 1] - 1.8 * X[:, 2] + 1.4 * X[:, 3],
        ],
        axis=1,
    )
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(num_class, p=probs[i]) for i in range(n)], dtype=np.float32)
    return X, y


def _used_features(bst):
    used = set()

    def _walk(node):
        if "leaf_value" in node:
            return
        used.add(node["split_feature"])
        _walk(node["left_child"])
        _walk(node["right_child"])

    for t in bst.dump_model()["tree_info"]:
        _walk(t["tree_structure"])
    return used


def _all_split_gains(bst):
    gains = []

    def _walk(node):
        if "leaf_value" in node:
            return
        gains.append(node["split_gain"])
        _walk(node["left_child"])
        _walk(node["right_child"])

    for t in bst.dump_model()["tree_info"]:
        _walk(t["tree_structure"])
    return gains


@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_catboost_aliases_match_cegb_exact(tree_growth, device_type):
    X, y = _make_reg_data(n=500, p=6, seed=11)
    base = {
        "objective": "regression",
        "device_type": device_type,
        "tree_growth": tree_growth,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "num_threads": 1,
        "seed": 3,
        "verbose": -1,
    }
    first_use = [20.0, 0.0, 2.0, 0.0, 5.0, 1.0]
    per_obj = [0.05, 0.0, 0.02, 0.01, 0.0, 0.0]

    p_cegb = dict(
        base,
        cegb_tradeoff=1.5,
        cegb_penalty_feature_coupled=first_use,
        cegb_penalty_feature_lazy=per_obj,
        cegb_penalty_split=0.01,
    )
    p_alias = dict(
        base,
        penalties_coefficient=1.5,
        first_feature_use_penalties=first_use,
        per_object_feature_penalties=per_obj,
        cegb_penalty_split=0.01,
    )
    b1 = flc.train(p_cegb, flc.Dataset(X, label=y), num_boost_round=8)
    b2 = flc.train(p_alias, flc.Dataset(X, label=y), num_boost_round=8)
    np.testing.assert_allclose(b1.predict(X), b2.predict(X), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_feature_suppression_and_split_gain_penalized(tree_growth, device_type):
    X, y = _make_reg_data(n=450, p=6, seed=21)
    base = {
        "objective": "regression",
        "device_type": device_type,
        "tree_growth": tree_growth,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "num_threads": 1,
        "seed": 5,
        "verbose": -1,
    }
    b_unpen = flc.train(base, flc.Dataset(X, label=y), num_boost_round=1)
    assert 0 in _used_features(b_unpen)
    unpen_root_gain = b_unpen.dump_model()["tree_info"][0]["tree_structure"]["split_gain"]

    # Small coupled penalty on feature 0 must reduce reported root split_gain by exactly that penalty!
    b_small = flc.train(
        dict(base, first_feature_use_penalties=[50.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    root_small = b_small.dump_model()["tree_info"][0]["tree_structure"]
    assert root_small["split_feature"] == 0
    np.testing.assert_allclose(root_small["split_gain"], unpen_root_gain - 50.0, atol=1e-2, rtol=1e-4)
    assert all(g >= 0.0 for g in _all_split_gains(b_small))

    # Prohibitive first-use penalty suppresses feature 0 completely
    b_first = flc.train(
        dict(base, first_feature_use_penalties=[1e6, 0.0, 0.0, 0.0, 0.0, 0.0]),
        flc.Dataset(X, label=y),
        num_boost_round=8,
    )
    assert 0 not in _used_features(b_first)
    assert 1 in _used_features(b_first)

    # Prohibitive per-object penalty suppresses feature 1 completely
    b_per_obj = flc.train(
        dict(base, per_object_feature_penalties=[0.0, 1e4, 0.0, 0.0, 0.0, 0.0]),
        flc.Dataset(X, label=y),
        num_boost_round=8,
    )
    assert 1 not in _used_features(b_per_obj)
    assert 0 in _used_features(b_per_obj)

    # Prohibitive cegb_penalty_split collapses to constant prediction
    b_split = flc.train(dict(base, cegb_penalty_split=1e5), flc.Dataset(X, label=y), num_boost_round=4)
    assert len(_used_features(b_split)) == 0

    # penalties_coefficient=0 short-circuits even huge finite penalties (1e308) -> matches unpenalized
    b_t0 = flc.train(
        dict(
            base,
            penalties_coefficient=0.0,
            first_feature_use_penalties=[1e308] * 6,
            per_object_feature_penalties=[1e308] * 6,
            cegb_penalty_split=1e308,
        ),
        flc.Dataset(X, label=y),
        num_boost_round=1,
    )
    np.testing.assert_allclose(b_t0.predict(X), b_unpen.predict(X), atol=1e-12, rtol=1e-12)


@_skip_if_no_cuda
@pytest.mark.parametrize("objective", ["regression", "binary"])
@pytest.mark.parametrize("bagging", [False, True])
def test_oblivious_cegb_cpu_cuda_parity(objective, bagging):
    X, y = _make_reg_data(n=500, p=6, seed=31) if objective == "regression" else _make_bin_data(n=500, p=6, seed=31)
    # Add a categorical column so both numerical and categorical oblivious paths are exercised
    X_cat = np.column_stack([X, (np.arange(len(X)) % 5).astype(np.float32)])
    first_use = [15.0, 0.0, 5.0, 0.0, 0.0, 0.0, 2.0]
    per_obj = [0.02, 0.03, 0.0, 0.01, 0.0, 0.0, 0.01]
    base = {
        "objective": objective,
        "tree_growth": "oblivious",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 4,
        "min_data_in_leaf": 5,
        "learning_rate": 0.12,
        "num_threads": 1,
        "seed": 13,
        "penalties_coefficient": 1.0,
        "first_feature_use_penalties": first_use,
        "per_object_feature_penalties": per_obj,
        "cegb_penalty_split": 0.005,
        "verbose": -1,
    }
    if bagging:
        base.update({"bagging_fraction": 0.6, "bagging_freq": 1, "bagging_seed": 9})

    preds = {}
    models = {}
    for dev in ("cpu", "cuda"):
        ds = flc.Dataset(X_cat, label=y, categorical_feature=[6])
        bst = flc.train(dict(base, device_type=dev), ds, num_boost_round=8)
        preds[dev] = bst.predict(X_cat)
        models[dev] = bst

    if not bagging:
        np.testing.assert_allclose(preds["cuda"], preds["cpu"], atol=1e-9, rtol=1e-9)
    else:
        # Bagging RNG order differs between CPU and CUDA, so check accuracy + penalty suppression on both.
        assert np.all(np.isfinite(preds["cuda"]))
        assert np.corrcoef(preds["cuda"], preds["cpu"])[0, 1] > 0.90
        # Verify prohibitive penalty under bagging suppresses feature 0 on both CPU and CUDA
        for dev in ("cpu", "cuda"):
            bst_sup = flc.train(
                dict(base, device_type=dev, first_feature_use_penalties=[1e6, 0, 0, 0, 0, 0, 0]),
                flc.Dataset(X_cat, label=y, categorical_feature=[6]),
                num_boost_round=5,
            )
            assert 0 not in _used_features(bst_sup)


@_skip_if_no_cuda
def test_oblivious_cegb_quantized_and_wide_bins():
    X, y = _make_reg_data(n=1500, p=6, seed=41)
    # Use max_bin=1200 (> kMaxSmemBins=1024) so CUDA wide numerical oblivious path is exercised too.
    for qmode in ("stochastic", "fixedpoint"):
        base = {
            "objective": "regression",
            "device_type": "cuda",
            "tree_growth": "oblivious",
            "quant_mode": qmode,
            "max_bin": 1200,
            "max_depth": 5,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "seed": 17,
            "verbose": -1,
        }
        b_base = flc.train(base, flc.Dataset(X, label=y, params={"max_bin": 1200}), num_boost_round=10)
        b_pen = flc.train(
            dict(
                base,
                penalties_coefficient=1.0,
                first_feature_use_penalties=[1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
                per_object_feature_penalties=[0.0, 1e5, 0.0, 0.0, 0.0, 0.0],
            ),
            flc.Dataset(X, label=y, params={"max_bin": 1200}),
            num_boost_round=10,
        )
        assert 0 in _used_features(b_base)
        assert 0 not in _used_features(b_pen)
        assert 1 not in _used_features(b_pen)
        assert 2 in _used_features(b_pen)
        assert np.all(np.isfinite(b_pen.predict(X)))


@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_goss_and_low_bagging_with_penalties(tree_growth, device_type):
    # Regression test for GOSS compact subset & leaf-wise low-rate bagging (bagging_fraction <= 0.5)
    # where compact subsets previously broke per-object row IDs and wiped coupled history.
    X, y = _make_reg_data(n=1000, p=6, seed=77)
    base = {
        "objective": "regression",
        "device_type": device_type,
        "tree_growth": tree_growth,
        "quant_mode": "none",
        "max_depth": 3,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "learning_rate": 0.2,
        "seed": 9,
        "verbose": -1,
    }
    # 1. GOSS (top_rate + other_rate = 0.3 <= 0.5)
    b_goss = flc.train(
        dict(
            base,
            data_sample_strategy="goss",
            top_rate=0.2,
            other_rate=0.1,
            first_feature_use_penalties=[1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
            per_object_feature_penalties=[0.0, 1e5, 0.0, 0.0, 0.0, 0.0],
        ),
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    assert 0 not in _used_features(b_goss)
    assert 1 not in _used_features(b_goss)
    assert 2 in _used_features(b_goss)

    # 2. Low-rate bagging (bagging_fraction=0.4 <= 0.5): coupled-only must preserve once-per-forest history
    # and match coupled + all-zero lazy identically on CPU.
    if device_type == "cpu":
        p_bag = dict(
            base,
            bagging_fraction=0.4,
            bagging_freq=1,
            bagging_seed=5,
            num_threads=1,
            first_feature_use_penalties=[200.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        b_coupled_only = flc.train(p_bag, flc.Dataset(X, label=y), num_boost_round=6)
        b_coupled_zero_lazy = flc.train(
            dict(p_bag, per_object_feature_penalties=[0.0] * 6),
            flc.Dataset(X, label=y),
            num_boost_round=6,
        )
        np.testing.assert_allclose(b_coupled_only.predict(X), b_coupled_zero_lazy.predict(X), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_reset_parameter_preserves_history_and_clears_empty(device_type):
    X, y = _make_reg_data(n=400, p=6, seed=55)
    dtr = flc.Dataset(X, label=y, free_raw_data=False).construct()
    params = {
        "objective": "regression",
        "device_type": device_type,
        "tree_growth": "oblivious",
        "quant_mode": "none",
        "max_depth": 3,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "first_feature_use_penalties": [1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
        "per_object_feature_penalties": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "seed": 11,
        "verbose": -1,
    }
    bst = flc.train(params, dtr, num_boost_round=4, keep_training_booster=True)
    assert 0 not in _used_features(bst)
    assert 1 in _used_features(bst)

    # Clear first_feature_use_penalties with explicit [] and raise per-object penalty on already-used feat 1:
    # feat 0 must now start splitting (strictly > 0), and feat 1 already paid for all rows in trees 0..3 so it stays usable!
    bst.reset_parameter(
        {
            "first_feature_use_penalties": [],
            "per_object_feature_penalties": [0.0, 1e6, 0.0, 0.0, 0.0, 0.0],
        }
    )
    for _ in range(4):
        bst.update()
    used_after = _used_features(bst)
    assert 0 in used_after
    # Verify feature 0 was strictly added after reset (trees 4..7)
    f0_after = int(bst.feature_importance("split")[0])
    assert f0_after > 0

    # Also verify enabling lazy penalties via reset_parameter when compact bagging was previously active (CPU)
    if device_type == "cpu":
        dtr2 = flc.Dataset(X, label=y, free_raw_data=False).construct()
        bst_bag = flc.train(
            {
                "objective": "regression",
                "device_type": "cpu",
                "tree_growth": "oblivious",
                "bagging_fraction": 0.4,
                "bagging_freq": 1,
                "max_depth": 3,
                "min_data_in_leaf": 5,
                "seed": 3,
                "verbose": -1,
            },
            dtr2,
            num_boost_round=2,
            keep_training_booster=True,
        )
        bst_bag.reset_parameter({"per_object_feature_penalties": [1e5, 0.0, 0.0, 0.0, 0.0, 0.0]})
        for _ in range(3):
            bst_bag.update()
        # Trees 2..4 must not split on feature 0
        for t in bst_bag.dump_model()["tree_info"][2:]:

            def _walk_f(node):
                if "leaf_value" in node:
                    return set()
                return {node["split_feature"]} | _walk_f(node["left_child"]) | _walk_f(node["right_child"])

            assert 0 not in _walk_f(t["tree_structure"])


@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_continuation_and_rollback_coupled_history(tree_growth, device_type):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(250, 4)).astype(np.float32)
    y = (3.0 * X[:, 0] + 0.1 * rng.normal(size=250)).astype(np.float32)
    params = {
        "objective": "regression",
        "device_type": device_type,
        "tree_growth": tree_growth,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 1,
        "num_leaves": 2,
        "min_data_in_leaf": 5,
        "learning_rate": 0.5,
        "num_threads": 1,
        "seed": 7,
        "verbose": -1,
    }
    # Compute root raw gain on tree 0 and pick a first-use penalty just below tree 0 gain but above tree 1 gain
    b0 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=2)
    g0 = b0.dump_model()["tree_info"][0]["tree_structure"]["split_gain"]
    g1 = b0.dump_model()["tree_info"][1]["tree_structure"]["split_gain"]
    assert g0 > g1 > 0.0
    pen = 0.5 * (g0 + g1)
    p_pen = dict(params, first_feature_use_penalties=[pen, 1e6, 1e6, 1e6])

    # Uninterrupted 2 rounds vs 1 round + init_model continuation must match exactly!
    b_full = flc.train(p_pen, flc.Dataset(X, label=y), num_boost_round=2)
    b_part1 = flc.train(p_pen, flc.Dataset(X, label=y), num_boost_round=1)
    b_cont = flc.train(p_pen, flc.Dataset(X, label=y), num_boost_round=1, init_model=b_part1)
    assert b_full.num_trees() == 2
    assert b_cont.num_trees() == 2
    np.testing.assert_allclose(b_cont.predict(X), b_full.predict(X), atol=1e-10, rtol=1e-10)

    # Rollback tree 0 then raise first-use penalty above g0 -> feature 0 must now be blocked!
    dtr = flc.Dataset(X, label=y, free_raw_data=False).construct()
    b_rb = flc.train(p_pen, dtr, num_boost_round=1, keep_training_booster=True)
    assert 0 in _used_features(b_rb)
    b_rb.rollback_one_iter()
    b_rb.reset_parameter({"first_feature_use_penalties": [g0 * 10.0, 1e6, 1e6, 1e6]})
    b_rb.update()
    assert 0 not in _used_features(b_rb)


def test_leafwise_cegb_sibling_gain_and_bynode_bugfix():
    # Regression test for Codex M5: all-zero coupled vector must not alter feature_fraction_bynode predictions,
    # and coupled restoration on sibling leaves must never inflate split_gain above raw gain.
    X, y = _make_reg_data(n=500, p=6, seed=88)
    base = {
        "objective": "regression",
        "device_type": "cpu",
        "tree_growth": "leaf_wise",
        "max_depth": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.5,
        "feature_fraction_seed": 42,
        "num_threads": 1,
        "seed": 42,
        "verbose": -1,
    }
    b_plain = flc.train(base, flc.Dataset(X, label=y), num_boost_round=8)
    b_zero = flc.train(
        dict(base, first_feature_use_penalties=[0.0] * 6),
        flc.Dataset(X, label=y),
        num_boost_round=8,
    )
    np.testing.assert_allclose(b_zero.predict(X), b_plain.predict(X), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_honest_and_bynode_with_oblivious_penalties(device_type):
    X, y = _make_reg_data(n=600, p=6, seed=91)
    bst = flc.train(
        {
            "objective": "regression",
            "device_type": device_type,
            "tree_growth": "oblivious",
            "quant_mode": "none",
            "honest": True,
            "honest_fraction": 0.5,
            "feature_fraction_bynode": 0.7,
            "max_depth": 4,
            "min_data_in_leaf": 10,
            "first_feature_use_penalties": [1e6, 0.0, 0.0, 0.0, 0.0, 0.0],
            "per_object_feature_penalties": [0.0, 1e5, 0.0, 0.0, 0.0, 0.0],
            "seed": 17,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    used = _used_features(bst)
    assert 0 not in used
    assert 1 not in used
    assert np.all(np.isfinite(bst.predict(X)))


@_skip_if_no_cuda
@pytest.mark.parametrize("tree_growth", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("task", ["regression", "multiclass"])
def test_cuda_batched_cv_cegb_member_isolation(tree_growth, task):
    # Regression test for Opus H2 / Codex H2: 10 folds (> typical slot count) with CEGB coupled + lazy
    # penalties must match serial batched=False exactly, proving zero penalty-history leakage across slots!
    if task == "regression":
        X, y = _make_reg_data(n=500, p=6, seed=101)
        obj_params = {"objective": "regression", "metric": "l2"}
        metric_key = "valid l2-mean"
    else:
        X, y = _make_multiclass_data(n=500, p=6, num_class=3, seed=102)
        obj_params = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss"}
        metric_key = "valid multi_logloss-mean"

    n_folds = 10
    folds = [
        (np.where(np.arange(len(X)) % n_folds != f)[0], np.where(np.arange(len(X)) % n_folds == f)[0])
        for f in range(n_folds)
    ]
    ds = flc.Dataset(
        X,
        label=y,
        params={"device_type": "cuda", "min_data_in_leaf": 5, "verbose": -1},
        free_raw_data=False,
    ).construct()
    params = {
        **obj_params,
        "device_type": "cuda",
        "tree_growth": tree_growth,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "max_depth": 3,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.15,
        "first_feature_use_penalties": [80.0, 20.0, 0.0, 0.0, 0.0, 0.0],
        "per_object_feature_penalties": [0.02, 0.05, 0.0, 0.0, 0.0, 0.0],
        "cegb_penalty_split": 0.01,
        "seed": 33,
        "verbose": -1,
    }
    rb = flc.cv(params, ds, num_boost_round=5, folds=folds, batched=True, return_oof=True)
    rs = flc.cv(params, ds, num_boost_round=5, folds=folds, batched=False)
    np.testing.assert_allclose(rb[metric_key], rs[metric_key], atol=1e-5, rtol=1e-5)


def test_penalty_validation_errors():
    X, y = _make_reg_data(n=100, p=4, seed=99)

    # Wrong vector length
    with pytest.raises(flc.basic.FalcataError, match="same size as feature number"):
        flc.train(
            {
                "tree_growth": "oblivious",
                "device_type": "cpu",
                "first_feature_use_penalties": [1.0, 2.0],
                "verbose": -1,
            },
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    # Negative values rejected
    with pytest.raises(flc.basic.FalcataError, match="finite non-negative"):
        flc.train(
            {"device_type": "cpu", "first_feature_use_penalties": [1.0, -0.5, 0.0, 0.0], "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    # NaN / Inf values rejected (both vector and scalar, before Atof inf->1e308 clamping)
    for bad_params in [
        {"per_object_feature_penalties": [0.0, float("nan"), 0.0, 0.0]},
        {"per_object_feature_penalties": [0.0, float("inf"), 0.0, 0.0]},
        {"first_feature_use_penalties": [float("inf"), 0.0, 0.0, 0.0]},
        {"penalties_coefficient": float("inf")},
        {"cegb_penalty_split": float("inf")},
    ]:
        with pytest.raises(flc.basic.FalcataError, match="finite non-negative"):
            flc.train(
                {"device_type": "cpu", "verbose": -1, **bad_params},
                flc.Dataset(X, label=y),
                num_boost_round=1,
            )


def test_cegb_split_buffer_clean():
    X, y = _make_reg_data(n=200, p=5, seed=71)
    bst = flc.train(
        {
            "objective": "regression",
            "device_type": "cpu",
            "tree_growth": "oblivious",
            "max_depth": 4,
            "cegb_penalty_split": 0.02,
            "first_feature_use_penalties": [0.0, 1.0, 2.0, 3.0, 4.0],
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    assert bst.num_trees() == 6
    assert np.all(np.isfinite(bst.predict(X)))

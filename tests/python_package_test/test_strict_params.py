"""Tests for opt-in strict unknown-parameter validation (#1062)."""

import numpy as np
import pytest

import falcata as flc


def _make_regression_data(n: int = 256, p: int = 8, seed: int = 77):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + X[:, 3]).astype(np.float32)
    return X, y


def _tree_growth_lines(model_str: str):
    return [line for line in model_str.splitlines() if line.startswith("[tree_growth:")]


def test_train_strict_params_rejects_unknown_keys_before_binning_even_with_quiet_logging():
    X, y = _make_regression_data()
    base = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 16,
        "max_depth": 4,
        "verbose": -1,
        "num_threads": 1,
        "seed": 77,
    }

    # Permissive default preserves historical behavior (no exception; serializes leaf_wise).
    ds_perm = flc.Dataset(X, label=y, params={**base, "oblivious_tree": True})
    bst_perm = flc.train({**base, "oblivious_tree": True}, ds_perm, 3)
    assert _tree_growth_lines(bst_perm.model_to_string()) == ["[tree_growth: leaf_wise]"]

    # Opt-in strict_params=True rejects oblivious_tree & grow_policy even at verbose=-1 / verbosity=-1,
    # suggests tree_growth="oblivious", and fails BEFORE Dataset bin construction (ds._handle stays None).
    for bad_key, bad_val in (("oblivious_tree", True), ("grow_policy", "symmetric"), ("grow_policy", None)):
        params = {**base, "strict_params": True, bad_key: bad_val}
        ds = flc.Dataset(X, label=y, params=params)
        with pytest.raises(flc.basic.FalcataError, match=r'tree_growth="oblivious"') as exc_info:
            flc.train(params, ds, 3)
        assert bad_key in str(exc_info.value)
        assert ds._handle is None

    # Value-aware hint: grow_policy=lossguide mentions leaf_wise rather than blindly suggesting only oblivious.
    ds_lg = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="leaf_wise"):
        flc.train({**base, "strict_params": True, "grow_policy": "lossguide"}, ds_lg, 2)
    assert ds_lg._handle is None

    # Misspelling surfaces the unknown key and suggests the closest canonical parameter.
    typo_params = {**base, "strict_parameter_validation": True, "verbosity": -1, "num_leavs": 16}
    ds_typo = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="num_leaves") as exc_info:
        flc.train(typo_params, ds_typo, 3)
    assert "num_leavs" in str(exc_info.value)
    assert ds_typo._handle is None

    # Malformed keys (spaces, '=', quotes, empty, NUL, non-string) are never silently split into valid keys.
    for bad_dict in (
        {"num_leaves max_depth": 4},
        {"num_leaves=": 7},
        {"'num_leaves'": 7},
        {"": 1},
        {"num_leaves\x00bad": 7},
        {123: 7},
    ):
        ds_bad = flc.Dataset(X, label=y)
        with pytest.raises(flc.basic.FalcataError, match="Unknown parameter"):
            flc.train({**base, "strict_params": True, **bad_dict}, ds_bad, 2)
        assert ds_bad._handle is None

    # Precedence: strict_params=False beats alias True; strict_params=None falls through to alias True.
    ds_prec = flc.Dataset(X, label=y)
    flc.train({**base, "strict_params": False, "strict_parameter_validation": True, "oblivious_tree": True}, ds_prec, 2)
    ds_none = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="oblivious_tree"):
        flc.train(
            {**base, "strict_params": None, "strict_parameter_validation": True, "oblivious_tree": True}, ds_none, 2
        )
    assert ds_none._handle is None

    # Supported aliases + valid tree_growth="oblivious" succeed, serialize [tree_growth: oblivious], and round-trip.
    valid_params = {
        **base,
        "strict_params": True,
        "colsample_bytree": 0.8,
        "eta": 0.1,
        "tree_growth": "oblivious",
    }
    ds_ok = flc.Dataset(X, label=y, params=valid_params)
    bst_ok = flc.train(valid_params, ds_ok, 5)
    model_str = bst_ok.model_to_string()
    assert _tree_growth_lines(model_str) == ["[tree_growth: oblivious]"]
    assert "[strict_params:" not in model_str

    reloaded = flc.Booster(model_str=model_str)
    assert _tree_growth_lines(reloaded.model_to_string()) == ["[tree_growth: oblivious]"]
    np.testing.assert_allclose(bst_ok.predict(X), reloaded.predict(X), rtol=1e-12, atol=1e-12)


def test_strict_params_dataset_reuse_init_model_reset_subset_valid_sets_cv_and_ensemble():
    X, y = _make_regression_data()
    base = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 16,
        "max_depth": 4,
        "verbose": -1,
        "num_threads": 1,
        "seed": 77,
    }

    # 1. Reusing a constructed Dataset across permissive -> strict and strict -> permissive calls works cleanly.
    ds_reuse = flc.Dataset(X, label=y, free_raw_data=False)
    bst_prev = flc.train({**base, "oblivious_tree": True}, ds_reuse, 2)
    # Subsequent clean strict call on the same Dataset must NOT fail on the earlier permissive call's key.
    flc.train({**base, "strict_params": True}, ds_reuse, 2)
    # Subsequent permissive call with an unknown key must NOT inherit strict_params from the earlier strict run.
    flc.train({**base, "oblivious_tree": True}, ds_reuse, 2)

    # 2. Continuing via init_model from a permissive Booster under strict_params=True succeeds with clean params.
    ds_cont = flc.Dataset(X, label=y)
    bst_cont = flc.train({**base, "strict_params": True}, ds_cont, 2, init_model=bst_prev)
    assert bst_cont.num_trees() == 4

    # 3. A strict Booster stays strict on reset_parameter and reset_parameter callbacks.
    ds_rst = flc.Dataset(X, label=y)
    bst_strict = flc.train({**base, "strict_params": True}, ds_rst, 2)
    with pytest.raises(flc.basic.FalcataError, match="learning_rate"):
        bst_strict.reset_parameter({"learning_rat": 0.05})
    # Valid reset works cleanly.
    bst_strict.reset_parameter({"learning_rate": 0.05})
    # Reset callback with typo fails under strict_params=True.
    ds_cb = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="learning_rate"):
        flc.train(
            {**base, "strict_params": True},
            ds_cb,
            3,
            callbacks=[flc.reset_parameter(learning_rat=lambda it: 0.05)],
        )

    # 4. Direct Booster, Dataset.subset, valid_sets, and cv() all reject before binning.
    ds_bad_direct = flc.Dataset(X, label=y, params={"num_leavs": 8})
    with pytest.raises(flc.basic.FalcataError, match="num_leaves"):
        flc.Booster(params={**base, "strict_params": True}, train_set=ds_bad_direct)
    assert ds_bad_direct._handle is None

    parent_ds = flc.Dataset(X, label=y)
    child_ds = parent_ds.subset([0, 1, 2, 3, 4], params={"strict_params": True, "num_leavs": 8})
    with pytest.raises(flc.basic.FalcataError, match="num_leaves"):
        child_ds.construct()
    assert parent_ds._handle is None

    ds_tr = flc.Dataset(X, label=y)
    ds_va = flc.Dataset(X[:32], label=y[:32], params={"num_leavs": 8})
    with pytest.raises(flc.basic.FalcataError, match="num_leaves"):
        flc.train({**base, "strict_params": True}, ds_tr, 2, valid_sets=[ds_va])
    assert ds_tr._handle is None

    ds_cv = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="oblivious_tree"):
        flc.cv(
            {**base, "strict_params": True, "oblivious_tree": True}, ds_cv, num_boost_round=2, nfold=3, stratified=False
        )
    assert ds_cv._handle is None

    # 5. Ensemble on CPU rejects typos in member overrides AND accepts strict_params in member overrides.
    with pytest.raises(flc.basic.FalcataError, match="num_leaves"):
        flc.Ensemble(
            params={**base, "strict_params": True},
            members=flc.Bags(k=2),
            overrides={"num_leavs": [8, 16]},
            num_boost_round=2,
        ).fit(X, y)

    ens_ok = flc.Ensemble(
        params={**base, "strict_params": True},
        members=flc.Bags(k=2),
        overrides={"num_leaves": [8, 16], "strict_params": [True, True]},
        num_boost_round=2,
    ).fit(X, y)
    assert len(ens_ok.boosters_) == 2


def test_sklearn_strict_params_validation_aliases_and_oblivious_roundtrip():
    X, y = _make_regression_data()
    y_bin = (y > np.median(y)).astype(np.int32)

    # Sklearn path rejects unknown keys even with verbose=-1 and suggests tree_growth="oblivious".
    for bad_kwargs in (
        {"oblivious_tree": True},
        {"grow_policy": "SymmetricTree"},
    ):
        reg = flc.FalcataRegressor(
            n_estimators=5,
            num_leaves=16,
            max_depth=4,
            device_type="cpu",
            verbose=-1,
            n_jobs=1,
            random_state=77,
            strict_params=True,
            **bad_kwargs,
        )
        with pytest.raises(flc.basic.FalcataError, match=r'tree_growth="oblivious"'):
            reg.fit(X, y)

    # Misspelling on FalcataClassifier with quiet logging.
    clf_bad = flc.FalcataClassifier(
        n_estimators=5,
        device_type="cpu",
        verbose=-1,
        n_jobs=1,
        strict_params=True,
        num_leavs=15,
    )
    with pytest.raises(flc.basic.FalcataError, match="num_leaves"):
        clf_bad.fit(X, y_bin)

    # Valid sklearn wrapper options (n_estimators, importance_type, class_weight, random_state=None)
    # plus supported aliases (colsample_bytree, subsample, min_child_samples) and tree_growth="oblivious".
    reg_ok = flc.FalcataRegressor(
        n_estimators=6,
        num_leaves=16,
        max_depth=4,
        colsample_bytree=0.8,
        subsample=0.9,
        subsample_freq=1,
        min_child_samples=10,
        importance_type="gain",
        device_type="cpu",
        verbose=-1,
        n_jobs=1,
        random_state=None,
        strict_params=True,
        tree_growth="oblivious",
    ).fit(X, y)
    model_str = reg_ok.booster_.model_to_string()
    assert _tree_growth_lines(model_str) == ["[tree_growth: oblivious]"]
    reloaded = flc.Booster(model_str=model_str)
    np.testing.assert_allclose(reg_ok.predict(X), reloaded.predict(X), rtol=1e-12, atol=1e-12)

    clf_ok = flc.FalcataClassifier(
        n_estimators=5,
        num_leaves=16,
        max_depth=4,
        class_weight="balanced",
        device_type="cpu",
        verbose=-1,
        n_jobs=1,
        random_state=77,
        strict_params=True,
        tree_growth="oblivious",
    ).fit(X, y_bin)
    assert _tree_growth_lines(clf_ok.booster_.model_to_string()) == ["[tree_growth: oblivious]"]

    # FalcataRanker with group and eval_at works cleanly under strict_params=True.
    y_rank = (np.arange(len(y)) % 4).astype(np.int32)
    rank_ok = flc.FalcataRanker(
        n_estimators=4,
        num_leaves=16,
        max_depth=4,
        device_type="cpu",
        verbose=-1,
        n_jobs=1,
        random_state=77,
        strict_params=True,
        tree_growth="oblivious",
    ).fit(X, y_rank, group=[64, 64, 64, 64])
    assert _tree_growth_lines(rank_ok.booster_.model_to_string()) == ["[tree_growth: oblivious]"]

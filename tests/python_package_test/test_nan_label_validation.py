import os

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA, reason="requires TASK=cuda")),
]


def _objective_case(obj, rng, n=200):
    X = rng.random((n, 4))
    y_reg = X[:, 0] + X[:, 1] + 5.0
    y_pos = np.abs(y_reg) + 1.0
    y_bin = (X[:, 0] > 0.5).astype(np.float64)
    y_prob = np.clip(X[:, 0], 0.05, 0.95)
    y_mc = rng.integers(0, 3, size=n).astype(np.float64)
    y_rank = rng.integers(0, 4, size=n).astype(np.float64)
    groups = [20] * (n // 20)
    cgroups = rng.integers(0, 2, size=n, dtype=np.int32)
    eras = rng.integers(0, 4, size=n, dtype=np.int32)

    mapping = {
        "regression": (y_reg, {}, {}),
        "regression_l1": (y_reg, {}, {}),
        "huber": (y_reg, {}, {}),
        "fair": (y_reg, {}, {}),
        "poisson": (y_pos, {}, {}),
        "quantile": (y_reg, {}, {}),
        "mape": (y_pos, {}, {}),
        "tweedie": (y_pos, {}, {}),
        "gamma": (y_pos, {}, {}),
        "negative_binomial": (np.floor(y_pos), {}, {}),
        "binary": (y_bin, {}, {}),
        "cross_entropy": (y_prob, {}, {}),
        "cross_entropy_lambda": (y_prob, {}, {}),
        "multiclass": (y_mc, {"num_class": 3}, {}),
        "multiclassova": (y_mc, {"num_class": 3}, {}),
        "lambdarank": (y_rank, {}, {"group": groups}),
        "rank_xendcg": (y_rank, {}, {"group": groups}),
        "query_softmax": (y_rank, {}, {"group": groups}),
        "yetirank": (y_rank, {}, {"group": groups}),
        "fairgbm": (y_bin, {}, {"constraint_group": cgroups}),
        "survival_aft": (y_pos, {}, {"label_upper_bound": y_pos + 2.0}),
        "survival_cox": (y_pos, {}, {}),
        "rmse_with_uncertainty": (y_reg, {}, {}),
        "distributional": (y_reg, {"dist_family": "normal"}, {}),
        "era_corr": (y_reg, {}, {"era": eras}),
        "era_sharpe": (y_reg, {}, {"era": eras}),
    }
    y, extra_p, ds_kw = mapping[obj]
    return X, y, extra_p, ds_kw


ALL_SINGLE_TARGET_OBJECTIVES = [
    "regression",
    "regression_l1",
    "huber",
    "fair",
    "poisson",
    "quantile",
    "mape",
    "tweedie",
    "gamma",
    "negative_binomial",
    "binary",
    "cross_entropy",
    "cross_entropy_lambda",
    "multiclass",
    "multiclassova",
    "lambdarank",
    "rank_xendcg",
    "query_softmax",
    "yetirank",
    "fairgbm",
    "survival_aft",
    "survival_cox",
    "rmse_with_uncertainty",
    "distributional",
    "era_corr",
    "era_sharpe",
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ALL_SINGLE_TARGET_OBJECTIVES)
def test_single_target_objective_rejects_nan_labels(device, objective):
    rng = np.random.default_rng(1311)
    X, y, extra_p, ds_kw = _objective_case(objective, rng, n=200)
    y_nan = y.copy()
    y_nan[17] = np.nan
    y_nan[95] = np.nan
    params = {"objective": objective, "device_type": device, "verbosity": -1, **extra_p}
    ds = flc.Dataset(X, y_nan, params=params, **ds_kw)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 17"):
        flc.train(params, ds, num_boost_round=2)


@pytest.mark.parametrize("device", DEVICES)
def test_validation_set_nan_label_rejected(device):
    rng = np.random.default_rng(1312)
    X = rng.random((200, 4))
    y = X[:, 0] + 2.0
    y_val = y.copy()
    y_val[23] = np.nan
    params = {"objective": "regression", "metric": "rmse", "device_type": device, "verbosity": -1}
    dtrain = flc.Dataset(X, y, params=params)
    dvalid = flc.Dataset(X, y_val, reference=dtrain, params=params)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 23"):
        flc.train(params, dtrain, num_boost_round=2, valid_sets=[dvalid])


@pytest.mark.parametrize("device", DEVICES)
def test_cv_rejects_nan_labels(device):
    rng = np.random.default_rng(1313)
    X = rng.random((200, 4))
    y = X[:, 0] + 2.0
    y[13] = np.nan
    params = {"objective": "regression", "device_type": device, "verbosity": -1}
    ds = flc.Dataset(X, y, params=params)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row"):
        flc.cv(params, ds, num_boost_round=2, nfold=3, stratified=False)


def test_subset_clean_vs_dirty_and_set_label_clears_nan():
    rng = np.random.default_rng(1314)
    X = rng.random((200, 4))
    y_clean = X[:, 0] + 2.0
    y_nan = y_clean.copy()
    y_nan[150] = np.nan
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}
    ds = flc.Dataset(X, y_nan, params=params, free_raw_data=False).construct()

    # Clean subset excluding row 150 trains fine.
    sub_clean = ds.subset(list(range(0, 100)))
    bst = flc.train(params, sub_clean, num_boost_round=3)
    assert bst.num_trees() == 3

    # Dirty subset containing row 150 at subset position 50 fails naming row 50.
    sub_dirty = ds.subset(list(range(100, 200)))
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 50"):
        flc.train(params, sub_dirty, num_boost_round=2)

    # Replacing labels with clean values clears the NaN flag.
    ds.set_label(y_clean)
    bst_fixed = flc.train(params, ds, num_boost_round=3)
    assert bst_fixed.num_trees() == 3


def test_dataset_rebuild_preserves_nan_rejection():
    rng = np.random.default_rng(1317)
    X = rng.random((200, 4))
    y_clean = X[:, 0] + 2.0
    y_nan = y_clean.copy()
    y_nan[19] = np.nan
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}

    # Changing max_bin forces a rebuild of an already-constructed free_raw_data=False Dataset.
    ds = flc.Dataset(X, y_nan, params=params, free_raw_data=False).construct()
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 19"):
        flc.train(params, ds, num_boost_round=2)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 19"):
        flc.train({**params, "max_bin": 63}, ds, num_boost_round=2)

    # set_reference also forces a rebuild of a preconstructed validation Dataset.
    ref = flc.Dataset(X, y_clean, params=params, free_raw_data=False).construct()
    val = flc.Dataset(X, y_nan, params=params, free_raw_data=False).construct()
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 19"):
        flc.train({**params, "metric": "rmse"}, ref, num_boost_round=2, valid_sets=[val])


@pytest.mark.parametrize("value", [-np.inf, np.inf])
@pytest.mark.parametrize("subset", [False, True])
def test_dataset_rebuild_preserves_infinity_rejection(value, subset):
    X, y, extra, _ = _objective_case("distributional", np.random.default_rng(1319))
    y[19] = value
    params = {"objective": "distributional", "device_type": "cpu", "verbosity": -1, **extra}
    data = flc.Dataset(X, y, params=params, free_raw_data=False).construct()
    if subset:
        data = data.subset(list(range(150))).construct()
    with pytest.raises(flc.basic.FalcataError, match="requires finite labels"):
        flc.train(params, data, num_boost_round=2)
    data.set_categorical_feature([0]).construct()
    with pytest.raises(flc.basic.FalcataError, match="requires finite labels"):
        flc.train(params, data, num_boost_round=2)


def test_subset_retry_applies_queued_replacement_labels():
    rng = np.random.default_rng(1318)
    X = rng.random((200, 4))
    y_clean = X[:, 0] + 2.0
    y_nan = y_clean.copy()
    y_nan[120] = np.nan
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}
    parent = flc.Dataset(X, y_nan, params=params).construct()

    sub = parent.subset(list(range(150))).set_weight(np.full(149, 2.0))
    with pytest.raises(flc.basic.FalcataError, match="Length of weights"):
        sub.construct()
    assert sub._handle is None

    # Queue both clean labels and valid weights before retrying construction.
    sub.set_label(y_clean[:150]).set_weight(np.full(150, 2.0))
    bst = flc.train(params, sub, num_boost_round=3)
    assert bst.num_trees() == 3


def test_binary_dataset_roundtrip_preserves_nan_mask_and_clean_subsets(tmp_path):
    rng = np.random.default_rng(1315)
    X = rng.random((160, 4))
    y = X[:, 0] + 1.0
    y[120] = np.nan
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}
    bin_path = tmp_path / "nan_labels.bin"
    flc.Dataset(X, y, params=params).construct().save_binary(bin_path)
    reloaded = flc.Dataset(str(bin_path), params=params)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 120"):
        flc.train(params, reloaded, num_boost_round=2)

    # Clean subset excluding row 120 must still train after binary reload.
    clean_sub = reloaded.subset(list(range(0, 100)))
    assert flc.train(params, clean_sub, num_boost_round=2).num_trees() == 2

    # Dirty subset containing row 120 at subset index 20 must fail naming row 20.
    dirty_sub = reloaded.subset(list(range(100, 160)))
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 20"):
        flc.train(params, dirty_sub, num_boost_round=2)


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble_rejects_held_out_nan_labels_on_cpu_and_cuda(device):
    rng = np.random.default_rng(1319)
    X = rng.random((300, 4))
    y = X[:, 0] + 2.0
    fold = np.arange(300) % 3
    y[0] = np.nan  # held out by fold-0 member
    params = {"objective": "regression", "device_type": device, "verbosity": -1}
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 0"):
        flc.Ensemble(params, members=3, num_boost_round=2).fit(flc.Dataset(X, y, params=params), fold_ids=fold)


def test_mid_training_nan_label_update_rejected():
    rng = np.random.default_rng(1320)
    X = rng.random((120, 4))
    y = X[:, 0] + 1.0
    params = {"objective": "regression", "device_type": "cpu", "verbosity": -1}
    ds = flc.Dataset(X, y, params=params, free_raw_data=False).construct()
    bst = flc.Booster(params, ds)
    bst.update()
    y_bad = y.copy()
    y_bad[9] = np.nan
    ds.set_label(y_bad)
    with pytest.raises(flc.basic.FalcataError, match=r"NaN at row 9"):
        bst.update()


def test_set_exposure_and_duplicate_feature_names_preserved():
    rng = np.random.default_rng(1321)
    X = rng.random((80, 3))
    y = np.abs(X[:, 0]) + 1.0
    exp = np.full(80, 2.0)
    ds = flc.Dataset(
        X, y, exposure=exp, feature_name=["f0", "f1", "f2"], params={"device_type": "cpu", "verbosity": -1}
    ).construct()
    np.testing.assert_array_equal(ds.exposure, exp)
    with pytest.raises(flc.basic.FalcataError, match="appears more than one time"):
        ds.set_feature_name(["dup", "dup", "f2"])
    assert ds.feature_name == ["f0", "f1", "f2"]
    assert ds.get_feature_name() == ["f0", "f1", "f2"]


@pytest.mark.parametrize("device", DEVICES)
def test_multi_target_and_custom_objectives_still_work_with_nan(device):
    rng = np.random.default_rng(1316)
    X = rng.random((200, 4))
    y2d = np.column_stack([X[:, 0] + 1.0, X[:, 1] + 2.0])
    y2d[5, 0] = np.nan
    y2d_bin = np.column_stack([(X[:, 0] > 0.5).astype(float), (X[:, 1] > 0.5).astype(float)])
    y2d_bin[5, 1] = np.nan
    y1d = X[:, 0] + 1.0
    y1d[5] = np.nan

    for obj, y, extra in [
        ("multi_regression", y2d, {"num_class": 2}),
        ("multi_label", y2d_bin, {"num_class": 2}),
        ("multi_quantile", y1d, {"quantile_alphas": [0.2, 0.5, 0.8]}),
    ]:
        p = {"objective": obj, "device_type": device, "verbosity": -1, **extra}
        bst = flc.train(p, flc.Dataset(X, y, params=p), num_boost_round=2)
        assert bst.num_trees() > 0

    # Custom Python objective handles NaN labels itself.
    def custom_obj(preds, train_data):
        lbl = train_data.get_label()
        return preds - lbl, np.ones_like(preds)

    p_custom = {"objective": custom_obj, "metric": "None", "device_type": "cpu", "verbosity": -1}
    bst_custom = flc.train(p_custom, flc.Dataset(X, y1d, params=p_custom), num_boost_round=2)
    assert bst_custom.num_trees() == 2

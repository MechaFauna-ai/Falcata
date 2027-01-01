"""Regressions for safe Booster model replacement and reset failures."""

import os
from copy import deepcopy

import numpy as np
import pytest

import falcata as lgb
from falcata import basic


def _trained_model(target_sign: float = 1.0):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(180, 5)).astype(np.float32)
    y = target_sign * (x[:, 0] - 0.4 * x[:, 1])
    params = {"objective": "regression", "verbosity": -1, "num_threads": 1, "device_type": "cpu"}
    model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=4)
    return model, x


def test_failed_text_and_binary_replacement_keep_old_model():
    model, x = _trained_model()
    expected = model.predict(x)

    with pytest.raises(lgb.basic.FalcataError, match=".+"):
        model.model_from_string("not a model")
    np.testing.assert_array_equal(model.predict(x), expected)

    with pytest.raises(lgb.basic.FalcataError, match=".+"):
        model.model_from_binary(b"FALB" + b"\0" * 32)
    np.testing.assert_array_equal(model.predict(x), expected)


@pytest.mark.parametrize("populate_config_first", [False, True])
def test_loaded_model_rejects_forced_splits_without_poisoning_config(tmp_path, populate_config_first):
    trained, _ = _trained_model()
    model = lgb.Booster(model_str=trained.model_to_string())

    if populate_config_first:
        model.reset_parameter({"learning_rate": 0.05})
    with pytest.raises(lgb.basic.FalcataError, match="forcedsplits_filename.*training data"):
        model.reset_parameter({"forcedsplits_filename": str(tmp_path / "splits.json")})

    # The rejected setting must not be committed, and a later normal reset
    # should still work after the first reset populated the native config.
    model.reset_parameter({"learning_rate": 0.1})


def test_owned_serialization_frees_buffer_if_copy_fails(monkeypatch):
    model, _ = _trained_model()
    real_free = basic._LIB.FLC_FreeOwnedBuffer
    freed = []

    def free_and_record(pointer):
        freed.append(pointer)
        real_free(pointer)

    monkeypatch.setattr(basic._LIB, "FLC_FreeOwnedBuffer", free_and_record)
    monkeypatch.setattr(
        basic.ctypes,
        "string_at",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("copy failed")),
    )
    with pytest.raises(RuntimeError, match="copy failed"):
        model.model_to_binary()
    assert len(freed) == 1


@pytest.fixture
def reset_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 6))
    y = (x[:, 0] + rng.normal(size=len(x)) > 1).astype(float)
    return x, y


_RF = {"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1}


def _reset_model(data, *, attached=False, **extra):
    x, y = data
    params = {"objective": "binary", "device_type": "cpu", "num_threads": 2, "verbosity": -1, **extra}
    return lgb.train(params, lgb.Dataset(x, y), 10, keep_training_booster=attached)


def _refitted_predictions(model, data):
    x, y = data
    return model.refit(x, y, decay_rate=0.5, num_threads=2).predict(x)


@pytest.mark.parametrize(
    "params",
    [
        {"learning_rate": 0.3, "num_leaves": 15},
        {"objective": "poisson"},
        _RF,
        {**_RF, "rf_breiman_leaves": True},
        {**_RF, "rf_breiman_leaves": False},
    ],
    ids=["binary", "poisson", "default-forest", "empirical-forest", "newton-forest"],
)
def test_detached_reset_preserves_refit_and_copies(reset_data, params, tmp_path):
    model = _reset_model(reset_data, **params)
    expected = _refitted_predictions(model, reset_data)
    before = model.model_to_string()
    model.reset_parameter({"verbosity": -1})
    np.testing.assert_array_equal(_refitted_predictions(model, reset_data), expected)
    assert model.model_to_string() == before
    path = tmp_path / "reset.falb"
    model.save_model(path)
    for clone in [deepcopy(model), lgb.Booster(model_str=model.model_to_string()), lgb.Booster(model_file=path)]:
        np.testing.assert_array_equal(_refitted_predictions(clone, reset_data), expected)


def test_detached_reset_after_training_reset(reset_data):
    model = _reset_model(reset_data, attached=True, **_RF)
    model.reset_parameter({"num_leaves": 17})
    model.free_dataset()
    expected = _refitted_predictions(model, reset_data)
    model.reset_parameter({"verbosity": -1})
    clone = deepcopy(model)
    assert clone.params["num_leaves"] == 17
    np.testing.assert_array_equal(_refitted_predictions(clone, reset_data), expected)


def test_detached_reset_changes_only_requested_parameters(reset_data):
    model = _reset_model(reset_data, learning_rate=0.3, num_leaves=15)
    expected = model._get_loaded_param()
    model.reset_parameter({"eta": 0.125})
    model.reset_parameter({"verbose": 0})
    expected.update(learning_rate=0.125, verbosity=0)
    assert model._get_loaded_param() == expected
    assert deepcopy(model).params == expected
    before = model.model_to_string()
    with pytest.raises(basic.FalcataError, match="training data"):
        model.reset_parameter({"learning_rate": 0.4, "objective": "poisson"})
    assert model.model_to_string() == before


@pytest.mark.parametrize(
    ("train_params", "reset_params"),
    [
        ({"model_shrink_rate": 0.25}, {"verbosity": -1}),
        ({"min_data_in_leaf": 50, "feature_pre_filter": True}, {"min_data_in_leaf": 25}),
        ({}, {"device_type": "cpu"}),
    ],
)
def test_detached_reset_does_not_reactivate_training_checks(reset_data, train_params, reset_params):
    model = _reset_model(reset_data, **train_params)
    x, _ = reset_data
    expected = model.predict(x)
    model.reset_parameter(reset_params)
    np.testing.assert_array_equal(model.predict(x), expected)


def test_detached_reset_does_not_invent_missing_parameters(reset_data):
    model = _reset_model(reset_data, **_RF, rf_breiman_leaves=False)
    text = model.model_to_string()
    legacy = lgb.Booster(model_str=text.replace("[rf_breiman_leaves: 0]\n", ""))
    expected = _refitted_predictions(legacy, reset_data)
    legacy.reset_parameter({"verbosity": -1})
    assert "[rf_breiman_leaves:" not in legacy.model_to_string()
    np.testing.assert_array_equal(_refitted_predictions(deepcopy(legacy), reset_data), expected)

    prefix, rest = text.split("\nparameters:\n")
    stripped = lgb.Booster(model_str=prefix + rest.split("\nend of parameters\n")[1])
    stripped.reset_parameter({"verbosity": -1})
    assert "\nparameters:\n" not in stripped.model_to_string()
    assert stripped._get_loaded_param() == {}


@pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="CUDA forest refit")
def test_cuda_detached_reset_preserves_default_forest_refit(reset_data):
    model = _reset_model(reset_data, device_type="cuda", **_RF)
    expected = _refitted_predictions(model, reset_data)
    model.reset_parameter({"verbosity": -1})
    np.testing.assert_array_equal(_refitted_predictions(model, reset_data), expected)

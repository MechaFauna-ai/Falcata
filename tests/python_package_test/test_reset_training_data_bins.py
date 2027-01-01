"""Booster.update(train_set=...) accepts only data binned like the training data, and trains on what it accepts.

Data is binned alike when each feature has the same kind (numeric or categorical), the same bins and comes from the
same column; validation data is held to the same check. Data built without reference= that passes it can still have
another most frequent bin, which the tree learner's cached histograms must follow.
"""

import os

import numpy as np
import pytest

import falcata as flc

DEVICES = ["cpu", "cuda"] if os.environ.get("TASK", "") == "cuda" else ["cpu"]


def _params(device, **extra):
    return {
        "objective": "binary",
        "device_type": device,
        "verbose": -1,
        "num_threads": 1,
        "min_data_in_bin": 1,
        "min_data_in_leaf": 1,
        "feature_pre_filter": False,
        "seed": 1,
        **extra,
    }


def _data(x, params, **kwargs):
    y = (np.arange(len(x)) % 3 == 0).astype(float)
    return flc.Dataset(x, label=y, params=dict(params), free_raw_data=False, **kwargs)


def _values(n, shares, seed):
    """n values 0, 1, 2 in the given shares."""
    return np.random.default_rng(seed).choice(3, size=n, p=shares).astype(float)


def _columns(n, used, categorical):
    """Two columns, only column ``used`` with values, with 4 bins either way: 4 numbers, or 3 categories and their NaN bin."""
    # the unused column has no split: all zero if numeric, all missing if categorical
    x = np.tile([np.nan if column in categorical else 0.0 for column in range(2)], (n, 1))
    x[:, used] = np.arange(n) % (3 if used in categorical else 4)
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("categorical", [[0], []])
def test_other_columns_are_refused_and_the_booster_stays_usable(device, categorical):
    """Each Dataset uses one column with equally many bins, but not the same column, numeric in one, maybe not in the other."""
    params = _params(device, tree_growth="oblivious")
    booster = flc.Booster(params, _data(_columns(200, 0, categorical), params, categorical_feature=categorical))
    booster.update()
    with pytest.raises(flc.basic.FalcataError, match="different bin mappers.*reference="):
        booster.update(train_set=_data(_columns(100, 1, categorical), params, categorical_feature=categorical))
    booster.update()
    assert booster.current_iteration() == 2
    assert np.all(np.isfinite(booster.predict(_columns(20, 0, categorical))))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("growth", ["oblivious", "leafwise"])
@pytest.mark.parametrize("quantized", [False, True])
def test_accepted_data_with_another_most_frequent_bin(device, growth, quantized):
    """Built with or without reference=, the same new rows with the same bins give the same model."""
    # CUDA takes deterministic=true only with quantized gradients; cuda_plan below covers the others
    params = _params(
        device,
        tree_growth=growth,
        use_quantized_grad=quantized,
        stochastic_rounding=False,
        deterministic=device == "cpu" or quantized,
    )
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    old = _values(300, [0.8, 0.1, 0.1], 0).reshape(-1, 1)
    new = _values(600, [0.1, 0.1, 0.8], 1).reshape(-1, 1)
    models = []
    for with_reference in (True, False):
        train = _data(old, params)
        booster = flc.Booster(params, train)
        booster.update()
        other = _data(new, params, reference=train if with_reference else None)
        booster.update(train_set=other)
        for _ in range(3):
            booster.update()
        models.append(booster.predict(new))
    np.testing.assert_allclose(models[0], models[1], rtol=1e-12)


class _Rows(flc.Sequence):
    batch_size = 64

    def __init__(self, x):
        self.x = x

    def __getitem__(self, idx):
        return self.x[idx]

    def __len__(self):
        return len(self.x)


def _mixed(n, seed):
    """An unused column, numbers with missing values, categories and exclusive indicator columns (bundled)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 7))
    x[:, 1] = rng.normal(size=n)
    x[::7, 1] = np.nan
    x[:, 2] = rng.integers(0, 6, n)
    x[np.arange(n), 3 + rng.integers(0, 4, n)] = 1.0
    return x


def _like_train(source, train, x, params, path):
    """``x`` binned like ``train``, built the given way."""
    if source == "reference":
        return _data(x, params, reference=train)
    if source == "subset":
        twice = _data(np.concatenate([x, x]), params, reference=train)
        return twice.subset(list(range(len(x))), params=dict(params))
    if source == "binary":
        _data(x, params, reference=train).construct().save_binary(path)
        return flc.Dataset(str(path), params=dict(params))
    return _data(_Rows(x), params, reference=train)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("source", ["reference", "subset", "binary", "parts"])
def test_data_binned_like_the_training_data_is_accepted(device, source, tmp_path):
    """As validation data and as new training data."""
    params = _params(device, metric="binary_logloss", min_data_per_group=1)
    train = _data(_mixed(400, 0), params, categorical_feature=[2]).construct()
    x = _mixed(200, 1)
    booster = flc.Booster(params, train)
    booster.add_valid(_like_train(source, train, x, params, tmp_path / "valid.bin"), "valid")
    for _ in range(3):
        booster.update()
    y = (np.arange(len(x)) % 3 == 0).astype(float)
    p = booster.predict(x)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert booster.eval_valid()[0][2] == pytest.approx(loss, rel=1e-6)
    booster.update(train_set=_like_train(source, train, x, params, tmp_path / "train.bin"))
    booster.update()
    assert booster.current_iteration() == 5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("categorical", [[0], []])
def test_validation_data_using_other_columns_is_refused(device, categorical):
    params = _params(device)
    booster = flc.Booster(params, _data(_columns(200, 0, categorical), params, categorical_feature=categorical))
    with pytest.raises(flc.basic.FalcataError, match="different bin mappers.*reference="):
        booster.add_valid(_data(_columns(100, 1, categorical), params, categorical_feature=categorical), "bad")
    booster.update()
    assert booster.eval_valid() == []


@pytest.mark.parametrize("device", DEVICES)
def test_the_same_column_of_another_kind_is_refused(device):
    """3 categories and their NaN bin against 4 numbers: equally many bins of the one column."""
    params = _params(device)
    categories, numbers = (np.arange(200) % 3.0).reshape(-1, 1), (np.arange(200) % 4.0).reshape(-1, 1)
    for x, categorical, other, other_categorical in ((categories, [0], numbers, []), (numbers, [], categories, [0])):
        booster = flc.Booster(params, _data(x, params, categorical_feature=categorical))
        bad = _data(other, params, categorical_feature=other_categorical)
        with pytest.raises(flc.basic.FalcataError, match="different bin mappers"):
            booster.add_valid(bad, "bad")
        with pytest.raises(flc.basic.FalcataError, match="different bin mappers"):
            booster.update(train_set=bad)
        booster.update()
        assert booster.eval_valid() == []


@pytest.mark.parametrize("device", DEVICES)
def test_validation_data_is_checked_before_its_metrics_read_it(device):
    """A ranking metric fails on data without groups: the bins are refused first."""
    params = _params(device, objective="lambdarank", metric="ndcg")
    booster = flc.Booster(params, _data(_columns(200, 0, []), params, group=[20] * 10))
    with pytest.raises(flc.basic.FalcataError, match="different bin mappers"):
        booster.add_valid(_data(_columns(100, 1, []), params), "bad")

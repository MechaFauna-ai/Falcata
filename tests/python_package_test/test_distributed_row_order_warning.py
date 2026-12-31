# coding: utf-8
"""Distributed training warns when the machines hold differently distributed rows.

Each feature's bins come from the sample of one machine only (distributed bin finding), so rows that were
sorted or grouped before they were divided among the machines give bins that miss most of the range of the
other machines' rows (GitHub issue 1441). Dataset construction compares the machines' samples of every
feature and logs one warning that names the features and asks for shuffled rows. It changes no bins.

The machines are threads of this process, see fake_cluster.py. The orderings are those of the issue.
"""

import re

import numpy as np
import pytest

import falcata as flc

from .fake_cluster import run_machines, split_rows

NAMES = ["x0", "x1", "x2", "x3"]
PARAMS = {"verbose": 0, "num_threads": 1, "max_bin": 63}
MARK = "Shuffle the rows"


def _named(text):
    """Indices of the features that a warning names, with their names."""
    return {int(index): name for index, name in re.findall(r"feature (\d+) '([^']*)'", text)}


def _issue_data(seed, num_rows=6000):
    """The target of the issue: sin(3 * x0) + x1 + 0.5 * x0 * x2 plus noise of 0.3, 4 standard normal features."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((num_rows, 4))
    y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.5 * X[:, 0] * X[:, 2] + 0.3 * rng.standard_normal(num_rows)
    return rng, X, y


def _orderings(rng, X, y):
    return {
        "shuffled": rng.permutation(len(y)),
        "sorted by a noise feature": np.argsort(X[:, 3]),
        "partly sorted by an informative feature": np.argsort(X[:, 0] + rng.standard_normal(len(y))),
        "sorted by the target": np.argsort(y),
        "sorted by an informative feature": np.argsort(X[:, 0]),
    }


def _construct(parts_of, num_machines, make_dataset):
    """Warnings logged while `make_dataset(rows of the machine)` is constructed on every machine."""

    def work(rank):
        make_dataset(parts_of[rank]).construct()

    _, messages = run_machines(num_machines, work)
    return [message for message in messages if MARK in message]


def _warnings_for(X, y, order, num_machines, params=None, feature_name=NAMES):
    parts = split_rows(order, num_machines)
    all_params = {**PARAMS, **(params or {})}
    return _construct(
        parts,
        num_machines,
        lambda rows: flc.Dataset(X[rows], label=y[rows], feature_name=feature_name, params=all_params),
    )


@pytest.mark.parametrize("num_machines", [2, 4])
def test_sorted_by_an_informative_feature_names_it(num_machines):
    rng, X, y = _issue_data(0)
    warnings = _warnings_for(X, y, np.argsort(X[:, 0]), num_machines)
    assert len(warnings) == num_machines, "one warning on every machine"
    for text in warnings:
        assert _named(text) == {0: "Column_0"}
        assert "Shuffle the rows before dividing them among the machines" in text
        assert f"over the {num_machines} machines" in text


@pytest.mark.parametrize("num_machines", [2, 4])
def test_sorted_by_a_noise_feature_names_only_that_feature(num_machines):
    rng, X, y = _issue_data(1)
    warnings = _warnings_for(X, y, np.argsort(X[:, 3]), num_machines)
    assert len(warnings) == num_machines
    assert set(_named(warnings[0])) == {3}


@pytest.mark.parametrize("num_machines", [2, 4])
def test_the_other_orderings_of_the_issue_are_detected(num_machines):
    rng, X, y = _issue_data(2)
    for name, order in _orderings(rng, X, y).items():
        warnings = _warnings_for(X, y, order, num_machines)
        assert len(warnings) == (0 if name == "shuffled" else num_machines), name


def test_one_warning_per_machine_however_many_features_differ():
    rng, X, y = _issue_data(3)
    X = np.column_stack([X, X[:, 0] * 2.0 + 1.0, X[:, 1]])
    names = NAMES + ["x4", "x5"]
    warnings = _warnings_for(X, y, np.argsort(X[:, 0]), 2, feature_name=names)
    assert len(warnings) == 2
    assert "samples of 2 feature(s)" in warnings[0]
    assert set(_named(warnings[0])) == {0, 4}


def _feature_mix(rng, num_rows):
    """Columns of every kind that a sample can show: continuous, heavy tails, ties, sparse, missing, constant."""
    normal = rng.standard_normal(num_rows)
    sparse = np.where(rng.random(num_rows) < 0.9, 0.0, rng.standard_normal(num_rows))
    missing = np.where(rng.random(num_rows) < 0.1, np.nan, rng.standard_normal(num_rows))
    return np.column_stack(
        [
            normal,
            rng.random(num_rows),
            rng.lognormal(0.0, 2.0, num_rows),
            rng.standard_cauchy(num_rows),
            rng.integers(0, 2, num_rows).astype(float),
            rng.integers(0, 5, num_rows).astype(float),
            np.round(normal, 1),
            sparse,
            missing,
            np.full(num_rows, 3.0),
        ]
    )


@pytest.mark.parametrize("num_machines", [2, 3, 8])
def test_shuffled_rows_never_warn(num_machines):
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        X = _feature_mix(rng, 4000)
        y = rng.standard_normal(4000)
        warnings = _warnings_for(X, y, rng.permutation(4000), num_machines, feature_name="auto")
        assert warnings == [], f"seed {seed}"


def test_small_samples_do_not_warn():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 3))
    warnings = _warnings_for(X, X[:, 0], rng.permutation(120), 4, params={"min_data_in_leaf": 1}, feature_name="auto")
    assert warnings == []


def test_missing_values_on_one_machine_only_are_named():
    rng, X, y = _issue_data(4, num_rows=4000)
    X[: len(y) // 2, 2] = np.nan  # the first half of the rows, which one of two machines holds, lacks x2
    warnings = _warnings_for(X, y, np.arange(len(y)), 2)
    assert len(warnings) == 2
    assert set(_named(warnings[0])) == {2}
    assert re.search(r"feature 2 'Column_2' \(1\.00, machine [01], missing values\)", warnings[0])


def test_sparse_input_is_checked():
    sparse = pytest.importorskip("scipy.sparse")
    rng, X, y = _issue_data(5)
    X = np.where(rng.random(X.shape) < 0.5, 0.0, X)
    order = np.argsort(X[:, 0])
    parts = split_rows(order, 2)
    warnings = _construct(
        parts,
        2,
        lambda rows: flc.Dataset(sparse.csr_matrix(X[rows]), label=y[rows], feature_name=NAMES, params=PARAMS),
    )
    assert len(warnings) == 2
    assert set(_named(warnings[0])) == {0}


@pytest.mark.parametrize("two_round", [False, True])
def test_text_files_are_checked(tmp_path, two_round):
    rng, X, y = _issue_data(6, num_rows=4000)
    parts = split_rows(np.argsort(X[:, 0]), 2)
    paths = []
    for rank, rows in enumerate(parts):
        path = tmp_path / f"part{rank}.csv"
        np.savetxt(path, np.column_stack([y[rows], X[rows]]), delimiter=",", header="y,x0,x1,x2,x3", comments="")
        paths.append(str(path))
    params = {**PARAMS, "header": True, "label_column": "name:y", "pre_partition": True, "two_round": two_round}

    def work(rank):
        flc.Dataset(paths[rank], params=params).construct()

    _, messages = run_machines(2, work)
    warnings = [message for message in messages if MARK in message]
    assert len(warnings) == 2
    assert _named(warnings[0]) == {0: "x0"}


def test_unnamed_columns_are_named_by_their_index():
    rng, X, y = _issue_data(8)
    warnings = _warnings_for(X, y, np.argsort(X[:, 1]), 2, feature_name="auto")
    assert len(warnings) == 2
    assert _named(warnings[0]) == {1: "Column_1"}

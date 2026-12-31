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

from .distributed_fixtures import NAMES, ORDERS, SHUFFLED, feature_mix, issue_data, issue_orders
from .fake_cluster import run_machines, split_rows

PARAMS = {"verbose": 0, "num_threads": 1, "max_bin": 63}
MARK = "Shuffle the rows"
# the native log passes at most 511 bytes of a message on to Python (after the "[Falcata] [Warning] " prefix)
MAX_BYTES = 511


def _named(text):
    """Indices of the features that a warning names, with their names."""
    return {int(index): name for index, name in re.findall(r"feature (\d+) '([^']*)'", text)}


def _construct(parts, make_dataset):
    """Warnings logged while `make_dataset(rows of the machine)` is constructed on every machine."""

    def work(rank):
        make_dataset(parts[rank]).construct()

    _, messages = run_machines(len(parts), work)
    warnings = [message for message in messages if MARK in message]
    for message in warnings:
        text = message.split("[Warning] ", 1)[1].rstrip()
        assert len(text.encode()) < MAX_BYTES
        assert text.endswith("."), "the warning was cut off"
    return warnings


def _warnings_for(X, y, order, num_machines, params=None, feature_name=NAMES):
    all_params = {**PARAMS, **(params or {})}
    return _construct(
        split_rows(order, num_machines),
        lambda rows: flc.Dataset(X[rows], label=y[rows], feature_name=feature_name, params=all_params),
    )


@pytest.mark.parametrize("num_machines", [2, 4])
def test_sorted_by_an_informative_feature_names_it(num_machines):
    X, y = issue_data(np.random.default_rng(0), 6000)
    warnings = _warnings_for(X, y, np.argsort(X[:, 0]), num_machines)
    assert len(warnings) == num_machines, "one warning on every machine"
    for text in warnings:
        assert _named(text) == {0: "Column_0"}
        assert (
            "Shuffle the rows (for ranking, whole queries with their group sizes) unless the split is intended" in text
        )


@pytest.mark.parametrize("num_machines", [2, 4])
def test_sorted_by_a_noise_feature_names_only_that_feature(num_machines):
    X, y = issue_data(np.random.default_rng(1), 6000)
    warnings = _warnings_for(X, y, np.argsort(X[:, 3]), num_machines)
    assert len(warnings) == num_machines
    assert set(_named(warnings[0])) == {3}


@pytest.mark.parametrize("num_machines", [2, 4])
def test_the_orderings_of_the_issue(num_machines):
    """Shuffled rows do not warn; rows sorted by a feature do, also when only partly sorted or sorted by the target."""
    rng = np.random.default_rng(2)
    X, y = issue_data(rng, 6000)
    for name, order in issue_orders(rng, X, y).items():
        warnings = _warnings_for(X, y, order, num_machines)
        assert len(warnings) == (0 if name == SHUFFLED else num_machines), name
    assert ORDERS[0] == SHUFFLED


def test_long_warnings_keep_whole_names_and_count_the_rest(tmp_path):
    """Names from a text header, where the 48th byte of a name falls inside a two-byte character."""
    X, y = issue_data(np.random.default_rng(12), 6000)
    X = np.column_stack([X[:, 0] + k for k in range(12)])
    names = ["a" * 47 + f"é_{k:02d}" for k in range(12)]
    paths = []
    for rank, rows in enumerate(split_rows(np.argsort(X[:, 0]), 2)):
        path = tmp_path / f"part{rank}.csv"
        header = ",".join(["y", *names])
        np.savetxt(
            path, np.column_stack([y[rows], X[rows]]), delimiter=",", header=header, comments="", encoding="utf-8"
        )
        paths.append(str(path))
    params = {**PARAMS, "header": True, "label_column": "name:y", "pre_partition": True}
    warnings = _construct([0, 1], lambda rank: flc.Dataset(paths[rank], params=params))
    assert len(warnings) == 2
    named = _named(warnings[0])
    assert named
    assert set(named.values()) == {"a" * 47 + "..."}
    assert f"and {12 - len(named)} more." in warnings[0]


def test_one_warning_per_machine_however_many_features_differ():
    rng = np.random.default_rng(3)
    X, y = issue_data(rng, 6000)
    X = np.column_stack([X, X[:, 0] * 2.0 + 1.0, X[:, 1]])
    warnings = _warnings_for(X, y, np.argsort(X[:, 0]), 2, feature_name=NAMES + ["x4", "x5"])
    assert len(warnings) == 2
    assert "samples of 2 feature(s)" in warnings[0]
    assert set(_named(warnings[0])) == {0, 4}


@pytest.mark.parametrize("num_machines", [2, 3, 8])
def test_shuffled_rows_never_warn(num_machines):
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        X = feature_mix(rng, 4000)
        y = rng.standard_normal(4000)
        warnings = _warnings_for(X, y, rng.permutation(4000), num_machines, feature_name="auto")
        assert warnings == [], f"seed {seed}"


@pytest.mark.parametrize("columns", [list(range(20)), [6]])
def test_the_rounding_of_the_summaries_alone_does_not_warn(columns):
    """Shuffled rows whose 16 quantiles differ by 0.25 in column 6, while the samples differ by 0.20 only.

    With 20 columns the margin over all of them also covers this; with that column alone only the allowance
    for the rounding does.
    """
    rng = np.random.default_rng(19)
    X = rng.uniform(1, 2, (384, 20))
    X = X[rng.permutation(384)][:, columns]
    y = np.arange(384) % 192
    assert _warnings_for(X, y, np.arange(384), 2, feature_name="auto") == []


@pytest.mark.parametrize(("more_stretches", "warns"), [(54, False), (68, True)])
def test_missing_shares_of_samples_larger_than_a_summary(more_stretches, warns):
    """3,840 rows per machine, of which 192 are drawn: one from each stretch of 20 rows.

    Whole stretches are missing, so the drawn share is exact only if every stretch gives one draw. With 1,000
    features the shares of 2 machines must differ by 0.29: 54/192 (0.28) stays below, 68/192 (0.35) is above.
    """
    rng = np.random.default_rng(13)
    X = rng.standard_normal((2 * 3840, 1000))
    X[: 48 * 20] = np.nan
    X[3840 : 3840 + (48 + more_stretches) * 20] = np.nan
    warnings = _warnings_for(X, rng.standard_normal(len(X)), np.arange(len(X)), 2, feature_name="auto")
    assert len(warnings) == (2 if warns else 0)
    if warns:
        assert "samples of 1000 feature(s)" in warnings[0]
        assert ", missing)" in warnings[0]


def test_small_samples_do_not_warn():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 3))
    warnings = _warnings_for(X, X[:, 0], rng.permutation(120), 4, params={"min_data_in_leaf": 1}, feature_name="auto")
    assert warnings == []


def test_a_tiny_partition_does_not_silence_the_others():
    """Sorted shards of 5,000, 4,995 and 5 rows: the two large ones differ, the tiny one has no evidence."""
    rng = np.random.default_rng(9)
    X, y = issue_data(rng, 10000)
    order = np.argsort(X[:, 0])
    parts = [order[:5000], order[5000:9995], order[9995:]]
    warnings = _construct(
        parts,
        lambda rows: flc.Dataset(X[rows], label=y[rows], feature_name=NAMES, params={**PARAMS, "min_data_in_leaf": 1}),
    )
    assert len(warnings) == 3
    assert set(_named(warnings[0])) == {0}


def test_disjoint_timestamps_are_told_apart():
    """Event times of 64-bit precision that a 32-bit float cannot tell apart (all of them round to one value)."""
    rng = np.random.default_rng(11)
    first = 1700000000.0 + 10.0 * rng.random(10000)
    X = np.column_stack([np.concatenate([first, first + 10.0]), rng.standard_normal(20000)])
    y = rng.standard_normal(20000)
    assert len(np.unique(X[:, 0].astype(np.float32))) < 10
    warnings = _warnings_for(X, y, np.arange(20000), 2, feature_name=["time", "noise"])
    assert len(warnings) == 2
    assert set(_named(warnings[0])) == {0}


def test_missing_values_on_one_machine_only_are_named():
    X, y = issue_data(np.random.default_rng(4), 4000)
    X[: len(y) // 2, 2] = np.nan  # the first half of the rows, which one of two machines holds, lacks x2
    warnings = _warnings_for(X, y, np.arange(len(y)), 2)
    assert len(warnings) == 2
    assert set(_named(warnings[0])) == {2}
    assert re.search(r"feature 2 'Column_2' \(1\.00, machine [01], missing\)", warnings[0])


def test_sparse_input_is_checked():
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(5)
    X, y = issue_data(rng, 6000)
    X = np.where(rng.random(X.shape) < 0.5, 0.0, X)
    warnings = _construct(
        split_rows(np.argsort(X[:, 0]), 2),
        lambda rows: flc.Dataset(sparse.csr_matrix(X[rows]), label=y[rows], feature_name=NAMES, params=PARAMS),
    )
    assert len(warnings) == 2
    assert set(_named(warnings[0])) == {0}


@pytest.mark.parametrize("two_round", [False, True])
def test_text_files_are_checked(tmp_path, two_round):
    X, y = issue_data(np.random.default_rng(6), 4000)
    paths = []
    for rank, rows in enumerate(split_rows(np.argsort(X[:, 0]), 2)):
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
    X, y = issue_data(np.random.default_rng(8), 6000)
    warnings = _warnings_for(X, y, np.argsort(X[:, 1]), 2, feature_name="auto")
    assert len(warnings) == 2
    assert _named(warnings[0]) == {1: "Column_1"}

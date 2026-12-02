import hashlib

import numpy as np
import pytest
from scipy import sparse

import falcata as flc


def _model_trees_md5(bst: flc.Booster) -> str:
    # Strip trailing `parameters:` block because it records `num_threads`.
    model_str = bst.model_to_string().split("\nparameters:\n", 1)[0]
    return hashlib.md5(model_str.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("num_leaves", [15, 63, 255])
@pytest.mark.parametrize("max_bin", [15, 255])
def test_cpu_partition_thread_invariance_regression_and_missing(num_leaves, max_bin):
    rng = np.random.default_rng(101)
    n, p = 4000, 12
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[rng.random((n, p)) < 0.08] = np.nan
    X[rng.random((n, p)) < 0.15] = 0.0
    y = (
        0.7 * np.nan_to_num(X[:, 0])
        - 0.4 * np.nan_to_num(X[:, 1])
        + 0.3 * np.nan_to_num(X[:, 2] * X[:, 3])
        + rng.standard_normal(n).astype(np.float32) * 0.25
    ).astype(np.float32)

    md5s = []
    preds = []
    for nt in (1, 4, 8):
        params = {
            "objective": "regression",
            "device_type": "cpu",
            "num_leaves": num_leaves,
            "max_bin": max_bin,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "force_col_wise": True,
            "deterministic": True,
            "num_threads": nt,
            "seed": 7,
            "verbose": -1,
        }
        ds = flc.Dataset(
            X,
            label=y,
            params={
                "device_type": "cpu",
                "max_bin": max_bin,
                "deterministic": True,
                "num_threads": nt,
            },
        )
        bst = flc.train(params, ds, num_boost_round=15)
        md5s.append(_model_trees_md5(bst))
        preds.append(bst.predict(X, device="cpu"))
    assert md5s[0] == md5s[1] == md5s[2]
    assert np.array_equal(preds[0], preds[1])
    assert np.array_equal(preds[0], preds[2])


@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_cpu_partition_thread_invariance_categorical_low_and_high_card(objective):
    rng = np.random.default_rng(202)
    n = 4000
    X = rng.standard_normal((n, 10)).astype(np.float32)
    # Mix of 4-bit (<16), <=64, <=256, and >256 cardinalities
    cards = [6, 14, 40, 120, 320]
    cat_cols = list(range(len(cards)))
    for c, card in enumerate(cards):
        X[:, c] = rng.integers(0, card, size=n).astype(np.float32)
    raw = (
        ((X[:, 0].astype(np.int32) % 3) - 1) * 0.6
        + ((X[:, 2].astype(np.int32) % 5) - 2) * 0.3
        + ((X[:, 4].astype(np.int32) % 7) - 3) * 0.2
        + 0.5 * X[:, 5]
        + rng.standard_normal(n).astype(np.float32) * 0.4
    )
    y = (raw > 0).astype(np.float32) if objective == "binary" else raw.astype(np.float32)

    md5s = []
    preds = []
    for nt in (1, 4):
        params = {
            "objective": objective,
            "device_type": "cpu",
            "num_leaves": 63,
            "min_data_in_leaf": 10,
            "max_bin": 512,
            "learning_rate": 0.1,
            "force_col_wise": True,
            "deterministic": True,
            "num_threads": nt,
            "seed": 11,
            "verbose": -1,
        }
        ds = flc.Dataset(
            X,
            label=y,
            categorical_feature=cat_cols,
            params={
                "device_type": "cpu",
                "max_bin": 512,
                "deterministic": True,
                "num_threads": nt,
            },
        )
        bst = flc.train(params, ds, num_boost_round=12)
        md5s.append(_model_trees_md5(bst))
        preds.append(bst.predict(X, device="cpu"))
    assert md5s[0] == md5s[1]
    assert np.array_equal(preds[0], preds[1])


def test_cpu_partition_thread_invariance_sparse_and_bagging():
    rng = np.random.default_rng(303)
    n, p = 3500, 20
    dense = rng.standard_normal((n, p)).astype(np.float32)
    dense[rng.random((n, p)) < 0.88] = 0.0
    X_csc = sparse.csc_matrix(dense)
    y = (dense[:, 0] * 1.2 - dense[:, 1] * 0.8 + rng.standard_normal(n) * 0.3).astype(np.float32)

    for extra in (
        {},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
        {"data_sample_strategy": "goss", "top_rate": 0.2, "other_rate": 0.2},
    ):
        md5s = []
        preds = []
        for nt in (1, 4):
            params = {
                "objective": "regression",
                "device_type": "cpu",
                "num_leaves": 63,
                "min_data_in_leaf": 10,
                "learning_rate": 0.1,
                "force_col_wise": True,
                "deterministic": True,
                "num_threads": nt,
                "seed": 19,
                "verbose": -1,
                **extra,
            }
            ds = flc.Dataset(
                X_csc,
                label=y,
                params={"device_type": "cpu", "deterministic": True, "num_threads": nt},
            )
            bst = flc.train(params, ds, num_boost_round=10)
            md5s.append(_model_trees_md5(bst))
            preds.append(bst.predict(X_csc, device="cpu"))
        assert md5s[0] == md5s[1]
        assert np.array_equal(preds[0], preds[1])

    # Non-deterministic GOSS exercises ParallelPartitionRunner<data_size_t, false> directly.
    for nt in (1, 4):
        params = {
            "objective": "regression",
            "device_type": "cpu",
            "num_leaves": 31,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "force_col_wise": True,
            "data_sample_strategy": "goss",
            "top_rate": 0.2,
            "other_rate": 0.2,
            "num_threads": nt,
            "seed": 19,
            "verbose": -1,
        }
        ds = flc.Dataset(X_csc, label=y, params={"device_type": "cpu", "num_threads": nt})
        bst = flc.train(params, ds, num_boost_round=6)
        pred = bst.predict(X_csc, device="cpu")
        assert np.all(np.isfinite(pred))

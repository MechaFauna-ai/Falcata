"""Multi-target vector leaves with ``cuda_precision=fp32``.

The histograms are in single precision only where the split search tolerates their rounding errors. Elsewhere, training
keeps double precision and says so.
"""

import numpy as np
import pytest

import falcata as flc

from . import test_era_multi_target as era_data
from .test_vector_leaf_regularization import IS_CUDA, check_against_reference, make_data, to_classes, train

pytestmark = pytest.mark.skipif(not IS_CUDA, reason="cuda_precision is a CUDA option")

FP32 = {"cuda_precision": "fp32", "cuda_plan": "auto", "verbosity": 2}
ENGAGED = "fp32 histogram mode engaged"
WARNING = "cuda_precision=fp32 has no effect"
OPTIONS = {
    "plain": {},
    "l1": {"lambda_l1": 3.0, "path_smooth": 5.0},
    "max_delta_step": {"max_delta_step": 0.5},
    "extra": {"extra_trees": True},
}


def assert_uses_fp32(log):
    assert ENGAGED in log
    assert WARNING not in log


def assert_keeps_fp64(log, reason):
    assert ENGAGED not in log
    if reason != "quantized gradients":  # that warning is given for every parsed set of parameters
        assert log.count(WARNING) == 1
    assert reason in log[log.index(WARNING) :].splitlines()[0]


@pytest.mark.parametrize("growth", [{"num_leaves": 9}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
@pytest.mark.parametrize("name", list(OPTIONS))
def test_fp32_matches_brute_force_reference(name, growth, capsys):
    check_against_reference("cuda", 17, {**OPTIONS[name], **growth, **FP32})
    assert_uses_fp32(capsys.readouterr().out)


@pytest.mark.parametrize("weighted", [False, True], ids=["equal", "uneven"])
@pytest.mark.parametrize("objective", ["multi_regression", "multiclass"])
@pytest.mark.parametrize("extra", [{}, {"max_depth": 6}, {"max_bin": 63}], ids=str)
def test_fp32_model_is_as_good_as_fp64(extra, objective, weighted, capsys):
    """Single precision can choose another split when two gains are nearly equal, so the models' errors are compared."""
    X, Y = make_data(11, n=3000)
    label = to_classes(Y) if objective == "multiclass" else Y
    weight = np.exp(np.random.default_rng(3).normal(size=len(X))).astype(np.float32) if weighted else None
    error = {}
    for precision in ("fp64", "fp32"):
        params = {"objective": objective, "num_class": 3, **extra, **FP32, "cuda_precision": precision}
        bst = train("cuda", X, label, params, rounds=20, weight=weight, keep_data=True)
        pred = bst.predict(X)
        np.testing.assert_allclose(bst._Booster__inner_predict(data_idx=0), pred, rtol=1e-4, atol=1e-4)
        if objective == "multiclass":
            loss = -np.log(pred[np.arange(len(X)), label])
        else:
            loss = np.mean((pred - Y) ** 2, axis=1)
        error[precision] = np.average(loss, weights=weight)
    assert_uses_fp32(capsys.readouterr().out)
    assert error["fp32"] < 1.05 * error["fp64"]


def missing_labels(Y):
    Y = Y.copy()
    Y[::3, 0] = np.nan
    return Y


FALLBACKS = {
    "missing_labels": ({}, "missing labels"),
    "local_imputation": ({"missing_value_policy": "local_imputation"}, "missing_value_policy"),
    "random_local_imputation": ({"missing_value_policy": "random_local_imputation"}, "missing_value_policy"),
    "monotone": ({"monotone_constraints": [1, 0, -1, 0, 0]}, "monotone_constraints"),
    "gpu_use_dp": ({"gpu_use_dp": True}, "gpu_use_dp"),
    "deterministic": ({"deterministic": True}, "deterministic histograms"),
    "deterministic_plan": ({"cuda_plan": "auto,nonquant_deterministic:on"}, "deterministic histograms"),
    "categorical": ({}, "categorical features"),
    "quantized": ({"quant_mode": "fixedpoint"}, "quantized gradients"),
}


@pytest.mark.parametrize("name", list(FALLBACKS))
def test_other_cases_keep_double_precision(name, capsys):
    extra, reason = FALLBACKS[name]
    cat = (1,) if name == "categorical" else ()
    X, Y = make_data(23, cat=cat)
    Y = missing_labels(Y) if name == "missing_labels" else Y
    pred = {}
    for precision in ("fp64", "fp32"):
        capsys.readouterr()
        params = {**FP32, "cuda_precision": precision, "num_leaves": 9, **extra}
        pred[precision] = train("cuda", X, Y, params, cat=cat).predict(X)
        log = capsys.readouterr().out
        if precision == "fp64":
            assert WARNING not in log
        else:
            assert_keeps_fp64(log, reason)
    np.testing.assert_allclose(pred["fp32"], pred["fp64"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("extra", "reason"),
    [({"era_split_mode": "mean"}, "era_split_mode"), ({"objective": "era_corr"}, "Hessian per target")],
    ids=["split_mode", "era_corr"],
)
def test_eras_keep_double_precision(extra, reason, capsys):
    X, Y, era = era_data.make_data()
    params = era_data.make_params("cuda", **{"mode": extra.get("era_split_mode", "none"), **FP32})
    params.update(extra)
    era_data.train(params, X, Y, era)
    assert_keeps_fp64(capsys.readouterr().out, reason)


@pytest.mark.parametrize("name", ["local_imputation", "random_local_imputation", "monotone"])
def test_a_reset_to_an_unsupported_option_goes_back_to_double_precision(name, capsys):
    extra, reason = FALLBACKS[name]
    X, Y = make_data(29)
    if name == "monotone":  # the trees before the reset must satisfy the constraints too
        extra = {"monotone_constraints": [1, 0, 0, 0, 0]}
        X, Y = make_data(29, nan=False)
        Y += 3.0 * X[:, [0]]
    pred = {}
    for precision in ("fp64", "fp32"):
        capsys.readouterr()
        params = {**FP32, "cuda_precision": precision, "num_leaves": 9}

        def change(env):
            if env.iteration == 2:
                env.model.reset_parameter(extra)

        change.before_iteration = True
        pred[precision] = train("cuda", X, Y, params, rounds=6, callbacks=[change]).predict(X)
    log = capsys.readouterr().out
    assert log.index(ENGAGED) < log.index(WARNING)
    assert reason in log[log.index(WARNING) :].splitlines()[0]
    np.testing.assert_allclose(pred["fp32"], pred["fp64"], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("first", ["fp64", "fp32"])
def test_a_reset_of_cuda_precision(first, capsys):
    """fp64 takes effect during training. fp32 does not, which gives a warning."""
    X, Y = make_data(31)
    second = "fp32" if first == "fp64" else "fp64"
    pred = {}
    for name, sequence in {"constant": ["fp64"] * 6, "changed": [first] * 3 + [second] * 3}.items():
        capsys.readouterr()
        params = {**FP32, "cuda_precision": sequence[0], "num_leaves": 9}
        bst = train("cuda", X, Y, params, 6, callbacks=[flc.reset_parameter(cuda_precision=sequence)])
        pred[name] = bst.predict(X)
    log = capsys.readouterr().out
    assert (ENGAGED in log) == (first == "fp32")
    assert log.count(WARNING) == (first == "fp64")
    np.testing.assert_allclose(pred["changed"], pred["constant"], rtol=1e-4, atol=1e-4)


SMALL = {
    **FP32,
    "cuda_plan": "auto,nonquant_hist_cost:off",
    "min_data_in_leaf": 1,
    "min_sum_hessian_in_leaf": 0.0,
    "num_leaves": 4,
}


def test_a_target_without_labels_in_a_node_adds_no_gain():
    """The left node has no labels of target 0: a rounding error of the subtraction there must not count as gain."""
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    Y = np.array([[np.nan, 0.0], [np.nan, 0.0], [5000.0, 0.0], [11000.0, 0.0]])
    weight = np.array([0.5, 0.5, 0.4, 0.6], dtype=np.float32)
    bst = train("cuda", X, Y, SMALL, 1, weight=weight)
    assert bst.dump_model()["tree_info"][0]["num_leaves"] == 1


def test_uneven_weights_with_local_imputation_match_fp64():
    """The row counts of the two sides come from the rows' share of the Hessian, not from quantized units."""
    X = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [2.0], [np.nan]])
    Y = np.stack([[3.0] * 3 + [-1.0] * 5] * 2, axis=1)
    weight = np.array([1, 1, 1, 4, 4, 2, 2, 1], dtype=np.float32) / 16
    roots = []
    for precision in ("fp64", "fp32"):
        params = {
            **SMALL,
            "min_data_in_leaf": 2,
            "missing_value_policy": "local_imputation",
            "cuda_precision": precision,
        }
        tree = train("cuda", X, Y, params, 1, weight=weight).dump_model()["tree_info"][0]["tree_structure"]
        roots.append((tree["threshold"], tree["split_gain"]))
    assert roots[0] == roots[1]


def test_weighted_local_imputation_with_one_row_per_leaf_splits_as_fp64():
    """The left side has 4 * 1 / 8 rows by its Hessian, which rounds to one row, not to zero."""
    X = np.array([[0.0], [1.0], [1.0], [np.nan]])
    Y = np.array([[0.0, 0.0], [10.0, -10.0], [10.0, -10.0], [10.0, -10.0]])
    weight = np.array([1.0, 3.0, 3.0, 1.0], dtype=np.float32)
    pred = {}
    for precision in ("fp64", "fp32"):
        params = {**SMALL, "missing_value_policy": "local_imputation", "cuda_precision": precision}
        bst = train("cuda", X, Y, params, 1, weight=weight)
        assert bst.dump_model()["tree_info"][0]["num_leaves"] == 2
        pred[precision] = bst.predict(X)
    np.testing.assert_allclose(pred["fp32"], pred["fp64"], rtol=1e-6)

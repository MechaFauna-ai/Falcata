"""Multi-target vector leaves with ``cuda_precision=fp32``."""

import numpy as np
import pytest

from .test_vector_leaf_regularization import IS_CUDA, check_against_reference, make_data, to_classes, train

pytestmark = pytest.mark.skipif(not IS_CUDA, reason="cuda_precision is a CUDA option")

OPTIONS = {
    "plain": {},
    "l1": {"lambda_l1": 3.0, "path_smooth": 5.0},
    "extra": {"extra_trees": True},
    "monotone": {"monotone_constraints": [1, 0, -1, 0, 0]},
    "local": {"missing_value_policy": "local_imputation"},
}


@pytest.mark.parametrize("growth", [{"num_leaves": 9}, {"num_leaves": 16, "max_depth": 4}], ids=["leaves", "depth"])
@pytest.mark.parametrize("name", list(OPTIONS))
def test_fp32_matches_brute_force_reference(name, growth):
    check_against_reference("cuda", 17, {**OPTIONS[name], **growth, "cuda_precision": "fp32", "cuda_plan": "auto"})


@pytest.mark.parametrize("scalar", [False, True], ids=["vector", "scalar"])
def test_fp32_warns_where_it_has_no_effect(scalar, capfd):
    X, Y = make_data(5, n=1500)
    cases = [{"tree_growth": "oblivious", "max_depth": 3, "quant_mode": "fixedpoint"}]
    if scalar:
        Y = Y[:, 0]
    else:
        cases.append({"quant_mode": "fixedpoint"})
    objective = {"objective": "regression", "tree_mode": "scalar"} if scalar else {}
    for case in cases:
        models = {}
        for precision in ("fp64", "fp32"):
            params = {**objective, **case, "cuda_precision": precision, "verbosity": 0}
            models[precision] = train("cuda", X, Y, params).predict(X)
            out, err = capfd.readouterr()
            assert ("cuda_precision=fp32 has no effect" in out + err) == (precision == "fp32")
        np.testing.assert_array_equal(models["fp64"], models["fp32"])


@pytest.mark.parametrize("objective", ["multi_regression", "multiclass"])
@pytest.mark.parametrize("extra", [{}, {"max_depth": 6}, {"quant_mode": "fixedpoint"}, {"max_bin": 63}], ids=str)
def test_fp32_model_is_as_good_as_fp64(extra, objective):
    """Single precision can choose another split when two gains are nearly equal, so the models' errors are compared."""
    X, Y = make_data(11, n=3000)
    label = to_classes(Y) if objective == "multiclass" else Y
    error = {}
    for precision in ("fp64", "fp32"):
        params = {"objective": objective, "num_class": 3, "cuda_plan": "auto", **extra, "cuda_precision": precision}
        bst = train("cuda", X, label, params, rounds=20, keep_data=True)
        pred = bst.predict(X)
        np.testing.assert_allclose(bst._Booster__inner_predict(data_idx=0), pred, rtol=1e-4, atol=1e-4)
        if objective == "multiclass":
            error[precision] = -np.log(pred[np.arange(len(X)), label]).mean()
        else:
            error[precision] = np.mean((pred - Y) ** 2)
    assert error["fp32"] < 1.05 * error["fp64"]

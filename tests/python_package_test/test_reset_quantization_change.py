# coding: utf-8
"""A parameter reset may not switch quantized training on, off, or between modes.

The tree learners choose quantized or float histogram storage, the gradient
discretizer and the split-search functions once, at Init. Booster::ResetConfig
rebuilt none of them (FeatureHistogram::ResetConfig does not even compare
use_quantized_grad), so switching quantization through reset_parameter left
the CUDA learner without a discretizer or with stale quantized buffers. The
reset is now rejected with a clear error.
"""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _booster(**params):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    p = {"objective": "regression", "verbose": -1, **params}
    booster = flc.Booster(p, flc.Dataset(X, label=X[:, 0], params=p))
    booster.update()
    return booster


def test_unrelated_reset_still_allowed_cpu():
    booster = _booster(device_type="cpu")
    booster.reset_parameter({"learning_rate": 0.05, "num_leaves": 15})
    booster.update()


def test_boolean_only_quantization_change_on_reset_raises_cpu():
    booster = _booster(device_type="cpu")
    with pytest.raises(FalcataError, match="Cannot change quantized training"):
        booster.reset_parameter({"use_quantized_grad": True})
    qbooster = _booster(device_type="cpu", quant_mode="fixedpoint")
    with pytest.raises(FalcataError, match="Cannot change quantized training"):
        qbooster.reset_parameter({"use_quantized_grad": False})


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("initial", "reset"),
    [
        ({"quant_mode": "none"}, {"quant_mode": "stochastic"}),
        ({}, {"quant_mode": "auto", "use_quantized_grad": True}),
        ({"deterministic": True, "use_quantized_grad": False}, {"use_quantized_grad": True}),
        ({"deterministic": True}, {"use_quantized_grad": False}),
        ({"quant_mode": "stochastic"}, {"use_quantized_grad": False}),
        ({"quant_mode": "stochastic"}, {"quant_mode": "none"}),
        ({"quant_mode": "stochastic"}, {"quant_mode": "fixedpoint"}),
    ],
)
def test_quantization_change_on_reset_raises_cuda(initial, reset):
    booster = _booster(device_type="cuda", **initial)
    with pytest.raises(FalcataError, match="Cannot change quantized training"):
        booster.reset_parameter(reset)
    booster.reset_parameter({"learning_rate": 0.05})
    booster.update()


@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_reset_parameter_preserves_deterministic_fixedpoint_auto_bins_cpu(objective):
    """Issue #1360: an unrelated reset_parameter must not drop quant_bins_from_auto."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    if objective == "regression":
        y = X[:, 0] + 0.3 * rng.normal(size=1500) + 4.0
    else:
        y = (X[:, 0] + 0.3 * rng.normal(size=1500) > 0.0).astype(np.float64)
    params = {
        "objective": objective,
        "device_type": "cpu",
        "deterministic": True,
        "quant_mode": "fixedpoint",
        "learning_rate": 0.2,
        "num_leaves": 8,
        "verbosity": -1,
    }
    preds = []
    for mode in ("no_reset", "reset_before", "reset_mid"):
        booster = flc.Booster(params, flc.Dataset(X, y, params=params))
        if mode == "reset_before":
            booster.reset_parameter({"learning_rate": 0.2})
        for it in range(4):
            if mode == "reset_mid" and it == 2:
                booster.reset_parameter({"learning_rate": 0.2})
            booster.update()
        preds.append(booster.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])

    # reset_parameter callback (e.g. learning-rate schedule) takes the same path.
    b_cb = flc.train(
        params,
        flc.Dataset(X, y, params=params),
        num_boost_round=4,
        callbacks=[flc.reset_parameter(learning_rate=lambda _it: 0.2)],
    )
    np.testing.assert_array_equal(preds[0], b_cb.predict(X))

    # Empty string value for num_grad_quant_bins is ignored and must preserve auto.
    b_empty = flc.Booster(params, flc.Dataset(X, y, params=params))
    b_empty.reset_parameter({"num_grad_quant_bins": ""})
    for _ in range(4):
        b_empty.update()
    np.testing.assert_array_equal(preds[0], b_empty.predict(X))

    # Explicitly setting num_grad_quant_bins (or its alias quant_bins) to 64 must turn off auto.
    for key in ("num_grad_quant_bins", "quant_bins"):
        b_explicit_init = flc.Booster({**params, key: 64}, flc.Dataset(X, y, params=params))
        b_explicit_reset = flc.Booster(params, flc.Dataset(X, y, params=params))
        b_explicit_reset.reset_parameter({key: 64})
        for _ in range(4):
            b_explicit_init.update()
            b_explicit_reset.update()
        np.testing.assert_array_equal(b_explicit_init.predict(X), b_explicit_reset.predict(X))
        if objective == "regression":
            # Auto raised to 2048 differs from explicit 64 on regression at equal iteration count.
            assert not np.array_equal(preds[0], b_explicit_reset.predict(X))


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["fixedpoint", None])
def test_reset_parameter_preserves_deterministic_fixedpoint_auto_bins_cuda(quant_mode):
    """Issue #1360 on CUDA, including ResetIsConstantHessian after a partial reset."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    y = X[:, 0] + 0.3 * rng.normal(size=1500) + 4.0
    w = rng.uniform(0.5, 2.0, size=1500)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "deterministic": True,
        "learning_rate": 0.2,
        "num_leaves": 8,
        "verbosity": -1,
    }
    if quant_mode is not None:
        params["quant_mode"] = quant_mode

    # 1. No-op learning_rate reset before and during training must match bit-for-bit.
    preds = []
    for mode in ("no_reset", "reset_before", "reset_mid"):
        booster = flc.Booster(params, flc.Dataset(X, y, params=params))
        if mode == "reset_before":
            booster.reset_parameter({"learning_rate": 0.2})
        for it in range(4):
            if mode == "reset_mid" and it == 2:
                booster.reset_parameter({"learning_rate": 0.2})
            booster.update()
        preds.append(booster.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])

    # 2. Resetting learning_rate then switching constant->non-constant hessians via set_weight
    # triggers ResolveQuantBins; quant_bins_from_auto must stay true (256 bins, not 64).
    ds_ref = flc.Dataset(X, y, weight=w, params=params)
    b_ref = flc.Booster(params, ds_ref)
    ds_after = flc.Dataset(X, y, params=params)
    b_after = flc.Booster(params, ds_after)
    b_after.reset_parameter({"learning_rate": 0.2})
    ds_after.set_weight(w)
    for _ in range(3):
        b_ref.update()
        b_after.update()
    np.testing.assert_array_equal(b_ref.predict(X), b_after.predict(X))

"""device_type=gpu selected the legacy OpenCL backend, which was removed.

``gpu`` now logs a deprecation warning and then behaves exactly as ``device_type=cuda``: the same model on a CUDA
build, the same error on a build without CUDA. The OpenCL-era parameter names still parse, so LightGBM parameter
files and models that carry them keep loading (Falcata stays interoperable with LightGBM parameter names).
"""

import numpy as np
import pytest

import falcata as flc

_ROUTED = "device_type=gpu (the OpenCL backend) has been removed; routing to device_type=cuda"


class _Capture:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(str(msg))

    def warning(self, msg):
        self.lines.append(str(msg))


@pytest.fixture
def captured_log():
    previous = (flc.basic._LOGGER, flc.basic._INFO_METHOD_NAME, flc.basic._WARNING_METHOD_NAME)
    capture = _Capture()
    flc.register_logger(capture)
    yield capture
    flc.register_logger(*previous)


def _data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    return X, (X[:, 0] > 0).astype(np.float64)


def _train(device_key, device_value):
    """Model text of a short deterministic run, or the error it raised."""
    X, y = _data()
    params = {"objective": "binary", device_key: device_value, "deterministic": True, "seed": 1, "verbose": 0}
    try:
        return "ok", flc.train(params, flc.Dataset(X, y), num_boost_round=3).model_to_string()
    except flc.basic.FalcataError as e:
        return "error", str(e)


@pytest.mark.parametrize("key", ["device_type", "device"])
@pytest.mark.parametrize("value", ["gpu", "GPU"])
def test_device_type_gpu_warns_and_behaves_as_cuda(key, value, captured_log):
    expected = _train("device_type", "cuda")
    assert not any(_ROUTED in line for line in captured_log.lines)
    got = _train(key, value)
    assert any(_ROUTED in line for line in captured_log.lines)
    # identical model text (it records device_type: cuda) on a CUDA build; the same error without CUDA
    assert got == expected


def test_opencl_parameter_names_still_parse():
    X, y = _data()
    params = {"objective": "binary", "device_type": "cpu", "gpu_platform_id": 0, "gpu_use_dp": True, "verbose": -1}
    bst = flc.train(params, flc.Dataset(X, y), num_boost_round=2)
    assert bst.num_trees() == 2


def test_model_saved_with_device_type_gpu_still_loads_and_predicts():
    X, y = _data()
    params = {"objective": "binary", "device_type": "cpu", "verbose": -1}
    bst = flc.train(params, flc.Dataset(X, y), num_boost_round=3)
    text = bst.model_to_string()
    assert "[device_type: cpu]" in text
    assert "[gpu_platform_id: -1]" in text
    # what a LightGBM model trained with the OpenCL backend writes
    legacy = text.replace("[device_type: cpu]", "[device_type: gpu]").replace(
        "[gpu_platform_id: -1]", "[gpu_platform_id: 0]"
    )
    loaded = flc.Booster(model_str=legacy)
    np.testing.assert_array_equal(loaded.predict(X, device="cpu"), bst.predict(X, device="cpu"))

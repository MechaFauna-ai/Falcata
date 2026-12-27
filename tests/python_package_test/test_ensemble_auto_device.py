# coding: utf-8
"""An unset device_type means auto in Ensemble and DiverseEnsemble too: a usable GPU, otherwise the CPU (#1148)."""

import os
import subprocess
import sys

import pytest

_SCRIPT = """
import sys
import numpy as np
import falcata as flc

which, device = sys.argv[1:]
rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5))
y = X[:, 0] + rng.normal(size=600)
P = {"objective": "regression", "num_leaves": 7, "num_threads": 2}
kw = {}
if device.startswith("alias:"):
    P["device"] = device[6:]
elif device != "unset":
    kw["device_type"] = device
if which == "ensemble":
    model = flc.Ensemble({**P, **kw}, members=flc.Bags(k=2), num_boost_round=3)
else:
    model = flc.DiverseEnsemble(task="regression", preset="fast", num_boost_round=3, base_params=P, **kw)
model.fit(X, y)
assert np.all(np.isfinite(model.predict(X)))
"""


def _run_without_gpu(which, device):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, which, device],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="CUDA_VISIBLE_DEVICES does not hide a Metal GPU")
@pytest.mark.parametrize("which", ["ensemble", "diverse"])
def test_unset_device_type_uses_the_cpu_without_a_gpu(which):
    res = _run_without_gpu(which, "unset")
    assert res.returncode == 0, res.stderr[-2000:]
    assert "device_type is unset: training the ensemble on cpu" in res.stdout + res.stderr


@pytest.mark.parametrize("which", ["ensemble", "diverse"])
def test_device_alias_is_respected(which):
    res = _run_without_gpu(which, "alias:cpu")
    assert res.returncode == 0, res.stderr[-2000:]
    assert "device_type is unset" not in res.stdout + res.stderr


@pytest.mark.parametrize("which", ["ensemble", "diverse"])
@pytest.mark.parametrize("device", ["cuda", "gpu", "alias:cuda"])
def test_explicit_cuda_fails_without_a_gpu(which, device):
    # also in a build without CUDA, where DiverseEnsemble used to train on the CPU (#1230)
    res = _run_without_gpu(which, device)
    assert res.returncode != 0
    assert "CUDA" in res.stderr


@pytest.mark.skipif(sys.platform == "darwin", reason="a Metal build can train on Metal")
@pytest.mark.parametrize("which", ["ensemble", "diverse"])
def test_explicit_metal_fails_in_a_build_without_metal(which):
    res = _run_without_gpu(which, "metal")
    assert res.returncode != 0
    assert "requires a Metal build" in res.stderr


@pytest.mark.skipif(sys.platform == "darwin", reason="CUDA_VISIBLE_DEVICES does not hide a Metal GPU")
@pytest.mark.parametrize("which", ["ensemble", "diverse"])
def test_auto_uses_the_cpu_without_a_gpu(which):
    res = _run_without_gpu(which, "auto")
    assert res.returncode == 0, res.stderr[-2000:]

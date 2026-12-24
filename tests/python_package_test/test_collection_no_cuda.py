# coding: utf-8
"""Collecting the test suite must not initialize CUDA or build a Dataset.

The nightly runs the CUDA suite with ``pytest --forked``: the parent collects every module, then forks a child per
test. A process forked after its parent initialized CUDA cannot use the GPU, so one module that touches CUDA at import
(a device probe in a skip condition, a module-level training run) makes every CUDA test after it fail.

Building a Dataset, loading a model or predicting at import also starts the OpenMP threads of the parent. A forked child
has none of them, so its first parallel region waits forever.

This collects the suite the way the nightly does (TASK=cuda) in a fresh interpreter and checks that the CUDA predictor
probe never ran there, which holds on every build and machine. On Linux it also checks the process maps and open file
descriptors: an initialized CUDA driver has libcuda mapped and /dev/nvidia* open. Dataset construction, Booster creation
and loading, and Booster.predict are recorded as calls, so a module that makes one is found on a CPU-only build too, even
if it catches the error.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]

_COLLECT = r"""
import json
import os
import sys

import pytest

from falcata import basic

native_calls_from = set()


def record_calls(owner, method):
    original = getattr(owner, method)

    def recording(*args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None:
            name = os.path.basename(frame.f_code.co_filename)
            if name.startswith("test_") or name == "conftest.py":
                native_calls_from.add(f"{name}: {owner.__name__}.{method}")
            frame = frame.f_back
        return original(*args, **kwargs)

    setattr(owner, method, recording)


record_calls(basic.Dataset, "construct")
# __init__ also covers a Booster loaded from a model file
for method in ("__init__", "model_from_string", "predict"):
    record_calls(basic.Booster, method)

rc = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *sys.argv[1:]])

state = {
    "rc": int(rc),
    "native_calls_from": sorted(native_calls_from),
    "probed": basic._CUDA_PREDICTOR_USABLE is not None,
    "libcuda": [],
    "nvidia_fds": [],
}
if sys.platform.startswith("linux"):
    with open("/proc/self/maps") as maps:
        state["libcuda"] = sorted({line.split()[-1] for line in maps if "libcuda.so" in line})
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/dev/nvidia"):
            state["nvidia_fds"].append(target)
print("COLLECT_STATE " + json.dumps(state))
"""


def test_collecting_the_suite_does_not_initialize_cuda_or_build_a_dataset():
    result = subprocess.run(
        [sys.executable, "-c", _COLLECT, str(_TESTS / "python_package_test"), str(_TESTS / "c_api_test")],
        cwd=_TESTS.parent,
        env={**os.environ, "TASK": "cuda"},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("COLLECT_STATE ")]
    assert lines, result.stdout[-4000:] + result.stderr[-4000:]
    state = json.loads(lines[-1].removeprefix("COLLECT_STATE "))
    assert state["rc"] == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert not state["native_calls_from"], f"test modules call into Falcata at import: {state['native_calls_from']}"
    assert not state["probed"], "a test module calls basic._cuda_predictor_usable() at import"
    assert not state["libcuda"], f"collection loaded the CUDA driver: {state['libcuda']}"
    assert not state["nvidia_fds"], f"collection opened NVIDIA devices: {state['nvidia_fds']}"

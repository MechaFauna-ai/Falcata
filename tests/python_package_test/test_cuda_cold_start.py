# coding: utf-8
"""Tests for CUDA cold-start defaults (lazy module loading and startup probe)."""

import os
import subprocess
import sys

import pytest

from falcata.libpath import _find_lib_path

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_import_does_not_mutate_cuda_module_loading():
    """Importing falcata alone must not alter process-wide CUDA env (especially on CPU-only builds)."""
    env = dict(os.environ)
    env.pop("CUDA_MODULE_LOADING", None)
    code = "import os, falcata; print(os.environ.get('CUDA_MODULE_LOADING', 'UNSET'))"
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True, timeout=30).strip()
    assert out == "UNSET"


@_REQUIRES_CUDA
def test_cuda_auto_detect_sets_lazy_via_driver_shim_cuda():
    """First CUDA entry (native C-API auto-detect) installs LAZY via CudaDriverShim before cudart init."""
    lib_path = _find_lib_path()[0]
    env = dict(os.environ)
    env.pop("CUDA_MODULE_LOADING", None)
    code = (
        "import ctypes, sys, numpy as np\n"
        "libc = ctypes.CDLL(None)\n"
        "libc.getenv.restype = ctypes.c_char_p\n"
        "libc.getenv.argtypes = [ctypes.c_char_p]\n"
        "assert libc.getenv(b'CUDA_MODULE_LOADING') is None\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "X = np.zeros((8, 2), dtype=np.float32)\n"
        "out = ctypes.c_void_p()\n"
        "# Empty device_type triggers Config::Set -> CUDADeviceUsableByDefault -> CudaDriverShim::Load\n"
        "rc = lib.FLC_DatasetCreateFromMat(\n"
        "    X.ctypes.data_as(ctypes.c_void_p), 0, 8, 2, 1, b'verbosity=-1', None, ctypes.byref(out)\n"
        ")\n"
        "assert rc == 0\n"
        "lib.FLC_DatasetFree(out)\n"
        "val = libc.getenv(b'CUDA_MODULE_LOADING')\n"
        "print(val.decode() if val else '')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code, lib_path], env=env, text=True, timeout=30).strip()
    assert out == "LAZY"


@_REQUIRES_CUDA
def test_cuda_module_loading_respects_user_override_cuda():
    """Explicit CUDA_MODULE_LOADING=EAGER is preserved across CudaDriverShim::Load."""
    lib_path = _find_lib_path()[0]
    env = dict(os.environ, CUDA_MODULE_LOADING="EAGER")
    code = (
        "import ctypes, sys, numpy as np\n"
        "libc = ctypes.CDLL(None)\n"
        "libc.getenv.restype = ctypes.c_char_p\n"
        "libc.getenv.argtypes = [ctypes.c_char_p]\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "X = np.zeros((8, 2), dtype=np.float32)\n"
        "out = ctypes.c_void_p()\n"
        "rc = lib.FLC_DatasetCreateFromMat(\n"
        "    X.ctypes.data_as(ctypes.c_void_p), 0, 8, 2, 1, b'verbosity=-1', None, ctypes.byref(out)\n"
        ")\n"
        "assert rc == 0\n"
        "lib.FLC_DatasetFree(out)\n"
        "val = libc.getenv(b'CUDA_MODULE_LOADING')\n"
        "print(val.decode() if val else '')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code, lib_path], env=env, text=True, timeout=30).strip()
    assert out == "EAGER"


@_REQUIRES_CUDA
def test_tomek_links_auto_sets_lazy_via_driver_shim_cuda():
    """Calling FLC_FindTomekLinks in auto mode goes through CudaDriverShim before cudart init."""
    lib_path = _find_lib_path()[0]
    env = dict(os.environ)
    env.pop("CUDA_MODULE_LOADING", None)
    code = (
        "import ctypes, sys, numpy as np\n"
        "libc = ctypes.CDLL(None)\n"
        "libc.getenv.restype = ctypes.c_char_p\n"
        "libc.getenv.argtypes = [ctypes.c_char_p]\n"
        "assert libc.getenv(b'CUDA_MODULE_LOADING') is None\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]], dtype=np.float32)\n"
        "y = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)\n"
        "keep = np.zeros(4, dtype=np.uint8)\n"
        "n_links = ctypes.c_int32(0)\n"
        "elapsed = ctypes.c_double(0.0)\n"
        "rc = lib.FLC_FindTomekLinks(\n"
        "    X.ctypes.data_as(ctypes.c_void_p),\n"
        "    y.ctypes.data_as(ctypes.c_void_p),\n"
        "    4, 2, 1, 0, 0,\n"
        "    keep.ctypes.data_as(ctypes.c_void_p),\n"
        "    ctypes.byref(n_links),\n"
        "    ctypes.byref(elapsed),\n"
        ")\n"
        "assert rc == 0\n"
        "val = libc.getenv(b'CUDA_MODULE_LOADING')\n"
        "print(val.decode() if val else '')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code, lib_path], env=env, text=True, timeout=30).strip()
    assert out == "LAZY"

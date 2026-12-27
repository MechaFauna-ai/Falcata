# coding: utf-8
"""CMake must honour an explicit CUDA architecture even when it equals nvcc's default target."""

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE_DIR = Path(__file__).resolve().parents[2]
NVCC = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)

pytestmark = pytest.mark.skipif(
    shutil.which("cmake") is None
    or shutil.which("ninja") is None
    or NVCC is None
    or not (SOURCE_DIR / "CMakeLists.txt").exists(),
    reason="needs cmake, ninja, nvcc and a source checkout",
)


def _configure(build_dir, *args, cudaarchs=None, path_prefix=None):
    env = {k: v for k, v in os.environ.items() if k != "CUDAARCHS"}
    if cudaarchs is not None:
        env["CUDAARCHS"] = cudaarchs
    if path_prefix is not None:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    out = subprocess.run(
        [
            "cmake",
            "-S",
            str(SOURCE_DIR),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DUSE_CUDA=ON",
            "-DUSE_CCACHE=OFF",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    archs = re.findall(r"^-- CUDA_ARCHITECTURES: (.*)$", out.stdout, re.MULTILINE)
    assert len(archs) == 1, out.stdout
    return archs[0]


def test_explicit_cuda_architecture_matching_nvcc_default_is_honoured(tmp_path):
    default = _configure(tmp_path / "default")
    assert default != "75"
    assert _configure(tmp_path / "default") == default
    assert _configure(tmp_path / "default", "-DCMAKE_CUDA_ARCHITECTURES=75") == "75"
    assert _configure(tmp_path / "explicit", "-DCMAKE_CUDA_ARCHITECTURES=75") == "75"
    assert _configure(tmp_path / "explicit") == "75"
    assert _configure(tmp_path / "env", cudaarchs="75") == "75"


@pytest.mark.skipif(platform.machine() != "aarch64", reason="sm_110 (Jetson Thor) is an ARM64 architecture")
def test_portable_arm64_build_covers_jetson_thor(tmp_path):
    # an nvcc too old for --list-gpu-code fails here and prints no codes
    codes = subprocess.run([NVCC, "--list-gpu-code"], capture_output=True, text=True, check=False).stdout.split()
    if "sm_110" not in codes:
        pytest.skip("this CUDA toolkit cannot compile for sm_110")
    # an nvidia-smi that fails: the build sees no GPU, as in a container build stage
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "nvidia-smi").write_text("#!/bin/sh\nexit 1\n")
    (fake_bin / "nvidia-smi").chmod(0o755)
    archs = _configure(tmp_path / "portable", path_prefix=fake_bin).split(";")
    assert "110-real" in archs
    assert "110-virtual" in archs
    assert archs.index("110-virtual") == archs.index("110-real") + 1
    assert archs[-1] == "120-virtual"

# coding: utf-8
"""Tests for the CUDA 13.0 refusal and 13.1-13.2 warning in cmake/CheckCudaToolkitVersion.cmake."""

import subprocess
from pathlib import Path

import pytest

SOURCE_DIR = Path(__file__).resolve().parents[2]
CHECK_CMAKE = SOURCE_DIR / "cmake" / "CheckCudaToolkitVersion.cmake"
CMAKELISTS = SOURCE_DIR / "CMakeLists.txt"


def _run_check(tmp_path: Path, label: str, version: str) -> subprocess.CompletedProcess:
    script = tmp_path / f"check_{label.replace(' ', '_')}_{version}.cmake"
    script.write_text(
        f'include("{CHECK_CMAKE.as_posix()}")\nfalcata_check_cuda_toolkit_version("{label}" "{version}")\n'
    )
    return subprocess.run(
        ["cmake", "-P", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("version", ["13.0.0", "13.0.1", "13.0.88"])
@pytest.mark.parametrize("label", ["CUDA Toolkit", "CUDA compiler"])
def test_refuses_cuda_13_0(tmp_path: Path, label: str, version: str):
    res = _run_check(tmp_path, label, version)
    assert res.returncode != 0
    combined = " ".join((res.stdout + res.stderr).split())
    assert "Use CUDA 13.3 or newer" in combined
    assert f"{label} {version} has a compiler fault that crashes training on sm_120." in combined
    assert "ULEA.HI.X" not in combined
    assert "CUDAConstructHistogramDenseCountBatchedKernel" not in combined


@pytest.mark.parametrize("version", ["13.1.0", "13.1.99", "13.2.0", "13.2.99"])
@pytest.mark.parametrize("label", ["CUDA Toolkit", "CUDA compiler"])
def test_warns_cuda_13_1_and_13_2(tmp_path: Path, label: str, version: str):
    res = _run_check(tmp_path, label, version)
    assert res.returncode == 0, res.stdout + res.stderr
    combined = " ".join((res.stdout + res.stderr).split())
    assert "CMake Warning" in combined
    assert f"{label} {version} is not tested with Falcata" in combined
    assert "CUDA 13.0 has a compiler fault that crashes training on sm_120" in combined
    assert "CUDA 13.3 or newer is recommended" in combined


@pytest.mark.parametrize("version", ["11.8.89", "12.8.0", "12.9.99", "13.3.0", "13.3.73", "13.5.37", "14.0.0"])
def test_accepts_supported_cuda_versions_without_warning(tmp_path: Path, version: str):
    res = _run_check(tmp_path, "CUDA Toolkit", version)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CMake Warning" not in (res.stdout + res.stderr)


def test_cmakelists_wires_cuda_toolkit_version_check():
    text = CMAKELISTS.read_text()
    assert "include(cmake/CheckCudaToolkitVersion.cmake)" in text
    assert 'falcata_check_cuda_toolkit_version("CUDA Toolkit" "${CUDAToolkit_VERSION}")' in text
    assert 'falcata_check_cuda_toolkit_version("CUDA compiler" "${CMAKE_CUDA_COMPILER_VERSION}")' in text

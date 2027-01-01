# coding: utf-8
"""Tests for the CUDA 13.0 refusal, 13.1-13.2 warning, and stale-cache live nvcc check."""

import subprocess
from pathlib import Path

import pytest

SOURCE_DIR = Path(__file__).resolve().parents[2]
CHECK_CMAKE = SOURCE_DIR / "cmake" / "CheckCudaToolkitVersion.cmake"
CMAKELISTS = SOURCE_DIR / "CMakeLists.txt"


def _run_cmake_snippet(tmp_path: Path, name: str, body: str) -> subprocess.CompletedProcess:
    script = tmp_path / f"{name}.cmake"
    script.write_text(f'include("{CHECK_CMAKE.as_posix()}")\n{body}\n')
    return subprocess.run(
        ["cmake", "-P", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )


def _run_check(tmp_path: Path, label: str, version: str) -> subprocess.CompletedProcess:
    return _run_cmake_snippet(
        tmp_path,
        f"check_{label.replace(' ', '_')}_{version}",
        f'falcata_check_cuda_toolkit_version("{label}" "{version}")',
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
    assert f"{label} {version} is not tested for this crash" in combined
    assert "CUDA 13.0 has a compiler fault that crashes training on sm_120" in combined
    assert "CUDA 13.3 or newer is recommended" in combined


@pytest.mark.parametrize("version", ["11.8.89", "12.8.0", "12.9.99", "13.3.0", "13.3.73", "13.5.37", "14.0.0"])
def test_accepts_supported_cuda_versions_without_warning(tmp_path: Path, version: str):
    res = _run_check(tmp_path, "CUDA Toolkit", version)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CMake Warning" not in (res.stdout + res.stderr)


@pytest.mark.parametrize("detected_gpu", [False, True])
def test_stale_cached_13_5_with_live_13_0_is_refused(tmp_path: Path, detected_gpu: bool):
    # Reproduces switching the toolkit behind a stable nvcc path and reusing a build directory.
    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text(
        "#!/bin/sh\n"
        "printf 'nvcc: NVIDIA (R) Cuda compiler driver\\n"
        "Cuda compilation tools, release 13.0, V13.0.88\\n'\n"
    )
    fake_nvcc.chmod(0o755)
    body = (
        f'set(FALCATA_DETECTED_ARCHS "{"120" if detected_gpu else ""}")\n'
        f'execute_process(COMMAND "{fake_nvcc.as_posix()}" --version '
        "OUTPUT_VARIABLE _out RESULT_VARIABLE _rc ERROR_QUIET)\n"
        'if(NOT _rc EQUAL 0)\n  message(FATAL_ERROR "stub nvcc failed")\nendif()\n'
        'falcata_parse_nvcc_version("${_out}" _live)\n'
        'falcata_validate_cuda_versions("13.5.37" "NVIDIA" "13.5.37" "${_live}")\n'
    )
    res = _run_cmake_snippet(tmp_path, f"stale_135_live_130_{int(detected_gpu)}", body)
    assert res.returncode != 0
    combined = " ".join((res.stdout + res.stderr).split())
    assert "Use CUDA 13.3 or newer" in combined
    assert "CUDA compiler 13.0.88 has a compiler fault that crashes training on sm_120." in combined


def test_cached_13_3_with_live_13_5_is_accepted_without_error(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "cached_133_live_135",
        'falcata_validate_cuda_versions("13.3.73" "NVIDIA" "13.3.73" "13.5.37")',
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CMake Warning" not in (res.stdout + res.stderr)


def test_cached_13_0_with_live_13_3_is_accepted_without_error(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "cached_130_live_133",
        'falcata_validate_cuda_versions("13.0.1" "NVIDIA" "13.0.1" "13.3.73")',
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CMake Warning" not in (res.stdout + res.stderr)


def test_nvidia_unreadable_nvcc_falls_back_to_compiler_version(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "nvidia_fallback_130",
        'falcata_validate_cuda_versions("13.5.37" "NVIDIA" "13.0.88" "")',
    )
    assert res.returncode != 0
    combined = " ".join((res.stdout + res.stderr).split())
    assert "Use CUDA 13.3 or newer" in combined
    assert "CUDA compiler 13.0.88" in combined


def test_non_nvidia_cuda_compiler_is_not_flagged(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "clang_13_0_1",
        'falcata_validate_cuda_versions("11.4.0" "Clang" "13.0.1" "")',
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CMake Warning" not in (res.stdout + res.stderr)


def test_non_nvidia_cuda_compiler_uses_toolkit_version(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "clang_toolkit_13_0_1",
        'falcata_validate_cuda_versions("13.0.1" "Clang" "18.1.0" "")',
    )
    assert res.returncode != 0
    combined = " ".join((res.stdout + res.stderr).split())
    assert "Use CUDA 13.3 or newer" in combined
    assert "CUDA Toolkit 13.0.1" in combined


def test_matching_13_2_versions_emit_single_warning(tmp_path: Path):
    res = _run_cmake_snippet(
        tmp_path,
        "single_warn_13_2",
        'falcata_validate_cuda_versions("13.2.0" "NVIDIA" "13.2.0" "13.2.0")',
    )
    assert res.returncode == 0, res.stdout + res.stderr
    combined = res.stdout + res.stderr
    assert combined.count("CMake Warning") == 1


def test_cmakelists_wires_live_nvcc_probe_before_arch_probe():
    text = CMAKELISTS.read_text()
    assert "include(cmake/CheckCudaToolkitVersion.cmake)" in text
    assert "falcata_parse_nvcc_version" in text
    assert "falcata_validate_cuda_versions(" in text
    assert text.index("falcata_validate_cuda_versions(") < text.index('if(NOT "${FALCATA_DETECTED_ARCHS}" STREQUAL "")')
    assert text.count("COMMAND ${_falcata_nvcc} --version") == 1

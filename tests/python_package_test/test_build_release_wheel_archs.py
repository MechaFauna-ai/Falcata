# coding: utf-8
"""Tests for architecture probing in tools/build-release-wheel.sh (runs on any Linux host)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="release wheel script targets Linux")

SOURCE_DIR = Path(__file__).resolve().parents[2]
SCRIPT = SOURCE_DIR / "tools" / "build-release-wheel.sh"


def _make_stub(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def _run_script(
    tmp_path: Path, *, machine: str, nvcc_body: str | None, extra_env: dict | None = None, args=("--print-archs",)
):
    fake_bin = tmp_path / f"bin_{machine}"
    fake_bin.mkdir(exist_ok=True)
    _make_stub(fake_bin / "uname", f'printf "{machine}\\n"\n')
    env = {k: v for k, v in os.environ.items() if k not in ("FALCATA_WHEEL_ARCHS", "CUDACXX")}
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    if nvcc_body is not None:
        nvcc_path = _make_stub(fake_bin / "fake_nvcc", nvcc_body)
        env["CUDACXX"] = str(nvcc_path)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_aarch64_with_sm110_emits_exact_ordered_archs(tmp_path):
    nvcc = '[ "$#" -eq 1 ] && [ "$1" = "--list-gpu-code" ] || exit 2\nprintf "sm_87\\nsm_110\\nsm_120\\n"\n'
    res = _run_script(tmp_path, machine="aarch64", nvcc_body=nvcc)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().split(";") == [
        "75-real",
        "80-real",
        "86-real",
        "87-real",
        "89-real",
        "90-real",
        "100-real",
        "110-real",
        "110-virtual",
        "120-real",
        "120-virtual",
    ]


@pytest.mark.parametrize("codes", ["sm_87\\nsm_100\\nsm_120\\n", "sm_87\\nsm_1100\\nsm_110a\\nsm_110f\\nsm_120\\n"])
def test_aarch64_without_exact_sm110_omits_thor_with_warning(tmp_path, codes):
    nvcc = f'[ "$#" -eq 1 ] && [ "$1" = "--list-gpu-code" ] || exit 2\nprintf "{codes}"\n'
    res = _run_script(tmp_path, machine="aarch64", nvcc_body=nvcc)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().split(";") == [
        "75-real",
        "80-real",
        "86-real",
        "87-real",
        "89-real",
        "90-real",
        "100-real",
        "120-real",
        "120-virtual",
    ]
    assert "sm_110" in res.stderr


def test_aarch64_failing_nvcc_probe_exits_nonzero(tmp_path):
    res = _run_script(tmp_path, machine="aarch64", nvcc_body="exit 1\n")
    assert res.returncode != 0
    assert "ERROR" in res.stderr


def test_aarch64_cudacxx_with_flags_is_supported(tmp_path):
    nvcc = _make_stub(
        tmp_path / "nvcc_flag_stub",
        '[ "$#" -eq 1 ] && [ "$1" = "--list-gpu-code" ] || exit 2\nprintf "sm_110\\nsm_120\\n"\n',
    )
    res = _run_script(
        tmp_path,
        machine="aarch64",
        nvcc_body=None,
        extra_env={"CUDACXX": f"{nvcc} -ccbin g++-13"},
    )
    assert res.returncode == 0, res.stderr
    archs = res.stdout.strip().split(";")
    assert "110-real" in archs
    assert "110-virtual" in archs


def test_x86_64_never_emits_tegra_archs(tmp_path):
    res = _run_script(tmp_path, machine="x86_64", nvcc_body='printf "sm_87\\nsm_110\\nsm_120\\n"\n')
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().split(";") == [
        "75-real",
        "80-real",
        "86-real",
        "89-real",
        "90-real",
        "100-real",
        "120-real",
        "120-virtual",
    ]


def test_explicit_override_skips_probe_and_unknown_arg_fails(tmp_path):
    res = _run_script(
        tmp_path,
        machine="aarch64",
        nvcc_body="exit 99\n",
        extra_env={"FALCATA_WHEEL_ARCHS": "90-real;90-virtual"},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "90-real;90-virtual"

    bad = _run_script(tmp_path, machine="x86_64", nvcc_body=None, args=("--print-arch",))
    assert bad.returncode == 2


def test_missing_cuobjdump_is_reported_before_the_build(tmp_path):
    dist = tmp_path / "dist"
    res = _run_script(
        tmp_path,
        machine="x86_64",
        nvcc_body="exit 99\n",
        extra_env={"FALCATA_DIST_DIR": str(dist)},
        args=(),
    )
    assert res.returncode == 1
    assert "cuobjdump not found" in res.stderr
    assert not dist.exists()

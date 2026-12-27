# coding: utf-8
"""A hung forked test fails by itself, with its stacks in the log, and the run goes on (tests/conftest.py)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pytest_forked")
pytest.importorskip("pytest_timeout")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="--forked needs fork")

_SUITE = """
import threading


def test_hangs_on_a_lock():
    lock = threading.Lock()
    lock.acquire()
    lock.acquire()


def test_runs_after_the_hung_one():
    pass
"""


def test_hung_forked_test_is_killed_with_its_stacks(tmp_path):
    shutil.copy(Path(__file__).resolve().parents[1] / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_suite.py").write_text(_SUITE)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--forked", "--timeout=3", "-p", "no:cacheprovider", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "1 failed, 1 passed" in output, output
    assert "hung for 3s, killing: test_suite.py::test_hangs_on_a_lock" in output, output
    assert "in test_hangs_on_a_lock" in output, output
    if sys.platform.startswith("linux") and shutil.which("gdb"):
        assert "Thread 1 " in output, output

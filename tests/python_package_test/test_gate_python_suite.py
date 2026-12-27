# coding: utf-8
"""The nightly's runner of the Python suite in several processes (tests/gates/python_suite.py)."""

import collections
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pytest_forked")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="--forked needs fork")

_RUNNER = Path(__file__).resolve().parents[1] / "gates" / "python_suite.py"
_spec = importlib.util.spec_from_file_location("python_suite", _RUNNER)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def test_split_balances_recorded_times_and_places_unrecorded_files():
    times = {"a": 10, "b": 6, "c": 5, "d": 1}
    groups, loads = runner.split(["a", "b", "c", "d", "new"], times, 2)
    assert sorted(f for g in groups for f in g) == ["a", "b", "c", "d", "new"]
    assert loads == [12, 11]


def test_coverage_errors_name_missing_repeated_and_unknown_tests():
    assert runner.coverage_errors(["a", "b"], collections.Counter(["a", "b"])) == []
    assert runner.coverage_errors(["a", "b"], collections.Counter(["a", "a", "c"])) == [
        "did not run: b",
        "ran 2 times: a",
        "ran but was not collected: c",
    ]


def _run(tmp_path, files):
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    return subprocess.run(
        [sys.executable, str(_RUNNER), "--processes", "2", ".", "--", "-q", "--forked", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )


def test_every_test_runs_once_and_one_failure_fails_the_run(tmp_path):
    result = _run(
        tmp_path,
        {
            "test_a.py": "def test_passes():\n    pass\n\n\ndef test_fails():\n    assert False\n",
            # SIGKILL: a crash that leaves no core dump behind
            "test_b.py": "import os\nimport signal\n\n\ndef test_dies():\n    os.kill(os.getpid(), signal.SIGKILL)\n",
            "test_c.py": "import pytest\n\npytest.skip('nothing here', allow_module_level=True)\n",
            # runs after the parallel groups, with the thread count the caller had
            "test_time_limit.py": "def test_alone():\n    pass\n",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "4 tests collected; 2 failed, 2 passed" in output, output
    assert "group alone" in output, output
    assert "FAILED test_a.py::test_fails" in output, output
    assert "FAILED test_b.py::test_dies" in output, output
    assert "did not run" not in output, output


def test_a_clean_run_passes(tmp_path):
    result = _run(
        tmp_path, {"test_a.py": "def test_passes():\n    pass\n", "test_b.py": "def test_passes():\n    pass\n"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 tests collected; 2 passed" in result.stdout, result.stdout


def test_a_group_that_ends_early_fails_the_run(tmp_path):
    # the second test of the file never runs: the group's process leaves during the first
    result = _run(
        tmp_path,
        {
            "test_a.py": "def test_passes():\n    pass\n",
            "conftest.py": "import os\n\n\ndef pytest_runtest_logstart(nodeid):\n"
            "    if 'test_b.py' in nodeid:\n        os._exit(0)\n",
            "test_b.py": "def test_first():\n    pass\n",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "did not run: test_b.py::test_first" in output, output

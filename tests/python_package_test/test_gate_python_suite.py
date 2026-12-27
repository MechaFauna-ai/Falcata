# coding: utf-8
"""The nightly's runner of the Python suite in several processes (tests/gates/python_suite.py)."""

import collections
import importlib.util
import os
import signal
import subprocess
import sys
import time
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


def test_a_finished_test_without_an_outcome_is_an_error():
    records = [{"ran": "a"}, {"test": "a", "outcome": "passed"}, {"ran": "b"}]
    assert runner.missing_outcomes(records) == ["finished without an outcome: b"]


def test_a_test_skipped_beside_others_counts_by_its_run_alone(tmp_path):
    result = _run(
        tmp_path,
        {
            "test_a.py": "import os\n\nimport pytest\n\n\ndef test_needs_room():\n"
            "    if os.environ.get('PYTHON_SUITE_BESIDE'):\n        pytest.skip('no room')\n\n\n"
            "def test_never_runs():\n    pytest.skip('not here')\n\n\n"
            "@pytest.mark.xfail\ndef test_known():\n    assert False\n",
            "test_b.py": "def test_passes():\n    pass\n",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "2 tests skipped beside others ran again alone: 1 passed, 1 skipped" in output, output
    assert "4 tests collected; 2 passed, 1 skipped, 1 xfailed" in output, output


def test_a_failure_in_the_run_alone_fails_the_run(tmp_path):
    result = _run(
        tmp_path,
        {
            "test_a.py": "import os\n\nimport pytest\n\n\ndef test_broken_with_room():\n"
            "    if os.environ.get('PYTHON_SUITE_BESIDE'):\n        pytest.skip('no room')\n"
            "    assert False\n",
        },
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAILED test_a.py::test_broken_with_room" in result.stdout, result.stdout


# a forked test that records its process id and stays
_STAYS = (
    "import os\nimport signal\nimport time\nfrom pathlib import Path\n\n\ndef test_stays():\n"
    "    Path('pid.part').write_text(str(os.getpid()))\n    Path('pid.part').rename('pid')\n"
)


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_test_that_outlives_its_killed_group_is_ended_before_the_run_alone(tmp_path):
    result = _run(
        tmp_path,
        {
            "test_a.py": _STAYS + "    os.kill(os.getppid(), signal.SIGKILL)\n    time.sleep(120)\n",
            "test_time_limit.py": "import os\nfrom pathlib import Path\n\nimport pytest\n\n\n"
            "def test_nobody_beside():\n    with pytest.raises(ProcessLookupError):\n"
            "        os.kill(int(Path('pid').read_text()), 0)\n",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "did not run: test_a.py::test_stays" in output, output
    assert "FAILED test_time_limit.py" not in output, output
    assert "1 passed" in output, output
    assert _gone(int((tmp_path / "pid").read_text()))


def test_ending_the_runner_ends_the_forked_tests(tmp_path):
    (tmp_path / "test_a.py").write_text(_STAYS + "    time.sleep(120)\n")
    process = subprocess.Popen(
        [sys.executable, str(_RUNNER), "--processes", "1", ".", "--", "-q", "--forked", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not (tmp_path / "pid").exists():
            assert process.poll() is None, "the runner ended early"
            assert time.monotonic() < deadline, "the test never started"
            time.sleep(0.1)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=90) == 128 + signal.SIGTERM
    finally:
        process.kill()
    assert _gone(int((tmp_path / "pid").read_text()))


# runs the runner with one of its parts replaced, so a moment that no timing can hit is reached every time
_PATCHED = """
import importlib.util, os, signal, subprocess, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("python_suite", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
{patch}
sys.exit(runner.main(sys.argv[2:]))
"""

# SIGTERM arrives when the nth group's process exists and the runner has not yet noted it
_SIGNAL_AT_START = """
class Popen(subprocess.Popen):
    started = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if kwargs.get("start_new_session"):
            Popen.started += 1
            if Popen.started == {nth}:
                Path("pid").write_text(str(self.pid))
                os.kill(os.getpid(), signal.SIGTERM)


runner.subprocess.Popen = Popen
"""


def _run_patched(tmp_path, patch, files):
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    (tmp_path / "patched.py").write_text(_PATCHED.format(patch=patch))
    options = ["--processes", "1", ".", "--", "-q", "--forked", "-p", "no:cacheprovider"]
    # the output goes to a file: a process left running would hold a pipe open
    with open(tmp_path / "output", "w") as output:
        status = subprocess.run(
            [sys.executable, "patched.py", str(_RUNNER), *options],
            cwd=tmp_path,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=300,
            check=False,
        ).returncode
    return status, (tmp_path / "output").read_text(errors="replace")


@pytest.mark.parametrize("nth", [1, 2], ids=["beside", "alone"])
def test_a_signal_while_a_group_is_being_started_ends_that_group(tmp_path, nth):
    stays = "import time\n\n\ndef test_stays():\n    time.sleep(120)\n"
    passes = "def test_passes():\n    pass\n"
    status, output = _run_patched(
        tmp_path,
        _SIGNAL_AT_START.format(nth=nth),
        {"test_a.py": stays if nth == 1 else passes, "test_time_limit.py": stays if nth == 2 else passes},
    )
    assert status == 128 + signal.SIGTERM, output
    pid = int((tmp_path / "pid").read_text())
    left = not _gone(pid)
    if left:
        os.killpg(pid, signal.SIGKILL)
    assert not left, "the group outlived the runner"


def test_a_group_that_cannot_be_ended_keeps_the_run_alone_from_starting(tmp_path):
    patch = "end = runner.end_session\nrunner.end_session = lambda process: end(process) and False\n"
    status, output = _run_patched(
        tmp_path,
        patch,
        {
            "test_a.py": "def test_passes():\n    pass\n",
            "test_time_limit.py": "from pathlib import Path\n\n\ndef test_alone():\n    Path('ran').touch()\n",
        },
    )
    assert status == 1, output
    assert "group 1 left processes that did not end" in output, output
    assert "the run alone was not started" in output, output
    assert not (tmp_path / "ran").exists(), output
    assert "===== group alone" not in output, output

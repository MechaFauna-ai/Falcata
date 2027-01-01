# coding: utf-8
"""The nightly's runner of the Python suite in several processes (tests/gates/python_suite.py)."""

import collections
import importlib.util
import json
import os
import shutil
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
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            stat = stat_path.read_text()
            rparen = stat.rfind(")")
            if rparen != -1:
                state = stat[rparen + 2 :].split()[0]
                if state in ("Z", "X", "x"):
                    return True
        except (FileNotFoundError, ProcessLookupError, IndexError):
            return True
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
    assert status == 125, output
    assert "group 1 left processes that did not end" in output, output
    assert "the run alone was not started" in output, output
    assert not (tmp_path / "ran").exists(), output
    assert "===== group alone" not in output, output


def test_a_stuck_alone_group_exits_125(tmp_path):
    patch = (
        "end = runner.end_session\n"
        "calls = [0]\n"
        "def fake_end(process):\n"
        "    calls[0] += 1\n"
        "    ok = end(process)\n"
        "    return ok if calls[0] == 1 else False\n"
        "runner.end_session = fake_end\n"
    )
    status, output = _run_patched(
        tmp_path,
        patch,
        {
            "test_a.py": "def test_passes():\n    pass\n",
            "test_time_limit.py": "def test_alone():\n    pass\n",
        },
    )
    assert status == 125, output
    assert "group alone left processes that did not end" in output, output


def test_a_child_in_a_new_process_group_inside_the_session_is_ended(tmp_path):
    child_spawner = (
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n\n\n"
        "def test_spawns_new_pgrp():\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], process_group=0)\n"
        "    Path('child.pid.part').write_text(str(p.pid))\n"
        "    Path('child.pid.part').rename('child.pid')\n"
        "    os.kill(os.getppid(), signal.SIGKILL)\n"
        "    time.sleep(120)\n"
    )
    result = _run(
        tmp_path,
        {
            "test_a.py": child_spawner,
            "test_time_limit.py": "def test_alone():\n    pass\n",
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert _gone(int((tmp_path / "child.pid").read_text()))


def test_launch_error_terminates_earlier_groups(tmp_path):
    patch = (
        "real_popen = runner.subprocess.Popen\n"
        "started = [0]\n"
        "class FailSecondPopen(real_popen):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        if kwargs.get('start_new_session'):\n"
        "            started[0] += 1\n"
        "            if started[0] == 2:\n"
        "                raise OSError('simulated spawn failure')\n"
        "        super().__init__(*args, **kwargs)\n"
        "        if kwargs.get('start_new_session') and started[0] == 1:\n"
        "            Path('first.pid').write_text(str(self.pid))\n"
        "runner.subprocess.Popen = FailSecondPopen\n"
    )
    (tmp_path / "test_a.py").write_text("import time\n\ndef test_a():\n    time.sleep(120)\n")
    (tmp_path / "test_b.py").write_text("def test_b():\n    pass\n")
    (tmp_path / "patched.py").write_text(_PATCHED.format(patch=patch))
    result = subprocess.run(
        [
            sys.executable,
            "patched.py",
            str(_RUNNER),
            "--processes",
            "2",
            ".",
            "--",
            "-q",
            "--forked",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    pid = int((tmp_path / "first.pid").read_text())
    assert _gone(pid)


def test_ignore_option_and_external_rootdir_preserve_coverage(tmp_path):
    suite = tmp_path / "suite"
    (suite / "one").mkdir(parents=True)
    (suite / "two").mkdir(parents=True)
    (suite / "one" / "test_a.py").write_text("def test_a():\n    pass\n")
    (suite / "two" / "test_b.py").write_text("def test_b():\n    pass\n")
    (suite / "two" / "test_ignored.py").write_text("def test_ignored():\n    assert False\n")
    work_cwd = tmp_path / "elsewhere"
    work_cwd.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            str(_RUNNER),
            "--processes",
            "2",
            str(suite),
            "--",
            "--ignore",
            str(suite / "two" / "test_ignored.py"),
            "-q",
            "--forked",
            "-p",
            "no:cacheprovider",
        ],
        cwd=work_cwd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "2 tests collected; 2 passed" in output, output


def test_stop_signals_all_groups_within_shared_deadline(tmp_path):
    patch = (
        "runner.STOP_SECONDS = 1.0\n"
        "killed = []\n"
        "real_kill = runner._kill_session_once\n"
        "def track_kill(process):\n"
        "    if process.pid not in killed:\n"
        "        killed.append(process.pid)\n"
        "        Path('killed.txt').write_text(str(len(killed)))\n"
        "    real_kill(process)\n"
        "    return False\n"
        "runner._kill_session_once = track_kill\n"
    )
    (tmp_path / "test_a.py").write_text(
        "import time\nfrom pathlib import Path\n\ndef test_a():\n    Path('a.ready').touch()\n    time.sleep(120)\n"
    )
    (tmp_path / "test_b.py").write_text(
        "import time\nfrom pathlib import Path\n\ndef test_b():\n    Path('b.ready').touch()\n    time.sleep(120)\n"
    )
    (tmp_path / "patched.py").write_text(_PATCHED.format(patch=patch))
    proc = subprocess.Popen(
        [
            sys.executable,
            "patched.py",
            str(_RUNNER),
            "--processes",
            "2",
            ".",
            "--",
            "-q",
            "--forked",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while not ((tmp_path / "a.ready").exists() and (tmp_path / "b.ready").exists()):
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.1)
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=30)
        elapsed = time.monotonic() - t0
    finally:
        proc.kill()
    assert rc == 128 + signal.SIGTERM
    assert elapsed < 10.0
    assert int((tmp_path / "killed.txt").read_text()) == 2


def test_stop_skips_cleanly_ended_groups(monkeypatch):
    shown = []
    sigs = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    before = {s: signal.getsignal(s) for s in sigs}

    class StubGroup:
        def __init__(self, name, seconds, ended):
            self.name = name
            self.seconds = seconds
            self.ended = ended

        def show(self):
            shown.append(self.name)

    recorded = {}

    def fake_end_sessions(target, timeout=runner.END_SECONDS):
        recorded["names"] = [g.name for g in target]
        recorded["timeout"] = timeout

    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runner, "end_sessions", fake_end_sessions)

    groups = runner.Groups()
    groups.extend(
        [
            StubGroup("running", None, True),
            StubGroup("stuck", 14, False),
            StubGroup("done", 10, True),
            StubGroup("zero", 0, True),
        ]
    )

    with pytest.raises(SystemExit) as exc:
        groups.stop(signal.SIGTERM, None)

    assert exc.value.code == 128 + signal.SIGTERM
    assert recorded == {"names": ["running", "stuck"], "timeout": runner.STOP_SECONDS}
    assert shown == ["running", "stuck", "done", "zero"]
    assert {s: signal.getsignal(s) for s in sigs} == before


def test_file_times_are_printed_and_times_out_is_removed(tmp_path):
    (tmp_path / "test_a.py").write_text("import time\n\n\ndef test_slow():\n    time.sleep(0.05)\n")
    (tmp_path / "test_b.py").write_text("def test_fast():\n    pass\n")
    result = subprocess.run(
        [
            sys.executable,
            str(_RUNNER),
            "--processes",
            "2",
            ".",
            "--",
            "-q",
            "--forked",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times json: ")), None)
    assert line is not None, output
    printed = json.loads(line.removeprefix("file times json: "))
    assert set(printed) == {"test_a.py", "test_b.py"}
    assert all(isinstance(v, int) and v >= 1 for v in printed.values())
    assert "file times incomplete:" not in result.stdout

    rejected = subprocess.run(
        [sys.executable, str(_RUNNER), "--times-out", str(tmp_path / "times.json"), ".", "--", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
        check=False,
    )
    assert rejected.returncode == 2
    assert "unrecognized arguments: --times-out" in rejected.stderr


def test_killed_fork_is_timed_by_parent_not_crash_report(tmp_path):
    result = _run(
        tmp_path,
        {
            "test_slow_kill.py": (
                "import os\nimport signal\nimport time\n\n\n"
                "def test_dies():\n"
                "    time.sleep(1.6)\n"
                "    os.kill(os.getpid(), signal.SIGKILL)\n"
            ),
        },
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "FAILED test_slow_kill.py::test_dies" in output, output
    line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times json: ")), None)
    assert line is not None, output
    printed = json.loads(line.removeprefix("file times json: "))
    assert printed["test_slow_kill.py"] >= 2, printed
    assert "file times incomplete:" not in result.stdout, output


def test_incomplete_file_is_not_printed_as_a_small_time(tmp_path):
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
    json_line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times json: ")), None)
    printed = json.loads(json_line.removeprefix("file times json: ")) if json_line else {}
    assert "test_b.py" not in printed, output
    inc_line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times incomplete: ")), None)
    assert inc_line is not None, output
    incomplete = json.loads(inc_line.removeprefix("file times incomplete: "))
    assert "test_b.py" in incomplete, output


def test_stuck_group_exits_125_and_marks_file_incomplete(tmp_path):
    patch = "end = runner.end_session\nrunner.end_session = lambda process: end(process) and False\n"
    status, output = _run_patched(
        tmp_path,
        patch,
        {
            "test_a.py": "def test_passes():\n    pass\n",
        },
    )
    assert status == 125, output
    assert "group 1 left processes that did not end" in output, output
    json_line = next((ln for ln in output.splitlines() if ln.startswith("file times json: ")), None)
    printed = json.loads(json_line.removeprefix("file times json: ")) if json_line else {}
    assert "test_a.py" not in printed, output
    inc_line = next((ln for ln in output.splitlines() if ln.startswith("file times incomplete: ")), None)
    assert inc_line is not None, output
    assert json.loads(inc_line.removeprefix("file times incomplete: ")) == ["test_a.py"], output


def test_record_times_parent_interval_and_ignores_report_duration(tmp_path, monkeypatch):
    clock = iter([10.0, 12.4, 20.0, 20.6])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    record_path = tmp_path / "record.jsonl"
    rec = runner.Record(record_path)
    p_a = str(tmp_path / "test_a.py")
    rec._file_by_nodeid = {"test_a.py::t1": p_a, "test_a.py::t2": p_a}

    class FakeReport:
        def __init__(self, nodeid, when, outcome, duration):
            self.nodeid = nodeid
            self.when = when
            self.outcome = outcome
            self.duration = duration
            self.passed = outcome == "passed"

    rec.pytest_runtest_logstart("test_a.py::t1", (p_a, 1, "t1"))
    rec.pytest_runtest_logreport(FakeReport("test_a.py::t1", "???", "failed", 0.00002))
    rec.pytest_runtest_logfinish("test_a.py::t1", (p_a, 1, "t1"))
    # Duplicate logfinish without a new logstart must not double count.
    rec.pytest_runtest_logfinish("test_a.py::t1", (p_a, 1, "t1"))

    rec.pytest_runtest_logstart("test_a.py::t2", (p_a, 2, "t2"))
    rec.pytest_runtest_logreport(FakeReport("test_a.py::t2", "setup", "passed", 50.0))
    rec.pytest_runtest_logreport(FakeReport("test_a.py::t2", "call", "passed", 50.0))
    rec.pytest_runtest_logreport(FakeReport("test_a.py::t2", "teardown", "passed", 50.0))
    rec.pytest_runtest_logfinish("test_a.py::t2", (p_a, 2, "t2"))
    rec.pytest_sessionfinish(None, 0)

    records = runner.read(record_path)
    assert runner.file_times(records, tmp_path.resolve()) == {"test_a.py": 3}


def test_retry_group_thread_timeout_marks_completed_retry_incomplete(tmp_path):
    pytest.importorskip("pytest_timeout")
    shutil.copy(Path(__file__).resolve().parents[1] / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_a.py").write_text(
        "import os\nimport time\n\nimport pytest\n\n\n"
        "def test_retried_pass():\n"
        "    if os.environ.get('PYTHON_SUITE_BESIDE'):\n"
        "        pytest.skip('no room')\n"
        "    time.sleep(1.7)\n"
    )
    (tmp_path / "test_b.py").write_text(
        "import os\nimport time\n\nimport pytest\n\n\n"
        "def test_retried_timeout():\n"
        "    if os.environ.get('PYTHON_SUITE_BESIDE'):\n"
        "        pytest.skip('no room')\n"
        "    time.sleep(5)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(_RUNNER),
            "--processes",
            "1",
            ".",
            "--",
            "-q",
            "--forked",
            "--timeout=3",
            "--timeout-method=thread",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    json_line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times json: ")), None)
    printed = json.loads(json_line.removeprefix("file times json: ")) if json_line else {}
    assert "test_a.py" not in printed, output
    assert "test_b.py" not in printed, output
    inc_line = next((ln for ln in result.stdout.splitlines() if ln.startswith("file times incomplete: ")), None)
    assert inc_line is not None, output
    assert json.loads(inc_line.removeprefix("file times incomplete: ")) == ["test_a.py", "test_b.py"], output


def test_file_times_helper_merges_records_and_rounds(tmp_path):
    p_a = str(tmp_path / "test_a.py")
    p_b = str(tmp_path / "test_b.py")
    records = [
        {"file_seconds": p_a, "seconds": 0.2},
        {"file_seconds": p_a, "seconds": 0.4},
        {"file_seconds": p_b, "seconds": 2.6},
        {"test": "test_a.py::x", "outcome": "passed"},
    ]
    assert runner.file_times(records, tmp_path.resolve()) == {"test_a.py": 1, "test_b.py": 3}

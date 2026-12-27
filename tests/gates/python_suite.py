#!/usr/bin/env python3
"""Run a pytest suite in several processes, and check that every collected test ran exactly once.

    python_suite.py [--processes N] [--threads T] PATH... -- PYTEST_OPTION...

The test files under the paths are split into N groups of about equal time, by the seconds recorded in
python_suite_times.json; a file without a record goes into the lightest group. The groups run side by side,
each in one pytest process with T OpenMP threads and a session of their own, whose remaining processes are
killed before anything else starts; if they do not end, nothing else is started and the run fails. The files in ALONE measure wall time, card memory or process state,
so they run afterwards in a process of their own, with the machine to themselves and the environment
unchanged. A test can skip itself because the others left too little card memory, so every test that was
skipped in a group runs once more in that last process, and its result there counts. The groups' output
is printed one after the other, then a summary. The exit status is 1 if a group failed, a collected test
did not run exactly once, or a finished test left no outcome.
"""

import argparse
import collections
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TIMES = Path(__file__).with_name("python_suite_times.json")
DEFAULT_SECONDS = 1.0
# set in the groups that run beside each other, absent in the process that runs alone
BESIDE = "PYTHON_SUITE_BESIDE"
# how long a killed group's processes may take to disappear
END_SECONDS = 60

# why each of them runs alone
ALONE = {
    "test_benchmark_stderr.py": "expects a child to exceed a wall-clock timeout",
    "test_device_memory.py": "reads this process's card memory",
    "test_gpu_guard_timeout.py": "wall-clock timeout of the card query",
    "test_hang_guard.py": "3 s per-test timeout",
    "test_lattice_worker_timeouts.py": "worker timeouts in seconds",
    "test_network_machine_address.py": "waits on a network address",
    "test_perf_remeasure_timeout.py": "wall-clock deadlines in seconds",
    "test_time_limit.py": "trains against time limits of fractions of a second",
    "test_wave6_pr34_tabm_zoo.py": "trains against a time limit",
}


def split(files, times, processes):
    """Longest first, each into the group with the least time so far; the order within a group is kept."""
    groups = [[] for _ in range(processes)]
    load = [0.0] * processes
    for name in sorted(files, key=lambda f: (-times.get(f, DEFAULT_SECONDS), f)):
        i = load.index(min(load))
        groups[i].append(name)
        load[i] += times.get(name, DEFAULT_SECONDS)
    return [sorted(g) for g in groups if g], [s for s, g in zip(load, groups) if g]


def test_files(paths):
    found = set()
    for path in map(Path, paths):
        if path.is_file():
            found.add(path.as_posix())
        for pattern in ("test_*.py", "*_test.py"):
            found.update(p.as_posix() for p in path.rglob(pattern))
    return sorted(found)


class Record:
    """Writes the collected test ids and each test's outcome, from the pytest process itself.

    With `only`, the files in ALONE run whole, and of the other files just the listed tests.
    """

    def __init__(self, path, only=None):
        self.path = path
        self.only = only

    def _write(self, **record):
        with open(self.path, "a") as out:
            out.write(json.dumps(record) + "\n")

    def pytest_collection_modifyitems(self, items):
        if self.only is not None:
            items[:] = [i for i in items if i.nodeid in self.only or i.path.name in ALONE]

    def pytest_collection_finish(self, session):
        for item in session.items:
            self._write(collected=item.nodeid)

    def pytest_runtest_logfinish(self, nodeid, location):
        self._write(ran=nodeid)

    def pytest_runtest_logreport(self, report):
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xpassed" if report.passed else "xfailed"
        if outcome != "passed" or report.when == "call":
            self._write(test=report.nodeid, outcome=outcome)


def run_pytest(record, only, args):
    """One group, as `python -m pytest` would run it."""
    import pytest

    sys.path[0] = os.getcwd()
    if only:
        only = set(json.loads(Path(only).read_text()))
    return pytest.main(args, plugins=[Record(record, only or None)])


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def outcomes(records):
    """The worst outcome of each test."""
    rank = {"passed": 0, "xpassed": 1, "xfailed": 2, "skipped": 3, "failed": 4}
    worst = {}
    for r in records:
        if "test" in r and rank[r["outcome"]] >= rank.get(worst.get(r["test"]), 0):
            worst[r["test"]] = r["outcome"]
    return worst


def missing_outcomes(records):
    """Tests that a process finished without writing how they ended."""
    with_outcome = {r["test"] for r in records if "test" in r}
    return [f"finished without an outcome: {r['ran']}" for r in records if "ran" in r and r["ran"] not in with_outcome]


def same_file(test, path):
    """Whether the test id, which is relative to pytest's root directory, names a test of this file."""
    name = test.split("::", 1)[0]
    full = Path(path).resolve().as_posix()
    return full == name or full.endswith("/" + name)


def counted(worst):
    return ", ".join(f"{n} {o}" for o, n in sorted(collections.Counter(worst.values()).items()))


def coverage_errors(collected, ran):
    errors = [f"did not run: {t}" for t in sorted(set(collected) - set(ran))]
    errors += [f"ran {n} times: {t}" for t, n in sorted(ran.items()) if n > 1]
    errors += [f"ran but was not collected: {t}" for t in sorted(set(ran) - set(collected))]
    return errors


def end_session(process):
    """Kill a group's whole session and wait until it is gone. False if something stays past END_SECONDS."""
    deadline = time.monotonic() + END_SECONDS
    while True:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return True
        # reaps the leader without blocking: unreaped, it would keep the process group alive
        process.poll()
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


class Group:
    def __init__(self, name, files, options, env, work, only=None):
        self.name = name
        self.files = files
        self.record = work / f"{name}.jsonl"
        self.log = work / f"{name}.log"
        self.record.touch()
        self.started = time.monotonic()
        self.seconds = None
        self.ended = True
        selection = []
        if only is not None:
            (work / f"{name}.only").write_text(json.dumps(sorted(only)))
            selection = ["--only", str(work / f"{name}.only")]
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [sys.executable, __file__, "--record", str(self.record), *selection, "--", *files, *options],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def end(self):
        """The group's pytest process and every test it forked; a fork can outlive a killed parent."""
        self.ended = end_session(self.process)

    def show(self):
        print(
            f"===== group {self.name}: {len(self.files)} files, {self.seconds or 0:.0f}s, "
            f"exit {self.process.returncode} ====="
        )
        sys.stdout.write(self.log.read_text(errors="replace"))
        sys.stdout.flush()


def wait(groups):
    while any(g.seconds is None for g in groups):
        for g in groups:
            if g.seconds is None and g.process.poll() is not None:
                g.end()
                g.seconds = time.monotonic() - g.started
        time.sleep(0.2)


class Groups(list):
    """The started groups. A termination signal ends every one of them, also one that is just being started."""

    def __init__(self):
        super().__init__()
        self.starting = False
        self.held = None
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, self.stop)

    def start(self, *args, **kwargs):
        # a signal that arrives between the start of a process and its entry here would leave it running
        self.starting = True
        try:
            self.append(Group(*args, **kwargs))
        finally:
            self.starting = False
            if self.held is not None:
                self.stop(self.held)

    def stop(self, signum, frame=None):
        # a step's time limit ends this process: end the groups, then show what they had written
        if self.starting:
            self.held = signum
            return
        for g in self:
            g.end()
        for g in self:
            g.show()
        sys.exit(128 + signum)


def main(argv):
    if argv[:1] == ["--record"]:
        rest = argv[2:]
        only = rest[1] if rest[0] == "--only" else None
        return run_pytest(argv[1], only, rest[rest.index("--") + 1 :])
    split_at = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="per process; 0: the CPUs divided among them")
    args = parser.parse_args(argv[:split_at])
    options = argv[split_at + 1 :]
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    threads = args.threads or max(1, cpus // args.processes)

    started = time.monotonic()
    times = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    files = test_files(args.paths)
    alone = [f for f in files if Path(f).name in ALONE]
    parts, loads = split([f for f in files if f not in alone], times, args.processes)
    work = Path(tempfile.mkdtemp(prefix="python-suite-"))
    print(
        f"{len(files)} files, {len(parts)} processes of {threads} threads each, then {len(alone)} alone; "
        f"recorded seconds per group: {[round(s) for s in loads]}; records in {work}",
        flush=True,
    )

    groups = Groups()

    # what one run of everything would collect
    record = work / "collect.jsonl"
    record.touch()
    collect = subprocess.run(
        [sys.executable, __file__, "--record", str(record), "--", *args.paths, *options, "--collect-only", "-qq"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    collected = [r["collected"] for r in read(record)]
    if collect.returncode != 0 or not collected:
        sys.stdout.write(collect.stdout)
        print(f"FAILED: collection exit {collect.returncode}, {len(collected)} tests")
        return 1

    shared = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="PASSIVE", **{BESIDE: "1"})
    for i, part in enumerate(parts):
        groups.start(f"{i + 1}", part, options, shared, work)
    wait(groups)

    beside = [r for g in groups for r in read(g.record)]
    again = {test for test, outcome in outcomes(beside).items() if outcome == "skipped"}
    retried = []
    # a process that did not end would run beside the files that need the machine to themselves
    stuck = not all(g.ended for g in groups)
    if (alone or again) and not stuck:
        environment = {k: v for k, v in os.environ.items() if k != BESIDE}
        files_again = [f for f in files if f not in alone and any(same_file(test, f) for test in again)]
        # the listed tests of the other files, and the ALONE files whole
        groups.start("alone", alone + files_again, options, environment, work, only=again)
        wait(groups[-1:])
        retried = read(groups[-1].record)

    for g in groups:
        g.show()
    first = beside + [r for r in retried if r.get("ran", r.get("test")) not in again]
    second = [r for r in retried if r.get("ran", r.get("test")) in again]
    ran = collections.Counter(r["ran"] for r in first if "ran" in r)
    worst = outcomes(first)
    alone_again = outcomes(second)
    worst.update(alone_again)
    errors = coverage_errors(collected, ran)
    rerun = collections.Counter(r["ran"] for r in second if "ran" in r)
    errors += [f"skipped beside others and not run again exactly once: {t}" for t in sorted(again) if rerun[t] != 1]
    errors += [e for g in groups for e in missing_outcomes(read(g.record))]
    # exit 5: a group of files whose tests are all skipped at import
    errors += [
        f"group {g.name} ended with exit {g.process.returncode}" for g in groups if g.process.returncode not in (0, 5)
    ]
    errors += [f"group {g.name} left processes that did not end" for g in groups if not g.ended]
    if (alone or again) and stuck:
        errors.append("the run alone was not started, because a group did not end")
    print("===== all groups =====")
    if again:
        print(f"{len(again)} tests skipped beside others ran again alone: " + counted(alone_again))
    print(
        f"{len(collected)} tests collected; {counted(worst)}; {time.monotonic() - started:.0f}s ("
        + ", ".join(f"group {g.name} {g.seconds:.0f}s" for g in groups)
        + ")"
    )
    for test in sorted(t for t, o in worst.items() if o == "failed"):
        print(f"FAILED {test}")
    for error in errors:
        print(f"FAILED {error}")
    return 1 if errors or "failed" in worst.values() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

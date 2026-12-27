#!/usr/bin/env python3
"""Run a pytest suite in several processes, and check that every collected test ran exactly once.

    python_suite.py [--processes N] [--threads T] PATH... -- PYTEST_OPTION...

The test files under the paths are split into N groups of about equal time, by the seconds recorded in
python_suite_times.json; a file without a record goes into the lightest group. The groups run side by side,
each in one pytest process with T OpenMP threads. The files in ALONE measure wall time, card memory or
process state, so they run afterwards in a process of their own, with the machine to themselves and the
environment unchanged. The groups' output is printed one after the other, then a summary. The exit status
is 1 if a group failed or a collected test did not run exactly once.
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
    """Writes the collected test ids and each test's outcome, from the pytest process itself."""

    def __init__(self, path):
        self.path = path

    def _write(self, **record):
        with open(self.path, "a") as out:
            out.write(json.dumps(record) + "\n")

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


def run_pytest(record, args):
    """One group, as `python -m pytest` would run it."""
    import pytest

    sys.path[0] = os.getcwd()
    return pytest.main(args, plugins=[Record(record)])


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


def coverage_errors(collected, ran):
    errors = [f"did not run: {t}" for t in sorted(set(collected) - set(ran))]
    errors += [f"ran {n} times: {t}" for t, n in sorted(ran.items()) if n > 1]
    errors += [f"ran but was not collected: {t}" for t in sorted(set(ran) - set(collected))]
    return errors


class Group:
    def __init__(self, name, files, options, env, work):
        self.name = name
        self.files = files
        self.record = work / f"{name}.jsonl"
        self.log = work / f"{name}.log"
        self.record.touch()
        self.started = time.monotonic()
        self.seconds = None
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [sys.executable, __file__, "--record", str(self.record), "--", *files, *options],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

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
                g.seconds = time.monotonic() - g.started
        time.sleep(0.2)


def main(argv):
    if argv[:1] == ["--record"]:
        return run_pytest(argv[1], argv[3:])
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

    groups = []

    def stop(signum, frame):
        # a step's time limit ends this process: show what the groups had written, then end them
        for g in groups:
            g.process.kill()
            g.show()
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)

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

    shared = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="PASSIVE")
    for i, part in enumerate(parts):
        groups.append(Group(f"{i + 1}", part, options, shared, work))
    wait(groups)
    if alone:
        groups.append(Group("alone", alone, options, dict(os.environ), work))
        wait(groups)

    for g in groups:
        g.show()
    records = [r for g in groups for r in read(g.record)]
    ran = collections.Counter(r["ran"] for r in records if "ran" in r)
    worst = outcomes(records)
    errors = coverage_errors(collected, ran)
    # exit 5: a group of files whose tests are all skipped at import
    errors += [
        f"group {g.name} ended with exit {g.process.returncode}" for g in groups if g.process.returncode not in (0, 5)
    ]
    print("===== all groups =====")
    print(
        f"{len(collected)} tests collected; "
        + ", ".join(f"{n} {o}" for o, n in sorted(collections.Counter(worst.values()).items()))
        + f"; {time.monotonic() - started:.0f}s ("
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

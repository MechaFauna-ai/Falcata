#!/usr/bin/env python3
"""Run a pytest suite in several processes, and check that every collected test ran exactly once.

    python_suite.py [--processes N] [--threads T] PATH... -- PYTEST_OPTION...

The test files collected under the paths are split into N groups of about equal time, by the seconds recorded in
python_suite_times.json; a file without a record goes into the lightest group. The groups run side by side,
each in one pytest process with T OpenMP threads and a session of their own, whose remaining processes are
killed before anything else starts; if they do not end, nothing else is started and the run exits 125. The files
in ALONE measure wall time, card memory, quiet-vs-loaded GPU behavior or process state, so they run afterwards
in a process of their own, with the machine to themselves and the environment unchanged. A test can skip itself
because the others left too little card memory, so every test that was skipped in a group runs once more in that
last process, and its result there counts. The groups' output is printed one after the other, then a summary.
The exit status is 125 if any group left live processes behind, 1 if a group failed, a collected test did not
run exactly once, or a finished test left no outcome.
"""

import argparse
import collections
import json
import os
import shutil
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
# how long a killed group's processes may take to disappear during normal cleanup
END_SECONDS = 60
# shared cleanup deadline on termination signal (must stay under nightly_local.sh timeout --kill-after=30)
STOP_SECONDS = 20
# reserved nightly exit status for unresolved CUDA/process cleanup so later GPU gates do not start
UNRESOLVED_EXIT = 125

# why each of them runs alone
ALONE = {
    "test_benchmark_stderr.py": "expects a child to exceed a wall-clock timeout",
    "test_clip_excess.py": "trains against wall-clock time limits of 0.6 to 2.5 s",
    "test_cuda_quant_renew_leaf.py": "compares quiet and GPU-loaded fits",
    "test_cuda_refit_leaf_counts.py": "compares quiet and GPU-loaded fits",
    "test_cuda_quant_plan_parity.py": "20000-row classic-plan fits now and then differ while the card is shared (f-2088)",
    "test_device_memory.py": "reads this process's card memory",
    "test_gpu_guard_timeout.py": "wall-clock timeout of the card query",
    "test_hang_guard.py": "3 s per-test timeout",
    "test_lattice_worker_timeouts.py": "worker timeouts in seconds",
    "test_network_machine_address.py": "waits on a network address",
    "test_perf_remeasure_timeout.py": "wall-clock deadlines in seconds",
    "test_signed_magnitude.py": "trains against a 1.0 s wall-clock time limit",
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


def _display_path(path, cwd):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return resolved.as_posix()


def _has_rootdir_option(options):
    return any(opt == "--rootdir" or opt.startswith("--rootdir=") for opt in options)


class Record:
    """Writes the collected test ids and each test's outcome, from the pytest process itself.

    With `only`, the files in ALONE run whole, and of the other files just the listed tests.
    """

    def __init__(self, path, only=None):
        self.path = path
        self.only = only
        self._file_by_nodeid = {}
        self._started = {}
        self._file_seconds = collections.defaultdict(float)

    def _write(self, **record):
        with open(self.path, "a") as out:
            out.write(json.dumps(record) + "\n")

    def pytest_collection_modifyitems(self, items):
        if self.only is not None:
            items[:] = [i for i in items if i.nodeid in self.only or i.path.name in ALONE]

    def pytest_collection_finish(self, session):
        self._write(rootdir=str(session.config.rootpath))
        for item in session.items:
            path = str(item.path)
            self._file_by_nodeid[item.nodeid] = path
            self._write(collected=item.nodeid, file=path)

    def pytest_runtest_logstart(self, nodeid, location):
        self._started[nodeid] = time.monotonic()

    def pytest_runtest_logfinish(self, nodeid, location):
        started = self._started.pop(nodeid, None)
        path = self._file_by_nodeid.get(nodeid)
        if started is not None and path is not None:
            self._file_seconds[path] += max(0.0, time.monotonic() - started)
        self._write(ran=nodeid)

    def pytest_runtest_logreport(self, report):
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xpassed" if report.passed else "xfailed"
        if outcome != "passed" or report.when == "call":
            self._write(test=report.nodeid, outcome=outcome)

    def pytest_sessionfinish(self, session, exitstatus):
        for path, seconds in sorted(self._file_seconds.items()):
            self._write(file_seconds=path, seconds=seconds)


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


def counted(worst):
    return ", ".join(f"{n} {o}" for o, n in sorted(collections.Counter(worst.values()).items()))


def file_times(records, cwd):
    """Per-file elapsed seconds rounded to at least 1 s, matching python_suite_times.json."""
    totals = collections.defaultdict(float)
    for r in records:
        if "file_seconds" in r:
            totals[_display_path(r["file_seconds"], cwd)] += float(r["seconds"])
    return {path: max(1, round(seconds)) for path, seconds in sorted(totals.items())}


def incomplete_files(file_by_nodeid, ran, again, rerun, missing_nodes, groups, cwd):
    """Files whose timing is incomplete because a test, retry, or group did not finish cleanly."""
    incomplete = set()
    for nodeid, path in file_by_nodeid.items():
        if ran[nodeid] != 1 or (nodeid in again and rerun[nodeid] != 1) or nodeid in missing_nodes:
            incomplete.add(path)
    for g in groups:
        if not g.ended or g.process.returncode not in (0, 1, 5):
            incomplete.update(g.files)
            continue
        records = read(g.record)
        recorded = {_display_path(r["file_seconds"], cwd) for r in records if "file_seconds" in r}
        ran_files = {file_by_nodeid[r["ran"]] for r in records if "ran" in r and r["ran"] in file_by_nodeid}
        incomplete.update(path for path in (set(g.files) | ran_files) if path not in recorded)
    return sorted(incomplete)


def coverage_errors(collected, ran):
    errors = [f"did not run: {t}" for t in sorted(set(collected) - set(ran))]
    errors += [f"ran {n} times: {t}" for t, n in sorted(ran.items()) if n > 1]
    errors += [f"ran but was not collected: {t}" for t in sorted(set(ran) - set(collected))]
    return errors


def _session_live_pids(sid):
    """Return live (non-zombie) PIDs belonging to session `sid` via Linux /proc, or None if /proc is unavailable."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    live = set()
    for entry in proc.iterdir():
        name = entry.name
        if not name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            rparen = stat.rfind(")")
            if rparen == -1:
                continue
            fields = stat[rparen + 2 :].split()
            if len(fields) < 4:
                continue
            state = fields[0]
            session = int(fields[3])
            if session == sid and state not in ("Z", "X", "x"):
                live.add(int(name))
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue
    return live


def _kill_session_once(process):
    """Send SIGKILL to the leader's process group and any live members of its session, and reap the leader."""
    sid = process.pid
    # Reap leader first if already exited so it stops keeping its session/pgrp occupied.
    process.poll()
    live = _session_live_pids(sid)
    if live is not None:
        try:
            os.killpg(sid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for pid in live:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        process.poll()
        return not _session_live_pids(sid) and process.poll() is not None
    # Non-Linux fallback without /proc: signal the leader's process group.
    try:
        os.killpg(sid, signal.SIGKILL)
    except ProcessLookupError:
        process.poll()
        return True
    process.poll()
    return False


def end_session(process, timeout=END_SECONDS):
    """Kill a group's whole session and wait until no live member remains. False if something stays past timeout."""
    deadline = time.monotonic() + timeout
    while True:
        if _kill_session_once(process):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


def end_sessions(groups, timeout=STOP_SECONDS):
    """Signal every group's session first, then wait against one shared deadline."""
    pending = list(groups)
    deadline = time.monotonic() + timeout
    while pending:
        still = []
        for g in pending:
            if _kill_session_once(g.process):
                g.ended = True
            else:
                still.append(g)
        pending = still
        if not pending or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    for g in pending:
        g.ended = False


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
        """End the group's pytest process and every live process in its session."""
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
        self.stopping = False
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
        # a step's time limit ends this process: kill every group first, wait on one shared deadline, then print
        if self.starting:
            self.held = signum
            return
        if self.stopping:
            return
        self.stopping = True
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        pending = [g for g in self if g.seconds is None or not g.ended]
        end_sessions(pending, timeout=STOP_SECONDS)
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
    work = Path(tempfile.mkdtemp(prefix="python-suite-"))
    groups = Groups()

    # what one run of everything would collect (respects --ignore, -k, module skips, and fixes one rootdir)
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
    collect_records = read(record)
    rootdir = next((r["rootdir"] for r in collect_records if "rootdir" in r), None)
    collected = [r["collected"] for r in collect_records if "collected" in r]
    if collect.returncode != 0 or not collected:
        sys.stdout.write(collect.stdout)
        print(f"FAILED: collection exit {collect.returncode}, {len(collected)} tests")
        return 1

    cwd = Path.cwd().resolve()
    file_by_nodeid = {r["collected"]: _display_path(r["file"], cwd) for r in collect_records if "collected" in r}
    files = sorted(set(file_by_nodeid.values()))
    alone = [f for f in files if Path(f).name in ALONE]
    parts, loads = split([f for f in files if f not in alone], times, args.processes)
    worker_options = list(options)
    if rootdir is not None and not _has_rootdir_option(worker_options):
        worker_options = [f"--rootdir={rootdir}", *worker_options]
    print(
        f"{len(files)} files, {len(parts)} processes of {threads} threads each, then {len(alone)} alone; "
        f"recorded seconds per group: {[round(s) for s in loads]}; records in {work}",
        flush=True,
    )

    shared = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="PASSIVE", **{BESIDE: "1"})
    retried = []
    beside = []
    again = set()
    stuck_beside = False
    try:
        for i, part in enumerate(parts):
            groups.start(f"{i + 1}", part, worker_options, shared, work)
        wait(groups)

        beside = [r for g in groups for r in read(g.record)]
        again = {test for test, outcome in outcomes(beside).items() if outcome == "skipped"}
        # a process that did not end would run beside the files that need the machine to themselves
        stuck_beside = not all(g.ended for g in groups)
        if (alone or again) and not stuck_beside:
            environment = {k: v for k, v in os.environ.items() if k != BESIDE}
            files_again = sorted({file_by_nodeid[test] for test in again if file_by_nodeid[test] not in alone})
            # the listed tests of the other files, and the ALONE files whole
            groups.start("alone", alone + files_again, worker_options, environment, work, only=again)
            wait(groups[-1:])
            retried = read(groups[-1].record)
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            end_sessions(groups, timeout=STOP_SECONDS)
        raise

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
    missing_list = [e for g in groups for e in missing_outcomes(read(g.record))]
    missing_nodes = {e.removeprefix("finished without an outcome: ") for e in missing_list}
    errors += missing_list
    # exit 5: a group of files whose tests are all skipped at import
    errors += [
        f"group {g.name} ended with exit {g.process.returncode}" for g in groups if g.process.returncode not in (0, 5)
    ]
    stuck_any = any(not g.ended for g in groups)
    errors += [f"group {g.name} left processes that did not end" for g in groups if not g.ended]
    if (alone or again) and stuck_beside:
        errors.append("the run alone was not started, because a group did not end")
    print("===== all groups =====")
    if again:
        print(f"{len(again)} tests skipped beside others ran again alone: " + counted(alone_again))
    print(
        f"{len(collected)} tests collected; {counted(worst)}; {time.monotonic() - started:.0f}s ("
        + ", ".join(f"group {g.name} {g.seconds:.0f}s" for g in groups)
        + ")"
    )
    measured = file_times(beside + retried, cwd)
    incomplete = incomplete_files(file_by_nodeid, ran, again, rerun, missing_nodes, groups, cwd)
    for path in incomplete:
        measured.pop(path, None)
    if measured:
        print("file times json: " + json.dumps(measured, separators=(",", ":"), sort_keys=True))
    if incomplete:
        print("file times incomplete: " + json.dumps(incomplete, separators=(",", ":")))
    for test in sorted(t for t, o in worst.items() if o == "failed"):
        print(f"FAILED {test}")
    for error in errors:
        print(f"FAILED {error}")
    if stuck_any:
        return UNRESOLVED_EXIT
    if errors or "failed" in worst.values():
        return 1
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

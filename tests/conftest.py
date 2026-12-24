# coding: utf-8
"""Kill a hung forked test and record where it was stuck.

Under ``pytest --forked`` the per-test alarm of pytest-timeout runs in the parent. Its exception is raised inside
pytest-forked's wait for the child, which pytest takes for an internal error: the session ends, and the interpreter
then waits for the hung child forever. For forked tests the alarm instead prints the child's stacks and kills it, so
that one test is reported as crashed and the run goes on.
"""

import ctypes
import faulthandler
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_SESSION_PID = os.getpid()
# stacks: the file the forked child of the running test writes its Python stacks to, through the inherited descriptor
_running = SimpleNamespace(stacks=None)


def _descendants(pid):
    """Return the processes below ``pid``, as far as /proc shows them."""
    children = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            parent = int(stat.read_text().rpartition(")")[2].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(parent, []).append(int(stat.parent.name))
    found = list(children.get(pid, []))
    for child in found:
        found.extend(children.get(child, []))
    return found


def _native_stacks(pid):
    if shutil.which("gdb") is None:
        return "gdb not found: no native stacks\n"
    command = ["gdb", "--batch", "-nx", "-iex", "set debuginfod enabled off", "-ex", "thread apply all bt", "-p"]
    try:
        result = subprocess.run(
            [*command, str(pid)], capture_output=True, text=True, errors="replace", timeout=120, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"gdb failed: {error}\n"
    return result.stdout + result.stderr


def _send(pid, signum):
    try:
        os.kill(pid, signum)
    except ProcessLookupError:
        pass


def _record_and_kill(pid, out):
    _send(pid, signal.SIGUSR1)
    time.sleep(1)
    _running.stacks.seek(0)
    out.line(f"--- Python stacks of the test process {pid}")
    out.line(_running.stacks.read() or "none recorded")
    out.line(f"--- native stacks of the test process {pid}")
    out.line(_native_stacks(pid))
    out.flush()
    # listed before the kill, which would hand them to another parent
    for process in [*_descendants(pid), pid]:
        _send(process, signal.SIGKILL)


# optionalhook: the hook belongs to pytest-timeout, which not every run of the tests installs
@pytest.hookimpl(optionalhook=True, tryfirst=True)
def pytest_timeout_set_timer(item, settings):
    """Replace pytest-timeout's alarm for a forked test."""
    forked = item.config.getoption("forked", False) or item.get_closest_marker("forked")
    # with timeout_func_only the timer is set in the forked child itself, where pytest-timeout's own alarm works
    if not forked or settings.method != "signal" or os.getpid() != _SESSION_PID:
        return None
    _running.stacks = tempfile.TemporaryFile("w+", errors="replace")

    def on_timeout(signum, frame):
        out = item.config.get_terminal_writer()
        out.line()
        out.sep("+", f"hung for {settings.timeout:g}s, killing: {item.nodeid}")
        for child in multiprocessing.active_children():
            _record_and_kill(child.pid, out)
        out.sep("+")

    def cancel():
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        _running.stacks.close()

    item.cancel_timeout = cancel
    signal.signal(signal.SIGALRM, on_timeout)
    signal.setitimer(signal.ITIMER_REAL, settings.timeout)
    return True


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """In a forked child, let the parent ask for the stacks."""
    if os.getpid() == _SESSION_PID or _running.stacks is None or _running.stacks.closed:
        return
    faulthandler.register(signal.SIGUSR1, file=_running.stacks, all_threads=True)
    if sys.platform.startswith("linux"):
        # Yama lets only an ancestor attach; this admits the parent's gdb, which is a sibling
        pr_set_ptracer = 0x59616D61
        ctypes.CDLL(None).prctl(pr_set_ptracer, ctypes.c_ulong(os.getppid()), 0, 0, 0)

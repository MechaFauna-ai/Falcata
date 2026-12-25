"""Perf regression gate over every timed phase of each cell.

Each cell's result yields several timing series, judged independently by the
same rule: the cell id itself (construct+train, the series kept since the gate
began), plus "<cell>:construct", "<cell>:train" and, when the tier times it,
"<cell>:predict". A regression in any series fails the gate, and the failure
names the phase and the cells. A phase is judged on its own so that a slower
dataset construction cannot hide inside a long training time.

Only strict gpuq jobs may evaluate or record timings: invoke with --gpuq-strict
inside a gpuq submit --exclusive job with an explicit bounded timeout. The daemon
must supply GPUQ_JOB_ID and a readable GPUQ_CONTENTION_LOG, including an empty log
for a clean job. Missing/unreadable context is an error, never an idle verdict.
There is no standalone bypass or second GPU-idle detector. Desktop contexts and
broad slowdowns do not override the scheduler's contention evidence.

The baseline is machine-local: --baseline-file overrides FALCATA_PERF_BASELINE,
which defaults to ~/.cache/falcata-gates/perf_baseline.json. Warn/fail thresholds,
a 95% prediction band from at least six dated clean windows and confirmation
on a second eligible night govern clean jobs. The flat arrays remain readable
for the parent publisher; undated history never contributes to the verdict.
Only a disturbance that touches the timed part voids the timings: from the start
of a timed measurement to its end, with MARGIN_SEC on both sides (see
disturbed()). The bench tier records that window in its results; results without
one are judged against the whole log. A disturbed bench pass is measured once
more when the job (FALCATA_JOB_DEADLINE_UNIX) has REPEAT_MIN_REMAINING_SEC left.
Disturbed timings cannot change timing history or the per-cell pending latch. The
log is reread after remeasurements and immediately before saving. A warning on
remeasurement does not itself establish contention.

A child cannot certify the remainder of its queue job. Nightly recovery should
point FALCATA_PERF_BASELINE at staged history; its parent must publish only after
the daemon confirms that the completed strict job remained clean.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

DEFAULT_BASELINE = Path.home() / ".cache" / "falcata-gates" / "perf_baseline.json"
HISTORY = 20
MIN_REFERENCE = 6
REMEASURE_TRIES = 3
# Timed phases each result may carry, as (series suffix, result field).
PHASES = (("construct", "construct_sec"), ("train", "train_sec"), ("predict", "predict_sec"))
TOTAL = "construct+train"

# The scheduler looks every 5 seconds, so a line can be that late.
MARGIN_SEC = 10
# The scheduler's own limit: a smaller holder (a browser, an unloaded service) is
# not a disturbance.
FOREIGN_MIB_FLOOR = 1024
DESKTOP_GRAPHICS_MARKERS = (
    "--type=gpu-process",
    "/Xorg",
    "Xwayland",
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "plasmashell",
    "mutter",
    "gnome-remote-desktop",
    "Hyprland",
    "quickshell",
    "hyprlock",
    "omarchy-shell",
)
QUIET_LINE = "quiet again"
GPU_LINE = "GPU in use by pid"
REPEAT_MIN_REMAINING_SEC = 600
WINDOW_PREFIX = "PERF_TIMING_WINDOW "
DISCARDED_MARKER = "PERF_TIMING_DISCARDED"


def disturbed(text, start, end, quiet_looks=()):
    """Whether the contention log shows a disturbance touching [start, end].

    A line "<unix seconds> <text>" starts or changes a disturbance. It lasts until
    a "quiet again" line, or until a look of our own (quiet_looks: times at which
    no other program held memory on the card) at or before start. Such a look
    cannot end a disturbance of another kind (an awake desktop). A line without a
    time counts as a disturbance.
    """
    low, high = start - MARGIN_SEC, end + MARGIN_SEC
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        stamp, _, what = line.strip().partition(" ")
        if not (stamp.isascii() and stamp.isdigit()):
            return True
        events.append((int(stamp), 0, what.strip()))
    events += [(look, 1, "") for look in quiet_looks if look <= start]
    since, kind = None, None
    for when, is_look, what in sorted(events, key=lambda event: event[:2]):
        if is_look:
            if kind == GPU_LINE:
                if low <= since <= high:
                    return True
                since, kind = None, None
            continue
        if since is not None and since <= high and when >= low:
            return True
        if what == QUIET_LINE:
            since, kind = None, None
        else:
            since, kind = when, GPU_LINE if what.startswith(GPU_LINE) else what
    return since is not None and since <= high


def quiet_look():
    """True only if nvidia-smi shows no other program holding a relevant amount of card memory."""
    try:
        out = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True, text=True, timeout=30, check=True)
        own = Path("/proc/self/cgroup").read_text()
        for proc in ET.fromstring(out.stdout).iter("process_info"):
            pid = int(proc.findtext("pid"))
            if int(proc.findtext("used_memory").split()[0]) < FOREIGN_MIB_FLOOR:
                continue
            if Path(f"/proc/{pid}/cgroup").read_text() == own:
                continue
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if not any(marker in cmdline for marker in DESKTOP_GRAPHICS_MARKERS):
                return False
    except (OSError, ValueError, AttributeError, IndexError, subprocess.SubprocessError, ET.ParseError):
        return False
    return True


def valid_time(seconds):
    return type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0


def series(cell_id, result):
    """The timing series one cell result contributes: {series key: (phase, seconds)}."""
    out = {}
    construct, train = result.get("construct_sec"), result.get("train_sec")
    if all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in (construct, train)):
        out[cell_id] = (TOTAL, round(construct + train, 4))
    for phase, field in PHASES:
        if field in result:
            out[f"{cell_id}:{phase}"] = (phase, result[field])
    return out


def timing_context(provenance, profile):
    # The parent validates the machine-local epoch, including toolkit, inputs,
    # queue and THP policy. Invalidate on a host or driver change as well.
    driver = Path("/proc/driver/nvidia/version")
    gpu_info = sorted(Path("/proc/driver/nvidia/gpus").glob("*/information"))
    evidence = [
        provenance,
        socket.gethostname(),
        driver.read_text() if driver.exists() else "",
        [path.read_text() for path in gpu_info],
        profile,
    ]
    return hashlib.sha256(json.dumps(evidence).encode()).hexdigest()


def prediction_band(past):
    """95% Student-t prediction interval for one future log timing."""
    from scipy.stats import t

    logs = [math.log(seconds) for seconds in past]
    mean = statistics.mean(logs)
    half_width = t.ppf(0.975, len(logs) - 1) * statistics.stdev(logs) * math.sqrt(1 + 1 / len(logs))
    return mean - half_width, mean + half_width


def observation(seconds, median, band):
    log_seconds = math.log(seconds)
    low, high = (math.expm1(log_seconds - edge) * 100 for edge in reversed(band))
    return {
        "seconds": seconds,
        "change_pct": (seconds / median - 1) * 100,
        "shift_low_pct": low,
        "shift_high_pct": high,
    }


def comparison(observed, median):
    return (
        f"{observed['seconds']:.4f}s vs median {median:.4f}s ({observed['change_pct']:+.2f}%, "
        f"95% shift band [{observed['shift_low_pct']:+.2f}%, {observed['shift_high_pct']:+.2f}%])"
    )


def clears(seconds, median, band, threshold):
    return seconds > max(median, math.exp(band[1])) * (1 + threshold / 100)


class UnresolvedCUDATimeout(RuntimeError):
    """A worker timeout requires stopping the entire GPU job."""


class GPUQContextError(RuntimeError):
    """The scheduler's strict-job evidence cannot be trusted or read."""


class StrictGPUQ:
    def __init__(self):
        self.job = os.environ.get("GPUQ_JOB_ID", "")
        path = os.environ.get("GPUQ_CONTENTION_LOG", "")
        if not self.job.isascii() or not self.job.isdigit() or int(self.job) <= 0 or not path:
            raise GPUQContextError("requires GPUQ_JOB_ID and GPUQ_CONTENTION_LOG from a strict gpuq job")
        self.path = Path(path)
        self.identity = None
        self.text = ""
        self.windows = []
        self.looks = []

    def timed(self, start, end, quiet_at_start):
        """Add a timed window; from then on only disturbances touching a window count."""
        self.windows.append((start, end))
        if quiet_at_start:
            self.looks.append(start)
        window = {"start": start, "end": end, "quiet_at_start": quiet_at_start}
        print(WINDOW_PREFIX + json.dumps(window))
        # A line about the end of the window can be written up to the margin later.
        time.sleep(min(MARGIN_SEC, max(0.0, end + MARGIN_SEC - time.time())))

    def contended(self):
        try:
            if not self.path.is_file():
                raise GPUQContextError(f"contention log is missing or not a regular file: {self.path}")
            with self.path.open() as log:
                info = os.fstat(log.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise GPUQContextError(f"contention log is not a regular file: {self.path}")
                text = log.read()
        except (OSError, UnicodeError) as e:
            raise GPUQContextError(f"cannot read contention log {self.path}: {e}") from e
        identity = (info.st_dev, info.st_ino)
        if (self.identity is not None and identity != self.identity) or not text.startswith(self.text):
            raise GPUQContextError(f"contention log was replaced or truncated: {self.path}")
        self.identity, self.text = identity, text
        if not self.windows:
            return bool(text.strip())
        return any(disturbed(text, start, end, self.looks) for start, end in self.windows)

    def skip(self):
        print(f"  WARN strict gpuq job {self.job} is contended ({self.path}); timing history and pending unchanged")
        return 0


def _children_pids(pid):
    children = set()
    for entry in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            children.update(int(child) for child in entry.read_text().split())
        except FileNotFoundError:
            pass  # A thread exited while its task directory was enumerated.
    return children


def _wait_stopped(pid):
    deadline = time.monotonic() + 1
    while True:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
        except FileNotFoundError:
            return
        if state in ("T", "t", "Z", "X"):
            return
        if time.monotonic() >= deadline:
            raise UnresolvedCUDATimeout(f"CUDA timeout: could not stop worker {pid}")
        time.sleep(0.001)


def _stop_lattice_tree(proc):
    # Finish cleanup before honoring cancellation: SIGTERM cannot resume a
    # stopped child, whereas the SIGKILL below always terminates it.
    cancel = {signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, cancel)
    pending, frozen, seen, stop_errors = [proc.pid], [], set(), []
    try:
        try:
            while pending:
                pid = pending.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    os.kill(pid, signal.SIGSTOP)
                except ProcessLookupError:
                    continue
                frozen.append(pid)
                try:
                    _wait_stopped(pid)
                except UnresolvedCUDATimeout as exc:
                    stop_errors.append(str(exc))
                pending.extend(_children_pids(pid))
        finally:
            for pid in reversed(frozen):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired as exc:
            raise UnresolvedCUDATimeout("CUDA timeout: lattice cleanup did not complete; stop GPU job") from exc
        if stop_errors:
            raise UnresolvedCUDATimeout("; ".join(stop_errors))
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def _remeasure_timeout():
    try:
        timeout = int(os.environ.get("FALCATA_REMEASURE_TIMEOUT_SEC", "1800"))
        if timeout <= 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError("FALCATA_REMEASURE_TIMEOUT_SEC must be a positive integer") from exc
    return timeout


def _validate_supervision():
    children = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children")
    if sys.platform != "linux" or not children.is_file():
        raise GPUQContextError("remeasurement supervision requires Linux procfs child tracking")


def remeasure_argv(cell_id, out):
    """Command that re-runs only cell_id through the tier defining it, writing results to out.

    bench/* cells live in bench_tier.py; every other perf-tracked cell is a lattice cell.
    """
    gates_dir = Path(__file__).resolve().parent
    if cell_id.startswith("bench/"):
        return [sys.executable, str(gates_dir / "bench_tier.py"), "--only", cell_id, "--out", str(out)]
    return [sys.executable, str(gates_dir / "lattice.py"), "--check", "--only", cell_id]


def remeasure(cell_id, profile=None):
    """Re-run one cell and return its timing series, as series() gives them.

    Returns None if the re-run cannot be done (tier failure, missing cell or data).
    An unresolved timeout
    aborts the GPU job with 125; the owned process tree is stopped before returning.
    FALCATA_REMEASURE_TIMEOUT_SEC overrides the 30-minute default.
    """
    _validate_supervision()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "results.json"
        timeout = _remeasure_timeout()
        proc = subprocess.Popen(
            remeasure_argv(cell_id, out),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "FALCATA_GATES_RESULTS": str(out)},
        )
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _stop_lattice_tree(proc)
            raise UnresolvedCUDATimeout(f"CUDA timeout remeasuring {cell_id} after {timeout}s; stop GPU job") from exc
        except BaseException:
            _stop_lattice_tree(proc)
            raise
        if proc.returncode == 125:
            raise UnresolvedCUDATimeout("tier reported an unresolved CUDA timeout; stop GPU job")
        try:
            if proc.returncode != 0:
                raise ValueError(f"exit {proc.returncode}")
            r = json.loads(out.read_text())["results"][cell_id]
            if not r.get("ok") or (profile is not None and r.get("timing_profile") != profile):
                raise ValueError("cell failed or timing profile changed")
            return {key: seconds for key, (_, seconds) in series(cell_id, r).items()}
        except (OSError, KeyError, TypeError, ValueError) as exc:
            last = (stderr or "").strip().splitlines()[-1:] or [""]
            print(f"  note {cell_id}: re-measurement unavailable ({exc!r} {last[0][:200]}), keeping original timing")
            return None


def remaining_job_seconds():
    try:
        return float(os.environ["FALCATA_JOB_DEADLINE_UNIX"]) - time.time()
    except (KeyError, ValueError):
        return 0.0


def repeat_bench_tier(queue, marker, results_path):
    """Measure a disturbed bench pass again, once per job. True if new results were written."""
    remaining = remaining_job_seconds()
    if remaining < REPEAT_MIN_REMAINING_SEC or (marker.is_file() and marker.read_text() == queue.job):
        return False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(queue.job)
    print(f"  WARN the timed part was disturbed; measuring it once more\n{DISCARDED_MARKER}", flush=True)
    bench = Path(__file__).resolve().parent / "bench_tier.py"
    proc = subprocess.Popen([sys.executable, str(bench), "--out", str(results_path)])
    try:
        proc.communicate(timeout=min(_remeasure_timeout(), remaining - 120))
    except subprocess.TimeoutExpired as exc:
        _stop_lattice_tree(proc)
        raise UnresolvedCUDATimeout("CUDA timeout repeating the bench tier; stop GPU job") from exc
    except BaseException:
        _stop_lattice_tree(proc)
        raise
    if proc.returncode == 125:
        raise UnresolvedCUDATimeout("tier reported an unresolved CUDA timeout; stop GPU job")
    if proc.returncode != 0:
        print(f"  note repeated bench tier failed (exit {proc.returncode})")
    return proc.returncode == 0


def confirm(queue, samples, profile, key, row, median, band, threshold):
    """Return whether all retries corroborate, or None if the job is contended."""
    for attempt in range(REMEASURE_TRIES):
        if attempt == len(samples):
            if queue.contended():
                return None
            quiet, start = queue.windows and quiet_look(), time.time()
            samples.append(remeasure(row["cell"], profile))
            if queue.windows:
                queue.timed(start, time.time(), quiet)
            if queue.contended():
                return None
        again = (samples[attempt] or {}).get(key)
        if not valid_time(again):
            row["confirmations"].append(None)
            print(f"  CONFIRM {key} {attempt + 1}: unavailable")
            return False
        observed = observation(again, median, band)
        observed["corroborates"] = clears(again, median, band, threshold)
        row["confirmations"].append(observed)
        print(f"  CONFIRM {key} {attempt + 1}: {comparison(observed, median)}")
        if not observed["corroborates"]:
            return False
    return True


def judge(key, row, seconds, past, fail_pct, warn_pct):
    """Return a verdict and the reference used for a possible confirmation."""
    n = len(past)
    median = statistics.median(past) if n else None
    row["reference_count"] = n
    row["reference_seconds"] = median if n >= 3 else None
    row["primary"] = {"seconds": seconds}
    if n < MIN_REFERENCE:
        row["verdict"] = "warmup"
        provisional = f", provisional median {median:.4f}s" if n >= 3 else ""
        print(f"  WARMUP {key}: {seconds:.4f}s ({n}/{MIN_REFERENCE} prior clean nights{provisional})")
        return "record", None

    band = prediction_band(past)
    row["primary"] = observation(seconds, median, band)
    description = f"{key}: {comparison(row['primary'], median)}, n={n} prior clean nights"
    if seconds > median * (1 + fail_pct / 100):
        if clears(seconds, median, band, fail_pct):
            return "confirm", (median, band, description)
        row["verdict"] = "warn" if clears(seconds, median, band, warn_pct) else "inconclusive"
        row["detail"] = "failure threshold within noise"
        print(f"  {row['verdict'].upper()} {description} [{row['detail']}]")
    elif seconds > median * (1 + warn_pct / 100):
        if clears(seconds, median, band, warn_pct):
            row["verdict"] = "warn"
            print(f"  WARN {description}")
        else:
            row["verdict"] = "inconclusive"
            row["detail"] = "warning threshold within noise"
            print(f"  INCONCLUSIVE {description} [{row['detail']}]")
    else:
        row["verdict"] = "ok"
        print(f"  ok   {description}")
        return "record", None
    return "exclude", None


def save_baseline(path, history, queue):
    payload = json.dumps(history, indent=1)
    if queue.contended():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)
    return True


def report_verdict(window, state, rows):
    report = {"schema": 1, "window": window, "state": state, "series": rows}
    print("PERF_GATE_RESULT " + json.dumps(report, allow_nan=False))


def same_window(queue, window, results):
    has_timing = any(
        valid_time(series(cell, result).get(cell, (None, None))[1])
        for cell, result in results.items()
        if result.get("ok")
    )
    if queue.contended():
        return queue.skip()
    report_verdict(window, "already_evaluated" if has_timing else "completed", [])
    return 0


def settle_timing(queue, baseline_file, results_file):
    """Whether results_file holds undisturbed timings, after at most one repeat of the bench tier."""
    timing = json.loads(results_file.read_text()).get("timing") if results_file.is_file() else None
    if timing:
        queue.timed(timing["start"], timing["end"], timing["quiet_at_start"])
    if queue.contended():
        if not (timing and repeat_bench_tier(queue, Path(f"{baseline_file}.repeated"), results_file)):
            return False
        timing = json.loads(results_file.read_text())["timing"]
        queue.windows.clear()
        queue.timed(timing["start"], timing["end"], timing["quiet_at_start"])
        if queue.contended():
            return False
    if queue.text.strip():
        print(f"  NOTE the GPU was disturbed outside the timed part ({queue.path}); timings stand")
    elif timing and not timing["quiet_at_start"]:
        # The scheduler's log decides; a holder it never wrote down is worth seeing.
        print(f"  NOTE the card was not seen free before timing, yet {queue.path} is empty; timings stand")
    return True


def evaluate(args, queue):
    baseline_file = Path(args.baseline_file).expanduser()
    window = args.nightly_window
    print(
        f"perf policy: strict-gpuq job={queue.job} contention_log={queue.path} baseline={baseline_file} "
        f"window={window} warn={args.warn_pct:g}% fail={args.fail_pct:g}% repeat=2 "
        f"remeasure={REMEASURE_TRIES} record={args.record}"
    )
    results_file = Path(args.results)
    if not settle_timing(queue, baseline_file, results_file):
        return queue.skip()

    results = json.loads(results_file.read_text())["results"]
    history = json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    references = history.setdefault("_nightly", {})
    last_window = history.get("_last_window", "")
    primary = not args.recovery_repeat and (not args.record or window > last_window)
    if not primary:
        print(f"  SKIP {window}: only the first primary in a nightly window contributes to the verdict")
        if not args.recovery_repeat:
            return same_window(queue, window, results)
        if window == last_window and history.get("_primary_job") != queue.job:
            return 0

    # A read-only recheck may run even after this date is published, but it
    # cannot confirm a pending slowdown from the same or a later window.
    pending_prev = set(history.get("_pending", [])) if window > last_window else set()
    pending_now = []
    record = {}
    failures = {}
    remeasured = {}
    rows = []

    for cell, result in sorted(results.items()):
        if not result.get("ok"):
            continue
        profile = result.get("timing_profile")
        context = timing_context(history.get("_provenance"), profile)
        for key, (phase, seconds) in series(cell, result).items():
            if not valid_time(seconds):
                status = "too short to judge" if seconds == 0 else "invalid timing"
                print(f"  SKIP {key}: {status} ({seconds!r})")
                if primary:
                    rows.append({"cell": cell, "phase": phase, "verdict": "unavailable", "detail": status})
                continue
            if not primary:
                # The existing recovery publisher checks the numeric arrays
                # for successful bench passes. These are not dated references.
                if args.record:
                    record[key] = seconds
                continue
            row = {"cell": cell, "phase": phase, "confirmations": []}
            rows.append(row)
            reference = references.get(key, {})
            comparable = reference.get("context") == context
            nights = reference.get("nights", {}) if comparable else {}
            if reference and not comparable:
                print(f"  RESET {key}: timing provenance changed")
            past = [value for day, value in sorted(nights.items()) if day < window and valid_time(value)][-HISTORY:]
            action, reference_band = judge(key, row, seconds, past, args.fail_pct, args.warn_pct)
            if action == "confirm":
                median, band, description = reference_band
                pending_now.append(key)
                if not comparable or key not in pending_prev:
                    row["verdict"] = "pending"
                    print(f"  WARN {description} [1st occurrence]")
                else:
                    print(f"  WARN {description} [repeated primary, checking confirmations]")
                    corroborated = confirm(
                        queue, remeasured.setdefault(cell, []), profile, key, row, median, band, args.fail_pct
                    )
                    if corroborated is None:
                        return queue.skip()
                    if corroborated:
                        row["verdict"] = "fail"
                        failures.setdefault(phase, []).append(cell)
                        print(f"  FAIL {description} [2nd consecutive night, all 3 confirmations]")
                    else:
                        row["verdict"] = "inconclusive"
                        row["detail"] = "confirmation incomplete or did not corroborate"
                        print(f"  INCONCLUSIVE {key}: {row['detail']}")
            if action == "record" and args.record:
                record[key] = seconds
                nights[window] = seconds
                references[key] = {"context": context, "nights": dict(sorted(nights.items())[-HISTORY:])}

    for phase, cells in sorted(failures.items()):
        print(f"  FAIL {phase} regressed on: {', '.join(sorted(cells))}")
    if failures or not args.record:
        clean = not queue.contended()
    else:
        if primary:
            history["_last_window"] = window
            history["_primary_job"] = queue.job
            history["_pending"] = sorted(pending_now)
        for key, seconds in record.items():
            history[key] = [*history.get(key, []), seconds][-HISTORY:]
        clean = save_baseline(baseline_file, history, queue)
        if clean and record:
            print(f"perf baseline updated -> {baseline_file}")
    if not clean:
        return queue.skip()
    if primary:
        report_verdict(window, "completed", rows)
    return int(bool(failures))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "lattice_results.json"))
    ap.add_argument("--record", action="store_true", help="append clean green timings to the rolling baseline")
    ap.add_argument("--baseline-file", default=os.environ.get("FALCATA_PERF_BASELINE") or str(DEFAULT_BASELINE))
    ap.add_argument(
        "--nightly-window",
        type=date.fromisoformat,
        default=date.today(),
        help="calendar date of the primary nightly window (YYYY-MM-DD)",
    )
    ap.add_argument("--recovery-repeat", action="store_true", help="record a recovery pass without a nightly verdict")
    ap.add_argument("--warn-pct", type=float, default=10.0)
    ap.add_argument("--fail-pct", type=float, default=25.0)
    ap.add_argument(
        "--gpuq-strict", action="store_true", help="declare strict gpuq submission; scheduler context is mandatory"
    )
    args = ap.parse_args(argv)
    args.nightly_window = args.nightly_window.isoformat()
    if not args.gpuq_strict:
        ap.error("use --gpuq-strict inside gpuq submit --exclusive with an explicit bounded timeout; no bypass")
    try:
        _validate_supervision()
        _remeasure_timeout()
    except (ValueError, GPUQContextError) as exc:
        print(f"  FAIL perf configuration: {exc}", file=sys.stderr)
        return 2
    try:
        return evaluate(args, StrictGPUQ())
    except UnresolvedCUDATimeout as e:
        print(f"UNRESOLVED_CUDA_TIMEOUT: {e}", file=sys.stderr)
        return 125
    except GPUQContextError as e:
        print(f"  FAIL strict gpuq context: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

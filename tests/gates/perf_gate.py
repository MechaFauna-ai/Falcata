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
two consecutive regressions and best-of-three remeasurement govern clean jobs.
Contended jobs cannot change timing history or the per-cell pending latch. The
log is reread after remeasurements and immediately before saving. A warning on
remeasurement does not itself establish contention.

A child cannot certify the remainder of its queue job. Nightly recovery should
point FALCATA_PERF_BASELINE at staged history; its parent must publish only after
the daemon confirms that the completed strict job remained clean.
"""

import argparse
import json
import os
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_BASELINE = Path.home() / ".cache" / "falcata-gates" / "perf_baseline.json"
HISTORY = 20
REMEASURE_TRIES = 3
# Timed phases each result may carry, as (series suffix, result field).
PHASES = (("construct", "construct_sec"), ("train", "train_sec"), ("predict", "predict_sec"))
TOTAL = "construct+train"


def series(cell_id, result):
    """The timing series one cell result contributes: {series key: (phase, seconds)}."""
    out = {cell_id: (TOTAL, round(result["construct_sec"] + result["train_sec"], 4))}
    for phase, field in PHASES:
        if field in result:
            out[f"{cell_id}:{phase}"] = (phase, round(result[field], 4))
    return out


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
        return bool(text.strip())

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


def remeasure(cell_id):
    """Re-run one cell and return its timing series, as series() gives them.

    Returns None if the re-run cannot be done (tier failure, missing cell or data);
    the caller then falls back to the original timing. An unresolved timeout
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
            return {key: seconds for key, (_, seconds) in series(cell_id, r).items()}
        except (OSError, KeyError, TypeError, ValueError) as exc:
            last = (stderr or "").strip().splitlines()[-1:] or [""]
            print(f"  note {cell_id}: re-measurement unavailable ({exc!r} {last[0][:200]}), keeping original timing")
            return None


def evaluate(args, queue):
    baseline_file = Path(args.baseline_file).expanduser()
    print(
        f"perf policy: strict-gpuq job={queue.job} contention_log={queue.path} baseline={baseline_file} "
        f"warn={args.warn_pct:g}% fail={args.fail_pct:g}% repeat=2 remeasure={REMEASURE_TRIES} record={args.record}"
    )
    if queue.contended():
        return queue.skip()

    results = json.loads(Path(args.results).read_text())["results"]
    times, phase_of, cell_of = {}, {}, {}
    for rid, r in results.items():
        if r.get("ok") and "construct_sec" in r:
            for key, (phase, seconds) in series(rid, r).items():
                times[key], phase_of[key], cell_of[key] = seconds, phase, rid
    history = json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    pending_prev = set(history.get("_pending", []))
    failures, warnings, pending_now = [], [], []
    regressed = {}  # phase -> cells that failed in it
    # Re-measurements of a cell serve every series of that cell: a cell whose
    # construction and total both regressed is re-run REMEASURE_TRIES times, not twice that.
    remeasured = {}

    for cid, t in sorted(times.items()):
        past = history.get(cid, [])
        if len(past) >= 3:
            ref = statistics.median(past)
            if ref <= 0:
                print(f"  ok   {cid}: {t:.3f}s (median {ref:.3f}s, too short to judge)")
                continue
            pct = (t - ref) / ref * 100.0
            if pct > args.fail_pct:
                if cid in pending_prev:
                    best = None
                    samples = remeasured.setdefault(cell_of[cid], [])
                    for attempt in range(REMEASURE_TRIES):
                        if attempt == len(samples):
                            if queue.contended():
                                return queue.skip()
                            samples.append(remeasure(cell_of[cid]))
                            if queue.contended():
                                return queue.skip()
                        again = (samples[attempt] or {}).get(cid)
                        if again is None:
                            break
                        best = again if best is None else min(best, again)
                        if (best - ref) / ref * 100.0 <= args.fail_pct:
                            break
                    if best is not None and best < t:
                        t = times[cid] = best
                        pct = (t - ref) / ref * 100.0
                    how = (
                        f"confirmed by best of {REMEASURE_TRIES} re-measurements"
                        if best is not None
                        else "re-measurement unavailable"
                    )
                    if pct > args.fail_pct:
                        failures.append(
                            f"{cid}: {t:.3f}s vs median {ref:.3f}s (+{pct:.0f}%) [2nd consecutive run, {how}]"
                        )
                        regressed.setdefault(phase_of[cid], []).append(cell_of[cid])
                    else:
                        warnings.append(
                            f"{cid}: cleared on re-measurement ({t:.3f}s vs median {ref:.3f}s, {pct:+.0f}%)"
                        )
                else:
                    pending_now.append(cid)
                    warnings.append(
                        f"{cid}: {t:.3f}s vs median {ref:.3f}s (+{pct:.0f}%) [1st occurrence -- fails if it repeats next run]"
                    )
            elif pct > args.warn_pct:
                warnings.append(f"{cid}: {t:.3f}s vs median {ref:.3f}s (+{pct:.0f}%)")
            else:
                print(f"  ok   {cid}: {t:.3f}s (median {ref:.3f}s, {pct:+.0f}%)")
        else:
            so_far = ""
            if past and statistics.median(past) > 0:
                ref = statistics.median(past)
                so_far = f", median so far {ref:.3f}s, {(t - ref) / ref * 100.0:+.0f}%"
            print(f"  new  {cid}: {t:.3f}s ({len(past)} historical runs; gate needs 3{so_far})")

    # Preserve consecutiveness even without --record. Suspect timings never
    # enter history, and any failure prevents the entire run from recording.
    history["_pending"] = sorted(pending_now)
    recording = args.record and not failures
    if recording:
        for cid, t in times.items():
            if cid in pending_now:
                continue
            history.setdefault(cid, []).append(t)
            history[cid] = history[cid][-HISTORY:]
    payload = json.dumps(history, indent=1)
    baseline_file.parent.mkdir(parents=True, exist_ok=True)
    if queue.contended():
        return queue.skip()
    baseline_file.write_text(payload)

    for w in warnings:
        print(f"  WARN {w}")
    for f in failures:
        print(f"  FAIL {f}")
    for phase, cells in sorted(regressed.items()):
        print(f"  FAIL {phase} regressed on: {', '.join(sorted(cells))}")
    if recording:
        print(f"perf baseline updated -> {baseline_file}")
    return 1 if failures else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "lattice_results.json"))
    ap.add_argument("--record", action="store_true", help="append clean green timings to the rolling baseline")
    ap.add_argument("--baseline-file", default=os.environ.get("FALCATA_PERF_BASELINE") or str(DEFAULT_BASELINE))
    ap.add_argument("--warn-pct", type=float, default=10.0)
    ap.add_argument("--fail-pct", type=float, default=25.0)
    ap.add_argument(
        "--gpuq-strict", action="store_true", help="declare strict gpuq submission; scheduler context is mandatory"
    )
    args = ap.parse_args(argv)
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

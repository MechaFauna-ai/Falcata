"""CPU fixtures for strict-gpuq timing policy; never start a GPU workload."""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

GATES = Path(__file__).resolve().parents[1] / "gates"
FIRST_WINDOW = date(2026, 12, 8)


def canonical_result(output):
    prefix = "PERF_GATE_RESULT "
    (result,) = (json.loads(line[len(prefix) :]) for line in output.splitlines() if line.startswith(prefix))
    return result


def dated_history(perf, samples, pending=()):
    return {
        **samples,
        "_pending": list(pending),
        "_nightly": {
            key: {
                "context": perf.timing_context(None, None),
                "nights": {
                    (FIRST_WINDOW - timedelta(days=len(values) - i)).isoformat(): value
                    for i, value in enumerate(values)
                },
            }
            for key, values in samples.items()
        },
    }


def seed(perf, files, samples, pending=()):
    files[1].write_text(json.dumps(dated_history(perf, samples, pending)))


@pytest.fixture
def perf(monkeypatch):
    spec = importlib.util.spec_from_file_location("perf_policy_under_test", GATES / "perf_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_validate_supervision", lambda: None)
    return module


@pytest.fixture
def queue(tmp_path, monkeypatch):
    log = tmp_path / "contention.log"
    log.write_text("")
    monkeypatch.setenv("GPUQ_JOB_ID", "1234")
    monkeypatch.setenv("GPUQ_CONTENTION_LOG", str(log))
    return log


@pytest.fixture
def files(tmp_path, perf):
    results, baseline = tmp_path / "results.json", tmp_path / "baseline.json"
    results.write_text(json.dumps({"results": {"a": {"ok": True, "construct_sec": 0.25, "train_sec": 0.75}}}))
    seed(perf, (results, baseline), {"a": [1.0] * 6})
    return results, baseline


def invoke(perf, monkeypatch, files, *extra, record=True):
    results, baseline = files
    argv = ["perf_gate.py", "--gpuq-strict", "--results", str(results), "--baseline-file", str(baseline)]
    last = json.loads(baseline.read_text()).get("_last_window") if baseline.exists() else None
    window = FIRST_WINDOW if last is None else date.fromisoformat(last) + timedelta(days=1)
    argv += ["--warn-pct", "4", "--fail-pct", "8", "--nightly-window", window.isoformat(), *extra]
    if record:
        argv.append("--record")
    monkeypatch.setattr(sys, "argv", argv)
    return perf.main()


def set_times(files, **times):
    files[0].write_text(
        json.dumps({"results": {cid: {"ok": True, "construct_sec": 0, "train_sec": t} for cid, t in times.items()}})
    )


def test_clean_scheduler_is_only_idle_authority(perf, queue, files, monkeypatch):
    probes = []

    def persistent_desktop_contexts(*args, **kwargs):
        probes.append(args)
        return subprocess.CompletedProcess(args, 0, "2727, 16\n7256, 503\n203829, 374\n", "")

    monkeypatch.setattr(perf.subprocess, "run", persistent_desktop_contexts)
    assert invoke(perf, monkeypatch, files) == 0
    assert json.loads(files[1].read_text())["a"] == [1.0] * 7
    assert probes == []  # No nvidia-smi, desktop or other independent idle query.


def test_broad_real_regression_fails_under_clean_strict(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, {"a": [1.0] * 6, "b": [1.0] * 6})
    set_times(files, a=1.5, b=1.5)
    assert invoke(perf, monkeypatch, files) == 0
    first = json.loads(files[1].read_text())
    assert (first["a"], first["b"], first["_pending"]) == ([1.0] * 6, [1.0] * 6, ["a", "b"])
    calls = []
    monkeypatch.setattr(perf, "remeasure", lambda cid, _profile: calls.append(cid) or {cid: 1.5})
    assert invoke(perf, monkeypatch, files) == 1
    assert calls == ["a"] * 3 + ["b"] * 3
    assert "2nd consecutive night" in capsys.readouterr().out
    after = json.loads(files[1].read_text())
    assert after["a"] == after["b"] == [1.0] * 6


def test_warn_threshold_excludes_suspect_observation(perf, queue, files, monkeypatch, capsys):
    set_times(files, a=1.05)
    assert invoke(perf, monkeypatch, files) == 0
    assert "WARN a:" in capsys.readouterr().out
    assert json.loads(files[1].read_text())["a"] == [1.0] * 6


def test_nonrecord_recheck_does_not_consume_nightly_window(perf, queue, files, monkeypatch, capsys):
    set_times(files, a=1.5)
    before = files[1].read_bytes()
    assert invoke(perf, monkeypatch, files, record=False) == 0
    assert "1st occurrence" in capsys.readouterr().out
    assert files[1].read_bytes() == before

    # The supported recheck reads the live file. Full validation then starts
    # from a separate stage containing the same history on the same date.
    stage = files[1].with_name("candidate.json")
    stage.write_bytes(files[1].read_bytes())
    set_times(files, a=1.0)
    assert invoke(perf, monkeypatch, (files[0], stage)) == 0
    result = canonical_result(capsys.readouterr().out)
    assert result["window"] == FIRST_WINDOW.isoformat()
    assert result["state"] == "completed"
    assert json.loads(stage.read_text())["a"] == [1.0] * 7
    assert files[1].read_bytes() == before


def test_nonrecord_recheck_cannot_confirm_pending_from_same_window(perf, queue, files, monkeypatch, capsys):
    set_times(files, a=1.5)
    assert invoke(perf, monkeypatch, files) == 0
    before = files[1].read_bytes()
    capsys.readouterr()
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("same window cannot confirm"))
    assert invoke(perf, monkeypatch, files, "--nightly-window", FIRST_WINDOW.isoformat(), record=False) == 0
    row = next(row for row in canonical_result(capsys.readouterr().out)["series"] if row["phase"] == perf.TOTAL)
    assert row["verdict"] == "pending"
    assert files[1].read_bytes() == before


@pytest.mark.parametrize("exists", [False, True])
def test_contended_job_cannot_seed_or_change_pending(perf, queue, files, monkeypatch, exists):
    queue.write_text("1792200000 desktop woke\n")
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    before = files[1].read_bytes() if exists else None
    if not exists:
        files[1].unlink()
    monkeypatch.setattr(perf, "remeasure", lambda _cid, _profile: pytest.fail("must not remeasure contended timings"))
    assert invoke(perf, monkeypatch, files) == 0
    assert (files[1].read_bytes() if files[1].exists() else None) == before


@pytest.mark.parametrize("bad", ["job_missing", "job_zero", "job_invalid", "path_missing", "log_missing", "directory"])
def test_invalid_context_rejected_before_history_changes(perf, queue, files, monkeypatch, bad):
    if bad == "job_missing":
        monkeypatch.delenv("GPUQ_JOB_ID")
    elif bad == "job_zero":
        monkeypatch.setenv("GPUQ_JOB_ID", "0")
    elif bad == "job_invalid":
        monkeypatch.setenv("GPUQ_JOB_ID", "relaxed")
    elif bad == "path_missing":
        monkeypatch.delenv("GPUQ_CONTENTION_LOG")
    elif bad == "log_missing":
        queue.unlink()
    else:
        queue.unlink()
        queue.mkdir()
    before = files[1].read_bytes()
    assert invoke(perf, monkeypatch, files) == 2
    assert files[1].read_bytes() == before


def test_unreadable_context_is_an_error(perf, queue, files, monkeypatch):
    original_open = Path.open

    def no_access(path, *args, **kwargs):
        if path == queue:
            raise PermissionError("fixture denies reading scheduler evidence")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_access)
    before = files[1].read_bytes()
    assert invoke(perf, monkeypatch, files) == 2
    assert files[1].read_bytes() == before


@pytest.mark.parametrize("again", [None, 1.02, 1.5])
def test_contention_during_remeasurement_invalidates_entire_run(perf, queue, files, monkeypatch, again):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    set_times(files, a=1.5)
    before = files[1].read_bytes()
    calls = []

    def remeasure(cid, _profile):
        calls.append(cid)
        queue.write_text("1792200001 foreign compute\n")
        return None if again is None else {cid: again}

    monkeypatch.setattr(perf, "remeasure", remeasure)
    assert invoke(perf, monkeypatch, files) == 0
    assert calls == ["a"]
    assert files[1].read_bytes() == before


@pytest.mark.parametrize("lost", ["missing", "replaced"])
def test_evidence_lost_during_remeasurement_is_an_error(perf, queue, files, monkeypatch, lost):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    set_times(files, a=1.5)
    before = files[1].read_bytes()

    def remeasure(cid, _profile):
        if lost == "missing":
            queue.unlink()
        else:
            replacement = queue.with_suffix(".new")
            replacement.write_text("")
            replacement.replace(queue)
        return {cid: 1.0}

    monkeypatch.setattr(perf, "remeasure", remeasure)
    assert invoke(perf, monkeypatch, files) == 2
    assert files[1].read_bytes() == before


def test_contention_immediately_before_history_write_is_not_recorded(perf, queue, files, monkeypatch):
    before = files[1].read_bytes()
    original_dumps = json.dumps

    def mark_during_serialization(*args, **kwargs):
        payload = original_dumps(*args, **kwargs)
        if "indent" in kwargs:
            queue.write_text("1792200002 desktop woke before save\n")
        return payload

    monkeypatch.setattr(perf.json, "dumps", mark_during_serialization)
    assert invoke(perf, monkeypatch, files) == 0
    assert files[1].read_bytes() == before


def test_cleared_remeasurement_does_not_record_either_sample(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    set_times(files, a=1.5)
    monkeypatch.setattr(perf, "remeasure", lambda cid, _profile: {cid: 1.02})
    assert invoke(perf, monkeypatch, files) == 0
    after = json.loads(files[1].read_text())
    assert (after["a"], after["_pending"]) == ([1.0] * 6, ["a"])
    out = capsys.readouterr().out
    assert "confirmation incomplete or did not corroborate" in out
    assert "CONFIRM a 1:" in out
    assert "CONFIRM a 2:" not in out
    assert "earlier timing was contention" not in out


@pytest.mark.parametrize("retries", [[None], [{"a": 1.5}, None], [{"a": 1.5}, {"a": float("nan")}]])
def test_unavailable_remeasurement_cannot_fail(perf, queue, files, monkeypatch, capsys, retries):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    set_times(files, a=1.5)
    attempts = iter(retries)
    monkeypatch.setattr(perf, "remeasure", lambda _cid, _profile: next(attempts))
    assert invoke(perf, monkeypatch, files) == 0
    assert json.loads(files[1].read_text())["a"] == [1.0] * 6
    assert f"CONFIRM a {len(retries)}: unavailable" in capsys.readouterr().out


def test_history_window_stays_bounded(perf, queue, files, monkeypatch):
    seed(perf, files, {"a": [1] * perf.HISTORY})
    assert invoke(perf, monkeypatch, files) == 0
    history = json.loads(files[1].read_text())
    assert len(history["a"]) == perf.HISTORY
    assert len(history["_nightly"]["a"]["nights"]) == perf.HISTORY


def test_env_baseline_and_cli_precedence(perf, queue, files, monkeypatch, tmp_path):
    env_baseline = tmp_path / "staged.json"
    monkeypatch.setenv("FALCATA_PERF_BASELINE", str(env_baseline))
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", "--gpuq-strict", "--results", str(files[0]), "--record"])
    assert perf.main() == 0
    assert json.loads(env_baseline.read_text())["a"] == [1.0]
    before = env_baseline.read_bytes()
    assert invoke(perf, monkeypatch, files) == 0
    assert env_baseline.read_bytes() == before


def test_old_standalone_baseline_path_is_fallback(perf, queue, files, monkeypatch, tmp_path):
    fallback = tmp_path / "old-cache" / "perf_baseline.json"
    monkeypatch.setattr(perf, "DEFAULT_BASELINE", fallback)
    monkeypatch.delenv("FALCATA_PERF_BASELINE", raising=False)
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", "--gpuq-strict", "--results", str(files[0]), "--record"])
    assert perf.main() == 0
    assert json.loads(fallback.read_text())["a"] == [1.0]


def test_no_implicit_standalone_bypass(perf, queue, files, monkeypatch):
    before = files[1].read_bytes()
    monkeypatch.setattr(sys, "argv", ["perf_gate.py", "--results", str(files[0]), "--record"])
    with pytest.raises(SystemExit, match="2"):
        perf.main()
    assert files[1].read_bytes() == before


def set_phases(files, **cells):
    """Write results with explicit phase times: cell=(construct, train, predict)."""
    files[0].write_text(
        json.dumps(
            {
                "results": {
                    cid: {"ok": True, "construct_sec": c, "train_sec": t, "predict_sec": p}
                    for cid, (c, t, p) in cells.items()
                }
            }
        )
    )


def phase_history(**cells):
    """Six clean nights of every series for cell=(construct, train, predict)."""
    history = {}
    for cid, (c, t, p) in cells.items():
        history[cid] = [round(c + t, 4)] * 6
        for phase, seconds in (("construct", c), ("train", t), ("predict", p)):
            history[f"{cid}:{phase}"] = [seconds] * 6
    return history


REFERENCE = {"covtype": (0.1, 0.9, 0.2), "h60": (3.0, 4.0, 0.5)}


def test_unchanged_build_passes_and_records_every_phase(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, phase_history(**REFERENCE))
    set_phases(files, **REFERENCE)
    monkeypatch.setattr(
        perf, "remeasure", lambda _cid, _profile: pytest.fail("an unchanged build needs no re-measurement")
    )
    assert invoke(perf, monkeypatch, files) == 0
    after = json.loads(files[1].read_text())
    assert after["_pending"] == []
    for key, runs in phase_history(**REFERENCE).items():
        assert after[key] == runs + [runs[0]], key
    out = capsys.readouterr().out
    assert "WARN" not in out
    assert "FAIL" not in out
    assert "ok   covtype:construct: 0.1000s vs median 0.1000s (+0.00%, 95% shift band [+0.00%, +0.00%]), n=6" in out


@pytest.mark.parametrize("phase", ["construct", "train", "predict"])
def test_injected_slowdown_in_one_phase_fails_naming_phase_and_cell(perf, queue, files, monkeypatch, capsys, phase):
    # Three times slower in one phase; for construct and predict the total
    # construct+train series stays within the fail threshold, so only the
    # phase's own series can catch it.
    seed(perf, files, phase_history(**REFERENCE))
    slow = dict(zip(("construct", "train", "predict"), REFERENCE["covtype"], strict=True))
    slow[phase] *= 3
    if phase == "construct":
        slow["train"] = 0.75  # total 1.05 against 1.0: a warning at most
    set_phases(files, covtype=tuple(slow.values()), h60=REFERENCE["h60"])
    calls = []

    def remeasure(cid, _profile):
        calls.append(cid)
        return {f"{cid}:{p}": s for p, s in slow.items()} | {cid: round(slow["construct"] + slow["train"], 4)}

    monkeypatch.setattr(perf, "remeasure", remeasure)
    assert invoke(perf, monkeypatch, files) == 0
    assert f"covtype:{phase}" in json.loads(files[1].read_text())["_pending"]
    assert "1st occurrence" in capsys.readouterr().out

    assert invoke(perf, monkeypatch, files) == 1
    out = capsys.readouterr().out
    assert f"FAIL covtype:{phase}: " in out
    assert f"FAIL {phase} regressed on: covtype" in out
    result = canonical_result(out)
    assert result["schema"] == 1
    assert result["state"] == "completed"
    row = next(row for row in result["series"] if row["cell"] == "covtype" and row["phase"] == phase)
    assert row["verdict"] == "fail"
    assert row["primary"]["seconds"] == pytest.approx(slow[phase])
    assert row["reference_count"] == 6
    assert len(row["confirmations"]) == 3
    assert all(attempt["corroborates"] for attempt in row["confirmations"])
    assert all("h60" not in line for line in out.splitlines() if line.startswith("  FAIL"))
    # One cell's re-measurements serve all its regressed series.
    assert calls == ["covtype"] * perf.REMEASURE_TRIES
    after = json.loads(files[1].read_text())
    assert after[f"covtype:{phase}"] == phase_history(**REFERENCE)[f"covtype:{phase}"]


def test_slowdown_that_clears_on_remeasurement_passes(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, phase_history(**REFERENCE), pending=["covtype:construct"])
    set_phases(files, covtype=(0.3, 0.9, 0.2), h60=REFERENCE["h60"])
    monkeypatch.setattr(perf, "remeasure", lambda cid, _profile: {cid: 1.0, f"{cid}:construct": 0.101})
    assert invoke(perf, monkeypatch, files) == 0
    assert "INCONCLUSIVE covtype:construct: confirmation incomplete or did not corroborate" in capsys.readouterr().out
    assert json.loads(files[1].read_text())["covtype:construct"] == [0.1] * 6


def test_cells_without_a_predict_phase_are_judged_on_the_others(perf, queue, files, monkeypatch):
    files[0].write_text(json.dumps({"results": {"h60": {"ok": True, "construct_sec": 3.0, "train_sec": 4.0}}}))
    assert invoke(perf, monkeypatch, files) == 0
    history = json.loads(files[1].read_text())
    assert {key for key in history["_nightly"] if key.startswith("h60")} == {"h60", "h60:construct", "h60:train"}


def test_young_series_report_against_the_history_so_far(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, {"a": [1.0, 1.1, 1.2], "a:construct": [0.1]})
    monkeypatch.setattr(perf, "prediction_band", lambda _: pytest.fail("warm-up must not calculate a band"))
    set_phases(files, a=(0.3, 0.7, 0.2))
    assert invoke(perf, monkeypatch, files) == 0
    out = capsys.readouterr().out
    assert "WARMUP a: 1.0000s (3/6 prior clean nights, provisional median 1.1000s)" in out
    assert "WARMUP a:construct: 0.3000s (1/6 prior clean nights)" in out
    assert "WARMUP a:predict: 0.2000s (0/6 prior clean nights)" in out
    row = next(row for row in canonical_result(out)["series"] if row["phase"] == "predict")
    assert row["verdict"] == "warmup"
    assert row["reference_count"] == 0
    assert row["primary"] == {"seconds": 0.2}


def test_zero_reference_is_not_judged(perf, queue, files, monkeypatch, capsys):
    files[1].write_text(json.dumps({"a": [1.0] * 3, "a:construct": [0] * 3}))
    set_times(files, a=1.0)
    assert invoke(perf, monkeypatch, files) == 0
    assert "SKIP a:construct: too short to judge" in capsys.readouterr().out


@pytest.mark.parametrize(("seconds", "threshold"), [(1.05, "warning"), (1.20, "failure")])
def test_noisy_threshold_crossing_is_inconclusive(perf, queue, files, monkeypatch, capsys, seconds, threshold):
    values = [0.7, 0.9, 1.0, 1.0, 1.1, 1.3]
    seed(perf, files, {"a": values}, pending=["a"])
    set_times(files, a=seconds)
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("noise cannot trigger confirmation"))
    assert invoke(perf, monkeypatch, files) == 0
    out = capsys.readouterr().out
    assert "INCONCLUSIVE a:" in out
    assert "95% shift band [-" in out
    assert f"[{threshold} threshold within noise]" in out
    row = next(row for row in canonical_result(out)["series"] if row["phase"] == perf.TOTAL)
    assert row["verdict"] == "inconclusive"
    assert row["primary"]["shift_low_pct"] < 0 < row["primary"]["shift_high_pct"]
    assert row["confirmations"] == []
    history = json.loads(files[1].read_text())
    assert history["a"] == values
    assert history["_pending"] == []


def test_prediction_band_uses_student_t_and_future_observation_variance(perf):
    values = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    # For these six observations, log mean is log(2)/6 and sample standard
    # deviation is log(2)/sqrt(6). The future-observation factor is sqrt(7/6).
    mean = math.log(2) / 6
    half_width = 2.570581835636314 * math.log(2) * math.sqrt(7) / 6
    assert perf.prediction_band(values) == pytest.approx((mean - half_width, mean + half_width))


def test_undated_history_cannot_fail_or_count_as_warmup(perf, queue, files, monkeypatch, capsys):
    files[1].write_text(json.dumps({"a": [1.0] * 20, "_pending": ["a"]}))
    set_times(files, a=3.0)
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("undated history is never used for confirmation"))
    assert invoke(perf, monkeypatch, files) == 0
    assert "WARMUP a: 3.0000s (0/6 prior clean nights)" in capsys.readouterr().out
    assert json.loads(files[1].read_text())["a"] == [1.0] * 19 + [3.0]


def test_same_window_cannot_confirm_or_add_an_independent_sample(perf, queue, files, monkeypatch):
    set_times(files, a=1.5)
    assert invoke(perf, monkeypatch, files) == 0
    before = files[1].read_bytes()
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("same window cannot confirm"))
    assert invoke(perf, monkeypatch, files, "--nightly-window", FIRST_WINDOW.isoformat()) == 0
    assert files[1].read_bytes() == before


def test_same_window_staged_rerun_preserves_baseline_bytes(perf, queue, files, monkeypatch, capsys):
    files[1].write_text(json.dumps({"_provenance": "staged-epoch"}))
    assert invoke(perf, monkeypatch, files) == 0
    before = files[1].read_bytes()
    capsys.readouterr()
    monkeypatch.setenv("GPUQ_JOB_ID", "1235")
    set_times(files, a=3.0)
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("same window cannot confirm"))
    assert invoke(perf, monkeypatch, files, "--nightly-window", FIRST_WINDOW.isoformat()) == 0
    assert canonical_result(capsys.readouterr().out)["state"] == "already_evaluated"
    assert invoke(perf, monkeypatch, files, "--nightly-window", FIRST_WINDOW.isoformat(), "--recovery-repeat") == 0
    assert files[1].read_bytes() == before


def test_missing_confirmation_preserves_consecutiveness(perf, queue, files, monkeypatch):
    set_times(files, a=1.5)
    assert invoke(perf, monkeypatch, files) == 0
    results = iter([None, {"a": 1.5}, {"a": 1.5}, {"a": 1.5}])
    monkeypatch.setattr(perf, "remeasure", lambda *_: next(results))
    assert invoke(perf, monkeypatch, files) == 0
    assert json.loads(files[1].read_text())["_pending"] == ["a"]
    assert invoke(perf, monkeypatch, files) == 1


def test_provenance_change_resets_the_dated_reference(perf, queue, files, monkeypatch, capsys):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    history = json.loads(files[1].read_text())
    history["_provenance"] = "new-epoch"
    files[1].write_text(json.dumps(history))
    set_times(files, a=1.5)
    monkeypatch.setattr(perf, "remeasure", lambda *_: pytest.fail("previous epoch cannot confirm"))
    assert invoke(perf, monkeypatch, files) == 0
    assert "RESET a: timing provenance changed" in capsys.readouterr().out
    history = json.loads(files[1].read_text())
    assert history["_nightly"]["a"]["nights"] == {FIRST_WINDOW.isoformat(): 1.5}
    assert history["_pending"] == []


@pytest.fixture
def nightly(tmp_path):
    """Run the real shell orchestration with CPU stubs for every GPU command."""
    if os.name != "posix":
        pytest.skip("native nightly shell fixtures require POSIX")
    repo, home, bin_dir = tmp_path / "repo", tmp_path / "home", tmp_path / "bin"
    (repo / "tests/gates").mkdir(parents=True)
    (repo / ".gates-venv/bin").mkdir(parents=True)
    home.mkdir()
    bin_dir.mkdir()
    queue = tmp_path / "contention.log"
    queue.write_text("")
    calls = tmp_path / "calls.jsonl"
    stub = f"""#!{sys.executable}
import json, os, pathlib, subprocess, sys
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps([name, *args]) + "\\n")
if name == "git":
    if args and args[0] == "rev-parse": print("3a17c70f")
    sys.exit(0)
if name != "python": sys.exit(0)
if args and args[0] == "tests/gates/bench_tier.py":
    p = pathlib.Path("bench-count")
    n = int(p.read_text()) + 1 if p.exists() else 1
    p.write_text(str(n))
    pathlib.Path(args[args.index("--out") + 1]).write_text(json.dumps({{"results": {{"a": {{"ok": True, "construct_sec": 0, "train_sec": n}}}}}}))
    if os.environ.get("MARK_CONTENDED"): pathlib.Path(os.environ["GPUQ_CONTENTION_LOG"]).write_text("1 desktop woke\\n")
    if str(n) == os.environ.get("FAIL_BENCH_PASS"): sys.exit(1)
elif args and args[0] == "tests/gates/perf_gate.py":
    sys.exit(subprocess.run([sys.executable, os.environ["REAL_PERF"], *args[1:]]).returncode)
"""
    for path in [bin_dir / "git", bin_dir / "bash", bin_dir / "gpuq", repo / ".gates-venv/bin/python"]:
        path.write_text(stub)
        path.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(home),
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "FALCATA_REPO": str(repo),
        "GPUQ_JOB_ID": "1234",
        # the checks job runs these tests with its own part and run set
        "FALCATA_NIGHTLY_PART": "",
        "FALCATA_NIGHTLY_RUN": "",
        "GPUQ_CONTENTION_LOG": str(queue),
        "CALLS": str(calls),
        "REAL_PERF": str(GATES / "perf_gate.py"),
    }
    for key in ("FALCATA_PERF_BASELINE", "FALCATA_PERF_SEED_RUNS", "FAIL_BENCH_PASS", "MARK_CONTENDED"):
        env.pop(key, None)

    def run(**updates):
        proc = subprocess.run(
            ["/bin/bash", str(GATES / "nightly_local.sh")],
            env={**env, **updates},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        commands = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
        logs = list((home / ".cache/falcata-gates").glob("nightly-*.log"))
        return proc, commands, logs[0].read_text() if logs else ""

    return run, repo, home, queue


@pytest.mark.parametrize("passes", [None, "3"])
def test_nightly_seed_passes_are_explicit_independent_and_scoped(nightly, tmp_path, passes):
    run, repo, home, queue = nightly
    updates = (
        {}
        if passes is None
        else {"FALCATA_PERF_SEED_RUNS": passes, "FALCATA_PERF_BASELINE": str(tmp_path / "staged.json")}
    )
    proc, calls, log = run(**updates)
    n = int(passes or "1")
    assert proc.returncode == 0, log + proc.stderr
    scripts = [x[1] for x in calls if x[0] == "python"]
    assert scripts.count("tests/gates/bench_tier.py") == scripts.count("tests/gates/perf_gate.py") == n
    assert scripts.count("tests/gates/lattice.py") == scripts.count("tests/gates/canonical.py") - 1 == 1
    assert "tests/gates/gpu_guard.py" not in scripts
    perf_calls = [x for x in calls if len(x) > 1 and x[1] == "tests/gates/perf_gate.py"]
    assert all(
        "--gpuq-strict" in x and x[x.index("--warn-pct") + 1] == "4" and x[x.index("--fail-pct") + 1] == "8"
        for x in perf_calls
    )
    baseline = tmp_path / "staged.json" if passes else home / ".cache/falcata-gates/bench_baseline.json"
    history = json.loads(baseline.read_text())
    assert history["a"] == list(range(1, n + 1))
    assert list(history["_nightly"]["a"]["nights"].values()) == [1]
    assert ["--recovery-repeat" in args for args in perf_calls] == [False] + [True] * (n - 1)
    assert "policy=strict-gpuq job=1234" in log
    assert f"seed_runs={n}" in log
    assert "perf_gate_schema=1" in log
    assert canonical_result(log)["state"] == "completed"
    assert str(baseline) in log


@pytest.mark.parametrize(
    "updates",
    [
        {"GPUQ_JOB_ID": ""},
        {"GPUQ_CONTENTION_LOG": ""},
        {"FALCATA_PERF_SEED_RUNS": "0"},
        {"FALCATA_PERF_SEED_RUNS": "4"},
    ],
)
def test_nightly_invalid_context_or_seed_count_aborts_before_build(nightly, updates):
    run, repo, home, queue = nightly
    proc, calls, log = run(**updates)
    assert proc.returncode == 1
    assert "ABORT" in log
    assert not any(x[0] in ("python", "bash") for x in calls)


def test_nightly_failed_bench_does_not_consume_stale_results(nightly):
    run, repo, home, queue = nightly
    proc, calls, log = run(FALCATA_PERF_SEED_RUNS="2", FAIL_BENCH_PASS="1")
    assert proc.returncode == 1
    assert "FAIL: bench tier" in log
    assert sum(len(x) > 1 and x[1] == "tests/gates/perf_gate.py" for x in calls) == 1
    assert json.loads((home / ".cache/falcata-gates/bench_baseline.json").read_text())["a"] == [2]


def test_nightly_scheduler_contention_never_seeds_history(nightly):
    run, repo, home, queue = nightly
    proc, calls, log = run(MARK_CONTENDED="1")
    assert proc.returncode == 0, log  # Parent still must reject publication after daemon completion.
    assert not (home / ".cache/falcata-gates/bench_baseline.json").exists()
    assert "timing history and pending unchanged" in log


def test_unresolved_remeasurement_never_updates_history(perf, queue, files, monkeypatch):
    seed(perf, files, {"a": [1.0] * 6}, pending=["a"])
    set_times(files, a=1.5)
    before = files[1].read_bytes()

    def stalled(_cid, _profile):
        raise perf.UnresolvedCUDATimeout("CUDA timeout")

    monkeypatch.setattr(perf, "remeasure", stalled)
    assert invoke(perf, monkeypatch, files) == 125
    assert files[1].read_bytes() == before


WINDOW = (1000, 1090)
GPU = "GPU in use by pid 7 (1200 MiB)"


@pytest.mark.parametrize(
    ("text", "looks", "expected"),
    [
        (f"800 {GPU}\n850 quiet again\n", (), False),  # ended before
        (f"800 {GPU}\n", (), True),  # no end in the log: still going on
        (f"800 {GPU}\n", (1000,), False),  # no end, but our own look found the card free
        (f"800 {GPU}\n", (1200,), True),  # a later look says nothing about the window
        ("800 desktop awake\n", (1000,), True),  # a look at the card cannot end this
        (f"995 {GPU}\n", (1000,), True),  # inside the margin
        (f"900 {GPU}\n1050 quiet again\n", (), True),  # began before, lasted into it
        (f"1040 {GPU}\n1045 quiet again\n", (1000,), True),  # during
        (f"1105 {GPU}\n", (), False),  # after
        (f"1100 {GPU}\n", (), True),  # within the margin after
        ("500 quiet again\n", (), False),
        ("garbage\n", (1000,), True),
        ("", (), False),
    ],
)
def test_only_a_disturbance_touching_the_timed_part_counts(perf, text, looks, expected):
    assert perf.disturbed(text, *WINDOW, looks) is expected


def timed_results(files, start):
    document = json.loads(files[0].read_text())
    document["timing"] = {"start": start, "end": start + 90, "quiet_at_start": False}
    files[0].write_text(json.dumps(document))


@pytest.mark.parametrize("second_disturbed", [False, True])
def test_disturbed_bench_pass_is_measured_once_more(perf, queue, files, monkeypatch, second_disturbed, capsys):
    timed_results(files, 1000)
    queue.write_text(f"1040 {GPU}\n1050 quiet again\n")
    monkeypatch.setenv("FALCATA_JOB_DEADLINE_UNIX", str(time.time() + 3600))
    runs = []

    class Bench:
        returncode = 0

        def __init__(self, argv):
            runs.append(argv)

        def communicate(self, timeout=None):
            timed_results(files, 1020 if second_disturbed else 2000)

    monkeypatch.setattr(perf.subprocess, "Popen", Bench)
    seeded = files[1].read_bytes()
    args = argparse.Namespace(
        results=str(files[0]),
        baseline_file=str(files[1]),
        nightly_window="2026-12-25",
        record=True,
        recovery_repeat=False,
        warn_pct=4.0,
        fail_pct=8.0,
    )
    assert perf.evaluate(args, perf.StrictGPUQ()) == 0
    assert len(runs) == 1
    assert (files[1].read_bytes() == seeded) is second_disturbed
    assert perf.DISCARDED_MARKER in capsys.readouterr().out


@pytest.mark.parametrize(
    ("memory", "cgroup", "cmdline", "free"),
    [
        ("1200 MiB", "other", "python train.py", False),
        ("1023 MiB", "other", "python train.py", True),
        ("1200 MiB", "own", "python bench_tier.py", True),
        ("1200 MiB", "other", "chrome --type=gpu-process", True),
        ("N/A", "other", "python train.py", False),
    ],
)
def test_quiet_look_reports_only_a_relevant_foreign_holder(perf, tmp_path, monkeypatch, memory, cgroup, cmdline, free):
    for pid, group in (("self", "own"), ("7", cgroup)):
        (tmp_path / "proc" / pid).mkdir(parents=True)
        (tmp_path / "proc" / pid / "cgroup").write_text(group)
    (tmp_path / "proc" / "7" / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode())
    xml = f"<log><process_info><pid>7</pid><used_memory>{memory}</used_memory></process_info></log>"
    monkeypatch.setattr(perf.subprocess, "run", lambda args, **_: subprocess.CompletedProcess(args, 0, xml, ""))
    monkeypatch.setattr(perf, "Path", lambda path: tmp_path / str(path).lstrip("/"))
    assert perf.quiet_look() is free


def test_quiet_look_without_nvidia_smi_is_not_free(perf, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(perf.subprocess, "run", missing)
    assert perf.quiet_look() is False


@pytest.mark.parametrize(("deadline_in", "repeated_by"), [(None, None), (500, None), (3600, "1234")])
def test_bench_pass_is_not_repeated_without_time_or_twice_in_a_job(
    perf, queue, tmp_path, monkeypatch, deadline_in, repeated_by
):
    marker = tmp_path / "baseline.json.repeated"
    if repeated_by:
        marker.write_text(repeated_by)
    if deadline_in is None:
        monkeypatch.delenv("FALCATA_JOB_DEADLINE_UNIX", raising=False)
    else:
        monkeypatch.setenv("FALCATA_JOB_DEADLINE_UNIX", str(time.time() + deadline_in))
    runs = []
    monkeypatch.setattr(perf.subprocess, "Popen", lambda *args, **kwargs: runs.append(args))
    assert perf.repeat_bench_tier(perf.StrictGPUQ(), marker, tmp_path / "results.json") is False
    assert runs == []


def test_each_confirmation_run_is_its_own_timed_window(perf, queue, monkeypatch):
    checked = perf.StrictGPUQ()
    checked.timed(1000, 1090, False)
    clock = iter([2000.0, 2060.0])
    monkeypatch.setattr(perf.time, "time", lambda: next(clock, 3000.0))
    monkeypatch.setattr(perf, "quiet_look", lambda: True)

    def remeasure(cell, _profile):
        queue.write_text("2030 GPU in use by pid 7 (1200 MiB)\n")
        return {cell: 1.5}

    monkeypatch.setattr(perf, "remeasure", remeasure)
    row = {"cell": "a", "confirmations": []}
    assert perf.confirm(checked, [], None, "a", row, 1.0, (0.0, 0.0), 8.0) is None
    assert checked.windows == [(1000, 1090), (2000.0, 2060.0)]
    assert checked.looks == [2000.0]


@pytest.mark.parametrize("quiet", [False, True])
def test_a_holder_the_log_never_named_is_reported(perf, queue, files, monkeypatch, capsys, quiet):
    document = json.loads(files[0].read_text())
    document["timing"] = {"start": 1000, "end": 1090, "quiet_at_start": quiet}
    files[0].write_text(json.dumps(document))
    assert invoke(perf, monkeypatch, files) == 0
    assert ("not seen free before timing" in capsys.readouterr().out) is not quiet

"""The benchmark report must refuse to compare systems that were run under different rules."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "fair_comparison.py"
_SPEC = importlib.util.spec_from_file_location("falcata_benchmark_fair_comparison", _PATH)
fair = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fair)


def _record(arm, dataset, score, *, split_seed=0, versions=None, **rules):
    rules = {"metric": "pr_auc", "time_limit_s": 240, "threads": 24, "gpus_available": 1, **rules}
    return {
        "arm": arm,
        "dataset": dataset,
        "split_seed": split_seed,
        "metrics": {"pr_auc": score, "logloss": score},
        "protocol": fair.protocol(versions=versions or {arm: "1.0"}, **rules),
    }


@pytest.mark.parametrize(
    ("rule", "value"), [("metric", "logloss"), ("time_limit_s", 120), ("threads", 8), ("gpus_available", 0)]
)
def test_runs_under_different_rules_are_refused(rule, value):
    records = [_record("falcata", "d", 0.6), _record("other", "d", 0.5, **{rule: value})]
    with pytest.raises(ValueError, match=f"{rule} differs"):
        fair.summarize(records, "other")


def test_missing_protocol_and_unmatched_cells_are_refused():
    ours = _record("falcata", "d", 0.6)
    theirs = _record("other", "d", 0.5)
    with pytest.raises(ValueError, match="same datasets and splits"):
        fair.check_same_rules([ours, _record("other", "d", 0.5, split_seed=1)])
    with pytest.raises(ValueError, match="different versions"):
        fair.check_same_rules([ours, theirs, _record("other", "e", 0.5, versions={"other": "2.0"})])
    del theirs["protocol"]
    with pytest.raises(ValueError, match="no recorded protocol"):
        fair.check_same_rules([ours, theirs])


def test_protocol_requires_a_known_metric_and_a_version():
    rules = {"time_limit_s": 240, "threads": 24, "gpus_available": 1}
    with pytest.raises(ValueError, match="metric must be one of"):
        fair.protocol(metric="accuracy", versions={"x": "1"}, **rules)
    with pytest.raises(ValueError, match="version"):
        fair.protocol(metric="pr_auc", versions={}, **rules)


@pytest.mark.parametrize(("metric", "sign"), [("pr_auc", 1), ("logloss", -1)])
def test_improvement_is_positive_when_better_and_splits_are_not_extra_datasets(metric, sign):
    records = []
    for i in range(6):
        for seed in range(3):
            records.append(_record("falcata", f"d{i}", 0.5 + sign * 0.1, split_seed=seed, metric=metric))
            records.append(_record("other", f"d{i}", 0.5, split_seed=seed, metric=metric))
    res = fair.summarize(records, "other")
    ours = res["arms"]["falcata"]
    assert res["n_datasets"] == 6
    assert ours["improvement"] == pytest.approx(0.1)
    assert (ours["wins"], ours["losses"], ours["clear"]) == (6, 0, True)
    assert not res["arms"]["other"]["clear"]


def test_a_mixed_result_is_not_called_clear():
    gains = [0.02, -0.02, 0.01, -0.01, 0.015, -0.014]
    records = [_record("falcata", f"d{i}", 0.5 + g) for i, g in enumerate(gains)]
    records += [_record("other", f"d{i}", 0.5) for i in range(len(gains))]
    assert not fair.summarize(records, "other")["arms"]["falcata"]["clear"]


@pytest.mark.parametrize("error", ["ImportError", "RayTaskError(AttributeError)", "NoGPUError"])
def test_a_system_with_broken_models_is_refused(error):
    slow = [
        {"model": "CatBoost", "exc_type": "TimeLimitExceeded"},
        {"model": "XGBoost", "exc_type": "RayTaskError(NotEnoughMemoryError)"},
    ]
    assert fair.check_no_broken_models(slow) == ["CatBoost: TimeLimitExceeded", "XGBoost: NotEnoughMemoryError"]
    with pytest.raises(RuntimeError, match="TabICL"):
        fair.check_no_broken_models([*slow, {"model": "TabICL", "exc_type": error}])

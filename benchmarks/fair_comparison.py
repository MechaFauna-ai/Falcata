"""Rules every "Falcata vs another AutoML system" benchmark must follow, enforced in code.

Why this exists: the first 1.5 imbalanced-AutoML table ranked systems by PR-AUC while Falcata selected its models on
PR-AUC and AutoGluon and FLAML selected theirs on log loss. The time limits differed too, and no versions were
recorded. Nothing stopped those runs from being put in one table, so this module does:

- ``METRICS`` names each contest metric once and maps it to every system's own option, so all systems optimise the
  metric they are ranked by;
- ``protocol`` records the rules a run was made under;
- ``check_same_rules`` refuses to compare runs whose rules differ;
- ``summarize`` reports wins and a bootstrap interval over datasets, never just a mean.

See "Comparing against other AutoML systems" in ``benchmarks/README.md``.
"""

from importlib import metadata
from typing import Any, Dict, Iterable, List, NamedTuple, Tuple

import numpy as np


class Metric(NamedTuple):
    """One contest metric and how each system is told to optimise it."""

    result_key: str
    higher_is_better: bool
    falcata_selector: str
    autogluon: str
    flaml: str


METRICS: Dict[str, Metric] = {
    "pr_auc": Metric("pr_auc", True, "pr_auc_blend", "average_precision", "ap"),
    "logloss": Metric("logloss", False, "nn_logistic", "log_loss", "log_loss"),
}

#: rules that must be identical for every system in one table
SHARED_RULES = ("metric", "time_limit_s", "threads", "gpus_available")


def package_versions(names: Iterable[str]) -> Dict[str, str]:
    """Versions of the installed packages among ``names``."""
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def protocol(
    *, metric: str, time_limit_s: float, threads: int, gpus_available: int, versions: Dict[str, str]
) -> Dict[str, Any]:
    """Describe the rules of one run; store the result in its record under ``"protocol"``."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}, got {metric!r}")
    if not versions:
        raise ValueError("record the version of the system under test")
    return {
        "metric": metric,
        "time_limit_s": float(time_limit_s),
        "threads": int(threads),
        "gpus_available": int(gpus_available),
        "versions": dict(versions),
    }


# Reasons an AutoML system may drop a model that are part of the contest: its budget, or a model that does not fit the data
_FAIR_DROPS = {
    "ConstraintViolationError",
    "InsufficientTime",
    "MemoryError",
    "NoStackFeatures",
    "NoValidFeatures",
    "NotEnoughCudaMemoryError",
    "NotEnoughMemoryError",
    "NotValidStacker",
    "OutOfMemoryError",
    "TimeLimitExceeded",
}


def check_no_broken_models(failures: List[Dict[str, Any]]) -> List[str]:
    """Return ``model: error`` for each model a system dropped, and refuse a system whose installation is broken.

    AutoML systems skip a model that crashes (missing package, version clash, no GPU) and carry on, so the run looks fine
    but is handicapped. Models dropped for time, memory or unsuitable data are only recorded.
    """
    dropped = []
    broken = []
    for f in failures:
        error = str(f["exc_type"])
        # a crash inside a Ray worker arrives as "RayTaskError(TheRealError)"
        cause = error.removeprefix("RayTaskError(").removesuffix(")")
        dropped.append(f"{f['model']}: {cause}")
        if cause not in _FAIR_DROPS:
            broken.append(dropped[-1])
    if broken:
        raise RuntimeError(f"broken installation, models crashed and were skipped: {', '.join(broken)}")
    return dropped


def check_same_rules(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the shared rules of ``records``, or raise ``ValueError`` if they cannot share a table."""
    if not records:
        raise ValueError("no records to compare")
    for r in records:
        if "protocol" not in r:
            raise ValueError(f"{r.get('dataset')}/{r.get('arm')} has no recorded protocol; rerun it")
    for key in SHARED_RULES:
        seen: Dict[Any, str] = {}
        for r in records:
            seen.setdefault(r["protocol"][key], r["arm"])
        if len(seen) > 1:
            detail = ", ".join(f"{arm}={value!r}" for value, arm in seen.items())
            raise ValueError(f"these runs cannot share a table: {key} differs ({detail})")
    cells: Dict[str, set] = {}
    versions: Dict[str, Any] = {}
    for r in records:
        cells.setdefault(r["arm"], set()).add((r["dataset"], r["split_seed"]))
        if versions.setdefault(r["arm"], r["protocol"]["versions"]) != r["protocol"]["versions"]:
            raise ValueError(f"{r['arm']} mixes runs from different versions")
    first_arm = next(iter(cells))
    for arm, have in cells.items():
        if have != cells[first_arm]:
            raise ValueError(f"{arm} and {first_arm} did not run on the same datasets and splits")
    return {key: records[0]["protocol"][key] for key in SHARED_RULES}


def _by_dataset(records: List[Dict[str, Any]], key: str) -> Dict[Tuple[str, str], float]:
    values: Dict[Tuple[str, str], List[float]] = {}
    for r in records:
        values.setdefault((r["arm"], r["dataset"]), []).append(float(r["metrics"][key]))
    return {k: float(np.mean(v)) for k, v in values.items()}


def summarize(records: List[Dict[str, Any]], baseline: str, *, n_boot: int = 10_000, seed: int = 0) -> Dict[str, Any]:
    """Compare every arm with ``baseline``: wins, mean improvement and a 95% bootstrap interval over datasets.

    Splits of one dataset are averaged first: they are repeats, not extra datasets. ``improvement`` is signed so that
    positive always means better than ``baseline``. ``clear`` is true only when the interval excludes zero; without it,
    do not write that one system beats the other.
    """
    rules = check_same_rules(records)
    metric = METRICS[rules["metric"]]
    values = _by_dataset(records, metric.result_key)
    datasets = sorted({d for _, d in values})
    arms = sorted({a for a, _ in values})
    if baseline not in arms:
        raise ValueError(f"baseline {baseline!r} is not among {arms}")
    sign = 1.0 if metric.higher_is_better else -1.0
    draws = np.random.default_rng(seed).integers(0, len(datasets), size=(n_boot, len(datasets)))
    rows = {}
    for arm in arms:
        diff = np.array([sign * (values[arm, d] - values[baseline, d]) for d in datasets])
        lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        rows[arm] = {
            "mean": float(np.mean([values[arm, d] for d in datasets])),
            "improvement": float(diff.mean()),
            "ci95": (float(lo), float(hi)),
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "clear": bool(lo > 0 or hi < 0),
        }
    return {"rules": rules, "baseline": baseline, "n_datasets": len(datasets), "arms": rows}

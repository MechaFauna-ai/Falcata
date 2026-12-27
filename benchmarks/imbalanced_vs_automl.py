#!/usr/bin/env python3
"""Imbalanced binary classification: Falcata DiverseEnsemble vs AutoGluon and FLAML.

One process runs one (dataset, arm) pair and writes ``<out>/results/<dataset>.<arm>.json`` plus the test-set
probabilities ``<out>/preds/<dataset>.<arm>.npz`` (for paired bootstrap confidence intervals). Submit one job
per pair (e.g. through a GPU queue) so arms never share the machine::

    python benchmarks/imbalanced_vs_automl.py --list
    python benchmarks/imbalanced_vs_automl.py --dataset fraud --arm de_fast_auto --out /path/to/out

Every system in a contest gets the same ``--metric``, ``--time-limit``, threads and GPU; see ``fair_comparison.py``,
which holds the rules and refuses to tabulate runs that broke them. Build the table with::

    python benchmarks/imbalanced_vs_automl.py --report --metric pr_auc --group held_out --out /path/to/out

Datasets (``--group``), all read from a local dataset store (``--data-root``):

- ``dev``: ten tables (four gbm-bench caches, six OpenML) that Falcata 1.5's presets were tuned on. Good for finding
  regressions; a win here is not evidence of being better than another system.
- ``held_out``: tables from imbalanced-learn's Zenodo benchmark (https://zenodo.org/record/61452) with at least 4,000
  rows and 100 positives that are in neither ``dev`` nor TabArena. Never tune on these.

Each run uses a stratified 80/20 split drawn with ``--split-seed``. The positive class is always the minority class.

Arms:

- ``single_gbdt``: one 5-fold CV GPU GBDT, no imbalance handling. A reference point, not a contestant: it always
  early-stops on log loss and ignores the time limit.
- ``de_{fast,standard,max}_{off,auto}``: ``DiverseEnsemble`` presets with ``imbalance=False`` or ``"auto"`` (the
  default), otherwise with default settings.
- ``autogluon_{medium,best,extreme}`` and ``flaml``, otherwise with default settings.
"""

import argparse
import gc
import json
import os
import pickle
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fair_comparison import METRICS, Metric, check_no_broken_models, package_versions, protocol, summarize
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

THREADS = 24
SEED = 42

# name -> (source, locator, target column)
DATASETS: dict[str, tuple[str, str, str]] = {
    "fraud": ("cache", "gbm-bench/cache/fraud", ""),
    "baf": ("cache", "gbm-bench/cache/baf", ""),
    "porto-seguro": ("cache", "gbm-bench/cache/porto-seguro", ""),
    "home-credit": ("cache", "gbm-bench/cache/home-credit", ""),
    "bank-marketing": ("openml", "openml-imbalanced/dataset_1461.pq", "Class"),
    "mammography": ("openml", "openml-imbalanced/dataset_310.pq", "class"),
    "APSFailure": ("openml", "openml-imbalanced/dataset_41138.pq", "class"),
    "kick": ("openml", "openml-imbalanced/dataset_41162.pq", "IsBadBuy"),
    "amazon-employee": ("openml", "openml-imbalanced/dataset_4135.pq", "target"),
    "kddcup09-appetency": ("openml", "openml-imbalanced/dataset_1111.pq", "APPETENCY"),
}
DEV = tuple(DATASETS)
# name -> file number in the archive (its README.rst lists them)
ZENODO_IDS = {
    "optical_digits": 2,
    "satimage": 3,
    "pen_digits": 4,
    "abalone": 5,
    "isolet": 9,
    "letter_img": 21,
    "webpage": 23,
    "protein_homo": 26,
}
HELD_OUT = tuple(ZENODO_IDS)
DATASETS.update({name: ("zenodo", f"imbalanced-learn-zenodo/x{i}data.npz", "") for name, i in ZENODO_IDS.items()})
GROUPS = {"dev": DEV, "held_out": HELD_OUT}

ARMS: list[str] = [
    "single_gbdt",
    "de_fast_off",
    "de_fast_auto",
    "de_standard_off",
    "de_standard_auto",
    "de_max_off",
    "de_max_auto",
    "autogluon_medium",
    "autogluon_best",
    "autogluon_extreme",
    "flaml",
]


# ----------------------------------------------------------------------------------------------- data


def _minority_positive(y_raw: np.ndarray) -> np.ndarray:
    values, counts = np.unique(y_raw, return_counts=True)
    if len(values) != 2:
        raise ValueError(f"expected a binary target, got {len(values)} classes")
    return (y_raw == values[int(np.argmin(counts))]).astype(np.float32)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            out[col] = s
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_bool_dtype(s):
            out[col] = s.astype("category")
        else:
            out[col] = pd.to_numeric(s, errors="coerce").astype(np.float32)
    # constant columns carry no signal and trip some AutoML preprocessors
    keep = [c for c in out.columns if out[c].nunique(dropna=True) > 1]
    return out[keep]


def load(name: str, root: Path, split_seed: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    source, loc, target = DATASETS[name]
    if source == "cache":
        d = root / loc
        x = np.concatenate([np.load(d / "X_train.npy"), np.load(d / "X_test.npy")])
        y = _minority_positive(np.concatenate([np.load(d / "y_train.npy"), np.load(d / "y_test.npy")]).ravel())
        X = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    elif source == "zenodo":
        with np.load(root / loc) as f:
            x, y = f["data"].astype(np.float32), _minority_positive(f["label"].ravel())
        X = _clean_frame(pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])]))
    else:
        df = pd.read_parquet(root / loc)
        y = _minority_positive(df[target].astype(str).to_numpy())
        X = _clean_frame(df.drop(columns=[target]))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=split_seed)
    return X_tr.reset_index(drop=True), X_te.reset_index(drop=True), y_tr, y_te


def to_f32(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy(dtype=np.float32)
            cols.append(np.where(codes < 0, np.nan, codes).astype(np.float32))
        else:
            cols.append(s.to_numpy(dtype=np.float32))
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


# ------------------------------------------------------------------------------------------- metrics


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "logloss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_pred": float(np.mean(p)),
    }


def bench_ms(fn: Callable[[], Any], *, min_repeats: int = 5, max_repeats: int = 30, target_s: float = 0.1) -> float:
    """p25 wall latency in ms after one warm-up call."""
    fn()
    times: list[float] = []
    t_start = time.perf_counter()
    for i in range(max_repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
        if i + 1 >= min_repeats and time.perf_counter() - t_start >= target_s:
            break
    times.sort()
    return float(times[len(times) // 4])


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# ---------------------------------------------------------------------------------------------- arms

SINGLE_PARAMS = {
    "boosting": "gbdt",
    "max_depth": 6,
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.75,
    "min_data_in_leaf": 20,
    "lambda_l2": 1.0,
}


def run_falcata(
    arm: str,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    metric: Metric,
    time_limit: float,
) -> dict[str, Any]:
    import falcata as flc

    if arm == "single_gbdt":
        cfg: dict[str, Any] = {
            "specs": [flc.ModelSpec(name="gbdt_balanced", params=dict(SINGLE_PARAMS))],
            "num_boost_round": 2500,
            "early_stopping_rounds": 75,
            "selector": "best",
            "include_oblique": False,
            "imbalance": False,
        }
    else:
        _, preset, mode = arm.split("_")
        cfg = {
            "preset": preset,
            "selector": metric.falcata_selector,
            "time_limit": time_limit,
            "imbalance": "auto" if mode == "auto" else False,
        }
    t0 = time.perf_counter()
    ens = flc.DiverseEnsemble(
        task="binary", device_type="cuda", nfold=5, batch_mode="all_at_once", seed=SEED, **cfg
    ).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    if arm.startswith("de_max"):  # may select neural members, which cannot be merged into one Booster
        t0 = time.perf_counter()
        p = np.asarray(ens.predict(X_te), dtype=np.float64)
        return {
            "fit_s": fit_s,
            "latency": {"full_ms": (time.perf_counter() - t0) * 1000.0},
            "metrics": metrics(y_te, p),
            "pred": p,
        }

    X_te_f32 = to_f32(X_te)
    bst = ens.to_booster()
    p = np.asarray(bst.predict(X_te, device="cpu", num_threads=THREADS), dtype=np.float64)
    x1 = np.ascontiguousarray(X_te_f32[:1])
    lat = {
        "n1_cpu1_ms": bench_ms(lambda: bst.predict(x1, device="cpu", num_threads=1)),
        "full_cpu24_ms": bench_ms(lambda: bst.predict(X_te_f32, device="cpu", num_threads=THREADS), min_repeats=3),
    }
    if not bst.is_composite:  # a merge of different tree types predicts on the CPU only
        lat["full_cuda_ms"] = bench_ms(lambda: bst.predict(X_te_f32, device="cuda"), min_repeats=3)
    t_c = time.perf_counter()
    cal = np.ascontiguousarray(to_f32(X_tr.iloc[: min(4096, len(X_tr))]))
    dyn = bst.compress("dynamic", X_sample=cal, device="auto", target_threads=THREADS)
    compress_s = time.perf_counter() - t_c
    p_dyn = np.asarray(dyn.predict(X_te_f32, device="cpu", num_threads=THREADS), dtype=np.float64)
    lat.update(
        {
            "dyn_n1_ms": bench_ms(lambda: dyn.predict(x1, device="auto", num_threads=1)),
            "dyn_full_auto_ms": bench_ms(
                lambda: dyn.predict(X_te_f32, device="auto", num_threads=THREADS), min_repeats=3
            ),
        }
    )
    tmp = Path(tempfile.mkdtemp(prefix="flc_imb_", dir=os.environ.get("TMPDIR")))
    try:
        bst.save_model(str(tmp / "model.txt"))
        dyn.save(tmp / "model.flcd")
        sizes = {
            "booster_txt_bytes": (tmp / "model.txt").stat().st_size,
            "dynamic_bytes": dir_bytes(tmp) - (tmp / "model.txt").stat().st_size,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    fams = ens.selected_summary()
    return {
        "fit_s": fit_s,
        "train_timings": {k: float(v) for k, v in ens.timings_.items()},
        "compress_s": compress_s,
        "metrics": metrics(y_te, p),
        "dynamic_max_abs_diff": float(np.max(np.abs(p_dyn - p))),
        "latency": lat,
        "sizes": sizes,
        "minority_rate": ens.minority_rate_,
        "imbalance_applied": bool(ens.imbalance_applied_),
        "tomek_rows_removed": int(getattr(ens, "tomek_rows_removed_", 0) or 0),
        "num_families": len(ens.specs_),
        "selected_families": [
            {k: r.get(k) for k in ("name", "weight", "imbalance", "trees", "oof_metric") if k in r} for r in fams
        ],
        "total_trees": int(ens.total_trees_trained_),
        "selected_trees": int(ens.selected_trees_),
        "pred": p,
    }


def run_autogluon(
    arm: str,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    metric: Metric,
    time_limit: float,
    out: Path,
) -> dict[str, Any]:
    from autogluon.tabular import TabularPredictor

    preset = {"medium": "medium_quality", "best": "best_quality", "extreme": "extreme_quality"}[arm.split("_")[1]]
    tr = X_tr.copy()
    tr["__target__"] = y_tr.astype(np.int32)
    work = Path(tempfile.mkdtemp(prefix=f"ag_{arm}_", dir=out))
    try:
        t0 = time.perf_counter()
        pred = TabularPredictor(
            label="__target__", problem_type="binary", eval_metric=metric.autogluon, path=str(work), verbosity=0
        ).fit(train_data=tr, presets=preset, time_limit=time_limit, num_cpus=THREADS, num_gpus=1)
        fit_s = time.perf_counter() - t0
        models_failed = check_no_broken_models(pred.model_failures().to_dict("records"))

        def f(df: pd.DataFrame) -> np.ndarray:
            return np.asarray(pred.predict_proba(df, as_multiclass=False), dtype=np.float64)

        p = f(X_te)
        lat = {
            "n1_ms": bench_ms(lambda: f(X_te.iloc[:1]), min_repeats=3, max_repeats=10),
            "full_ms": bench_ms(lambda: f(X_te), min_repeats=2, max_repeats=5),
        }
        return {
            "fit_s": fit_s,
            "metrics": metrics(y_te, p),
            "latency": lat,
            "sizes": {"disk_bytes": dir_bytes(work)},
            "best_model": str(pred.model_best),
            "models_trained": len(pred.model_names()),
            "models_failed": models_failed,
            "pred": p,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_flaml(
    X_tr: pd.DataFrame, X_te: pd.DataFrame, y_tr: np.ndarray, y_te: np.ndarray, metric: Metric, time_limit: float
) -> dict[str, Any]:
    from flaml import AutoML

    am = AutoML()
    t0 = time.perf_counter()
    am.fit(
        X_train=X_tr,
        y_train=y_tr.astype(np.int32),
        task="classification",
        metric=metric.flaml,
        time_budget=time_limit,
        estimator_list=["lgbm", "xgboost", "catboost", "rf", "extra_tree"],
        n_jobs=THREADS,
        seed=SEED,
        verbose=0,
    )
    fit_s = time.perf_counter() - t0

    def f(df: pd.DataFrame) -> np.ndarray:
        return np.asarray(am.predict_proba(df)[:, 1], dtype=np.float64)

    p = f(X_te)
    return {
        "fit_s": fit_s,
        "metrics": metrics(y_te, p),
        "latency": {
            "n1_ms": bench_ms(lambda: f(X_te.iloc[:1]), min_repeats=3, max_repeats=15),
            "full_ms": bench_ms(lambda: f(X_te), min_repeats=3, max_repeats=10),
        },
        "sizes": {"pickle_bytes": len(pickle.dumps(am.model))},
        "best_estimator": str(am.best_estimator),
        "pred": p,
    }


def report(out: Path, metric: str, group: str, baseline: str, arms: list[str]) -> None:
    """Print one contest as a table; raises if the runs were not made under the same rules."""
    records = [json.loads(p.read_text()) for p in sorted((out / "results").glob(f"*.{metric}.s*.json"))]
    records = [r for r in records if r["dataset"] in GROUPS[group] and (not arms or r["arm"] in arms)]
    res = summarize(records, baseline)
    seeds = sorted({r["split_seed"] for r in records})
    print(f"{group}: {res['n_datasets']} datasets, split seeds {seeds}, rules {res['rules']}")
    print(f"\n| system | mean {metric} | better by vs {baseline} (95% interval) | wins/losses | clear? | mean fit |")
    print("|---|---:|---:|---:|---|---:|")
    for arm, a in sorted(res["arms"].items(), key=lambda kv: -kv[1]["improvement"]):
        fit = np.mean([r["fit_s"] for r in records if r["arm"] == arm])
        lo, hi = a["ci95"]
        print(
            f"| {arm} | {a['mean']:.4f} | {a['improvement']:+.4f} ({lo:+.4f} to {hi:+.4f}) | "
            f"{a['wins']}/{a['losses']} | {'yes' if a['clear'] else 'no'} | {fit:.0f} s |"
        )
    print()
    for arm in sorted(res["arms"]):
        print(arm, next(r["protocol"]["versions"] for r in records if r["arm"] == arm))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--out", type=Path, default=Path("imbalanced_vs_automl_out"))
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATASET_STORE", "/mnt/drive2/datasets")))
    ap.add_argument("--metric", choices=sorted(METRICS), help="what every system optimises and is ranked by")
    ap.add_argument("--time-limit", type=float, default=240.0, help="seconds per fit, the same for every system")
    ap.add_argument("--system-version", default="", help="commit or build id, for a build pip does not know about")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="print the table for --metric and --group, then exit")
    ap.add_argument("--group", choices=sorted(GROUPS), default="held_out")
    ap.add_argument("--baseline", default="single_gbdt", help="arm the report compares against")
    ap.add_argument("--arms", nargs="*", default=[], choices=ARMS, help="limit the report to these arms")
    ap.add_argument("--list", action="store_true", help="print datasets and arms, then exit")
    a = ap.parse_args()
    if a.list:
        for group, names in GROUPS.items():
            print(f"{group}:", " ".join(names))
        print("arms:", " ".join(ARMS))
        return
    if not a.metric:
        ap.error("--metric is required")
    if a.report:
        report(a.out, a.metric, a.group, a.baseline, a.arms)
        return
    if not a.dataset or not a.arm:
        ap.error("--dataset and --arm are required")
    (a.out / "results").mkdir(parents=True, exist_ok=True)
    (a.out / "preds").mkdir(parents=True, exist_ok=True)

    metric = METRICS[a.metric]
    X_tr, X_te, y_tr, y_te = load(a.dataset, a.data_root, a.split_seed)
    gc.collect()
    rec: dict[str, Any] = {
        "dataset": a.dataset,
        "arm": a.arm,
        "split_seed": a.split_seed,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "n_cols": X_tr.shape[1],
        "n_cat_cols": int(sum(isinstance(X_tr[c].dtype, pd.CategoricalDtype) for c in X_tr.columns)),
        "train_pos_rate": float(np.mean(y_tr)),
        "test_positives": int(np.sum(y_te)),
        "started_unix": time.time(),
    }
    print(
        f"[{a.dataset} / {a.arm}] train={len(X_tr):,} test={len(X_te):,} pos_rate={rec['train_pos_rate']:.4%}",
        flush=True,
    )
    if a.arm.startswith("autogluon"):
        res = run_autogluon(a.arm, X_tr, X_te, y_tr, y_te, metric, a.time_limit, a.out)
        packages = ["autogluon.tabular"]
    elif a.arm == "flaml":
        res = run_flaml(X_tr, X_te, y_tr, y_te, metric, a.time_limit)
        packages = ["FLAML"]
    else:
        res = run_falcata(a.arm, X_tr, X_te, y_tr, y_te, metric, a.time_limit)
        packages = ["falcata"]
    pred = res.pop("pred")
    rec.update(res)
    versions = package_versions(packages)
    if a.system_version:
        versions["build"] = a.system_version
    rec["protocol"] = protocol(
        metric=a.metric, time_limit_s=a.time_limit, threads=THREADS, gpus_available=1, versions=versions
    )
    stem = f"{a.dataset}.{a.arm}.{a.metric}.s{a.split_seed}"
    np.savez_compressed(a.out / "preds" / f"{stem}.npz", y=y_te.astype(np.int8), p=pred.astype(np.float64))
    with open(a.out / "results" / f"{stem}.json", "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    m = rec["metrics"]
    print(
        f"[{a.dataset} / {a.arm}] fit={rec['fit_s']:.1f}s AUC={m['roc_auc']:.5f} PR-AUC={m['pr_auc']:.5f} "
        f"LL={m['logloss']:.5f} Brier={m['brier']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

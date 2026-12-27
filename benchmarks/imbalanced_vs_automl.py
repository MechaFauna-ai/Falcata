#!/usr/bin/env python3
"""Imbalanced binary classification: Falcata DiverseEnsemble vs AutoGluon and FLAML.

One process runs one (dataset, arm) pair and writes ``<out>/results/<dataset>.<arm>.json`` plus the test-set
probabilities ``<out>/preds/<dataset>.<arm>.npz`` (for paired bootstrap confidence intervals). Submit one job
per pair (e.g. through a GPU queue) so arms never share the machine::

    python benchmarks/imbalanced_vs_automl.py --list
    python benchmarks/imbalanced_vs_automl.py --dataset fraud --arm de_fast_auto --out /path/to/out

Datasets: four imbalanced gbm-bench caches (fixed train/test split) and six OpenML tables (stratified 80/20,
seed 42), all read from a local dataset store (``--data-root``). The positive class is always the minority class.

Arms:

- ``single_gbdt``: one 5-fold CV GPU GBDT (``selector="best"``), no imbalance handling.
- ``de_{fast,automl}_{off,auto}``: ``DiverseEnsemble`` presets with ``imbalance=False`` or ``"auto"`` (the default),
  ``nn_logistic`` selector, compiled to one Booster.
- ``autogluon_medium`` (120 s), ``autogluon_best`` (240 s), ``flaml`` (120 s): CPU AutoML baselines with
  ``log_loss`` as the metric and 24 threads, as in the earlier DiverseEnsemble AutoML benchmark.
"""

import argparse
import json
import os
import pickle
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

THREADS = 24
SEED = 42

# name -> (source, locator, target column)
DATASETS: Dict[str, Tuple[str, str, str]] = {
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

ARMS: List[str] = [
    "single_gbdt",
    "de_fast_off",
    "de_fast_auto",
    "de_automl_off",
    "de_automl_auto",
    "autogluon_medium",
    "autogluon_best",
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


def load(name: str, root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, str]:
    source, loc, target = DATASETS[name]
    if source == "cache":
        d = root / loc
        x_tr, x_te = np.load(d / "X_train.npy"), np.load(d / "X_test.npy")
        y_tr_raw, y_te_raw = np.load(d / "y_train.npy"), np.load(d / "y_test.npy")
        cols = [f"f{i}" for i in range(x_tr.shape[1])]
        values, counts = np.unique(y_tr_raw, return_counts=True)
        pos = values[int(np.argmin(counts))]
        return (
            pd.DataFrame(x_tr, columns=cols),
            pd.DataFrame(x_te, columns=cols),
            (y_tr_raw == pos).astype(np.float32),
            (y_te_raw == pos).astype(np.float32),
            "gbm-bench cache split",
        )
    df = pd.read_parquet(root / loc)
    y = _minority_positive(df[target].astype(str).to_numpy())
    X = _clean_frame(df.drop(columns=[target]))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    return X_tr.reset_index(drop=True), X_te.reset_index(drop=True), y_tr, y_te, "stratified 80/20 seed 42"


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


def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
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
    times: List[float] = []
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


def run_falcata(arm: str, X_tr: pd.DataFrame, X_te: pd.DataFrame, y_tr: np.ndarray, y_te: np.ndarray) -> Dict[str, Any]:
    import falcata as flc  # noqa: PLC0415

    if arm == "single_gbdt":
        cfg: Dict[str, Any] = {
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
            "num_boost_round": 1000 if preset == "fast" else 2500,
            "early_stopping_rounds": 50 if preset == "fast" else 75,
            "selector": "nn_logistic",
            "include_oblique": True,
            "imbalance": "auto" if mode == "auto" else False,
        }
    t0 = time.perf_counter()
    ens = flc.DiverseEnsemble(
        task="binary", device_type="cuda", nfold=5, batch_mode="all_at_once", seed=SEED, **cfg
    ).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    X_te_f32 = to_f32(X_te)
    bst = ens.to_booster()
    p = np.asarray(bst.predict(X_te, device="cpu", num_threads=THREADS), dtype=np.float64)
    x1 = np.ascontiguousarray(X_te_f32[:1])
    lat = {
        "n1_cpu1_ms": bench_ms(lambda: bst.predict(x1, device="cpu", num_threads=1)),
        "full_cpu24_ms": bench_ms(lambda: bst.predict(X_te_f32, device="cpu", num_threads=THREADS), min_repeats=3),
        "full_cuda_ms": bench_ms(lambda: bst.predict(X_te_f32, device="cuda"), min_repeats=3),
    }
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
    tmp = Path(tempfile.mkdtemp(prefix="flc_imb_", dir=os.environ.get("TMPDIR", "/mnt/drive2/falcata-imbalanced-eval")))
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
    arm: str, X_tr: pd.DataFrame, X_te: pd.DataFrame, y_tr: np.ndarray, y_te: np.ndarray, out: Path
) -> Dict[str, Any]:
    from autogluon.tabular import TabularPredictor  # noqa: PLC0415

    preset, limit = ("medium_quality", 120) if arm == "autogluon_medium" else ("best_quality", 240)
    tr = X_tr.copy()
    tr["__target__"] = y_tr.astype(np.int32)
    work = Path(tempfile.mkdtemp(prefix=f"ag_{arm}_", dir=out))
    try:
        t0 = time.perf_counter()
        pred = TabularPredictor(
            label="__target__", problem_type="binary", eval_metric="log_loss", path=str(work), verbosity=0
        ).fit(train_data=tr, presets=preset, time_limit=limit, num_cpus=THREADS, num_gpus=0)
        fit_s = time.perf_counter() - t0

        def f(df: pd.DataFrame) -> np.ndarray:
            return np.asarray(pred.predict_proba(df, as_multiclass=False), dtype=np.float64)

        p = f(X_te)
        lat = {
            "n1_ms": bench_ms(lambda: f(X_te.iloc[:1]), min_repeats=3, max_repeats=10),
            "full_ms": bench_ms(lambda: f(X_te), min_repeats=2, max_repeats=5),
        }
        return {
            "fit_s": fit_s,
            "time_limit_s": limit,
            "metrics": metrics(y_te, p),
            "latency": lat,
            "sizes": {"disk_bytes": dir_bytes(work)},
            "best_model": str(pred.model_best),
            "models_trained": len(pred.model_names()),
            "pred": p,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_flaml(X_tr: pd.DataFrame, X_te: pd.DataFrame, y_tr: np.ndarray, y_te: np.ndarray) -> Dict[str, Any]:
    from flaml import AutoML  # noqa: PLC0415

    am = AutoML()
    t0 = time.perf_counter()
    am.fit(
        X_train=X_tr,
        y_train=y_tr.astype(np.int32),
        task="classification",
        metric="log_loss",
        time_budget=120,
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
        "time_limit_s": 120,
        "metrics": metrics(y_te, p),
        "latency": {
            "n1_ms": bench_ms(lambda: f(X_te.iloc[:1]), min_repeats=3, max_repeats=15),
            "full_ms": bench_ms(lambda: f(X_te), min_repeats=3, max_repeats=10),
        },
        "sizes": {"pickle_bytes": len(pickle.dumps(am.model))},
        "best_estimator": str(am.best_estimator),
        "pred": p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--out", type=Path, default=Path("imbalanced_vs_automl_out"))
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATASET_STORE", "/mnt/drive2/datasets")))
    ap.add_argument("--list", action="store_true", help="print datasets and arms, then exit")
    a = ap.parse_args()
    if a.list:
        print("datasets:", " ".join(DATASETS))
        print("arms:", " ".join(ARMS))
        return
    if not a.dataset or not a.arm:
        ap.error("--dataset and --arm are required")
    (a.out / "results").mkdir(parents=True, exist_ok=True)
    (a.out / "preds").mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te, split = load(a.dataset, a.data_root)
    rec: Dict[str, Any] = {
        "dataset": a.dataset,
        "arm": a.arm,
        "split": split,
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
        res = run_autogluon(a.arm, X_tr, X_te, y_tr, y_te, a.out)
    elif a.arm == "flaml":
        res = run_flaml(X_tr, X_te, y_tr, y_te)
    else:
        res = run_falcata(a.arm, X_tr, X_te, y_tr, y_te)
    pred = res.pop("pred")
    rec.update(res)
    np.savez_compressed(a.out / "preds" / f"{a.dataset}.{a.arm}.npz", y=y_te.astype(np.int8), p=pred.astype(np.float64))
    with open(a.out / "results" / f"{a.dataset}.{a.arm}.json", "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    m = rec["metrics"]
    print(
        f"[{a.dataset} / {a.arm}] fit={rec['fit_s']:.1f}s AUC={m['roc_auc']:.5f} PR-AUC={m['pr_auc']:.5f} "
        f"LL={m['logloss']:.5f} Brier={m['brier']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

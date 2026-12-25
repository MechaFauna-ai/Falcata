"""Record what the ensembles of the installed falcata package produce.

Run once per build (base and head of a step of the move of the ensemble logic
into the engine), then compare the output directories with ``compare.py``.

    python record.py --out DIR --device cpu|cuda --setting deterministic|default
    python record.py --out DIR --device cpu|cuda --speed
"""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import cells as C
import numpy as np

import falcata as flc

# Fitted attributes that say which families, gates and transforms were really used.
FLAGS = (
    "small_n_applied_",
    "imbalance_applied_",
    "skewed_target_applied_",
    "cat_ctr_applied_",
    "cat_ctr_nested_applied_",
    "feature_pool_applied_",
    "sparse_pruning_applied_",
    "successive_halving_applied_",
    "rff_applied_",
    "neural_applied_",
    "l2_applied_",
    "tomek_skipped_",
    "time_limit_reached_",
    "n_repeats_",
    "stage1_n_candidates_",
    "stage2_n_promoted_",
    "datetime_cols_parsed_",
)
EXACT_THREADS = 4


def device_params(device: str, setting: str) -> Dict[str, Any]:
    params: Dict[str, Any] = {"verbosity": -1}
    if setting == "deterministic":
        params.update(num_threads=EXACT_THREADS, deterministic=True, force_col_wise=True)
        if device == "cuda":
            params["cuda_plan"] = "auto,nonquant_deterministic:on"
    return params


def model_hash(booster: Any) -> str:
    """Hash of the trees only: the parameter block of the model text is not behaviour."""
    text = booster.model_to_string(num_iteration=-1).split("end of trees")[0]
    return hashlib.sha256(text.encode()).hexdigest()


def put_selection(prefix: str, ens: Any, X: Any, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    res = ens.selection_
    arrays[f"{prefix}weights"] = np.asarray(res.weights, dtype=np.float64)
    arrays[f"{prefix}pred_raw"] = np.asarray(ens.predict(X, raw_score=True), dtype=np.float64)
    arrays[f"{prefix}pred"] = np.asarray(ens.predict(X), dtype=np.float64)
    meta[f"{prefix}intercept"] = np.asarray(res.intercept, dtype=np.float64).tolist()
    meta[f"{prefix}selected"] = np.flatnonzero(np.asarray(res.weights).reshape(len(ens.specs_), -1).any(1)).tolist()
    meta[f"{prefix}threshold"] = getattr(ens, "optimal_threshold_", None)


def run_diverse(cell: C.Cell, data: C.Data, device: str, setting: str, arrays: dict, meta: dict) -> None:
    kwargs = dict(cell.kwargs)
    if kwargs.get("specs") == "user":
        kwargs["specs"] = C.user_specs(6)
    base = {**device_params(device, setting), **kwargs.pop("base_params", {})}
    ens = flc.DiverseEnsemble(
        task=data.task,
        num_class=data.num_class,
        device_type=device,
        base_params=base,
        **{**C.REDUCED, **kwargs},
    )
    ens.fit(data.X, data.y)
    arrays["fold_ids"] = np.asarray(ens.fold_ids_)
    arrays["oof"] = np.asarray(ens.oof_raw_, dtype=np.float64)
    meta["specs"] = [s.name for s in ens.specs_]
    meta["members"] = {
        str(i): [model_hash(b) for b in fam] for i, fam in enumerate(ens.family_boosters_) if fam is not None
    }
    meta["total_trees"] = int(ens.total_trees_trained_)
    meta["losses"] = {
        k: [s.get(k) for s in ens.family_stats_] for k in ("oof_metric",) if any(k in s for s in ens.family_stats_)
    }
    meta["l2_oof_metric"] = getattr(ens, "l2_oof_metric_", None)
    meta["flags"] = {f: getattr(ens, f, None) for f in FLAGS}
    meta["oblique_pool"] = getattr(ens, "oblique_pool_", None) is not None
    put_selection("", ens, data.X, arrays, meta)
    if not cell.select:
        return
    selectors = {
        "binary": C.SELECTORS_BINARY,
        "regression": C.SELECTORS_REGRESSION,
        "multiclass": C.SELECTORS_MULTICLASS,
    }[data.task]
    for method in selectors:
        # A selector that refuses this ensemble must refuse it the same way after the move.
        try:
            ens.select(method)
            put_selection(f"{method}/", ens, data.X, arrays, meta)
        except Exception as exc:  # noqa: BLE001
            meta[f"{method}/error"] = f"{type(exc).__name__}: {exc}"


def run_ensemble(cell: C.Cell, data: C.Data, device: str, setting: str, arrays: dict, meta: dict) -> None:
    policy = cell.kwargs["policy"]
    rows = {
        "subsample": flc.Subsample(0.8),
        "bootstrap": flc.Bootstrap(),
        "rus": flc.BalancedRUS(1.0),
        "ros": flc.BalancedROS(1.0),
    }.get(policy)
    X = data.X.drop(columns=["when"])
    params = {"objective": "binary", "device_type": device, **device_params(device, setting)}
    weight = np.random.default_rng(7).uniform(0.5, 2.0, len(data.y)) if policy == "weighted" else None
    folds = np.arange(len(data.y)) % 4
    ens = flc.Ensemble(params, members=flc.Bags(k=4, rows=rows), num_boost_round=C.REDUCED["num_boost_round"])
    ens.fit(
        flc.Dataset(X, label=data.y, weight=weight, params=params),
        fold_ids=folds,
        early_stopping_rounds=C.REDUCED["early_stopping_rounds"],
        return_oof=True,
    )
    arrays["oof"] = np.asarray(ens.oof_predictions_, dtype=np.float64)
    meta["members"] = {"0": [model_hash(b) for b in ens.boosters_]}
    meta["best_iterations"] = [int(i) for i in ens.best_iterations_]
    for aggregate in ("margin_mean", "prob_mean", "rank_mean"):
        arrays[f"pred_{aggregate}"] = np.asarray(ens.predict(X, aggregate=aggregate), dtype=np.float64)


def correctness(out: Path, device: str, setting: str, only: str) -> None:
    datasets: Dict[str, C.Data] = {}
    for cell in C.correctness_cells():
        if only and only not in cell.name:
            continue
        # Default settings are compared on the four dense sets of one preset only.
        if setting == "default" and not (cell.name.startswith("standard-") and cell.name.endswith("-s0")):
            continue
        if setting == "default" and cell.data not in C.DENSE:
            continue
        if cell.data not in datasets:
            datasets[cell.data] = C.DATASETS[cell.data]()
        arrays: Dict[str, np.ndarray] = {}
        meta: Dict[str, Any] = {"cell": cell.name, "data": cell.data}
        run = run_diverse if cell.kind == "diverse" else run_ensemble
        t0 = time.perf_counter()
        try:
            run(cell, datasets[cell.data], device, setting, arrays, meta)
        except Exception as exc:  # noqa: BLE001
            meta["error"] = f"{type(exc).__name__}: {exc}"
            meta["traceback"] = traceback.format_exc()
        meta["seconds"] = time.perf_counter() - t0
        np.savez_compressed(out / f"{cell.name}.npz", **arrays)
        (out / f"{cell.name}.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"{cell.name}: {meta['seconds']:.1f} s {meta.get('error', '')}", flush=True)


def speed_data(n: int) -> C.Data:
    rng = np.random.default_rng(200)
    X = rng.standard_normal((n, 30)).astype(np.float32)
    y = (X[:, :10] @ rng.standard_normal(10) + X[:, 0] * X[:, 1] + rng.standard_normal(n) > 0).astype(np.float32)
    return C.Data(X, y, "binary")


def speed_fit(data: C.Data, rows: int, device: str, rounds: int, nfold: int, kwargs: Dict[str, Any]) -> Any:
    ens = flc.DiverseEnsemble(
        task="binary",
        device_type=device,
        base_params={"verbosity": -1},
        num_boost_round=rounds,
        early_stopping_rounds=0,
        nfold=nfold,
        seed=0,
        **kwargs,
    )
    return ens.fit(data.X[:rows], data.y[:rows])


def speed(out: Path, device: str, sizes: str) -> None:
    """One process is one side of one pair; the caller alternates base and head."""
    wanted = {int(s) for s in sizes.split(",")} if sizes else None
    results = []
    for n, members, rounds, nfold in C.SPEED_SIZES:
        if wanted and n not in wanted:
            continue
        data = speed_data(n)
        kwargs: Dict[str, Any] = {"preset": "standard"}
        if members != "standard":
            kwargs["specs"] = C.user_specs(6 if members == "six" else 4)

        speed_fit(data, min(n, 5000), device, 5, nfold, kwargs)  # warm-up
        t0 = time.perf_counter()
        ens = speed_fit(data, n, device, rounds, nfold, kwargs)
        fit_s = time.perf_counter() - t0
        repeats, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            ens.predict(data.X)
            repeats += 1
        predict_s = (time.perf_counter() - t0) / repeats
        results.append({"rows": n, "fit_s": fit_s, "predict_s": predict_s, "predict_repeats": repeats})
        print(results[-1], flush=True)
    (out / "speed.json").write_text(json.dumps(results, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--setting", choices=["deterministic", "default"], default="deterministic")
    parser.add_argument("--only", default="", help="run the cells whose name contains this text")
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--sizes", default="", help="speed rows to run, comma separated (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.speed:
        speed(args.out, args.device, args.sizes)
    else:
        correctness(args.out, args.device, args.setting, args.only)


if __name__ == "__main__":
    main()

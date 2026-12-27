"""Record what the ensembles of the installed falcata package produce.

Run once per build (base and head of a step of the move of the ensemble logic
into the engine), then compare the output directories with ``compare.py``.

    python record.py --out DIR --device cpu|cuda --setting deterministic|default
    python record.py --out DIR --device cpu|cuda --speed

Each fit runs in its own process. The base of a step is recorded once and kept:
``DIR/record.json`` says which build, driver and scripts made it. On the
processor ``--scope step`` runs the smaller set of every step; the whole matrix
is recorded for the base and before Python is switched over. ``record.json``
also names the cells the directory is meant to hold.
"""

import argparse
import hashlib
import json
import re
import resource
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict

import cells as C
import numpy as np
import pandas as pd

import falcata as flc
from falcata import diverse_ensemble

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
    "tomek_rows_removed_",
    "sparse_features_pruned_",
)
EXACT_THREADS = 4
# Address space of one fit on the processor. A fit that needs more is recorded as
# not comparable there for memory; the card covers it.
CPU_ADDRESS_LIMIT = 38 * 1024**3
# How an allocation that failed under that limit says so.
OUT_OF_MEMORY = re.compile(r"MemoryError|bad_alloc|Cannot allocate memory|Unable to allocate|[Oo]ut of memory")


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


def sigmoids(boosters: "list[Any]") -> "list[str]":
    """Return the sigmoid settings the member models were trained with."""
    found: "set[str]" = set()
    for booster in boosters:
        found.update(re.findall(r"^objective=.*?sigmoid:(\S+)", booster.model_to_string(), re.MULTILINE))
    return sorted(found)


def spy_on_removals(ens: Any, seen: Dict[str, Any]) -> Any:
    """Note which rows Tomek removes and which columns are pruned; no object keeps either.

    Returns a function that takes the spies out again. The step that moves one of
    the two functions into the engine has to give this recorder another source.
    """
    keep_mask = ens._tomek_keep_mask
    sparse_mask = diverse_ensemble._sparse_feature_mask_ex_native

    def tomek(*args: Any, **kwargs: Any) -> Any:
        keep, exempt = keep_mask(*args, **kwargs)
        if keep is not None:
            seen.setdefault("tomek", []).append(np.flatnonzero(np.asarray(keep) == 0))
        return keep, exempt

    def sparse(*args: Any, **kwargs: Any) -> Any:
        out = sparse_mask(*args, **kwargs)
        seen.setdefault("sparse", []).append(np.flatnonzero(out[0] == 0))
        return out

    ens._tomek_keep_mask = tomek
    diverse_ensemble._sparse_feature_mask_ex_native = sparse

    def undo() -> None:
        del ens._tomek_keep_mask
        diverse_ensemble._sparse_feature_mask_ex_native = sparse_mask

    return undo


def put_selection(prefix: str, ens: Any, X: Any, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    res = ens.selection_
    arrays[f"{prefix}weights"] = np.asarray(res.weights, dtype=np.float64)
    arrays[f"{prefix}pred_raw"] = np.asarray(ens.predict(X, raw_score=True), dtype=np.float64)
    arrays[f"{prefix}pred"] = np.asarray(ens.predict(X), dtype=np.float64)
    meta[f"{prefix}blend_loss"] = float(res.oof_metric)
    meta[f"{prefix}intercept"] = np.asarray(res.intercept, dtype=np.float64).tolist()
    meta[f"{prefix}selected"] = np.flatnonzero(np.asarray(res.weights).reshape(len(ens.specs_), -1).any(1)).tolist()
    meta[f"{prefix}threshold"] = getattr(ens, "optimal_threshold_", None)


def run_diverse(cell: C.Cell, data: C.Data, device: str, setting: str, arrays: dict, meta: dict) -> None:
    kwargs = dict(cell.kwargs)
    if kwargs.get("specs") == "user":
        kwargs["specs"] = C.user_specs(6)
    elif kwargs.get("specs") == "weak":
        kwargs["specs"] = C.weak_specs()
    base = {**device_params(device, setting), **kwargs.pop("base_params", {})}
    ens = flc.DiverseEnsemble(
        task=data.task,
        num_class=data.num_class,
        device_type=device,
        base_params=base,
        **{**C.REDUCED, **kwargs},
    )
    seen: Dict[str, Any] = {}
    undo = spy_on_removals(ens, seen)
    try:
        ens.fit(data.X, data.y)
    finally:
        undo()
    # One entry per call: the screening stage of successive halving makes its own.
    meta["tomek_removed"] = [
        {"rows": int(r.size), "sha256": hashlib.sha256(r.astype(np.int64).tobytes()).hexdigest()}
        for r in seen.get("tomek", [])
    ]
    columns = list(ens.transform_features(data.X).columns) if isinstance(data.X, pd.DataFrame) else None
    meta["pruned_columns"] = [
        [columns[i] if columns and i < len(columns) else int(i) for i in pruned] for pruned in seen.get("sparse", [])
    ]
    meta["promoted"] = [s["name"] for s in getattr(ens, "stage1_screened_stats_", []) if s["promoted"]]
    second = getattr(ens, "l2_booster_", None)
    meta["l2_trees"] = None if second is None else model_hash(second)
    meta["batch_mode"] = ens.batch_mode
    meta["time_limit"] = ens.time_limit
    compressed = getattr(ens, "compressed_model_", None)
    meta["compressed"] = None if compressed is None else type(compressed).__name__
    meta["sigmoid"] = sigmoids([b for fam in ens.family_boosters_ if fam is not None for b in fam])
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
    meta["selectors"] = list(selectors)
    for method in selectors:
        # A selector that is expected to refuse this ensemble must do so the same way after the move.
        try:
            ens.select(method)
            put_selection(f"{method}/", ens, data.X, arrays, meta)
        except Exception as exc:  # noqa: BLE001
            meta[f"{method}/refused"] = f"{type(exc).__name__}: {exc}"


def run_ensemble(cell: C.Cell, data: C.Data, device: str, setting: str, arrays: dict, meta: dict) -> None:
    policy = cell.kwargs["policy"]
    rows = {
        "subsample": flc.Subsample(0.8),
        "bootstrap": flc.Bootstrap(),
        "rus": flc.BalancedRUS(1.0),
        "ros": flc.BalancedROS(1.0),
    }.get(policy)
    X = data.X.drop(columns=["when"]) if isinstance(data.X, pd.DataFrame) else data.X
    params = {"objective": "binary", "device_type": device, **device_params(device, setting)}
    params.update(cell.kwargs.get("params", {}))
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


def run_time_limit_check(cell: C.Cell, data: C.Data, device: str, setting: str, arrays: dict, meta: dict) -> None:
    """Fit under limits that are reached; the numbers depend on the clock and are not recorded."""

    def fit(time_limit: "float | None") -> Any:
        ens = flc.DiverseEnsemble(
            task=data.task,
            device_type=device,
            base_params=device_params(device, setting),
            preset="standard",
            time_limit=time_limit,
            **C.REDUCED,
        )
        return ens.fit(data.X, data.y)

    # One second is over before any family has all its folds: a clear error.
    try:
        fit(1)
        meta["one_second"] = "returned"
    except flc.basic.FalcataError as exc:
        meta["one_second"] = str(exc)
    # Half of what the same fit takes on this machine now: it returns what it finished.
    t0 = time.perf_counter()
    fit(None)
    ens = fit((time.perf_counter() - t0) / 2)
    meta["time_limit_reached"] = bool(ens.time_limit_reached_)
    meta["predicts"] = bool(np.isfinite(ens.predict(data.X)).all())


RUNNERS = {"diverse": run_diverse, "ensemble": run_ensemble, "time_limit_check": run_time_limit_check}


def cell_meta(cell: C.Cell) -> Dict[str, Any]:
    return {
        "cell": cell.name,
        "data": cell.data,
        "kind": cell.kind,
        "paths": list(cell.paths),
        "expected_refusals": list(cell.refuses),
    }


def record_cell(out: Path, cell: C.Cell, device: str, setting: str) -> None:
    data = C.DATASETS[cell.data]()
    arrays: Dict[str, np.ndarray] = {}
    meta = cell_meta(cell)
    t0 = time.perf_counter()
    try:
        RUNNERS[cell.kind](cell, data, device, setting, arrays, meta)
    except Exception as exc:  # noqa: BLE001
        text = f"{type(exc).__name__}: {exc}"
        if device == "cpu" and OUT_OF_MEMORY.search(text):
            meta["excluded"] = "memory"
        else:
            meta["error"] = text
        meta["traceback"] = traceback.format_exc()
    meta["seconds"] = time.perf_counter() - t0
    np.savez_compressed(out / f"{cell.name}.npz", **arrays)
    (out / f"{cell.name}.json").write_text(json.dumps(meta, indent=1, default=str))
    outcome = meta.get("error") or ("not comparable: memory" if meta.get("excluded") else "")
    print(f"{cell.name}: {meta['seconds']:.1f} s {outcome}", flush=True)


def selected_cells(device: str, setting: str, scope: str, only: str) -> "list[C.Cell]":
    cells = [c for c in C.correctness_cells() if any(part in c.name for part in only.split(","))]
    if setting == "default":
        # Default settings are compared on the four dense sets of one preset only.
        preset = "standard" if device == "cuda" else "fast"
        return [c for c in cells if c.data in C.DENSE and c.name == f"{preset}-{c.data}-s0"]
    if scope == "step":
        return [c for c in cells if C.processor_step_cell(c)]
    return cells


def run_child(command: "list[str]") -> "tuple[int, str]":
    """Run one fit; pass its error output on and return the end of it."""
    tail: "deque[str]" = deque(maxlen=200)
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True, errors="replace") as child:
        assert child.stderr is not None
        for line in child.stderr:
            sys.stderr.write(line)
            tail.append(line)
    return child.returncode, "".join(tail)


def correctness(args: argparse.Namespace) -> None:
    """Record every selected cell in a process of its own, so that no memory adds up."""
    for cell in selected_cells(args.device, args.setting, args.scope, args.only):
        # The result of a cell is written last, so a cell that has one is complete.
        if args.resume and (args.out / f"{cell.name}.json").exists():
            continue
        command = [sys.executable, __file__, "--out", str(args.out), "--device", args.device]
        returncode, errors = run_child([*command, "--setting", args.setting, "--cell", cell.name])
        if not returncode:
            continue
        if args.device != "cpu":
            sys.exit(f"{cell.name}: its process ended with {returncode}")
        # Out of address space can end the process before it writes its record.
        meta = cell_meta(cell)
        found = [line for line in errors.splitlines() if OUT_OF_MEMORY.search(line)]
        if found:
            meta["excluded"] = "memory"
            meta["memory_error"] = found[-1][:500]
        else:
            meta["error"] = f"the process ended with {returncode}"
        np.savez_compressed(args.out / f"{cell.name}.npz")
        (args.out / f"{cell.name}.json").write_text(json.dumps(meta, indent=1))
        print(f"{cell.name}: the process ended with {returncode}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_record(args: argparse.Namespace) -> None:
    """Say what made the records in ``args.out`` and which cells belong there.

    A directory that already has a record is only written to with ``--resume``,
    by the same build, driver, scripts, setting and list of cells.
    """
    here = Path(__file__).resolve().parent
    library = next((Path(flc.__file__).parent / "lib").glob("lib_falcata.*"))
    driver = None
    if args.device == "cuda":
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        driver = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()
    record = {
        "commit": args.commit,
        "library_sha256": sha256(library),
        "driver": driver,
        "device": args.device,
        "setting": args.setting,
        "scripts_sha256": {name: sha256(here / name) for name in ("cells.py", "record.py")},
        "scope": args.scope,
        "only": args.only,
        "cells": [c.name for c in selected_cells(args.device, args.setting, args.scope, args.only)],
    }
    path = args.out / "record.json"
    if path.exists():
        if not args.resume:
            sys.exit(f"{args.out} already holds a record; use --resume or a new directory")
        if json.loads(path.read_text()) != record:
            sys.exit(f"{path}: made by another build, driver, script or list of cells; record into a new directory")
    elif any(args.out.glob("*.npz")):
        sys.exit(f"{args.out} holds cells of an unknown origin; record into a new directory")
    path.write_text(json.dumps(record, indent=1))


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
    parser.add_argument("--only", default="", help="run the cells whose name contains one of these texts (a,b,...)")
    parser.add_argument("--scope", choices=["all", "step"], default="all", help="step: the processor set of a step")
    parser.add_argument("--resume", action="store_true", help="keep the cells that --out already holds")
    parser.add_argument("--commit", default="", help="commit the installed package was built from")
    parser.add_argument("--cell", default="", help=argparse.SUPPRESS)
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--sizes", default="", help="speed rows to run, comma separated (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cell:
        cell = next(c for c in C.correctness_cells() if c.name == args.cell)
        if args.device == "cpu":
            resource.setrlimit(resource.RLIMIT_AS, (CPU_ADDRESS_LIMIT, CPU_ADDRESS_LIMIT))
        record_cell(args.out, cell, args.device, args.setting)
    elif args.speed:
        speed(args.out, args.device, args.sizes)
    elif not args.commit:
        parser.error("--commit is required: the record says which build made it")
    else:
        write_record(args)
        correctness(args)


if __name__ == "__main__":
    main()

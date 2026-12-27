"""Run each revision in a fresh interpreter under one exclusive GPUQ job (base, head, head, base).

Use the fraud training arrays cached by the Thor report. Pass identical arguments
except --output and compare matching .npy files with --reference on the second run.
CPU deterministic outputs must match exactly. CUDA atomics permit 1e-5 relative
and 1e-6 absolute error. Larger deviations require investigation.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import falcata as flc

CASES = ("dense", "root", "rf", "sparse", "cv", "shap", "saved")


def timed(fn):
    """Return the result and elapsed milliseconds."""
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) / 1e6


def run(args):
    """Compare the selected build with optional reference predictions."""
    job = os.environ["GPUQ_JOB_ID"]
    if os.environ.get("GPUQ_EXCLUSIVE") != "1":
        raise RuntimeError("Requires exclusive GPUQ")
    if not args.case:
        args.output.mkdir(parents=True, exist_ok=False)
        failed = []
        for case in CASES:
            result = subprocess.run([sys.executable, *sys.argv, "--case", case], check=False)
            if result.returncode:
                failed.append(case)
        if failed:
            raise RuntimeError(f"Failed workloads: {failed}")
        return
    case = args.case
    args.output.mkdir(parents=True, exist_ok=True)
    x = np.load(args.data / "X_train.npy", mmap_mode="r")[: args.rows].astype(np.float32)
    y = np.load(args.data / "y_train.npy")[: len(x)].ravel()
    settings = {
        "case": case,
        "train_route": args.device,
        "parity_mode": args.parity,
        "threads": args.threads,
        "rows": len(x),
        "rounds": args.rounds,
        "data_sha256": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
    }
    manifest = f"{case}.json"
    if args.reference and json.loads((args.reference / manifest).read_text()) != settings:
        raise ValueError("Reference settings or data differ")
    (args.output / manifest).write_text(json.dumps(settings))
    library = Path(flc.basic._LIB._name).resolve()
    with library.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {
        "objective": "binary",
        "device_type": args.device,
        "num_threads": args.threads,
        "verbosity": -1,
        "seed": 1197,
        "deterministic": args.device == "cpu",
    }
    if args.device == "cpu":
        config.update(force_col_wise=True)
    elif args.parity:
        config.update(cuda_plan="auto,nonquant_deterministic:on")
    if case == "rf":
        config.update(
            boosting_type="rf",
            bagging_fraction=0.8,
            bagging_freq=1,
            feature_fraction=0.8,
        )
    if case == "root":
        config.update(use_quantized_grad=False)
    if case == "dense":
        config.update(use_quantized_grad=True)
    features = csr_matrix(np.where(np.abs(x) < 1, 0, x)) if case == "sparse" else x
    data, construct = timed(lambda: flc.Dataset(features, label=y, params=config).construct())
    if case == "cv":
        results, fit = timed(
            lambda: flc.cv(
                config,
                data,
                num_boost_round=args.rounds,
                nfold=3,
                return_cvbooster=True,
            )
        )
        models = results["cvbooster"].boosters
    else:
        model, fit = timed(lambda: flc.train(config, data, num_boost_round=args.rounds))
        models = [model]
    sample = features[:1024]
    route = "cpu" if case in ("shap", "sparse") else args.device
    load = 0
    if case == "saved":
        before = models[0].predict(
            sample, device=route, num_threads=args.threads, deterministic=args.parity or args.device == "cpu"
        )
        path = str(args.output / "model.txt")
        models[0].save_model(path)
        models[0], load = timed(lambda: flc.Booster(model_file=path))
    results_to_check = {}
    for state in ("first", "warm"):
        pred, predict = timed(
            lambda: np.mean(
                [
                    m.predict(
                        sample,
                        device=route,
                        num_threads=args.threads,
                        deterministic=args.parity or args.device == "cpu",
                        pred_contrib=case == "shap",
                    )
                    for m in models
                ],
                axis=0,
            )
        )
        if not np.isfinite(pred).all():
            raise ValueError(case)
        name = f"{case}-{state}.npy"
        np.save(args.output / name, pred)
        record = {
            "job": job,
            "revision": args.revision,
            **settings,
            "library": str(library),
            "library_sha256": digest,
            "predict_route": route,
            "state": state,
            **({"cold_construct_ms": construct, "fit_ms": fit, "load_ms": load} if state == "first" else {}),
            "predict_ms": predict,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        print(json.dumps(record), flush=True)  # noqa: T201
        results_to_check[name] = pred
    for name, pred in results_to_check.items():
        if case == "saved":
            if args.device == "cpu" or args.parity:
                np.testing.assert_array_equal(pred, before)
            else:
                np.testing.assert_allclose(pred, before, rtol=1e-5, atol=1e-6)
        if args.reference:
            expected = np.load(args.reference / name)
            if args.device == "cpu" or args.parity:
                np.testing.assert_array_equal(pred, expected)
            else:
                np.testing.assert_allclose(pred, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--parity", action="store_true", help="Pin deterministic nonquant CUDA plan")
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], required=True)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--rows", type=int, default=200000)
    run(parser.parse_args())

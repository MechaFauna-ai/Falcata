"""Run each revision in a fresh interpreter under one exclusive GPUQ job (base, head, head, base).

Use the fraud training arrays cached by the Thor report. Pass identical arguments
except --output and compare matching .npy files with --reference on the second run.
CPU deterministic outputs must match exactly. CUDA atomics permit 1e-5 relative
and 1e-6 absolute error. Larger deviations require investigation.
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

import falcata as flc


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
    args.output.mkdir(parents=True, exist_ok=False)
    x = np.load(args.data / "X_train.npy", mmap_mode="r")[: args.rows].astype(np.float32)
    y = np.load(args.data / "y_train.npy")[: len(x)].ravel()
    sparse = csr_matrix(np.where(np.abs(x) < 1, 0, x))
    failures = []
    for case in ("dense", "root", "rf", "sparse", "cv", "shap", "saved"):
        try:
            run_case(args, job, x, y, sparse, case=case)
        except AssertionError as error:
            failures.append((case, str(error)))
    if failures:
        raise AssertionError(failures)


def run_case(args, job, x, y, sparse, *, case):
    """Measure one workload including first and repeated prediction."""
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
    features = sparse if case == "sparse" else x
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
        before = models[0].predict(sample, device=route, num_threads=args.threads)
        path = str(args.output / "model.txt")
        models[0].save_model(path)
        models[0], load = timed(lambda: flc.Booster(model_file=path))
    for state in ("first", "warm"):
        pred, predict = timed(
            lambda: np.mean(
                [
                    m.predict(
                        sample,
                        device=route,
                        num_threads=args.threads,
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
            "case": case,
            "train_route": args.device,
            "predict_route": route,
            "parity_mode": args.parity,
            "threads": args.threads,
            "rows": len(x),
            "rounds": args.rounds,
            "state": state,
            "construct_ms": construct,
            "fit_ms": fit,
            "load_ms": load,
            "predict_ms": predict,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        print(json.dumps(record), flush=True)  # noqa: T201
        if case == "saved":
            np.testing.assert_allclose(pred, before, rtol=1e-5, atol=1e-6)
        if args.reference:
            expected = np.load(args.reference / name)
            if args.device == "cpu" or args.parity:
                np.testing.assert_array_equal(pred, expected)
            else:
                np.testing.assert_allclose(pred, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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

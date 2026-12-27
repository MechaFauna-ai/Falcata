"""Profile one depth, thread count and state per exclusive GPUQ invocation.

Use the fraud cache from the Thor report. Run depths 3 and 7 with 1 and 14 threads.
Loaded means a new model in a process with an initialized CUDA context.
"""

import argparse
import ctypes as c
import itertools
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

import falcata as flc


def native_auto(model, x, threads):
    """Return the C API route and predictions for contiguous float32 binary input."""
    used = c.c_int()
    length = c.c_int64()
    out = np.empty(len(x), dtype=np.float64)
    flc.basic._safe_call(
        flc.basic._LIB.FLC_BoosterPredictForMatAuto(
            model._handle,
            c.c_void_p(x.ctypes.data),
            0,
            c.c_int64(len(x)),
            x.shape[1],
            1,
            0,
            0,
            -1,
            f"num_threads={threads}".encode(),
            0,
            1,
            None,
            c.byref(used),
            None,
            c.byref(length),
            out.ctypes.data_as(c.POINTER(c.c_double)),
        )
    )
    if length.value != len(x):
        raise ValueError(length.value)
    return ("cuda" if used.value else "cpu"), out


def measure(args, train, x, saved):
    """Measure all six predictor orders and verify native routing."""

    def prepare():
        model = train() if args.state == "trained" else flc.Booster(model_str=saved)
        if args.state == "idle":
            for device in ("cpu", "cuda"):
                model.predict(x, device=device, num_threads=args.threads, deterministic=True)
            time.sleep(args.idle)
        return model

    samples = {key: [] for key in ("auto", "cpu", "cuda")}
    routes = []
    for repeat in range(args.repeats):
        order = list(itertools.permutations(samples))[repeat % 6]
        predictions = {}
        for key in order:
            model = prepare()
            device = None if key == "auto" else key
            start = time.perf_counter_ns()
            predictions[key] = model.predict(x, device=device, num_threads=args.threads, deterministic=True)
            samples[key].append((time.perf_counter_ns() - start) / 1e6)
            if device is None:
                chosen = model._last_auto_predict["device"]
                routes.append(chosen)
        for key in ("cuda", "auto"):
            np.testing.assert_allclose(predictions[key], predictions["cpu"], rtol=1e-5, atol=1e-6)
    # A previous prediction may have initialized CUDA for this process.
    # Compare both decisions on the same model before prediction packs it.
    other = prepare()
    python_route = other._predict_device(x, None, {"num_threads": args.threads}, False)
    native, out = native_auto(other, x, args.threads)
    if python_route != native:
        raise ValueError((native, python_route, len(x)))
    np.testing.assert_array_equal(out, predictions["auto"])
    med = {k: float(np.median(v)) for k, v in samples.items()}
    best = min(("cpu", "cuda"), key=med.get)
    paired = np.asarray(samples["auto"]) - samples[best]
    return {
        "job": os.environ["GPUQ_JOB_ID"],
        "state": args.state,
        "depth": args.depth,
        "threads": args.threads,
        "rows": len(x),
        "routes": routes,
        "median_ms": med,
        "extra_ms": float(np.median(paired)),
        "best_forced": best,
        "route_loss_ms": float(np.mean([med[route] - med[best] for route in routes])),
        "verified_route": native,
        "idle_seconds": args.idle if args.state == "idle" else 0,
        "extra_p95_ms": float(np.percentile(paired, 95)),
        "p95_ms": {k: float(np.percentile(v, 95)) for k, v in samples.items()},
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    """Sweep batch sizes with a fixed model configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--state", choices=["loaded", "trained", "idle"], required=True)
    parser.add_argument("--idle", type=float, default=1)
    parser.add_argument("--repeats", type=int, default=60)
    args = parser.parse_args()
    if args.repeats < 6 or args.repeats % 6:
        parser.error("--repeats must be a positive multiple of six")
    if not os.environ.get("GPUQ_JOB_ID") or os.environ.get("GPUQ_EXCLUSIVE") != "1":
        raise RuntimeError("Requires exclusive GPUQ")
    x = np.ascontiguousarray(np.load(args.data / "X_train.npy"), dtype=np.float32)
    if len(x) < 10000:
        parser.error("Need at least 10,000 training rows")
    y = np.load(args.data / "y_train.npy").ravel()
    params = {
        "objective": "binary",
        "device_type": "cuda",
        "num_threads": args.threads,
        "max_depth": args.depth,
        "num_leaves": 2**args.depth,
        "verbosity": -1,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 1197,
    }
    data = flc.Dataset(x, label=y, params=params).construct()

    def train():
        return flc.train(params, data, num_boost_round=30, keep_training_booster=True)

    saved = train().model_to_string()
    sizes = [
        1,
        10,
        100,
        500,
        1000,
        2000,
        *range(2500, 3501, 50),
        5000,
        7500,
        10000,
    ]
    np.random.default_rng(1197).shuffle(sizes)
    for rows in sizes:
        print(json.dumps(measure(args, train, x[:rows], saved)), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()

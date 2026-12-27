"""Run with python -I inside a fresh venv containing the repaired wheel and numpy."""

import os
import sys
from pathlib import Path

import numpy as np

import falcata as flc


def main():
    """Verify installed CUDA construction and prediction against the CPU evaluator."""
    if not os.environ.get("GPUQ_JOB_ID") or os.environ.get("GPUQ_EXCLUSIVE") != "1":
        raise RuntimeError("Run inside a strict GPUQ reservation")
    if not Path(flc.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected installed package, got {flc.__file__}")
    rng = np.random.default_rng(1197)
    x = rng.normal(size=(8192, 32)).astype(np.float32)
    y = x[:, 0] + x[:, 1] ** 2
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "verbosity": 2,
        "num_threads": 4,
        "enable_bundle": False,
    }
    messages = []

    class Logger:
        def info(self, message):
            messages.append(message)

        warning = info

    flc.register_logger(Logger())
    data = flc.Dataset(x, label=y, params=params).construct()
    if not any("GPU construct: binned" in line for line in messages):
        raise RuntimeError("CUDA construction did not run")
    model = flc.train(params, data, num_boost_round=16)
    cpu = model.predict(x, device="cpu")
    gpu = model.predict(x, device="cuda")
    if not model.cuda_predict_stats or model.cuda_predict_stats["num_chunks"] < 1:
        raise RuntimeError("CUDA prediction did not run")
    if not np.isfinite(cpu).all() or np.mean((cpu - y) ** 2) >= 0.5 * np.var(y):
        raise RuntimeError("Invalid regression predictions")
    np.testing.assert_allclose(gpu, cpu, rtol=1e-5, atol=1e-6)
    print("CUDA wheel smoke test passed", flc.__file__)  # noqa: T201


if __name__ == "__main__":
    main()

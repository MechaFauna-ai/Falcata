"""Run inside an exclusive GPUQ job with a finite Linux cgroup v2 memory.max.

Use a dedicated scope for the workload, e.g. systemd-run --user --scope
-p MemoryMax=8G python tools/thor_memory.py --members 1. Repeat with --members 4. The host cap does not constrain
all CUDA allocations. Inputs and member counts are deliberately bounded.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from falcata.ensemble import Ensemble


def main():
    """Compare repeated wide DART fits with one and four requested members."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=int, choices=(1, 4), required=True)
    count = parser.parse_args().members
    if not os.environ.get("GPUQ_JOB_ID") or os.environ.get("GPUQ_EXCLUSIVE") != "1":
        raise RuntimeError("Requires exclusive GPUQ")
    group = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    scope = Path("/sys/fs/cgroup", group.lstrip("/"))
    limit = (scope / "memory.max").read_text().strip()
    if limit == "max":
        raise RuntimeError("Set a finite memory.max on the benchmark scope")
    rng = np.random.default_rng(1197)
    x = rng.standard_normal((32769, 1024), dtype=np.float32)
    y = x[:, 0] + x[:, 3] ** 2
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "boosting_type": "dart",
        "num_threads": 4,
        "verbosity": 2,
        "seed": 1197,
        "cuda_plan": "auto,nonquant_deterministic:on",
    }
    reference = None
    for repeat in range(3):
        print(f"memory.max={limit} members={count} repeat={repeat}", flush=True)  # noqa: T201
        model = Ensemble(params, members=count, num_boost_round=30)
        model.fit(x, y)
        prediction = np.stack([m.predict(x[:1024], device="cpu", num_threads=4) for m in model.boosters_])
        if len(prediction) != count or not np.isfinite(prediction).all():
            raise ValueError("Unexpected member predictions")
        if reference is None:
            reference = prediction
        else:
            np.testing.assert_array_equal(prediction, reference)
        del model
        for field in ("memory.current", "memory.peak", "memory.events"):
            path = scope / field
            if path.is_file():
                print(field, path.read_text().strip().replace("\n", " "), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()

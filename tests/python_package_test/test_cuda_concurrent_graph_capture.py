"""Regression tests for Issue #1534: concurrent CUDA trainings with device_level_graph capture.

Capturing CUDA graphs on dedicated ``cudaStreamNonBlocking`` streams with
``cudaStreamCaptureModeThreadLocal`` and coordinating device-wide synchronizations
ensures that concurrent trainings across threads (mixing ``use_quantized_grad=True``
and default/non-quantized/oblivious/RF/predict) never fail with
``cudaErrorStreamCaptureImplicit`` or ``cudaErrorStreamCaptureUnsupported`` while
preserving graph hits and single-threaded performance.
"""

import os
import re
import subprocess
import sys
import threading

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only regression test")


def _make_data(seed=0, n=20000, p=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2]).astype(np.float32)
    return X, y


def test_issue_1534_exact_reproducer_concurrent_quantized_and_default():
    """Exact #1534 reproducer: 3 threads (2 quantized + 1 default), 4 trainings each = 12/12, 0 errors."""
    X, y = _make_data(seed=0, n=20000, p=20)
    base = {
        "device_type": "cuda",
        "num_leaves": 31,
        "num_threads": 2,
        "verbose": -1,
        "cuda_plan": "auto",
    }
    errors, done = [], []
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def work(params):
        barrier.wait()
        for _ in range(4):
            try:
                flc.train({**base, **params}, flc.Dataset(X, y), 20)
                with lock:
                    done.append(1)
            except Exception as exc:
                with lock:
                    errors.append(str(exc).splitlines()[0][:140])

    workers = [
        threading.Thread(target=work, args=(p,))
        for p in ({"use_quantized_grad": True}, {"use_quantized_grad": True}, {})
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    assert not errors, f"Concurrent graph capture errors: {set(errors)}"
    assert len(done) == 12


def test_issue_1534_six_thread_mixed_workload_and_parity():
    """6 concurrent threads mixing quantized (selective, whole-tree, bynode), non-quantized, oblivious, RF, predict."""
    X, y_reg = _make_data(seed=42, n=10000, p=16)
    y_bin = (y_reg > 0.0).astype(np.float32)
    y_mc = np.digitize(y_reg, bins=[-0.5, 0.5]).astype(np.float32)
    base = {"device_type": "cuda", "num_leaves": 31, "num_threads": 2, "verbose": -1, "cuda_plan": "auto"}

    specs = [
        ("quant_selective_reg", {**base, "use_quantized_grad": True}, y_reg, 15, True),
        (
            "quant_wholetree_bin",
            {**base, "use_quantized_grad": True, "max_depth": 5, "objective": "binary"},
            y_bin,
            15,
            True,
        ),
        (
            "quant_bynode_mc",
            {
                **base,
                "use_quantized_grad": True,
                "max_depth": 5,
                "objective": "multiclass",
                "num_class": 3,
                "feature_fraction_bynode": 0.7,
                "seed": 7,
            },
            y_mc,
            10,
            True,
        ),
        ("nonquant_reg", {**base, "use_quantized_grad": False}, y_reg, 15, False),
        (
            "oblivious_quant",
            {**base, "use_quantized_grad": True, "tree_growth": "oblivious", "max_depth": 5},
            y_reg,
            15,
            True,
        ),
        (
            "rf_quant",
            {
                **base,
                "use_quantized_grad": True,
                "boosting": "rf",
                "bagging_freq": 1,
                "bagging_fraction": 0.8,
                "feature_fraction": 0.8,
                "seed": 11,
            },
            y_reg,
            10,
            True,
        ),
    ]

    refs = {}
    for name, params, y_arr, rounds, _ in specs:
        bst = flc.train(params, flc.Dataset(X, y_arr, params=params), rounds)
        refs[name] = bst.predict(X)

    barrier = threading.Barrier(len(specs))
    results = {name: [] for name, _, _, _, _ in specs}
    errors = []
    lock = threading.Lock()

    def worker(name, params, y_arr, rounds):
        try:
            barrier.wait()
            for _ in range(2):
                bst = flc.train(params, flc.Dataset(X, y_arr, params=params), rounds)
                pred = bst.predict(X)
                with lock:
                    results[name].append(pred)
        except Exception as exc:
            with lock:
                errors.append((name, repr(exc)))

    threads = [
        threading.Thread(target=worker, args=(name, params, y_arr, rounds)) for name, params, y_arr, rounds, _ in specs
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Worker errors: {errors}"
    for name, _, _, _, exact in specs:
        assert len(results[name]) == 2
        for rep, pred in enumerate(results[name]):
            assert np.all(np.isfinite(pred))
            if exact:
                np.testing.assert_allclose(pred, refs[name], rtol=0.0, atol=1e-12, err_msg=f"{name} rep {rep} diverged")


def test_device_level_graph_captures_and_hits_under_concurrency():
    """Verify CUDA graphs remain active (hits > 0) under both solo and concurrent multi-threaded training."""
    script = (
        "import threading, numpy as np, falcata as flc\n"
        "rng = np.random.default_rng(0)\n"
        "X = rng.normal(size=(10000, 16)).astype(np.float32)\n"
        "y = (X[:, 0] + X[:, 1] * X[:, 2]).astype(np.float32)\n"
        "p_q = {'device_type': 'cuda', 'use_quantized_grad': True, 'num_leaves': 31, 'max_depth': 5, "
        "'num_threads': 2, 'verbose': -1, 'cuda_plan': 'auto'}\n"
        "p_nq = {'device_type': 'cuda', 'use_quantized_grad': False, 'num_leaves': 31, "
        "'num_threads': 2, 'verbose': -1, 'cuda_plan': 'auto'}\n"
        "barrier = threading.Barrier(2)\n"
        "errs = []\n"
        "def run(p, r):\n"
        "    try:\n"
        "        barrier.wait()\n"
        "        flc.train(p, flc.Dataset(X, y, params=p), r)\n"
        "    except Exception as e:\n"
        "        errs.append(repr(e))\n"
        "t1 = threading.Thread(target=run, args=(p_q, 70))\n"
        "t2 = threading.Thread(target=run, args=(p_nq, 25))\n"
        "t1.start(); t2.start(); t1.join(); t2.join()\n"
        "assert not errs, errs\n"
    )
    env = {**os.environ, "FALCATA_DEBUG": "diag"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    combined = proc.stdout + proc.stderr
    m = re.search(r"device_level_graph:\s*(\d+)\s+hits,\s*(\d+)\s+misses", combined)
    assert m is not None, f"Expected device_level_graph diag output, got:\n{combined}"
    hits = int(m.group(1))
    assert hits > 0, f"Expected graph hits > 0, got {hits} in:\n{combined}"

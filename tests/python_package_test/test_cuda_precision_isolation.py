"""Regression tests for Issue #1536: per-learner CUDA precision isolation.

Constructing, training, or resetting a CUDA booster with one ``cuda_precision`` must
never mutate the histogram layout or gain arithmetic precision of any other booster
alive in the same process (sequentially, interleaved, or across threads).
"""

import os
import threading

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only regression test")


def _make_regression_data(seed=0, n=12000, p=20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.3 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _make_booster(X, y, **extra):
    params = {
        "device_type": "cuda",
        "num_leaves": 63,
        "num_threads": 2,
        "verbose": -1,
        **extra,
    }
    return flc.Booster(params, flc.Dataset(X, y, params=params).construct())


@pytest.mark.parametrize(
    ("primary", "others"),
    [
        ({"cuda_precision": "fp64", "deterministic": True}, ({"cuda_precision": "fp32"},)),
        (
            {"cuda_precision": "fp64", "deterministic": True},
            ({"cuda_precision": "fp32"}, {"cuda_precision": "fp64"}),
        ),
        ({"cuda_precision": "fp32", "deterministic": True}, ({"cuda_precision": "fp64"},)),
        (
            {"cuda_precision": "fp32", "deterministic": True},
            ({"cuda_precision": "fp64"}, {"cuda_precision": "fp32"}),
        ),
        (
            {"cuda_precision": "fp64", "use_quantized_grad": True},
            ({"cuda_precision": "fp32", "use_quantized_grad": True},),
        ),
        (
            {"cuda_precision": "fp32", "use_quantized_grad": True},
            ({"cuda_precision": "fp64", "use_quantized_grad": True},),
        ),
        (
            {"cuda_precision": "fp64", "use_quantized_grad": True},
            ({"cuda_precision": "fp32", "use_quantized_grad": False},),
        ),
        (
            {"cuda_precision": "fp32", "use_quantized_grad": True},
            ({"cuda_precision": "fp64", "use_quantized_grad": False},),
        ),
    ],
)
def test_issue_1536_constructing_other_precision_does_not_perturb_live_booster(primary, others):
    """Exact #1536 scenario in both directions and with quantized gradients: exact 0.0 diff."""
    X, y = _make_regression_data(seed=0, n=12000, p=20)

    def train_a(extra_others):
        a = _make_booster(X, y, **primary)
        a.update()
        alive = [_make_booster(X, y, **p) for p in extra_others]
        for _ in range(5):
            a.update()
        pred = a.predict(X)
        del alive
        return pred

    alone = train_a(())
    perturbed = train_a(others)
    max_diff = float(np.abs(perturbed - alone).max())
    assert max_diff == 0.0, f"primary={primary}, others={others}, max_diff={max_diff}"


def test_issue_1536_fp32_float_atomic_hist_not_flipped_by_fp64_booster():
    """Non-deterministic fp32 float-atomic histogram booster stays fp32 when an fp64 booster is constructed."""
    X, y = _make_regression_data(seed=0, n=12000, p=20)

    def train_a(others):
        a = _make_booster(X, y, cuda_precision="fp32", cuda_plan="auto,nonquant_hist_cost:off")
        a.update()
        alive = [_make_booster(X, y, **p) for p in others]
        for _ in range(5):
            a.update()
        pred = a.predict(X)
        del alive
        return pred

    alone = train_a(())
    perturbed = train_a(({"cuda_precision": "fp64"},))
    # Float-atomic histograms have O(1e-6) scheduling noise across runs; before #1536 was fixed,
    # constructing an fp64 booster flipped gain math to fp64 and shifted predictions by ~0.65.
    max_diff = float(np.abs(perturbed - alone).max())
    assert max_diff < 1e-4, f"fp32 float-atomic booster drifted by {max_diff} when fp64 booster constructed"


def test_interleaved_updates_fp64_and_fp32_match_alone():
    """Interleaving .update() between fp64 and fp32 boosters matches training each alone exactly."""
    X, y = _make_regression_data(seed=7, n=10000, p=16)

    for quant in (False, True):
        common = {"use_quantized_grad": quant}
        if not quant:
            common["deterministic"] = True

        alone64 = _make_booster(X, y, cuda_precision="fp64", **common)
        for _ in range(6):
            alone64.update()
        pred_alone64 = alone64.predict(X)

        alone32 = _make_booster(X, y, cuda_precision="fp32", **common)
        for _ in range(6):
            alone32.update()
        pred_alone32 = alone32.predict(X)

        b64 = _make_booster(X, y, cuda_precision="fp64", **common)
        b32 = _make_booster(X, y, cuda_precision="fp32", **common)
        for _ in range(6):
            b64.update()
            b32.update()

        assert float(np.abs(b64.predict(X) - pred_alone64).max()) == 0.0
        assert float(np.abs(b32.predict(X) - pred_alone32).max()) == 0.0


def test_concurrent_threads_fp64_and_fp32_isolated():
    """Concurrent threads training fp64 and fp32 boosters produce exact 0.0 diff vs alone."""
    X, y = _make_regression_data(seed=13, n=8000, p=16)

    p64 = {"cuda_precision": "fp64", "deterministic": True, "cuda_plan": "auto,device_level_graph:off"}
    p32 = {"cuda_precision": "fp32", "deterministic": True, "cuda_plan": "auto,device_level_graph:off"}

    def train_solo(extra):
        b = _make_booster(X, y, **extra)
        for _ in range(6):
            b.update()
        return b.predict(X)

    ref64 = train_solo(p64)
    ref32 = train_solo(p32)

    barrier = threading.Barrier(4)
    results = [None] * 4
    errors = []

    def worker(idx, extra):
        try:
            barrier.wait()
            b = _make_booster(X, y, **extra)
            for _ in range(6):
                b.update()
            results[idx] = b.predict(X)
        except Exception as exc:
            errors.append(exc)

    specs = [p64, p32, p64, p32]
    threads = [threading.Thread(target=worker, args=(i, s)) for i, s in enumerate(specs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Worker errors: {errors}"
    for i, s in enumerate(specs):
        ref = ref64 if s["cuda_precision"] == "fp64" else ref32
        assert float(np.abs(results[i] - ref).max()) == 0.0


def test_reset_parameter_precision_does_not_affect_sibling_booster():
    """Calling reset_parameter(cuda_precision=...) on one booster never mutates another."""
    X, y = _make_regression_data(seed=19, n=8000, p=16)
    common = {"use_quantized_grad": True}

    ref32 = _make_booster(X, y, cuda_precision="fp32", **common)
    for _ in range(6):
        ref32.update()
    pred_ref32 = ref32.predict(X)

    ref_reset = _make_booster(X, y, cuda_precision="fp32", **common)
    ref_reset.update()
    ref_reset.reset_parameter({"cuda_precision": "fp64"})
    for _ in range(5):
        ref_reset.update()
    pred_ref_reset = ref_reset.predict(X)

    b_stay32 = _make_booster(X, y, cuda_precision="fp32", **common)
    b_reset = _make_booster(X, y, cuda_precision="fp32", **common)
    b_stay32.update()
    b_reset.update()
    b_reset.reset_parameter({"cuda_precision": "fp64"})
    for _ in range(5):
        b_reset.update()
        b_stay32.update()

    assert float(np.abs(b_stay32.predict(X) - pred_ref32).max()) == 0.0
    assert float(np.abs(b_reset.predict(X) - pred_ref_reset).max()) == 0.0


def test_failed_goss_reset_rollback_preserves_fp32_histograms():
    """A failed reset_parameter rolling back fp32 -> fp64 -> fp32 must keep fp32 histograms intact."""
    X, y = _make_regression_data(seed=23, n=8000, p=16)
    base = {
        "data_sample_strategy": "goss",
        "cuda_precision": "fp32",
        "cuda_plan": "auto,nonquant_hist_cost:off",
    }

    b_ok = _make_booster(X, y, **base)
    b_ok.update()
    for _ in range(5):
        b_ok.update()
    pred_ok = b_ok.predict(X)

    b_rb = _make_booster(X, y, **base)
    b_rb.update()
    with pytest.raises(flc.basic.FalcataError, match=r"(?i)bagging|goss"):
        b_rb.reset_parameter({"cuda_precision": "fp64", "bagging_freq": 1, "bagging_fraction": 0.5})
    for _ in range(5):
        b_rb.update()
    pred_rb = b_rb.predict(X)

    # Non-quantized float-atomic fp32 histograms have O(1e-6) scheduling noise, whereas losing
    # fp32 histograms on rollback would leave a much larger divergence or broken state.
    assert float(np.abs(pred_rb - pred_ok).max()) < 1e-4


def test_vector_leaf_nonquant_fp32_and_fp64_isolated():
    """Non-quantized multi-target vector-leaf fp64 and fp32 boosters stay isolated when constructed together."""
    rng = np.random.default_rng(29)
    X = rng.normal(size=(4000, 10)).astype(np.float32)
    Y = np.column_stack(
        [
            X[:, 0] + 0.5 * X[:, 1],
            X[:, 2] - X[:, 3] * X[:, 4],
            0.3 * X[:, 5] + X[:, 0] * X[:, 2],
        ]
    ).astype(np.float32)

    base = {
        "device_type": "cuda",
        "objective": "multi_regression",
        "num_class": 3,
        "tree_mode": "vector_leaf",
        "use_quantized_grad": False,
        "cuda_plan": "auto,nonquant_hist_cost:off",
        "num_leaves": 15,
        "num_threads": 2,
        "verbose": -1,
    }

    # Test fp32 vector leaf stays unaffected when an fp64 booster is constructed and reset beside it
    p32 = {**base, "cuda_precision": "fp32"}
    p64 = {**base, "cuda_precision": "fp64"}

    ref32 = flc.Booster(p32, flc.Dataset(X, Y, params=p32).construct())
    for _ in range(6):
        ref32.update()
    pred_ref32 = ref32.predict(X)

    b32 = flc.Booster(p32, flc.Dataset(X, Y, params=p32).construct())
    b32.update()
    b64 = flc.Booster(p64, flc.Dataset(X, Y, params=p64).construct())
    b64.update()
    b64.reset_parameter({"cuda_precision": "fp32"})
    for _ in range(5):
        b32.update()
        b64.update()
    pred_b32 = b32.predict(X)

    assert float(np.abs(pred_b32 - pred_ref32).max()) < 1e-4

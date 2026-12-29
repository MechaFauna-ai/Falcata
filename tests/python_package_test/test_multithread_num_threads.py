"""Thread-safety tests for concurrent calls with distinct ``num_threads`` (#1509)."""

import ctypes
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB


def test_concurrent_sparse_dataset_construct_varying_num_threads():
    """Issue #1509: concurrent sparse Dataset.construct() with different num_threads must not crash."""
    # Run in a subprocess so any regression produces a clean pytest failure instead of aborting the runner.
    script = textwrap.dedent(
        """
        import threading
        import numpy as np
        import falcata as flc

        rng = np.random.default_rng(0)
        X = np.where(rng.random((6000, 30)) < 0.9, 0.0, rng.normal(size=(6000, 30)))
        y = X[:, 0].copy()
        errors = []

        def work(seed):
            try:
                r = np.random.default_rng(seed)
                for _ in range(100):
                    threads = int(r.choice([1, 2, 3, 5, 8, 16]))
                    flc.Dataset(X, y, params={"device_type": "cpu", "verbose": -1, "num_threads": threads}).construct()
            except BaseException as exc:
                errors.append(exc)

        workers = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        assert not errors, errors
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"


def test_concurrent_train_and_predict_determinism():
    """Concurrent training & prediction with distinct num_threads match sequential references bit-for-bit."""
    rng = np.random.default_rng(42)
    X_sparse = np.where(rng.random((1500, 24)) < 0.9, 0.0, rng.normal(size=(1500, 24)))
    X_dense = rng.normal(size=(1500, 24))
    y_reg = (X_sparse[:, 0] + 0.5 * X_dense[:, 1]).astype(np.float32)
    y_bin = (y_reg > 0).astype(np.float32)
    y_multi = np.digitize(y_reg, [-0.5, 0.5]).astype(np.float32)

    configs = [
        (X_sparse, y_bin, {"objective": "binary", "num_threads": 1, "force_col_wise": True}),
        (X_sparse, y_reg, {"objective": "regression", "num_threads": 2, "force_row_wise": True}),
        (X_dense, y_multi, {"objective": "multiclass", "num_class": 3, "num_threads": 4, "force_col_wise": True}),
        (X_dense, y_bin, {"objective": "binary", "num_threads": 8, "force_row_wise": True}),
    ]

    def run_one(X, y, extra):
        params = {
            "verbose": -1,
            "deterministic": True,
            "seed": 123,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "device_type": "cpu",
            **extra,
        }
        ds = flc.Dataset(
            X,
            y,
            params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": params["num_threads"]},
        ).construct()
        bst = flc.train(params, ds, num_boost_round=10)
        return bst.predict(X, num_threads=params["num_threads"], device="cpu")

    refs = [run_one(X, y, extra) for X, y, extra in configs]
    got = [None] * len(configs)
    errors = []

    def worker(idx):
        try:
            X, y, extra = configs[idx]
            for _ in range(3):
                got[idx] = run_one(X, y, extra)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(configs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    for idx, (ref, actual) in enumerate(zip(refs, got, strict=True)):
        np.testing.assert_array_equal(actual, ref, err_msg=f"mismatch in config {idx}")


@pytest.mark.parametrize("cross_thread", [False, True])
def test_interleaved_boosters_distinct_num_threads(cross_thread):
    """Two Boosters with different num_threads interleaved on one thread or across threads stay exact."""
    rng = np.random.default_rng(7)
    X = np.where(rng.random((1000, 20)) < 0.85, 0.0, rng.normal(size=(1000, 20)))
    y = (X[:, 0] - 0.3 * X[:, 1] > 0).astype(np.float32)

    base = {
        "verbose": -1,
        "deterministic": True,
        "seed": 9,
        "objective": "binary",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
    }
    ref_ds1 = flc.Dataset(
        X, y, params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": 1}
    ).construct()
    ref1 = flc.train({**base, "num_threads": 1, "force_col_wise": True}, ref_ds1, num_boost_round=8).predict(
        X, num_threads=1, device="cpu"
    )
    ref_ds8 = flc.Dataset(
        X, y, params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": 8}
    ).construct()
    ref8 = flc.train({**base, "num_threads": 8, "force_row_wise": True}, ref_ds8, num_boost_round=8).predict(
        X, num_threads=8, device="cpu"
    )

    ds1 = flc.Dataset(
        X, y, params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": 1}
    ).construct()
    ds8 = flc.Dataset(
        X, y, params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": 8}
    ).construct()
    b1 = flc.Booster(params={**base, "num_threads": 1, "force_col_wise": True}, train_set=ds1)
    b8 = flc.Booster(params={**base, "num_threads": 8, "force_row_wise": True}, train_set=ds8)

    if not cross_thread:
        for _ in range(8):
            b1.update()
            b8.update()
    else:
        errors = []

        def finish(bst):
            try:
                for _ in range(8):
                    bst.update()
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=finish, args=(b1,))
        t8 = threading.Thread(target=finish, args=(b8,))
        t1.start()
        t8.start()
        t1.join()
        t8.join()
        assert not errors, errors

    np.testing.assert_array_equal(b1.predict(X, num_threads=1, device="cpu"), ref1)
    np.testing.assert_array_equal(b8.predict(X, num_threads=8, device="cpu"), ref8)


def test_sequence_dataset_and_custom_objective_do_not_leak_tls():
    """Sequence Dataset construction and custom-objective training must not leak thread-local num_threads."""
    get_default = getattr(_LIB, "OMP_GET_DEFAULT_NUM_THREADS", None)
    set_threads = getattr(_LIB, "OMP_SET_NUM_THREADS", None)
    if get_default is None or set_threads is None:
        pytest.skip("this build does not export OMP_GET_DEFAULT_NUM_THREADS")
    get_default.restype = ctypes.c_int
    set_threads.argtypes = [ctypes.c_int]

    class SimpleSeq(flc.Sequence):
        def __init__(self, data, batch_size=200):
            self.data = data
            self.batch_size = batch_size

        def __getitem__(self, idx):
            return self.data[idx]

        def __len__(self):
            return len(self.data)

    rng = np.random.default_rng(11)
    X = rng.normal(size=(600, 8))
    y = (X[:, 0] > 0).astype(np.float32)

    prev = get_default()
    try:
        set_threads(-1)
        assert get_default() == -1
        ds_seq = flc.Dataset(
            SimpleSeq(X),
            label=y,
            params={"device_type": "cpu", "verbose": -1, "min_data_in_leaf": 5, "num_threads": 2},
        ).construct()
        assert get_default() == -1

        def custom_obj(preds, train_data):
            labels = train_data.get_label()
            p = 1.0 / (1.0 + np.exp(-preds))
            return p - labels, np.maximum(p * (1.0 - p), 1e-6)

        bst = flc.train(
            {
                "objective": custom_obj,
                "verbose": -1,
                "num_leaves": 7,
                "min_data_in_leaf": 5,
                "num_threads": 2,
                "device_type": "cpu",
            },
            ds_seq,
            num_boost_round=5,
        )
        assert get_default() == -1
        preds = bst.predict(X, num_threads=2, device="cpu")
        assert np.all(np.isfinite(preds))
        assert get_default() == -1
    finally:
        set_threads(prev)

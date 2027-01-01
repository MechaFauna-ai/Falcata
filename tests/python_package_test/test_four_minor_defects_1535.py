# coding: utf-8
"""Regression tests for GitHub issue #1535 (four minor defects)."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


# ---------------------------------------------------------------------------
# Defect 1: Damaged compressor pickles must raise cleanly without double-free
# ---------------------------------------------------------------------------


def test_damaged_add_pickle_no_double_free() -> None:
    """Exact #1535 item 1 reproducer + missing keys / bad types in subprocess."""
    script = textwrap.dedent(
        """
        import gc
        import pickle
        import numpy as np
        import falcata as flc

        X = np.random.default_rng(0).normal(size=(200, 4))
        bst = flc.train({"device_type": "cpu", "verbose": -1, "num_leaves": 4}, flc.Dataset(X, X[:, 0]), 2)
        model = flc.compress(bst, "add")

        # 1. Exact reproducer from #1535: delete "mode"
        for missing_key in ("mode", "stats", "payload"):
            state = model.__getstate__()
            del state[missing_key]
            broken = type(model).__new__(type(model))
            try:
                broken.__setstate__(state)
                raise AssertionError(f"Expected KeyError for missing {missing_key!r}")
            except KeyError:
                pass
            del broken
            gc.collect()

        # 2. Bad state type and bad payload type/bytes
        for bad_state, exc_type in (
            (None, TypeError),
            ([], TypeError),
            ({"payload": None, "mode": "exact", "stats": model.stats}, TypeError),
            ({"payload": b"not-an-add-payload", "mode": "exact", "stats": model.stats}, flc.basic.FalcataError),
            ({"payload": model.to_bytes()[:10], "mode": "exact", "stats": model.stats}, flc.basic.FalcataError),
        ):
            broken = type(model).__new__(type(model))
            try:
                broken.__setstate__(bad_state)
                raise AssertionError(f"Expected {exc_type} for {bad_state!r}")
            except exc_type:
                pass
            del broken
            gc.collect()

        # 3. Calling __setstate__ on an already-live AddModel must not leak or double-free
        live = flc.compress(bst, "add")
        bad = live.__getstate__()
        del bad["mode"]
        try:
            live.__setstate__(bad)
            raise AssertionError("Expected KeyError")
        except KeyError:
            pass
        # Live model must still predict cleanly after failed __setstate__
        np.testing.assert_allclose(live.predict(X), model.predict(X), atol=1e-12)

        # Valid __setstate__ replacement on a live model must also work cleanly
        live.__setstate__(model.__getstate__())
        np.testing.assert_allclose(live.predict(X), model.predict(X), atol=1e-12)
        del live
        gc.collect()

        # Valid pickle round-trip still works
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(restored.predict(X), model.predict(X), atol=1e-12)
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_damaged_auto_and_tensor_compressor_pickles_no_double_free() -> None:
    """Audit companion: AutoCompressedModel and CompiledTensorModel damaged __setstate__."""
    script = textwrap.dedent(
        """
        import gc
        import pickle
        import numpy as np
        import falcata as flc

        X = np.random.default_rng(1).normal(size=(200, 4))
        bst = flc.train({"device_type": "cpu", "verbose": -1, "num_leaves": 4}, flc.Dataset(X, X[:, 0]), 2)

        # AutoCompressedModel
        auto_m = flc.compress(bst, "auto", device="cpu", allow_aot=False)
        for bad_state, exc_type in (
            ({}, KeyError),
            (None, TypeError),
            ({"payload": 123}, TypeError),
            ({"payload": b"corrupt"}, flc.basic.FalcataError),
        ):
            broken = type(auto_m).__new__(type(auto_m))
            try:
                broken.__setstate__(bad_state)
                raise AssertionError(f"Expected {exc_type}")
            except exc_type:
                pass
            del broken
            gc.collect()
        restored_auto = pickle.loads(pickle.dumps(auto_m))
        np.testing.assert_allclose(restored_auto.predict(X), auto_m.predict(X), atol=1e-6)

        # CompiledTensorModel
        tm = flc.compress(bst, "compiler-tensor")
        orig_state = tm.__getstate__()
        orig_keys = set(orig_state.keys())
        for bad_state, exc_type in (
            (None, TypeError),
            ({"_native_tensor_bytes": 123}, TypeError),
            ({"_native_tensor_bytes": b"bad"}, flc.basic.FalcataError),
        ):
            broken = type(tm).__new__(type(tm))
            try:
                broken.__setstate__(bad_state)
                raise AssertionError(f"Expected {exc_type}")
            except exc_type:
                pass
            del broken
            gc.collect()
        # __setstate__ must not mutate caller's state dict
        tm2 = type(tm).__new__(type(tm))
        tm2.__setstate__(orig_state)
        assert set(orig_state.keys()) == orig_keys
        np.testing.assert_allclose(tm2.predict(X), tm.predict(X), atol=1e-6)
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# Defect 2: Early-truncated text models must raise FalcataError, not 0 trees
# ---------------------------------------------------------------------------


def test_truncated_text_model_refused_everywhere_before_end_of_trees() -> None:
    """Every cut before 'end of trees' completes (and inside parameters) must raise."""
    X = np.random.default_rng(0).normal(size=(500, 4))
    text = flc.train({"device_type": "cpu", "verbose": -1}, flc.Dataset(X, X[:, 0]), 12).model_to_string()
    line = text.index("tree_sizes=")
    end = text.index("\n", line)
    eot = text.index("end of trees")

    # Exact cuts from issue #1535 plus boundary cuts around header, tree_sizes, and end of trees.
    critical_cuts = [
        0,
        1,
        text.index("feature_infos="),
        text.index("feature_infos=") + len("feature_infos=") + 5,
        line - 1,
        line,
        line + 1,
        line + len("tree_sizes"),
        line + len("tree_sizes="),
        line + len("tree_sizes=") + 1,
        line + len("tree_sizes=") + 8,
        end,
        end + 1,
        len(text) // 2,
        eot - 1,
        eot,
        eot + len("end of trees") - 1,
    ]
    for cut in critical_cuts:
        with pytest.raises(flc.basic.FalcataError, match=r"Model (format error|file doesn't)|Wrong size"):
            flc.Booster(model_str=text[:cut])

    # Truncation inside parameters: section must also be refused.
    if "\nparameters:\n" in text:
        p_idx = text.index("\nparameters:\n") + len("\nparameters:\n")
        eop_idx = text.index("\nend of parameters")
        for cut in (p_idx, (p_idx + eop_idx) // 2, eop_idx + len("\nend of param")):
            with pytest.raises(flc.basic.FalcataError, match="unterminated parameters section"):
                flc.Booster(model_str=text[:cut])

    # Complete model up through "end of trees\n" loads all 12 trees.
    assert flc.Booster(model_str=text[: eot + len("end of trees\n")]).num_trees() == 12
    assert flc.Booster(model_str=text).num_trees() == 12


def test_valid_zero_tree_text_model_still_loads() -> None:
    """Legitimate 0-tree models (with 'end of trees') must continue to load cleanly."""
    X = np.random.default_rng(0).normal(size=(50, 3))
    empty = flc.Booster(train_set=flc.Dataset(X, X[:, 0]), params={"device_type": "cpu", "verbose": -1})
    empty_text = empty.model_to_string()
    assert "\ntree_sizes=\n" in empty_text
    assert "end of trees" in empty_text

    loaded = flc.Booster(model_str=empty_text)
    assert loaded.num_trees() == 0

    # Even a 0-tree model truncated before "end of trees" must be refused.
    eot = empty_text.index("end of trees")
    for cut in (empty_text.index("tree_sizes="), eot, eot + len("end of trees") - 1):
        with pytest.raises(flc.basic.FalcataError, match="Model format error"):
            flc.Booster(model_str=empty_text[:cut])


# ---------------------------------------------------------------------------
# Defect 3: CUDA categorical training must not leak host/device memory
# ---------------------------------------------------------------------------


@_REQUIRES_CUDA
def test_cuda_categorical_no_host_memory_leak() -> None:
    """Exact #1535 item 3 reproducer: steady-state host RSS growth must be ~0 KiB/training."""
    script = textwrap.dedent(
        """
        import ctypes
        import gc
        import numpy as np
        import falcata as flc

        libc = ctypes.CDLL("libc.so.6")

        def resident_kib():
            gc.collect()
            libc.malloc_trim(0)
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * 4

        rng = np.random.default_rng(0)
        X = rng.normal(size=(20000, 20)).astype(np.float32)
        X[:, 19] = rng.integers(0, 200, 20000)
        y = X[:, 0] + X[:, 19] % 3
        params = {"device_type": "cuda", "num_threads": 2, "verbose": -1}
        data = flc.Dataset(X, y, categorical_feature=[19], params=params).construct()

        # Warm up CUDA allocator/context
        for _ in range(10):
            flc.train(params, data, 2)

        growth = []
        for _ in range(4):
            before = resident_kib()
            for _ in range(60):
                flc.train(params, data, 2)
            growth.append(round((resident_kib() - before) / 60.0, 2))
        print("GROWTH", growth, flush=True)
        # Previously leaked ~6.0 KiB/training in every single window.
        assert max(growth[1:]) < 2.0, f"Host RSS still growing per categorical training: {growth}"
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# Defect 4: CPU training in a forked child after parent training must not hang
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fork() only")
def test_forked_child_cpu_train_update_and_compressors_do_not_hang() -> None:
    """Exact #1535 item 4 reproducer + inherited booster update + compressors + nested fork."""
    script = textwrap.dedent(
        """
        import multiprocessing as mp
        import numpy as np
        import falcata as flc

        X = np.random.default_rng(0).normal(size=(5000, 5))
        y = X[:, 0]
        params = {"device_type": "cpu", "verbose": -1, "num_threads": 4}

        # Train in parent with 4 threads (initializes OpenMP pool) and keep training boosters
        # for both row-wise (MultiValBinWrapper) and col-wise histogram paths
        parent_ds = flc.Dataset(X, y, params=params).construct()
        parent_bst = flc.train({**params, "force_row_wise": True}, parent_ds, 5, keep_training_booster=True)
        parent_bst_col = flc.train({**params, "force_col_wise": True}, parent_ds, 5, keep_training_booster=True)
        parent_mean = float(np.mean(parent_bst.predict(X[:10], device="cpu", num_threads=4)))
        add_m = flc.compress(parent_bst, "add")
        tensor_m = flc.compress(parent_bst, "compiler-tensor")

        def train_and_predict(out_q):
            # Fresh training + prediction
            bst = flc.train(params, flc.Dataset(X, y, params=params), 5)
            preds = bst.predict(X[:10], device="cpu", num_threads=4)
            # Continuing inherited boosters exercises cached num_threads_ in MultiValBinWrapper & ParallelPartitionRunner
            parent_bst.update()
            parent_bst_col.update()
            # Explicit-thread compressor predictions on 5,000 rows
            add_p = add_m.predict(X, num_threads=4)
            ten_p = tensor_m.predict(X, num_threads=4)
            out_q.put((
                bst.num_trees(),
                parent_bst.num_trees(),
                parent_bst_col.num_trees(),
                float(np.mean(preds)),
                bool(np.all(np.isfinite(add_p)) and np.all(np.isfinite(ten_p))),
            ))

        ctx = mp.get_context("fork")
        q = ctx.Queue()
        child = ctx.Process(target=train_and_predict, args=(q,))
        child.start()
        child.join(30)
        if child.is_alive():
            child.kill()
            child.join()
            raise AssertionError("Forked child hung after parent OpenMP training")
        assert child.exitcode == 0, f"Child failed with exitcode={child.exitcode}"
        n_trees, upd_trees, upd_col_trees, child_mean, comp_ok = q.get(timeout=5)
        assert n_trees == 5
        assert upd_trees == 6
        assert upd_col_trees == 6
        assert comp_ok
        assert abs(child_mean - parent_mean) < 1e-6, (child_mean, parent_mean)

        # Nested fork: grandchild must also not hang
        def fork_grandchild(gq):
            gc_proc = ctx.Process(target=train_and_predict, args=(gq,))
            gc_proc.start()
            gc_proc.join(30)
            if gc_proc.is_alive():
                gc_proc.kill()
                gc_proc.join()
                raise AssertionError("Grandchild hung")
            assert gc_proc.exitcode == 0

        gq = ctx.Queue()
        p2 = ctx.Process(target=fork_grandchild, args=(gq,))
        p2.start()
        p2.join(30)
        if p2.is_alive():
            p2.kill()
            p2.join()
            raise AssertionError("Child spawning grandchild hung")
        assert p2.exitcode == 0
        gn_trees, _, _, _, gcomp_ok = gq.get(timeout=5)
        assert gn_trees == 5 and gcomp_ok
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fork() only")
def test_fork_before_pool_init_preserves_multithreading() -> None:
    """Forking before an OpenMP pool is spawned (including after 1-thread train + 1-row predict) keeps max_threads=-1."""
    script = textwrap.dedent(
        """
        import ctypes
        import multiprocessing as mp
        import sys
        import numpy as np
        import falcata as flc

        X = np.random.default_rng(0).normal(size=(1000, 4))
        y = X[:, 0]

        def read_os_threads():
            if not sys.platform.startswith("linux"):
                return -1
            with open("/proc/self/stat") as f:
                data = f.read()
            fields = data[data.rfind(")") + 1 :].split()
            return int(fields[17])

        def child_fn(q):
            out = ctypes.c_int(0)
            flc.basic._LIB.FLC_GetMaxThreads(ctypes.byref(out))
            max_t = out.value
            bst = flc.train({"device_type": "cpu", "verbose": -1, "num_threads": 2}, flc.Dataset(X, y), 3)
            q.put((max_t, bst.num_trees()))

        ctx = mp.get_context("fork")

        # Case 1: fork before any Falcata training
        q1 = ctx.Queue()
        p1 = ctx.Process(target=child_fn, args=(q1,))
        p1.start()
        p1.join(30)
        assert not p1.is_alive() and p1.exitcode == 0
        max_t1, nt1 = q1.get(timeout=5)
        q1.close()
        q1.join_thread()
        assert max_t1 == -1, f"Expected max_threads=-1 before parent OpenMP init, got {max_t1}"
        assert nt1 == 3

        # Case 2: 1-thread train keeps g_omp_multi_thread_used=false regardless of non-OpenMP threads
        bst1 = flc.train({"device_type": "cpu", "verbose": -1, "num_threads": 1}, flc.Dataset(X, y), 2)
        q2 = ctx.Queue()
        p2 = ctx.Process(target=child_fn, args=(q2,))
        p2.start()
        p2.join(30)
        assert not p2.is_alive() and p2.exitcode == 0
        max_t2, nt2 = q2.get(timeout=5)
        q2.close()
        q2.join_thread()
        assert max_t2 == -1, f"Expected max_threads=-1 after 1-thread train, got {max_t2}"
        assert nt2 == 3

        # Case 3: 1-row predict(num_threads=4) does not spawn OpenMP worker threads; when the
        # parent process has only 1 OS thread on Linux, OnForkPrepare must not downgrade children.
        _ = bst1.predict(X[:1], device="cpu", num_threads=4)
        parent_os_threads = read_os_threads()
        q3 = ctx.Queue()
        p3 = ctx.Process(target=child_fn, args=(q3,))
        p3.start()
        p3.join(30)
        assert not p3.is_alive() and p3.exitcode == 0
        max_t3, nt3 = q3.get(timeout=5)
        q3.close()
        q3.join_thread()
        if parent_os_threads == 1:
            assert max_t3 == -1, f"Expected max_threads=-1 when parent has 1 OS thread, got {max_t3}"
        assert nt3 == 3
        print("OK")
        """
    )
    # Keep BLAS libraries single-threaded in the child test process so their background threads
    # do not inflate /proc/self/stat's OS thread count in Case 3.
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout

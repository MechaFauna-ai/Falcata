# coding: utf-8
"""Tests for Issue #1228 Metal vector coverage, sparse columns, and predict observability."""

import ctypes
import mmap
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

import falcata as flc
from falcata.basic import _LIB


def _has_metal():
    try:
        out = ctypes.c_int(0)
        if _LIB.FLC_HasMetalPredictor(ctypes.byref(out)) == 0:
            return bool(out.value)
        return False
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_metal(), reason="Apple Metal GPU unavailable")


def _load_c_lib():
    return _LIB


def _predict_auto_ex(
    booster,
    X,
    device_mode=3,
    deterministic=1,
    predict_type=0,
    parameter="",
    is_row_major=1,
    start_iteration=0,
    num_iteration=-1,
):
    """Call FLC_BoosterPredictForMatAutoEx directly and return (preds, telemetry_dict)."""
    lib = _load_c_lib()
    fn = lib.FLC_BoosterPredictForMatAutoEx
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int

    if is_row_major:
        arr = np.ascontiguousarray(X)
    else:
        arr = np.asfortranarray(X)
    dtype = 0 if arr.dtype == np.float32 else 1
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64, order="C" if is_row_major else "F")
        dtype = 1

    nrow, ncol = arr.shape
    num_class = booster.num_model_per_iteration()
    if predict_type == 2:
        n_iter = num_iteration if num_iteration > 0 else booster.current_iteration()
        per_row = n_iter * num_class
    else:
        # Query exact per-row prediction size via FLC_BoosterCalcNumPredict
        calc_fn = lib.FLC_BoosterCalcNumPredict
        calc_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
        ]
        calc_fn.restype = ctypes.c_int
        per_row_c = ctypes.c_int64(0)
        assert calc_fn(booster._handle, 1, predict_type, start_iteration, num_iteration, ctypes.byref(per_row_c)) == 0
        per_row = per_row_c.value

    out = np.empty(nrow * per_row, dtype=np.float64)
    selected = ctypes.c_int(0)
    cpu_rows = ctypes.c_int64(0)
    cuda_rows = ctypes.c_int64(0)
    metal_rows = ctypes.c_int64(0)
    reason_len = ctypes.c_int64(0)
    reason_buf = ctypes.create_string_buffer(256)
    diag = (ctypes.c_double * 6)()
    out_len = ctypes.c_int64(0)

    ret = fn(
        booster._handle,
        arr.ctypes.data_as(ctypes.c_void_p),
        dtype,
        nrow,
        ncol,
        is_row_major,
        predict_type,
        start_iteration,
        num_iteration,
        parameter.encode("utf-8"),
        device_mode,
        deterministic,
        None,
        ctypes.byref(selected),
        ctypes.byref(cpu_rows),
        ctypes.byref(cuda_rows),
        ctypes.byref(metal_rows),
        len(reason_buf),
        ctypes.byref(reason_len),
        reason_buf,
        diag,
        ctypes.byref(out_len),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert ret == 0
    return out[: out_len.value], {
        "selected_backend": selected.value,
        "cpu_rows": cpu_rows.value,
        "cuda_rows": cuda_rows.value,
        "metal_rows": metal_rows.value,
        "fallback_reason": reason_buf.value.decode("utf-8"),
        "reason_len": reason_len.value,
    }


def _run_subprocess_check(code):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("python-package")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


# ============================================================================
# Item 1: Vector histogram admission budget uses sampled feature count
# ============================================================================
def test_vector_hist_budget_sampled_features_and_overbudget_control():
    # Exact #1228 reproducer: 4096 x 1024, num_class=8, num_leaves=31, feature_fraction=0.25 -> 72 MiB <= 256 MiB.
    code_fit = """
import numpy as np
import falcata as flc
rng = np.random.default_rng(42)
X = rng.standard_normal((4096, 1024), dtype=np.float32)
Y = rng.standard_normal((4096, 8), dtype=np.float32)
ds = flc.Dataset(X, label=Y)
params = dict(
    device_type="metal",
    objective="multi_regression",
    num_class=8,
    tree_mode="vector_leaf",
    num_leaves=31,
    feature_fraction=0.25,
    seed=7,
    num_threads=6,
    verbosity=1,
)
b1 = flc.train(params, ds, num_boost_round=3)
b2 = flc.train(params, flc.Dataset(X, label=Y), num_boost_round=3)
p1 = b1.predict(X[:256], raw_score=True)
p2 = b2.predict(X[:256], raw_score=True)
assert np.array_equal(p1, p2), f"non-deterministic repeat: max diff {np.max(np.abs(p1 - p2))}"
print("REPEAT_OK")
"""
    rc, out = _run_subprocess_check(code_fit)
    assert rc == 0, out
    assert "REPEAT_OK" in out, out
    assert "falling back to CPU vector-leaf learner" not in out, (
        f"Unexpected CPU fallback with feature_fraction=0.25:\n{out}"
    )

    # Over-budget control: feature_fraction=1.0 -> 288 MiB > 256 MiB -> falls back cleanly with warning
    # and matches CPU vector-leaf training identically (RNG consumed only once!).
    code_over = """
import numpy as np
import falcata as flc
rng = np.random.default_rng(42)
X = rng.standard_normal((4096, 1024), dtype=np.float32)
Y = rng.standard_normal((4096, 8), dtype=np.float32)
base = dict(
    objective="multi_regression",
    num_class=8,
    tree_mode="vector_leaf",
    num_leaves=31,
    feature_fraction=1.0,
    seed=7,
    num_threads=6,
    verbosity=1,
)
bm = flc.train({**base, "device_type": "metal"}, flc.Dataset(X, label=Y), num_boost_round=2)
bc = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=Y), num_boost_round=2)
pm = bm.predict(X[:128], raw_score=True)
pc = bc.predict(X[:128], raw_score=True)
max_diff = float(np.max(np.abs(pm - pc)))
assert max_diff < 1e-10, f"Over-budget fallback mismatch vs CPU: {max_diff}"
print("OVERBUDGET_OK")
"""
    rc2, out2 = _run_subprocess_check(code_over)
    assert rc2 == 0, out2
    assert "OVERBUDGET_OK" in out2, out2
    assert "exceeds 256 MiB" in out2, f"Expected budget fallback warning for feature_fraction=1.0:\n{out2}"


# ============================================================================
# Item 2: Shared vector prediction across output tiles + on-demand leaf packing
# ============================================================================
@pytest.mark.parametrize("D", [2, 8, 9, 16, 17, 32, 64, 130])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vector_predict_shared_tiles_parity_and_on_demand_packing(D, dtype):
    rng = np.random.default_rng(123 + D)
    X_train = rng.standard_normal((512, 16)).astype(dtype)
    base_y = X_train[:, :4].astype(np.float32)
    Y_train = np.hstack([base_y] + [base_y * (0.01 * (k + 1)) for k in range((D - 1) // 4 + 1)])[:, :D]
    Y_train = np.ascontiguousarray(Y_train, dtype=np.float32)

    X_test = rng.standard_normal((1024, 16)).astype(dtype)
    X_test[0, 0] = np.nan
    X_test[1, 1] = 0.0

    params = {
        "device_type": "metal",
        "objective": "multi_regression",
        "num_class": D,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "sketch_method": "top_k",
        "sketch_outputs": min(4, D),
        "learning_rate": 0.1,
        "seed": 7,
        "verbosity": -1,
    }
    booster = flc.train(params, flc.Dataset(X_train, label=Y_train), num_boost_round=13)

    # Order exercises on-demand packing: leaf-only -> fast -> deterministic on the SAME booster!
    cpu_leaf = booster.predict(X_test, pred_leaf=True, device="cpu")
    metal_leaf, tel_leaf = _predict_auto_ex(booster, X_test, device_mode=3, deterministic=1, predict_type=2)
    assert tel_leaf["metal_rows"] == len(X_test)
    assert tel_leaf["cpu_rows"] == 0
    np.testing.assert_array_equal(metal_leaf.reshape(cpu_leaf.shape), cpu_leaf)

    cpu_raw = booster.predict(X_test, raw_score=True, device="cpu")
    metal_fast, tel_fast = _predict_auto_ex(booster, X_test, device_mode=3, deterministic=0, predict_type=1)
    assert tel_fast["metal_rows"] == len(X_test)
    assert tel_fast["cpu_rows"] == 0
    np.testing.assert_allclose(metal_fast.reshape(cpu_raw.shape), cpu_raw, rtol=1e-9, atol=1e-10)

    metal_det, tel_det = _predict_auto_ex(booster, X_test, device_mode=3, deterministic=1, predict_type=1)
    assert tel_det["metal_rows"] == len(X_test)
    assert tel_det["cpu_rows"] == 0
    # Deterministic binary64 addition in exact ascending tree order -> bit-identical to CPU!
    np.testing.assert_array_equal(metal_det.reshape(cpu_raw.shape), cpu_raw)


def test_vector_predict_shared_tiles_with_categorical_and_single_tree():
    rng = np.random.default_rng(99)
    n_train, n_test, D = 512, 512, 16  # D=16 (d_tiles=2, power of 2) exercises shared traversal in det & fast!
    X_train = rng.standard_normal((n_train, 10)).astype(np.float32)
    X_train[:, 0] = rng.integers(0, 12, size=n_train).astype(np.float32)
    X_test = rng.standard_normal((n_test, 10)).astype(np.float32)
    X_test[:, 0] = rng.integers(0, 12, size=n_test).astype(np.float32)
    Y_train = rng.standard_normal((n_train, D)).astype(np.float32)
    Y_train += np.isin(X_train[:, 0:1], [3.0, 7.0, 10.0]) * 5.0

    ds = flc.Dataset(X_train, label=Y_train, categorical_feature=[0])
    params = {
        "device_type": "metal",
        "objective": "multi_regression",
        "num_class": D,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "sketch_method": "top_k",
        "sketch_outputs": 4,
        "verbosity": -1,
        "seed": 11,
    }
    booster = flc.train(params, ds, num_boost_round=1)
    model_dump = booster.dump_model()
    tree_str = str(model_dump["tree_info"][0]["tree_structure"])
    assert "'decision_type': '=='" in tree_str, "Expected a categorical split in the trained tree"

    cpu_raw = booster.predict(X_test, raw_score=True, device="cpu")
    metal_fast, tel_fast = _predict_auto_ex(booster, X_test, device_mode=3, deterministic=0, predict_type=1)
    assert tel_fast["metal_rows"] == n_test
    assert tel_fast["cpu_rows"] == 0
    np.testing.assert_allclose(metal_fast.reshape(cpu_raw.shape), cpu_raw, rtol=1e-9, atol=1e-10)

    metal_det, tel_det = _predict_auto_ex(booster, X_test, device_mode=3, deterministic=1, predict_type=1)
    assert tel_det["metal_rows"] == n_test
    assert tel_det["cpu_rows"] == 0
    np.testing.assert_array_equal(metal_det.reshape(cpu_raw.shape), cpu_raw)


# ============================================================================
# Item 3: SketchBoost segmented Metal refit parity & deterministic repeats
# ============================================================================
@pytest.mark.parametrize("D", [24, 64, 128])
@pytest.mark.parametrize("bagging", [False, True])
def test_sketchboost_metal_refit_parity_and_determinism(D, bagging):
    rng = np.random.default_rng(700 + D + int(bagging))
    n_rows, n_cols = 4096, 16
    X = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    latent = X[:, :4] @ rng.standard_normal((4, D)).astype(np.float32)
    Y = (latent + 0.2 * rng.standard_normal((n_rows, D)).astype(np.float32)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=n_rows).astype(np.float32)

    base = {
        "objective": "multi_regression",
        "num_class": D,
        "tree_mode": "vector_leaf",
        "num_leaves": 15,
        "sketch_method": "random_proj",
        "sketch_outputs": 8,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "seed": 17,
        "verbosity": -1,
    }
    if bagging:
        base.update({"bagging_fraction": 0.75, "bagging_freq": 1})

    bm1 = flc.train({**base, "device_type": "metal"}, flc.Dataset(X, label=Y, weight=w), num_boost_round=4)
    bm2 = flc.train({**base, "device_type": "metal"}, flc.Dataset(X, label=Y, weight=w), num_boost_round=4)
    bc = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, label=Y, weight=w), num_boost_round=4)

    pm1 = bm1.predict(X[:256], raw_score=True, device="cpu")
    pm2 = bm2.predict(X[:256], raw_score=True, device="cpu")
    pc = bc.predict(X[:256], raw_score=True, device="cpu")

    # Deterministic repeat on Metal is bit-exact!
    np.testing.assert_array_equal(pm1, pm2)
    # Tight numerical parity against CPU!
    np.testing.assert_allclose(pm1, pc, rtol=1e-4, atol=1e-4)


# ============================================================================
# Item 4: Sparse compressed columns in MetalTreeLearner
# ============================================================================
@pytest.mark.parametrize("density", [0.001, 0.01, 0.10])
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_metal_sparse_columns_parity_vs_dense_and_cpu(density, zero_as_missing):
    rng = np.random.default_rng(int(density * 10000) + int(zero_as_missing))
    n_rows, n_cols = 4096, 32
    X_csr = sparse.random(n_rows, n_cols, density=density, format="csr", random_state=rng, dtype=np.float32)
    X_dense = X_csr.toarray()
    # Inject explicit NaNs into ~1% of entries so implicit zeros + explicit NaNs are both tested.
    nan_rows = rng.choice(n_rows, size=32, replace=False)
    nan_cols = rng.integers(0, n_cols, size=32)
    X_dense[nan_rows, nan_cols] = np.nan
    X_csr_nan = sparse.csr_matrix(X_dense)

    coef = rng.standard_normal(n_cols).astype(np.float32)
    y = (np.nan_to_num(X_dense, nan=0.0) @ coef + 0.1 * rng.standard_normal(n_rows)).astype(np.float32)

    params_base = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
        "zero_as_missing": zero_as_missing,
        "seed": 42,
        "verbosity": -1,
    }

    bm_sparse = flc.train(
        {**params_base, "device_type": "metal"},
        flc.Dataset(X_csr_nan, label=y),
        num_boost_round=10,
    )
    bm_dense = flc.train(
        {**params_base, "device_type": "metal"},
        flc.Dataset(X_dense, label=y),
        num_boost_round=10,
    )
    bc_sparse = flc.train(
        {**params_base, "device_type": "cpu"},
        flc.Dataset(X_csr_nan, label=y),
        num_boost_round=10,
    )

    p_ms = bm_sparse.predict(X_dense[:512], device="cpu")
    p_md = bm_dense.predict(X_dense[:512], device="cpu")
    p_cs = bc_sparse.predict(X_dense[:512], device="cpu")

    np.testing.assert_allclose(p_ms, p_md, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_ms, p_cs, rtol=1e-4, atol=1e-4)


def test_metal_sparse_columns_mixed_bagging_and_i64_fallback():
    rng = np.random.default_rng(555)
    n_rows = 2048
    # Mix of 4 dense columns and 16 1%-sparse columns, plus bagging & an outlier gradient (triggers i64 hist).
    X_d = rng.standard_normal((n_rows, 4)).astype(np.float32)
    X_s = sparse.random(n_rows, 16, density=0.01, format="csr", random_state=rng, dtype=np.float32).toarray()
    X = np.hstack([X_d, X_s])
    y = (X[:, 0] * 1.5 - X[:, 1] + 2.0 * X[:, 5] + 0.2 * rng.standard_normal(n_rows)).astype(np.float32)
    y[0] = 1e6  # outlier triggers i64 histogram path (hist_sparse_cols_long)

    params = {
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.75,
        "seed": 21,
        "verbosity": -1,
    }
    bm = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=y), num_boost_round=6)
    bc = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    pm = bm.predict(X[:256], device="cpu")
    pc = bc.predict(X[:256], device="cpu")
    assert np.all(np.isfinite(pm))
    np.testing.assert_allclose(pm, pc, rtol=1e-3, atol=1.0)


# ============================================================================
# Item 5 & Item 6: FLC_BoosterPredictForMatAutoEx observability + COL_MAJOR R path
# ============================================================================
def test_predict_auto_ex_execution_telemetry_fallbacks_and_mixed_tail():
    rng = np.random.default_rng(314)
    X_train = rng.standard_normal((512, 12)).astype(np.float32)
    y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0).astype(np.float32)
    booster = flc.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.1, "verbosity": -1, "seed": 3},
        flc.Dataset(X_train, label=y_train),
        num_boost_round=30,
    )

    # 1. Pure Metal execution (scalar float64, row-major AND column-major R layout).
    X_f64 = rng.standard_normal((4096, 12)).astype(np.float64)
    cpu_norm = booster.predict(X_f64, device="cpu")
    cpu_raw = booster.predict(X_f64, raw_score=True, device="cpu")

    for is_rm in (1, 0):
        pred_norm, tel_n = _predict_auto_ex(
            booster, X_f64, device_mode=3, deterministic=1, predict_type=0, is_row_major=is_rm
        )
        assert tel_n["selected_backend"] == 3
        assert tel_n["metal_rows"] == 4096
        assert tel_n["cpu_rows"] == 0
        assert tel_n["cuda_rows"] == 0
        assert tel_n["fallback_reason"] == ""
        np.testing.assert_allclose(pred_norm, cpu_norm, rtol=1e-12, atol=1e-12)

        pred_raw, tel_r = _predict_auto_ex(
            booster, X_f64, device_mode=3, deterministic=1, predict_type=1, is_row_major=is_rm
        )
        assert tel_r["selected_backend"] == 3
        assert tel_r["metal_rows"] == 4096
        assert tel_r["cpu_rows"] == 0
        assert tel_r["fallback_reason"] == ""
        np.testing.assert_array_equal(pred_raw, cpu_raw)

    # 2. Known fallback: vector-leaf model with column-major input (is_row_major=0).
    Y_vec = rng.standard_normal((512, 4)).astype(np.float32)
    vec_booster = flc.train(
        {
            "device_type": "metal",
            "objective": "multi_regression",
            "num_class": 4,
            "tree_mode": "vector_leaf",
            "num_leaves": 15,
            "verbosity": -1,
            "seed": 5,
        },
        flc.Dataset(X_train, label=Y_vec),
        num_boost_round=10,
    )
    vec_cm_pred, tel_cm = _predict_auto_ex(
        vec_booster, X_f64[:256], device_mode=3, deterministic=1, predict_type=1, is_row_major=0
    )
    assert tel_cm["selected_backend"] == 3
    assert tel_cm["metal_rows"] == 0
    assert tel_cm["cpu_rows"] == 256
    assert tel_cm["fallback_reason"] == "vector_leaf_column_major"
    np.testing.assert_allclose(
        vec_cm_pred.reshape(256, 4), vec_booster.predict(X_f64[:256], raw_score=True, device="cpu"), atol=1e-12
    )

    # 3. Mixed GPU + CPU page-alignment tail: page-aligned mmap >= 4 MiB with non-page-multiple rows!
    page_sz = mmap.PAGESIZE
    ncol = 12
    row_bytes = ncol * 4  # 48 bytes/row; 16384 % 48 = 16 -> guaranteed non-zero tail!
    nrow_tail = 100003  # 4.8 MB >= 4 MiB threshold for nocopy partial prefix + CPU tail!
    buf = mmap.mmap(-1, ((nrow_tail * row_bytes + page_sz - 1) // page_sz) * page_sz)
    try:
        X_mm = np.frombuffer(buf, dtype=np.float32, count=nrow_tail * ncol).reshape(nrow_tail, ncol)
        X_mm[:] = rng.standard_normal((nrow_tail, ncol)).astype(np.float32)
        pred_mm, tel_mm = _predict_auto_ex(
            vec_booster, X_mm, device_mode=3, deterministic=1, predict_type=1, is_row_major=1
        )
        assert tel_mm["selected_backend"] == 3
        assert tel_mm["metal_rows"] > 0
        assert tel_mm["cpu_rows"] > 0
        assert tel_mm["metal_rows"] + tel_mm["cpu_rows"] == nrow_tail
        assert tel_mm["fallback_reason"] == "nocopy_page_tail"
        cpu_tail_ref = vec_booster.predict(X_mm[-256:], raw_score=True, device="cpu")
        np.testing.assert_array_equal(pred_mm.reshape(nrow_tail, 4)[-256:], cpu_tail_ref)
    finally:
        del X_mm
        buf.close()


def test_metal_sparse_rejected_candidate_order_and_level_batch_and_reset_config():
    """Verify Codex P1-1 (rejected sparse candidate ordering), Claude P1-1 (minority sparse),
    level-batched sparse growth (max_depth), and ResetConfig to oblivious."""
    rng = np.random.default_rng(1234)
    n_rows = 2048

    # Case A: sparse-backed column with 80% zeros (rejected because > 15% non-default)
    # preceding dense columns, with bagging -> dense_feats must stay sorted!
    c0 = np.zeros((n_rows, 1), dtype=np.float32)
    nz_idx = rng.choice(n_rows, size=n_rows // 5, replace=False)
    c0[nz_idx, 0] = rng.standard_normal(len(nz_idx)).astype(np.float32)
    X_dense_rest = rng.standard_normal((n_rows, 15)).astype(np.float32)
    X_a = sparse.csr_matrix(np.hstack([c0, X_dense_rest]))
    y_a = (2.0 * c0[:, 0] - 1.5 * X_dense_rest[:, 0] + X_dense_rest[:, 5] + 0.1 * rng.standard_normal(n_rows)).astype(
        np.float32
    )
    pa = {
        "objective": "regression",
        "num_leaves": 31,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.1,
        "seed": 42,
        "verbosity": -1,
    }
    bm_a = flc.train({**pa, "device_type": "metal"}, flc.Dataset(X_a, label=y_a), num_boost_round=8)
    bc_a = flc.train({**pa, "device_type": "cpu"}, flc.Dataset(X_a, label=y_a), num_boost_round=8)
    np.testing.assert_allclose(
        bm_a.predict(X_a.toarray()[:256], device="cpu"),
        bc_a.predict(X_a.toarray()[:256], device="cpu"),
        rtol=1e-4,
        atol=1e-4,
    )

    # Case B: all-sparse dataset with level-batched growth (max_depth=5) + ResetConfig -> oblivious!
    X_sp = sparse.random(n_rows, 24, density=0.02, format="csr", random_state=rng, dtype=np.float32)
    y_sp = (X_sp.toarray() @ rng.standard_normal(24) + 0.1 * rng.standard_normal(n_rows)).astype(np.float32)
    pb = {
        "objective": "regression",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.1,
        "seed": 7,
        "verbosity": -1,
    }
    bm_b = flc.train(
        {**pb, "device_type": "metal"},
        flc.Dataset(X_sp, label=y_sp),
        num_boost_round=8,
        keep_training_booster=True,
    )
    bc_b = flc.train({**pb, "device_type": "cpu"}, flc.Dataset(X_sp, label=y_sp), num_boost_round=8)
    np.testing.assert_allclose(
        bm_b.predict(X_sp.toarray()[:256], device="cpu"),
        bc_b.predict(X_sp.toarray()[:256], device="cpu"),
        rtol=1e-4,
        atol=1e-4,
    )

    # ResetConfig from sparse leaf-wise to oblivious must re-extract dense layout cleanly!
    bm_b.reset_parameter({"tree_growth": "oblivious", "max_depth": 4})
    bm_b.update()
    preds_obliv = bm_b.predict(X_sp.toarray()[:128], device="cpu")
    assert np.all(np.isfinite(preds_obliv))


def test_vector_over_budget_fallback_preserves_feature_sample_under_efb():
    """Verify Codex P1-2: feature_fraction < 1.0 over-budget fallback preserves ColSampler indices under EFB."""
    rng = np.random.default_rng(314)
    n_rows = 256
    # Sparse binary indicators trigger EFB bundling so inner features != valid feature positions!
    X_bin = (rng.random((n_rows, 400)) < 0.01).astype(np.float32)
    X_dense = rng.standard_normal((n_rows, 1100)).astype(np.float32)
    X = np.hstack([X_bin, X_dense])
    D = 8
    Y = (X[:, 400:404] @ rng.standard_normal((4, D)) + 0.1 * rng.standard_normal((n_rows, D))).astype(np.float32)
    # 1500 cols * 0.9 = 1350 active * 255 leaves * 256 * 9 * 4B = ~3.1 GB > 256 MiB -> triggers CPU fallback!
    params = {
        "objective": "multi_regression",
        "num_class": D,
        "tree_mode": "vector_leaf",
        "num_leaves": 255,
        "feature_fraction": 0.9,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 42,
        "verbosity": -1,
    }
    bm = flc.train({**params, "device_type": "metal"}, flc.Dataset(X, label=Y), num_boost_round=3)
    bc = flc.train({**params, "device_type": "cpu"}, flc.Dataset(X, label=Y), num_boost_round=3)
    np.testing.assert_allclose(
        bm.predict(X[:64], raw_score=True, device="cpu"),
        bc.predict(X[:64], raw_score=True, device="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )

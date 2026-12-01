# coding: utf-8
"""Bit-exact parity tests for native zero-copy float32 CPU FlatForest traversal."""

import ctypes
import hashlib

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _c_str, _safe_call

C_API_DTYPE_FLOAT32 = 0
C_API_PREDICT_NORMAL = 0
C_API_PREDICT_RAW_SCORE = 1


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _make_edge_matrix_f32(nrow: int, ncol: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((nrow, ncol), dtype=np.float32)
    fmax = np.finfo(np.float32).max
    fmin = np.finfo(np.float32).tiny
    fdenorm = np.nextafter(np.float32(0.0), np.float32(1.0))
    zt = np.float32(1e-35)
    edge_vals = [
        np.float32(np.nan),
        np.float32(-0.0),
        np.float32(0.0),
        np.float32(np.inf),
        np.float32(-np.inf),
        fmax,
        -fmax,
        fmin,
        -fmin,
        fdenorm,
        -fdenorm,
        zt,
        -zt,
        np.nextafter(zt, np.float32(np.inf)),
        np.nextafter(zt, np.float32(-np.inf)),
        np.nextafter(-zt, np.float32(np.inf)),
        np.nextafter(-zt, np.float32(-np.inf)),
        np.float32(1e-36),
        np.float32(-1e-36),
    ]
    for idx, val in enumerate(edge_vals):
        if idx < nrow:
            X[idx, idx % ncol] = val
    return np.ascontiguousarray(X)


def _predict_fastconfig_f32(
    booster: flc.Booster,
    X_f32: np.ndarray,
    raw_score: bool = False,
    start_iter: int = 0,
    num_iter: int = -1,
) -> np.ndarray:
    nrow, ncol = X_f32.shape
    pred_type = C_API_PREDICT_RAW_SCORE if raw_score else C_API_PREDICT_NORMAL
    fc = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_BoosterPredictForMatSingleRowFastInit(
            booster._handle,
            ctypes.c_int(pred_type),
            ctypes.c_int(start_iter),
            ctypes.c_int(num_iter),
            ctypes.c_int(C_API_DTYPE_FLOAT32),
            ctypes.c_int32(ncol),
            _c_str("num_threads=1"),
            ctypes.byref(fc),
        )
    )
    try:
        out_len = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterCalcNumPredict(
                booster._handle,
                ctypes.c_int(1),
                ctypes.c_int(pred_type),
                ctypes.c_int(start_iter),
                ctypes.c_int(num_iter),
                ctypes.byref(out_len),
            )
        )
        width = out_len.value
        out = np.empty((nrow, width), dtype=np.float64)
        for r in range(nrow):
            row = np.ascontiguousarray(X_f32[r : r + 1])
            row_out = np.empty(width, dtype=np.float64)
            _safe_call(
                _LIB.FLC_BoosterPredictForMatSingleRowFast(
                    fc,
                    row.ctypes.data_as(ctypes.c_void_p),
                    ctypes.byref(out_len),
                    row_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            out[r] = row_out
        return out[:, 0] if width == 1 else out
    finally:
        _safe_call(_LIB.FLC_FastConfigFree(fc))


@pytest.mark.parametrize(
    "objective,num_class",
    [("regression", 1), ("binary", 1), ("multiclass", 3), ("multiclass", 5)],
)
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_flat_f32_bit_exact_objectives_and_edges(objective, num_class, zero_as_missing):
    rng = np.random.default_rng(100 + int(zero_as_missing) + num_class)
    X_train = rng.standard_normal((500, 24), dtype=np.float32)
    X_train[rng.random(X_train.shape) < 0.15] = 0.0
    X_train[rng.random(X_train.shape) < 0.05] = np.nan

    params = {
        "objective": objective,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "zero_as_missing": zero_as_missing,
        "device_type": "cpu",
        "verbose": -1,
        "seed": 7,
        "num_threads": 4,
    }
    if objective == "regression":
        y = np.nan_to_num(X_train[:, 0]) * 2.0 - np.nan_to_num(X_train[:, 1])
    elif objective == "binary":
        y = (np.nan_to_num(X_train[:, 0]) + np.nan_to_num(X_train[:, 2]) > 0).astype(
            np.int32
        )
    else:
        params["num_class"] = num_class
        y = rng.integers(0, num_class, size=len(X_train))

    bst = flc.train(params, flc.Dataset(X_train, label=y), num_boost_round=16)

    # Also test exact thresholds from the trained model: nextafterf(t, +-inf)
    X_base = _make_edge_matrix_f32(128, 24, seed=42)
    tree_df = bst.trees_to_dataframe()
    split_rows = tree_df[tree_df["threshold"].notna()]
    for idx, (_, srow) in enumerate(split_rows.head(20).iterrows()):
        r = 25 + idx * 3
        if r + 2 >= len(X_base):
            break
        feat_name = srow["split_feature"]
        fidx = int(feat_name.split("_")[-1])
        tf32 = np.float32(srow["threshold"])
        X_base[r, fidx] = np.nextafter(tf32, np.float32(-np.inf))
        X_base[r + 1, fidx] = tf32
        X_base[r + 2, fidx] = np.nextafter(tf32, np.float32(np.inf))

    for nrow in (1, 7, 128):
        X_f32 = np.ascontiguousarray(X_base[:nrow])
        X_f64 = X_f32.astype(np.float64)
        X_f32_col = np.asfortranarray(X_f32)
        for raw_score in (False, True):
            for start_iter, num_iter in ((0, -1), (3, 7)):
                ref = bst.predict(
                    X_f64,
                    raw_score=raw_score,
                    start_iteration=start_iter,
                    num_iteration=num_iter,
                    device="cpu",
                    num_threads=4,
                )
                got_f32 = bst.predict(
                    X_f32,
                    raw_score=raw_score,
                    start_iteration=start_iter,
                    num_iteration=num_iter,
                    device="cpu",
                    num_threads=4,
                )
                got_col = bst.predict(
                    X_f32_col,
                    raw_score=raw_score,
                    start_iteration=start_iter,
                    num_iteration=num_iter,
                    device="cpu",
                    num_threads=4,
                )
                assert np.array_equal(got_f32, ref), (
                    f"f32 mismatch ({objective}, z={zero_as_missing}, n={nrow})"
                )
                assert _sha256(got_f32) == _sha256(ref)
                assert np.array_equal(got_col, ref)
                if nrow <= 7:
                    got_fc = _predict_fastconfig_f32(
                        bst,
                        X_f32,
                        raw_score=raw_score,
                        start_iter=start_iter,
                        num_iter=num_iter,
                    )
                    assert np.array_equal(got_fc, ref)
                    assert _sha256(got_fc) == _sha256(ref)


def test_flat_f32_wide_large_batch_and_wide_leaves():
    rng = np.random.default_rng(2026)
    # 500 features -> exercises tiled 4-tree ILP path (num_feature > 256)
    X_train = rng.standard_normal((600, 500), dtype=np.float32)
    y = X_train[:, 0] - 0.5 * X_train[:, 250] + X_train[:, 499]
    # num_leaves=150 > 128 exercises 12-byte FlatNodeF32 path alongside compact path
    bst_wide_leaves = flc.train(
        {
            "objective": "regression",
            "num_leaves": 150,
            "min_data_in_leaf": 2,
            "learning_rate": 0.1,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 3,
            "num_threads": 4,
        },
        flc.Dataset(X_train, label=y),
        num_boost_round=12,
    )
    X_test = _make_edge_matrix_f32(10000, 500, seed=99)
    ref = bst_wide_leaves.predict(
        X_test.astype(np.float64), device="cpu", num_threads=4
    )
    got = bst_wide_leaves.predict(X_test, device="cpu", num_threads=4)
    assert np.array_equal(got, ref)
    assert _sha256(got) == _sha256(ref)


def test_flat_f32_fallbacks_categorical_linear_padding_and_early_stop():
    rng = np.random.default_rng(77)
    X = rng.standard_normal((400, 8), dtype=np.float32)
    X[:, 0] = rng.integers(0, 6, size=400).astype(np.float32)
    y = (X[:, 0] == 2).astype(np.float32) + X[:, 1]

    # 1. Categorical tree fallback
    bst_cat = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 1,
        },
        flc.Dataset(X, label=y, categorical_feature=[0]),
        num_boost_round=10,
    )
    X_test = _make_edge_matrix_f32(64, 8, seed=11)
    assert np.array_equal(
        bst_cat.predict(X_test, device="cpu"),
        bst_cat.predict(X_test.astype(np.float64), device="cpu"),
    )

    # 2. Linear tree fallback
    bst_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 15,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=10,
    )
    assert np.array_equal(
        bst_lin.predict(X_test, device="cpu"),
        bst_lin.predict(X_test.astype(np.float64), device="cpu"),
    )

    # 3. Fewer columns (zero-padding fallback) & extra columns (strided direct path) & pred_leaf/pred_contrib/early_stop
    y_bin = (y > 0.5).astype(np.int32)
    bst_bin = flc.train(
        {
            "objective": "binary",
            "num_leaves": 31,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 2,
        },
        flc.Dataset(X, label=y_bin),
        num_boost_round=20,
    )
    X_narrow = np.ascontiguousarray(X_test[:, :5])
    assert np.array_equal(
        bst_bin.predict(X_narrow, predict_disable_shape_check=True, device="cpu"),
        bst_bin.predict(
            X_narrow.astype(np.float64), predict_disable_shape_check=True, device="cpu"
        ),
    )
    X_extra = np.ascontiguousarray(
        np.hstack([X_test, np.ones((64, 4), dtype=np.float32)])
    )
    assert np.array_equal(
        bst_bin.predict(X_extra, predict_disable_shape_check=True, device="cpu"),
        bst_bin.predict(
            X_extra.astype(np.float64), predict_disable_shape_check=True, device="cpu"
        ),
    )
    assert np.array_equal(
        bst_bin.predict(X_test, pred_leaf=True, device="cpu"),
        bst_bin.predict(X_test.astype(np.float64), pred_leaf=True, device="cpu"),
    )
    assert np.array_equal(
        bst_bin.predict(X_test, pred_contrib=True, device="cpu"),
        bst_bin.predict(X_test.astype(np.float64), pred_contrib=True, device="cpu"),
    )
    assert np.array_equal(
        bst_bin.predict(
            X_test,
            pred_early_stop=True,
            pred_early_stop_freq=4,
            pred_early_stop_margin=0.5,
            device="cpu",
        ),
        bst_bin.predict(
            X_test.astype(np.float64),
            pred_early_stop=True,
            pred_early_stop_freq=4,
            pred_early_stop_margin=0.5,
            device="cpu",
        ),
    )


def test_flat_f32_wide_multiclass_and_vector_leaf():
    rng = np.random.default_rng(314)
    # 300 features > 256 exercises tiled multiclass and tiled vector-leaf paths.
    X_wide = rng.standard_normal((400, 300), dtype=np.float32)
    y_mc = rng.integers(0, 5, size=len(X_wide))
    bst_mc = flc.train(
        {
            "objective": "multiclass",
            "num_class": 5,
            "num_leaves": 31,
            "device_type": "cpu",
            "verbose": -1,
            "seed": 5,
            "num_threads": 4,
        },
        flc.Dataset(X_wide, label=y_mc),
        num_boost_round=8,
    )
    X_wide_test = _make_edge_matrix_f32(64, 300, seed=19)
    for raw_score in (False, True):
        ref = bst_mc.predict(
            X_wide_test.astype(np.float64),
            raw_score=raw_score,
            device="cpu",
            num_threads=4,
        )
        got = bst_mc.predict(
            X_wide_test, raw_score=raw_score, device="cpu", num_threads=4
        )
        assert np.array_equal(got, ref)
        assert _sha256(got) == _sha256(ref)

    # Vector-leaf (multi_regression, leaf_value_dim=3) loaded from model string so it runs on CPU-only builds too
    for ncol in (24, 300):
        feat_names = " ".join(f"f{i}" for i in range(ncol))
        feat_infos = " ".join("none" for _ in range(ncol))
        trees_txt = []
        for t in range(5):
            if t == 4:
                trees_txt.append(
                    f"Tree={t}\n"
                    "num_leaves=1\n"
                    "num_cat=0\n"
                    "leaf_value_dim=3\n"
                    "leaf_value=0.125 -0.25 0.5\n"
                    "leaf_weight=1\n"
                    "leaf_count=1\n"
                    "is_linear=0\n"
                    "shrinkage=1\n"
                )
            else:
                f0 = (t * 7) % ncol
                f1 = (t * 13 + 1) % ncol
                trees_txt.append(
                    f"Tree={t}\n"
                    "num_leaves=3\n"
                    "num_cat=0\n"
                    f"split_feature={f0} {f1}\n"
                    "split_gain=1 1\n"
                    f"threshold={0.1 * (t + 1):.17g} {-0.05 * t:.17g}\n"
                    "decision_type=8 10\n"
                    "left_child=1 -2\n"
                    "right_child=-1 -3\n"
                    "leaf_value_dim=3\n"
                    f"leaf_value={0.3 + t} {-0.7 - t} {1.1 + t} {-0.2 + t} {0.4} {-0.9} {0.6} {0.8} {-0.1}\n"
                    "leaf_weight=1 1 1\n"
                    "leaf_count=1 1 1\n"
                    "internal_value=0 0\n"
                    "internal_weight=3 2\n"
                    "internal_count=3 2\n"
                    "is_linear=0\n"
                    "shrinkage=1\n"
                )
        model_str = (
            "tree\n"
            "version=v4\n"
            "num_class=3\n"
            "num_tree_per_iteration=1\n"
            "label_index=0\n"
            f"max_feature_idx={ncol - 1}\n"
            "objective=multi_regression num_class:3\n"
            f"feature_names={feat_names}\n"
            f"feature_infos={feat_infos}\n\n"
            + "\n".join(trees_txt)
            + "\nend of trees\n"
        )
        bst_vl = flc.Booster(model_str=model_str)
        X_vl_test = _make_edge_matrix_f32(64, ncol, seed=29 + ncol)
        for nrow in (1, 7, 64):
            sub = np.ascontiguousarray(X_vl_test[:nrow])
            ref = bst_vl.predict(sub.astype(np.float64), device="cpu", num_threads=4)
            got = bst_vl.predict(sub, device="cpu", num_threads=4)
            assert np.array_equal(got, ref)
            assert _sha256(got) == _sha256(ref)

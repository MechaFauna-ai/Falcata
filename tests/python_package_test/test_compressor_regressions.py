# coding: utf-8
"""Regression tests for compressor edge cases (MissingType, objectives, ADD, sklearn, serialization)."""

import pickle
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.compressor import compress
from falcata.compressor.add import AddModel, compress_add
from falcata.compressor.auto import AutoCompressedModel, compress_optimal
from falcata.compressor.lossless_encoding import LosslessEncodedModel, compress_lossless_encoding

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import scipy.sparse as sp

    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def _has_cuda() -> bool:
    try:
        return bool(flc.has_cuda_predictor())
    except Exception:
        return False


def _make_neg_threshold_data(n: int = 320, d: int = 6, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Shift features negative so trees learn negative split thresholds (e.g. thr < 0.0).
    X = rng.normal(loc=-2.5, scale=1.5, size=(n, d)).astype(np.float32)
    score = 1.4 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + 2.0
    y_bin = (score > np.median(score)).astype(np.float32)
    y_reg = score.astype(np.float32)
    return X, y_bin, y_reg


def _inject_nans_and_zeros(X: np.ndarray, seed: int = 19) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X_mod = X.copy()
    mask_nan = rng.random(X_mod.shape) < 0.25
    mask_zero = (~mask_nan) & (rng.random(X_mod.shape) < 0.25)
    X_mod[mask_nan] = np.nan
    X_mod[mask_zero] = 0.0
    # Ensure entire rows of NaNs, zeros, and exact kZeroThreshold=1e-35f boundary values exist.
    X_mod[0, :] = np.nan
    X_mod[1, :] = 0.0
    X_mod[2, :] = np.float32(1e-35)
    X_mod[3, :] = np.nextafter(np.float32(1e-35), np.float32(np.inf))
    X_mod[4, :] = np.nextafter(np.float32(-1e-35), np.float32(-np.inf))
    X_mod[8:16, 0] = 0.0
    X_mod[16:24, 1] = np.nan
    return X_mod


def test_missing_type_none_with_nans_at_predict_time() -> None:
    """When trained with no NaNs (MissingType::None), NaN at inference maps to 0.0 before comparing."""
    X_tr, y_bin, _ = _make_neg_threshold_data(n=300, d=6, seed=11)
    # No NaNs in training data => trees record MissingType::None on splits with negative thresholds.
    ds = flc.Dataset(X_tr, label=y_bin)
    bst = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 2,
        },
        ds,
        num_boost_round=12,
    )

    X_te_f32 = _inject_nans_and_zeros(X_tr[:64], seed=101)
    X_te_f64 = X_te_f32.astype(np.float64)
    ref_f32 = bst.predict(X_te_f32)
    ref_f64 = bst.predict(X_te_f64)

    methods = [
        "quickscorer",
        "v-quickscorer",
        "rapidscorer",
        "algebraic-decision-diagram",
        "compiler-tensor",
        "lossless-encoding",
        "optimal",
        "dynamic",
        "hybrid",
    ]
    if shutil.which("gcc") or shutil.which("clang"):
        methods.append("compiler-c")
    if shutil.which("clang"):
        methods.append("compiler-llvm")
    if _has_cuda():
        methods.append("compiler-fil")

    for method in methods:
        kw = {"X_sample": X_te_f32} if method == "dynamic" else {}
        cm = compress(bst, method, **kw)
        p32 = cm.predict(X_te_f32)
        np.testing.assert_allclose(p32, ref_f32, atol=1e-5, rtol=1e-5, err_msg=f"f32 mismatch for {method}")
        if method in (
            "quickscorer",
            "v-quickscorer",
            "rapidscorer",
            "algebraic-decision-diagram",
            "optimal",
            "dynamic",
        ):
            p64 = cm.predict(X_te_f64)
            np.testing.assert_allclose(p64, ref_f64, atol=1e-5, rtol=1e-5, err_msg=f"f64 mismatch for {method}")


def test_zero_as_missing_exact_parity_across_backends(tmp_path: Path) -> None:
    """zero_as_missing=True (MissingType::Zero) must match native Booster on both 0.0 and NaN."""
    X_tr, y_bin, _ = _make_neg_threshold_data(n=320, d=6, seed=23)
    X_tr = _inject_nans_and_zeros(X_tr, seed=24)
    ds = flc.Dataset(X_tr, label=y_bin, params={"zero_as_missing": True})
    bst = flc.train(
        {
            "objective": "binary",
            "zero_as_missing": True,
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 2,
        },
        ds,
        num_boost_round=12,
    )

    X_te_f32 = _inject_nans_and_zeros(X_tr[:64], seed=25)
    X_te_f64 = X_te_f32.astype(np.float64)
    ref_f32 = bst.predict(X_te_f32)
    ref_f64 = bst.predict(X_te_f64)

    methods = [
        "quickscorer",
        "v-quickscorer",
        "rapidscorer",
        "algebraic-decision-diagram",
        "compiler-tensor",
        "lossless-encoding",
        "optimal",
        "dynamic",
        "hybrid",
    ]
    if shutil.which("gcc") or shutil.which("clang"):
        methods.append("compiler-c")
    if shutil.which("clang"):
        methods.append("compiler-llvm")
    if _has_cuda():
        methods.append("compiler-fil")

    for method in methods:
        kw = {"X_sample": X_te_f32} if method == "dynamic" else {}
        cm = compress(bst, method, **kw)
        p32 = cm.predict(X_te_f32)
        np.testing.assert_allclose(
            p32, ref_f32, atol=1e-5, rtol=1e-5, err_msg=f"zero_as_missing f32 mismatch: {method}"
        )
        if method in (
            "quickscorer",
            "v-quickscorer",
            "rapidscorer",
            "algebraic-decision-diagram",
            "optimal",
            "dynamic",
        ):
            p64 = cm.predict(X_te_f64)
            np.testing.assert_allclose(
                p64, ref_f64, atol=1e-5, rtol=1e-5, err_msg=f"zero_as_missing f64 mismatch: {method}"
            )

    # Verify ADD v2 serialization round-trip preserves MissingType::Zero semantics deterministically.
    add_m = compress(bst, "algebraic-decision-diagram")
    b1 = add_m.to_bytes()
    b2 = add_m.to_bytes()
    assert b1 == b2
    add_path = tmp_path / "zero_missing.add"
    add_m.save(add_path)
    add_reloaded = AddModel.load(add_path)
    np.testing.assert_allclose(add_reloaded.predict(X_te_f32), ref_f32, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(add_reloaded.predict(X_te_f64), ref_f64, atol=1e-5, rtol=1e-5)

    # Born-Again must reject MissingType::Zero cleanly instead of silently changing semantics.
    with pytest.raises(FalcataError, match="zero_as_missing"):
        compress(bst, "born-again")


def test_add_sign_mode_constant_tree_and_single_predicate() -> None:
    """Regression test for ADD CollapseDecidedSign reallocation and single-leaf constant trees."""
    rng = np.random.default_rng(77)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    y = (X[:, 0] > 0.0).astype(np.float32)
    # min_data_in_leaf=80 forces single-leaf constant trees alongside depth-1 stumps.
    ds_const = flc.Dataset(X, label=y)
    bst_const = flc.train(
        {"objective": "binary", "min_data_in_leaf": 80, "learning_rate": 0.1, "verbose": -1},
        ds_const,
        num_boost_round=3,
    )
    add_const = compress(bst_const, "algebraic-decision-diagram", mode="sign")
    ref_const = bst_const.predict(X)
    assert np.array_equal(add_const.predict(X) > 0.5, ref_const > 0.5)

    # Depth-2 small forest exercising CollapseDecidedSign across many nodes.
    ds = flc.Dataset(X, label=y)
    bst = flc.train(
        {
            "objective": "binary",
            "num_leaves": 4,
            "max_depth": 2,
            "learning_rate": 0.2,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        ds,
        num_boost_round=6,
    )
    add_sign = compress(bst, "algebraic-decision-diagram", mode="sign")
    ref = bst.predict(X)
    assert np.array_equal(add_sign.predict(X) > 0.5, ref > 0.5)


@pytest.mark.parametrize(
    ("obj_params", "make_y"),
    [
        ({"objective": "poisson"}, lambda y_raw: np.exp(np.clip(y_raw * 0.2, -2.0, 2.0)).astype(np.float32)),
        ({"objective": "regression", "reg_sqrt": True}, lambda y_raw: (y_raw * 3.0).astype(np.float32)),
        ({"objective": "cross_entropy_lambda"}, lambda y_raw: (1.0 / (1.0 + np.exp(-y_raw))).astype(np.float32)),
    ],
)
def test_non_sigmoid_output_transforms_in_compilers(obj_params: dict, make_y) -> None:
    """C, LLVM, Tensor, FIL, and Auto compilers must preserve Exp, RegSqrt, and Softplus transforms."""
    X, _, y_raw = _make_neg_threshold_data(n=200, d=5, seed=31)
    y = make_y(y_raw)
    ds = flc.Dataset(X, label=y)
    params = {"num_leaves": 8, "max_depth": 3, "learning_rate": 0.1, "min_data_in_leaf": 5, "verbose": -1, **obj_params}
    bst = flc.train(params, ds, num_boost_round=8)
    X_te = X[:40]
    ref = bst.predict(X_te)
    ref_raw = bst.predict(X_te, raw_score=True)

    methods = ["compiler-tensor", "quickscorer", "algebraic-decision-diagram", "optimal", "dynamic"]
    if shutil.which("gcc") or shutil.which("clang"):
        methods.append("compiler-c")
    if shutil.which("clang"):
        methods.append("compiler-llvm")
    if _has_cuda():
        methods.append("compiler-fil")

    for method in methods:
        kw = {"X_sample": X_te} if method == "dynamic" else {}
        cm = compress(bst, method, **kw)
        np.testing.assert_allclose(cm.predict(X_te), ref, atol=1e-4, rtol=1e-4, err_msg=f"{obj_params} {method}")
        np.testing.assert_allclose(
            cm.predict(X_te, raw_score=True), ref_raw, atol=1e-4, rtol=1e-4, err_msg=f"{obj_params} {method} raw"
        )


def test_compress_respects_best_iteration() -> None:
    """compress(bst) must truncate to best_iteration when early stopping kept trailing trees."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 6)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=1.5, size=240) > 0.0).astype(np.float32)
    ds_tr = flc.Dataset(X[:180], label=y[:180])
    ds_va = flc.Dataset(X[180:], label=y[180:], reference=ds_tr)
    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "learning_rate": 0.3, "verbose": -1, "num_threads": 2},
        ds_tr,
        num_boost_round=30,
        valid_sets=[ds_va],
        keep_training_booster=True,
        callbacks=[flc.early_stopping(stopping_rounds=3, verbose=False)],
    )
    assert bst.best_iteration > 0
    assert bst.best_iteration < bst.current_iteration()
    ref = bst.predict(X[180:])
    for method in ("v-quickscorer", "optimal"):
        cm = compress(bst, method)
        np.testing.assert_allclose(cm.predict(X[180:]), ref, atol=1e-6, rtol=1e-6)


def test_diverse_ensemble_select_invalidates_compressed_model() -> None:
    """Calling DiverseEnsemble.select() must clear any cached compressed_model_."""
    rng = np.random.default_rng(99)
    X = rng.normal(size=(160, 6)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] > 0.0).astype(np.float32)
    specs = [
        flc.ModelSpec(name="shallow", params={"num_leaves": 7, "max_depth": 3, "learning_rate": 0.1}),
        flc.ModelSpec(name="deeper", params={"num_leaves": 15, "max_depth": 4, "learning_rate": 0.1}),
    ]
    ens = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        num_boost_round=10,
        early_stopping_rounds=5,
        include_oblique=False,
        selector="nn_logistic",
        compression="optimal",
        device_type="cpu",
    )
    ens.fit(X, y)
    assert ens.compressed_model_ is not None
    ens.select("best")
    assert ens.compressed_model_ is None
    # Verify pickle roundtrip works with compression configured.
    ens.compress("optimal")
    restored = pickle.loads(pickle.dumps(ens))
    assert restored.compressed_model_ is not None
    np.testing.assert_allclose(restored.predict(X[:20]), ens.predict(X[:20]), atol=1e-6)


def test_sklearn_compressed_sparse_validate_and_pickle() -> None:
    """Compressed FalcataClassifier must support sparse inputs, validate_features, and pickle."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(180, 6)).astype(np.float32)
    y = (X[:, 0] + 0.7 * X[:, 2] > 0.0).astype(np.int32)
    clf = flc.FalcataClassifier(
        n_estimators=15,
        num_leaves=15,
        learning_rate=0.1,
        verbose=-1,
        n_jobs=2,
        compression="optimal",
    )
    clf.fit(X, y)
    ref = clf.predict_proba(X[:30])

    # Pickle round-trip
    clf_loaded = pickle.loads(pickle.dumps(clf))
    assert clf_loaded._compressed_model is not None
    np.testing.assert_allclose(clf_loaded.predict_proba(X[:30]), ref, atol=1e-6)

    # Sparse matrix fallback
    if SCIPY_AVAILABLE:
        X_csr = sp.csr_matrix(X[:30])
        np.testing.assert_allclose(clf.predict_proba(X_csr), ref, atol=1e-6)

    # Pandas DataFrame with categorical columns & validate_features
    if PANDAS_AVAILABLE:
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        df["cat_col"] = pd.Categorical(np.where(X[:, 0] > 0, "pos", "neg"))
        clf_df = flc.FalcataClassifier(
            n_estimators=12,
            num_leaves=15,
            learning_rate=0.1,
            verbose=-1,
            n_jobs=2,
            compression="optimal",
        )
        clf_df.fit(df, y)
        p_df = clf_df.predict_proba(df.iloc[:20])
        p_bst = clf_df.booster_.predict(df.iloc[:20])
        np.testing.assert_allclose(p_df[:, 1], p_bst, atol=1e-6)
        # Reordered columns with validate_features=True must raise (via Booster fallback)
        bad_df = df.iloc[:10][list(reversed(df.columns))]
        with pytest.raises(FalcataError, match="Expected 'f0' at position 0"):
            clf_df.predict(bad_df, validate_features=True)


def test_undersized_columns_and_float64_precision() -> None:
    """Undersized input matrices must raise cleanly, and AutoCompressedModel preserves float64 precision."""
    rng = np.random.default_rng(55)
    X = rng.normal(size=(150, 5)).astype(np.float64)
    y = (X[:, 0] > 0.123456789).astype(np.float64)
    ds = flc.Dataset(X, label=y)
    bst = flc.train(
        {"objective": "binary", "num_leaves": 8, "learning_rate": 0.1, "min_data_in_leaf": 5, "verbose": -1},
        ds,
        num_boost_round=6,
    )

    X_short = np.zeros((4, 2), dtype=np.float32)
    for method in ("compiler-tensor", "optimal"):
        cm = compress(bst, method)
        with pytest.raises(FalcataError, match="columns|features"):
            cm.predict(X_short)
    if shutil.which("gcc") or shutil.which("clang"):
        cm_c = compress(bst, "compiler-c")
        with pytest.raises(FalcataError, match="columns|features"):
            cm_c.predict(X_short)
        cm_opt_aot = compress(bst, "optimal", device="cpu", allow_aot=True)
        with pytest.raises(FalcataError, match="columns|features"):
            cm_opt_aot.predict(X_short)
        # Float64 inputs near split thresholds must match native float64 booster (no silent f32 narrowing).
        dump = bst.dump_model()
        thrs = []
        for t in dump["tree_info"]:
            stack = [t["tree_structure"]]
            while stack:
                n = stack.pop()
                if "threshold" in n and "split_feature" in n:
                    thrs.append((int(n["split_feature"]), float(n["threshold"])))
                    stack.append(n["left_child"])
                    stack.append(n["right_child"])
        X_edge = np.zeros((len(thrs) * 2, 5), dtype=np.float64)
        for idx, (f, thr) in enumerate(thrs):
            X_edge[2 * idx, f] = np.nextafter(thr, -np.inf)
            X_edge[2 * idx + 1, f] = np.nextafter(thr, np.inf)
        if len(X_edge) > 0:
            np.testing.assert_allclose(cm_opt_aot.predict(X_edge), bst.predict(X_edge), atol=1e-12, rtol=1e-12)


def test_corrupt_serialized_payloads_raise_cleanly() -> None:
    """Truncated or corrupt payloads in ADD and LosslessEncoding must raise FalcataError, never crash."""
    with pytest.raises(FalcataError, match="ADD|Truncated|Invalid|header|deserialize|corrupt"):
        AddModel.from_bytes(b"FADD\x02\x00\x00\x00" + b"\xff" * 24)
    with pytest.raises(FalcataError, match="LosslessEncoding|truncated|corrupt|zlib|invalid"):
        LosslessEncodedModel.from_bytes(b"FENC\x01\x00\x00\x00" + b"\x00" * 16).to_booster()


def test_optimal_falls_back_cleanly_from_born_again_on_zero_as_missing() -> None:
    """Static optimal planner must fall back cleanly when Born-Again rejects zero_as_missing splits."""
    X, y_bin, _ = _make_neg_threshold_data(n=180, d=4, seed=41)
    X_z = _inject_nans_and_zeros(X, seed=42)
    ds = flc.Dataset(X_z, label=y_bin, params={"zero_as_missing": True})
    bst = flc.train(
        {
            "objective": "binary",
            "zero_as_missing": True,
            "num_leaves": 7,
            "max_depth": 3,
            "learning_rate": 0.15,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "num_threads": 2,
        },
        ds,
        num_boost_round=5,
    )
    X_te = _inject_nans_and_zeros(X[:40], seed=43)
    ref = bst.predict(X_te)

    cm_interp = compress(bst, "optimal", goal="interpretability", device="cpu")
    np.testing.assert_allclose(cm_interp.predict(X_te), ref, atol=1e-6, rtol=1e-6)

    cm_sign = compress(bst, "optimal", goal="speed", sign_only=True, device="cpu")
    assert np.array_equal(cm_sign.predict(X_te) > 0.5, ref > 0.5)


def test_add_v1_backward_compatible_deserialization() -> None:
    """AddModel.from_bytes must remain backward-compatible with legacy v1 ADD payloads."""
    rng = np.random.default_rng(88)
    X = rng.normal(size=(150, 4)).astype(np.float32)
    X[::5, 0] = np.nan
    y = (X[:, 1] > 0.0).astype(np.float32)
    bst = flc.train(
        {"objective": "binary", "num_leaves": 8, "max_depth": 3, "learning_rate": 0.1, "verbose": -1},
        flc.Dataset(X, label=y),
        num_boost_round=4,
    )
    add_v2 = compress_add(bst)
    raw = bytearray(add_v2.to_bytes())

    # Rewrite header version from 2 -> 1 and re-pack internal nodes from v2 (feat<<3|mt<<1|dl) to v1 (feat<<1|dl).
    magic, version, nf, avg_div, obj_len = struct.unpack_from("<IIidI", raw, 0)
    assert magic == 0x44444146
    assert version == 2
    struct.pack_into("<I", raw, 4, 1)
    pos = struct.calcsize("<IIidI") + obj_len
    n_dags, n_nodes, _n_leaves = struct.unpack_from("<QQQ", raw, pos)
    pos += struct.calcsize("<QQQ") + n_dags * 4
    # EvalAddNodeF64 layout: double threshold (8B), uint32 feat_and_dl (4B), int32 child[2] (8B), 4B tail pad = 24B.
    node_sz = 24
    for i in range(n_nodes):
        off = pos + i * node_sz
        fdl = struct.unpack_from("<I", raw, off + 8)[0]
        if fdl != 0xFFFFFFFF:
            feat = fdl >> 3
            dl = fdl & 1
            struct.pack_into("<I", raw, off + 8, (feat << 1) | dl)

    add_v1 = AddModel.from_bytes(bytes(raw))
    np.testing.assert_allclose(add_v1.predict(X[:30]), bst.predict(X[:30]), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas required")
def test_direct_compress_and_serialization_preserve_reordered_pandas_categoricals(tmp_path: Path) -> None:
    """Direct compress_*() calls and save/load roundtrips must preserve pandas category ordering."""
    rng = np.random.default_rng(13)
    n = 160
    x0 = rng.normal(size=n).astype(np.float32)
    cat_vals = np.where(x0 > 0.0, "high", "low")
    df_tr = pd.DataFrame(
        {
            "x0": x0,
            "cat": pd.Categorical(cat_vals, categories=["low", "high"]),
        }
    )
    y = (x0 + np.where(cat_vals == "high", 1.5, -1.5) > 0.0).astype(np.float32)
    # Train numerical-split model (cat column encoded as codes 0/1 via pandas_categorical).
    ds = flc.Dataset(df_tr, label=y, categorical_feature=[])
    bst = flc.train(
        {"objective": "binary", "num_leaves": 7, "max_depth": 3, "learning_rate": 0.15, "verbose": -1},
        ds,
        num_boost_round=6,
    )

    # Reverse the category order at inference time.
    df_te = pd.DataFrame(
        {
            "x0": np.array([0.0, 0.0], dtype=np.float32),
            "cat": pd.Categorical(["high", "low"], categories=["high", "low"]),
        }
    )
    ref = bst.predict(df_te)

    # Direct compress_optimal + save/load
    cm_opt = compress_optimal(bst, device="cpu")
    np.testing.assert_allclose(cm_opt.predict(df_te), ref, atol=1e-6)
    opt_path = tmp_path / "cat.flca"
    cm_opt.save(opt_path)
    cm_opt_reloaded = AutoCompressedModel.load(opt_path)
    np.testing.assert_allclose(cm_opt_reloaded.predict(df_te), ref, atol=1e-6)

    # Direct compress_add + to_bytes/from_bytes
    cm_add = compress_add(bst)
    np.testing.assert_allclose(cm_add.predict(df_te), ref, atol=1e-6)
    cm_add_reloaded = AddModel.from_bytes(cm_add.to_bytes())
    np.testing.assert_allclose(cm_add_reloaded.predict(df_te), ref, atol=1e-6)

    # Direct compress_lossless_encoding + to_bytes/from_bytes
    cm_le = compress_lossless_encoding(bst)
    np.testing.assert_allclose(cm_le.predict(df_te), ref, atol=1e-6)
    cm_le_reloaded = LosslessEncodedModel.from_bytes(cm_le.to_bytes())
    np.testing.assert_allclose(cm_le_reloaded.predict(df_te), ref, atol=1e-6)


@pytest.mark.skipif(not SCIPY_AVAILABLE, reason="scipy required")
def test_sklearn_dynamic_coo_sparse_and_manual_compress_pickle() -> None:
    """FalcataClassifier(compression='dynamic') must accept COO sparse matrices, and pickle preserves manual .compress()."""
    rng = np.random.default_rng(71)
    X = rng.normal(size=(160, 5)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] > 0.0).astype(np.int32)

    X_coo = sp.coo_matrix(X)
    clf_dyn = flc.FalcataClassifier(
        n_estimators=10,
        num_leaves=8,
        learning_rate=0.1,
        verbose=-1,
        n_jobs=2,
        compression="dynamic",
    )
    clf_dyn.fit(X_coo, y)
    np.testing.assert_allclose(clf_dyn.predict_proba(X[:20])[:, 1], clf_dyn.booster_.predict(X[:20]), atol=1e-5)
    # Calibrated dynamic plan must survive pickle round-trip without falling back to optimal.
    clf_dyn_restored = pickle.loads(pickle.dumps(clf_dyn))
    assert clf_dyn_restored._compressed_model is not None
    assert clf_dyn_restored._compressed_model.method == "dynamic"
    assert clf_dyn_restored._compressed_model.cpu_method == clf_dyn._compressed_model.cpu_method
    np.testing.assert_allclose(clf_dyn_restored.predict_proba(X[:20]), clf_dyn.predict_proba(X[:20]), atol=1e-6)

    # Manual .compress("add", mode="sign") must survive pickle round-trip with identical predictions.
    clf_manual = flc.FalcataClassifier(n_estimators=6, num_leaves=4, max_depth=2, learning_rate=0.2, verbose=-1)
    clf_manual.fit(X, y)
    clf_manual.compress("algebraic-decision-diagram", mode="sign")
    pred_before = clf_manual.predict_proba(X[:20])
    clf_restored = pickle.loads(pickle.dumps(clf_manual))
    pred_after = clf_restored.predict_proba(X[:20])
    np.testing.assert_allclose(pred_after, pred_before, atol=1e-12, rtol=1e-12)

    # Direct pickle of AutoCompressedModel and AddModel with _pre_transform must preserve the transform.
    from types import SimpleNamespace  # noqa: PLC0415

    from falcata.diverse_ensemble import DiverseEnsemble, ObliquePool  # noqa: PLC0415

    ens = DiverseEnsemble()
    ens.selection_ = SimpleNamespace(prediction_space="raw")  # type: ignore[assignment]
    ens._n_raw_features = 5
    ens.oblique_pool_ = ObliquePool(8).fit(X)
    ens.selected_uses_oblique_ = True
    Z = ens.transform_features(X)
    ens.unified_booster_ = (
        flc.FalcataClassifier(n_estimators=5, num_leaves=4, max_depth=2, verbose=-1, n_jobs=2)
        .fit(Z, (Z[:, 6] > np.median(Z[:, 6])).astype(int))
        .booster_
    )
    for m, kw in (("dynamic", {"X_sample": Z, "device": "cpu"}), ("algebraic-decision-diagram", {"mode": "exact"})):
        cm = ens.compress(m, **kw)
        cm_loaded = pickle.loads(pickle.dumps(cm))
        np.testing.assert_allclose(cm_loaded.predict(X[:20]), cm.predict(X[:20]), atol=1e-12, rtol=1e-12)
        ens_loaded = pickle.loads(pickle.dumps(ens))
        np.testing.assert_allclose(ens_loaded.predict(X[:20]), ens.predict(X[:20]), atol=1e-12, rtol=1e-12)


def test_direct_compressors_with_embedded_oblique_and_cat_ctr_pools() -> None:
    """lossless-encoding, quickscorer, v-quickscorer, rapidscorer, and FIL must expand embedded pools transparently."""
    from falcata.cat_ctr import CatCTRPool  # noqa: PLC0415
    from falcata.compressor import LosslessEncodedModel  # noqa: PLC0415
    from falcata.diverse_ensemble import ObliquePool  # noqa: PLC0415

    rng = np.random.default_rng(77)
    n_rows = 300
    X_raw = rng.normal(size=(n_rows, 6)).astype(np.float32)
    X_raw[:, 4] = rng.integers(0, 6, size=n_rows).astype(np.float32)
    X_raw[:, 5] = rng.integers(0, 4, size=n_rows).astype(np.float32)
    y = ((X_raw[:, 0] + 0.8 * X_raw[:, 1] + 0.5 * (X_raw[:, 4] == 2)) > 0.3).astype(np.float32)

    X_tr, X_te = X_raw[:220], X_raw[220:]
    y_tr = y[:220]

    # Case 1: Embedded ObliquePool only
    obq = ObliquePool(12, seed=42).fit(X_tr)
    X_tr_obq = obq.transform(X_tr)
    X_te_obq = obq.transform(X_te)
    bst_obq = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
        },
        flc.Dataset(X_tr_obq, label=y_tr),
        num_boost_round=12,
    )
    bst_obq.set_oblique_pool(obq)

    # Case 2: Composed CatCTRPool + ObliquePool
    ctr = CatCTRPool(max_order=2, max_pairs=4, seed=42)
    X_tr_ctr = ctr.fit_transform(X_tr, y_tr, categorical_cols=[4, 5])
    X_te_ctr = ctr.transform(X_te)
    obq2 = ObliquePool(10, seed=7).fit(X_tr_ctr)
    X_tr_both = obq2.transform(X_tr_ctr)
    X_te_both = obq2.transform(X_te_ctr)
    bst_both = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
        },
        flc.Dataset(X_tr_both, label=y_tr),
        num_boost_round=12,
    )
    bst_both.set_oblique_pool(obq2)
    bst_both.set_cat_ctr_pool(ctr)

    direct_methods = ["lossless-encoding", "quickscorer", "v-quickscorer", "rapidscorer", "optimal", "auto"]
    if _has_cuda():
        direct_methods.append("fil")

    for label, bst, X_te_aug in (("oblique", bst_obq, X_te_obq), ("ctr+oblique", bst_both, X_te_both)):
        ref = bst.predict(X_te)
        ref_raw = bst.predict(X_te, raw_score=True)
        for method in direct_methods:
            cm = compress(bst, method)
            pred_f32 = cm.predict(X_te)
            pred_raw = cm.predict(X_te, raw_score=True)
            atol = 0.0 if method == "lossless-encoding" else 1e-5
            np.testing.assert_allclose(pred_f32, ref, atol=atol, rtol=1e-5, err_msg=f"{label}/{method} f32")
            np.testing.assert_allclose(pred_raw, ref_raw, atol=atol, rtol=1e-5, err_msg=f"{label}/{method} raw")
            if method in ("lossless-encoding", "quickscorer", "v-quickscorer", "rapidscorer"):
                # float64 raw input must work cleanly across all direct CPU backends
                np.testing.assert_allclose(
                    cm.predict(X_te.astype(np.float64)), ref, atol=1e-5, rtol=1e-5, err_msg=f"{label}/{method} f64"
                )
            if method in ("quickscorer", "v-quickscorer", "rapidscorer"):
                # Pre-expanded augmented input must also work cleanly in QuickScorer backends
                np.testing.assert_allclose(
                    cm.predict(X_te_aug), ref, atol=1e-5, rtol=1e-5, err_msg=f"{label}/{method} pre-expanded"
                )
            if method == "lossless-encoding":
                reloaded = LosslessEncodedModel.from_bytes(cm.to_bytes())
                np.testing.assert_allclose(reloaded.predict(X_te), ref, atol=0.0, rtol=0.0, err_msg=f"{label}/reload")
            if method in ("quickscorer", "v-quickscorer", "rapidscorer", "fil"):
                with pytest.raises(FalcataError, match="columns|features"):
                    cm.predict(np.zeros((4, 3), dtype=np.float32))


@pytest.mark.skipif(not SCIPY_AVAILABLE, reason="scipy required")
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_compressed_l2_model_predict_scipy_sparse(task: str) -> None:
    """_CompressedL2Model.predict must extract top raw columns from CSR, CSC, and COO sparse matrices."""
    from falcata.diverse_ensemble import _CompressedL2Model  # noqa: PLC0415

    rng = np.random.default_rng(7)
    n_rows = 800
    X_dense = np.zeros((n_rows, 16), dtype=np.float32)
    for j in range(16):
        mask = rng.random(n_rows) < 0.45
        X_dense[mask, j] = rng.standard_normal(int(mask.sum())).astype(np.float32)
    # Place an XOR interaction plus small main effects in columns 0 and 1 so L1 ranks them first
    # into l2_top_col_indices while L2 captures the interaction.
    s0 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_rows)
    s1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_rows)
    X_dense[:, 0] = s0
    X_dense[:, 1] = s1
    signal = 3.0 * (s0 * s1) + 0.8 * s0 + 0.8 * s1
    if task == "binary":
        y = (signal > 0.0).astype(np.float32)
    else:
        y = (signal + 0.1 * rng.standard_normal(n_rows)).astype(np.float32)

    X_csr = sp.csr_matrix(X_dense)
    X_csc = sp.csc_matrix(X_dense)
    X_coo_sub = sp.coo_matrix(X_dense[:40])
    X_bsr_sub = sp.bsr_matrix(X_dense[:40])

    ens = flc.DiverseEnsemble(
        task=task,
        specs=[
            flc.ModelSpec("d1a", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.08}),
            flc.ModelSpec("d1b", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.05}),
        ],
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=5,
        include_oblique=False,
        include_linear_trees=False,
        meta_learner="gbdt_residual",
        compression="lossless-encoding",
        device_type="cpu",
        base_params={"num_threads": 2, "deterministic": True, "force_col_wise": True},
        seed=42,
    ).fit(X_csr, y)

    cm = ens.compressed_model_
    assert ens.l2_applied_ is True
    assert isinstance(cm, _CompressedL2Model)
    assert len(cm.l2_top_col_indices) > 0

    ref = ens.predict(X_dense[:40])
    ref_raw = ens.predict(X_dense[:40], raw_score=True)
    for label, X_sub in (("csr", X_csr[:40]), ("csc", X_csc[:40]), ("coo", X_coo_sub), ("bsr", X_bsr_sub)):
        np.testing.assert_allclose(ens.predict(X_sub), ref, rtol=1e-6, atol=1e-6, err_msg=f"{task}/{label}")
        np.testing.assert_allclose(
            ens.predict(X_sub, raw_score=True), ref_raw, rtol=1e-6, atol=1e-6, err_msg=f"{task}/{label}/raw"
        )
    restored = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(restored.predict(X_coo_sub), ref, rtol=1e-6, atol=1e-6)

    # Empty l2_top_col_indices must derive row count from L1 predictions, not len(X) (e.g. Path/file inputs).
    if task == "regression":

        class _DummyL1:
            def predict(self, _X: object, raw_score: bool = True, **_kw: object) -> np.ndarray:
                assert raw_score is True
                return np.zeros((5, cm.n_surviving), dtype=np.float64)

        class _DummyL2:
            def predict(self, M: np.ndarray, raw_score: bool = True, **_kw: object) -> np.ndarray:
                assert raw_score is True
                assert M.shape[0] == 5
                return np.ones(5, dtype=np.float64)

        cm_empty = _CompressedL2Model(
            task="regression",
            sig_scale=1.0,
            l2_compressed=_DummyL2(),
            l1_strided_booster=_DummyL1(),  # type: ignore[arg-type]
            l2_surviving_weights=np.zeros(cm.n_surviving, dtype=np.float64),
            l2_intercept=0.0,
            l2_top_col_indices=[],
            n_surviving=cm.n_surviving,
        )
        np.testing.assert_allclose(cm_empty.predict(Path("/tmp/nonexistent.csv")), np.ones(5), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cm_empty.predict("/tmp/nonexistent.csv"), np.ones(5), rtol=0.0, atol=0.0)

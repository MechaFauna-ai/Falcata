# coding: utf-8
"""Regression tests for compressor edge cases (MissingType, objectives, ADD, sklearn, serialization)."""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.compressor import compress
from falcata.compressor.add import AddModel
from falcata.compressor.lossless_encoding import LosslessEncodedModel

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
    # Ensure entire rows of NaNs and entire rows of zeros exist (tests AVX2 all-lanes + scalar tails).
    X_mod[0, :] = np.nan
    X_mod[1, :] = 0.0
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

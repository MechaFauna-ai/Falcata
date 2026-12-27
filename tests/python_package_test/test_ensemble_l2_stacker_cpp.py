# coding: utf-8
"""Python regression tests for native C++ L2 stacker helpers (#1136 Part 3)."""

import ctypes

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _safe_call
from falcata.diverse_ensemble import DiverseEnsemble


def test_l2_matrix_native_weights_vs_override_and_composite_parity():
    """FLC_EnsembleBuildL2Matrix weights mode matches _assemble_l2_matrix and handles NaNs & num_threads=1."""
    rng = np.random.default_rng(113601)
    n_rows = 1280
    n_fam = 9
    n_raw = 5
    fam = rng.normal(0.0, 2.0, size=(n_rows, n_fam)).astype(np.float64)
    fam[0, 2] = np.nan
    fam[1, :] = np.inf
    weights = rng.uniform(0.0, 1.0, size=n_fam).astype(np.float64)
    intercept = -0.25
    x_raw = rng.normal(0.0, 3.0, size=(n_rows, n_raw)).astype(np.float32)
    x_raw[2, 1] = np.nan

    out_c = np.empty((n_rows, 5 + n_fam + n_raw), dtype=np.float32)
    z_c = np.empty(n_rows, dtype=np.float64)
    _safe_call(
        _LIB.FLC_EnsembleBuildL2Matrix(
            fam.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(n_rows),
            ctypes.c_int(n_fam),
            weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(intercept),
            ctypes.c_double(1.0),
            ctypes.c_void_p(0),
            x_raw.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(0),
            ctypes.c_int(n_raw),
            ctypes.c_void_p(0),
            ctypes.c_int(n_raw),
            ctypes.c_int(1),
            out_c.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(0),
            z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )

    out_py = DiverseEnsemble._assemble_l2_matrix(z_c, fam, x_raw, num_threads=1)
    assert out_py.dtype == np.float32
    assert np.array_equal(np.isnan(out_py), np.isnan(out_c))
    mask = ~np.isnan(out_c)
    np.testing.assert_array_equal(out_py[mask], out_c[mask])


@pytest.mark.parametrize("group_kind", ["str", "uint64"])
def test_l2_nested_and_early_stop_with_non_int64_groups(group_kind):
    """String and uint64 groups stay group-clean through native nested inner folds and L2 early stopping."""
    rng = np.random.default_rng(113602)
    n = 360
    X = rng.normal(size=(n, 6)).astype(np.float32)
    raw_g = np.repeat(np.arange(18), 20)
    if group_kind == "str":
        groups = np.array([f"grp_{g:02d}" for g in raw_g], dtype=object)
    else:
        groups = (raw_g.astype(np.uint64) + np.uint64(1 << 62)).astype(np.uint64)
    logits = 1.4 * X[:, 0] - 0.9 * X[:, 1] + 0.8 * X[:, 0] * X[:, 1] + 0.3 * rng.normal(size=n)
    y = (logits > 0.0).astype(np.float32)

    specs = [flc.ModelSpec(name=f"d{d}", params={"max_depth": d, "num_leaves": 2**d}) for d in (2, 4)]
    de = flc.DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=2,
        num_boost_round=20,
        early_stopping_rounds=0,
        meta_learner="gbdt_residual",
        l2_eval_mode="nested",
        selector="nn_logistic",
        include_oblique=False,
        imbalance=False,
        device_type="cpu",
        base_params={"num_threads": 1},
        seed=23,
    ).fit(X, y, groups=groups)

    assert de.l2_eval_mode_ == "nested"
    assert de.l2_nested_l1_oof_ is not None
    assert de.l2_nested_l2_oof_ is not None
    for g in np.unique(groups):
        assert np.unique(de.fold_ids_[groups == g]).size == 1
    preds = de.predict(X[:30], num_threads=1)
    assert preds.shape == (30,)
    assert np.all(np.isfinite(preds))


def test_select_top_raw_cols_by_gain_matches_booster_importance():
    """FLC_EnsembleSelectTopRawColsByGain matches summed gain feature_importance with categorical exclusions."""
    rng = np.random.default_rng(113603)
    n, d = 300, 8
    X = rng.normal(size=(n, d)).astype(np.float32)
    y1 = (4.0 * X[:, 5] - 2.0 * X[:, 2] + 0.2 * rng.normal(size=n)).astype(np.float32)
    y2 = (3.5 * X[:, 1] + 1.5 * X[:, 7] + 0.2 * rng.normal(size=n)).astype(np.float32)

    b1 = flc.train({"objective": "regression", "num_leaves": 7, "verbosity": -1}, flc.Dataset(X, label=y1), 15)
    b2 = flc.train({"objective": "regression", "num_leaves": 7, "verbosity": -1}, flc.Dataset(X, label=y2), 15)

    excl = np.array([5, 0], dtype=np.int32)
    handles = (ctypes.c_void_p * 2)(b1._handle, b2._handle)
    out_cols = np.empty(4, dtype=np.int32)
    out_n = ctypes.c_int32(0)
    _safe_call(
        _LIB.FLC_EnsembleSelectTopRawColsByGain(
            handles,
            ctypes.c_int(2),
            ctypes.c_int(d),
            excl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(int(excl.size)),
            ctypes.c_int(4),
            out_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_n),
        )
    )
    gains = np.asarray(b1.feature_importance(importance_type="gain"), dtype=np.float64) + np.asarray(
        b2.feature_importance(importance_type="gain"), dtype=np.float64
    )
    expected = sorted((c for c in range(d) if c not in {0, 5}), key=lambda c: (-float(gains[c]), c))[:4]
    assert list(out_cols[: int(out_n.value)]) == expected

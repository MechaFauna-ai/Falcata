"""Regression tests for fold_ids validation and relabeling in ensemble selectors (#1053)."""

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import (
    _validate_fold_ids_uint8,
    select_and_merge_ensemble,
    select_ensemble_weights_cv,
    train_fold_members,
)


def test_validate_fold_ids_uint8_preserves_compact_and_remaps_wide():
    compact = np.array([2, 5, 255, 0, 5, 2], dtype=np.int64)
    out = _validate_fold_ids_uint8(compact, len(compact))
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous
    np.testing.assert_array_equal(out, np.array([2, 5, 255, 0, 5, 2], dtype=np.uint8))

    # Column vector (N, 1) is accepted; general 2-D matrices and 0-D scalars are rejected.
    np.testing.assert_array_equal(
        _validate_fold_ids_uint8(compact[:, None], len(compact)),
        np.array([2, 5, 255, 0, 5, 2], dtype=np.uint8),
    )

    wide_i64 = np.array([0, 1, 2**32, 2**32 + 1, 0, 2**32], dtype=np.int64)
    out_wide = _validate_fold_ids_uint8(wide_i64, len(wide_i64))
    assert out_wide.dtype == np.uint8
    np.testing.assert_array_equal(out_wide, np.array([0, 1, 2, 3, 0, 2], dtype=np.uint8))

    wide_u64 = np.array([0, 1, 2**63, 2**63 + 1], dtype=np.uint64)
    out_u64 = _validate_fold_ids_uint8(wide_u64, len(wide_u64))
    assert out_u64.dtype == np.uint8
    np.testing.assert_array_equal(out_u64, np.array([0, 1, 2, 3], dtype=np.uint8))

    neg_i64 = np.array([-(10**12), -1, 0, 10**12], dtype=np.int64)
    out_neg = _validate_fold_ids_uint8(neg_i64, len(neg_i64))
    np.testing.assert_array_equal(out_neg, np.array([0, 1, 2, 3], dtype=np.uint8))

    integral_f64 = np.array([-0.0, 0.0, 1.0, float(2**32), float(2**32 + 1)], dtype=np.float64)
    out_f64 = _validate_fold_ids_uint8(integral_f64, len(integral_f64))
    np.testing.assert_array_equal(out_f64, np.array([0, 0, 1, 2, 3], dtype=np.uint8))

    integral_f32 = np.array([-0.0, 0.0, 1.0, float(2**20), float(2**20 + 1)], dtype=np.float32)
    out_f32 = _validate_fold_ids_uint8(integral_f32, len(integral_f32))
    np.testing.assert_array_equal(out_f32, np.array([0, 0, 1, 2, 3], dtype=np.uint8))

    # Plain Python lists with mixed integral floats + wide ints must not collapse via float64 promotion.
    mixed_list = [0.0, 1, 2**53, 2**53 + 1]
    np.testing.assert_array_equal(
        _validate_fold_ids_uint8(mixed_list, 4),
        np.array([0, 1, 2, 3], dtype=np.uint8),
    )

    # Object array of Python ints (including > 2^63) remaps losslessly.
    obj_ints = np.array([0, 1, 2**63, 2**63 + 1], dtype=object)
    np.testing.assert_array_equal(
        _validate_fold_ids_uint8(obj_ints, 4),
        np.array([0, 1, 2, 3], dtype=np.uint8),
    )

    exact_256 = np.arange(256, dtype=np.int64) + 2**32
    out_256 = _validate_fold_ids_uint8(exact_256, 256)
    np.testing.assert_array_equal(out_256, np.arange(256, dtype=np.uint8))

    # Unmasked MaskedArray works; masked entries are rejected.
    unmasked = np.ma.array([0, 1, 2, 3], mask=[0, 0, 0, 0])
    np.testing.assert_array_equal(_validate_fold_ids_uint8(unmasked, 4), np.array([0, 1, 2, 3], dtype=np.uint8))


def test_validate_fold_ids_uint8_edge_cases_and_pandas():
    # Reject float precision loss (>= 2^53 for float64, >= 2^24 for float32).
    with pytest.raises(ValueError, match="exact integer precision"):
        _validate_fold_ids_uint8(np.array([0.0, 1.0, float(2**53), float(2**53 + 2)], dtype=np.float64), 4)
    with pytest.raises(ValueError, match="exact integer precision"):
        _validate_fold_ids_uint8(np.array([0.0, 1.0, float(2**24), float(2**24 + 2)], dtype=np.float32), 4)

    # Mixed list with 257 distinct labels including 2^53 and 2^53+1 must exceed 256 limit.
    with pytest.raises(ValueError, match="256"):
        _validate_fold_ids_uint8([0.0, *range(1, 255), 2**53, 2**53 + 1], 257)

    # Mixed bool + int list must be rejected.
    with pytest.raises(ValueError, match="not bool"):
        _validate_fold_ids_uint8([False, True, 2, 3], 4)

    # Masked array with masked entries must be rejected.
    with pytest.raises(ValueError, match="masked"):
        _validate_fold_ids_uint8(np.ma.array([0, 1, 2, 3], mask=[0, 0, 1, 0]), 4)

    # General 2-D matrix and 0-D scalar must be rejected.
    with pytest.raises(ValueError, match="1-D"):
        _validate_fold_ids_uint8(np.array([[0, 1], [2, 3]], dtype=np.int64), 4)
    with pytest.raises(ValueError, match="1-D"):
        _validate_fold_ids_uint8(np.array(0, dtype=np.int64), 1)

    # Empty fold_ids against non-empty observations must raise length error.
    with pytest.raises(ValueError, match="length"):
        _validate_fold_ids_uint8([], 4)

    pd = pytest.importorskip("pandas")
    s_nullable = pd.Series([0, 1, 2**32, 2**32 + 1], dtype="Int64")
    np.testing.assert_array_equal(
        _validate_fold_ids_uint8(s_nullable, 4),
        np.array([0, 1, 2, 3], dtype=np.uint8),
    )
    s_with_na = pd.Series([0, 1, pd.NA, 3], dtype="Int64")
    with pytest.raises(ValueError, match="finite integral|integer"):
        _validate_fold_ids_uint8(s_with_na, 4)


@pytest.mark.parametrize("method", ["nn_ridge", "nn_ridge_simplex"])
def test_select_ensemble_weights_ridge_wide_fold_relabeling_invariance(method):
    rng = np.random.default_rng(42)
    n_rows = 40
    X = rng.normal(size=(n_rows, 3))
    y = rng.normal(size=n_rows)
    f = np.arange(n_rows, dtype=np.int64) % 4
    alphas = [0.0, 0.01, 1.0, 10.0, 100.0]

    base = flc.select_ensemble_weights(X, y, task="regression", method=method, fold_ids=f, alphas=alphas, num_threads=1)

    relabelings = [
        np.array([0, 1, 2**32, 2**32 + 1], dtype=np.int64)[f],
        np.array([-(10**12), -7, 13, 10**12], dtype=np.int64)[f],
        np.array([0, 1, 2**63, 2**63 + 1], dtype=np.uint64)[f],
        np.array([10, 50, 120, 250], dtype=np.int64)[f],
        np.array([3, 1, 2, 0], dtype=np.int64)[f],
        np.array([0.0, 1.0, float(2**32), float(2**32 + 1)], dtype=np.float64)[f],
        [[0.0, 1, 2**53, 2**53 + 1][int(i)] for i in f],
    ]
    for ids in relabelings:
        res = flc.select_ensemble_weights(
            X, y, task="regression", method=method, fold_ids=ids, alphas=alphas, num_threads=1
        )
        assert res.alpha == base.alpha
        np.testing.assert_allclose(res.weights, base.weights, rtol=1e-12, atol=1e-12)
        assert res.intercept == pytest.approx(base.intercept, rel=1e-12, abs=1e-12)
        assert res.oof_metric == pytest.approx(base.oof_metric, rel=1e-12, abs=1e-12)

    # Confirm the 2-fold collapsed partition genuinely differs on the #1053 reproducer.
    if method == "nn_ridge":
        two_fold = flc.select_ensemble_weights(
            X, y, task="regression", method="nn_ridge", fold_ids=f % 2, alphas=alphas, num_threads=1
        )
        assert two_fold.alpha != base.alpha


@pytest.mark.parametrize(
    "method",
    ["nn_logistic", "nn_logistic_simplex", "nn_ridge", "pr_auc_blend", "roc_auc_optimal"],
)
def test_select_ensemble_weights_binary_wide_fold_relabeling_invariance(method):
    rng = np.random.default_rng(123)
    n_rows = 80
    X = rng.normal(size=(n_rows, 4))
    logits = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2]
    y = (logits + 0.5 * rng.normal(size=n_rows) > 0.0).astype(np.float64)
    f = np.arange(n_rows, dtype=np.int64) % 4
    alphas = [0.0, 1e-3, 1e-1, 1.0, 10.0]

    base = flc.select_ensemble_weights(X, y, task="binary", method=method, fold_ids=f, alphas=alphas, num_threads=1)

    relabelings = [
        np.array([0, 1, 2**32, 2**32 + 1], dtype=np.int64)[f],
        np.array([-5000, -1, 9999999999, 10000000000], dtype=np.int64)[f],
        np.array([0, 1, 2**63, 2**63 + 1], dtype=np.uint64)[f],
        np.array([2, 0, 3, 1], dtype=np.uint8)[f],
        np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)[f],
    ]
    for ids in relabelings:
        res = flc.select_ensemble_weights(
            X, y, task="binary", method=method, fold_ids=ids, alphas=alphas, num_threads=1
        )
        assert res.alpha == base.alpha
        np.testing.assert_allclose(res.weights, base.weights, rtol=1e-12, atol=1e-12)
        assert res.intercept == pytest.approx(base.intercept, rel=1e-12, abs=1e-12)
        assert res.oof_metric == pytest.approx(base.oof_metric, rel=1e-12, abs=1e-12)


def test_select_wrappers_wide_fold_ids_and_invalid_inputs():
    rng = np.random.default_rng(7)
    n_rows = 40
    X = rng.normal(size=(n_rows, 3))
    y = rng.normal(size=n_rows)
    f = np.arange(n_rows, dtype=np.int64) % 4
    wide = np.array([0, 1, 2**32, 2**32 + 1], dtype=np.int64)[f]
    alphas = [0.0, 0.01, 1.0, 10.0, 100.0]

    w_base, b_base, a_base, cv_base = select_ensemble_weights_cv(
        X, y, method="nn_ridge", eval_space=0, alphas=alphas, fold_ids=f, num_threads=1
    )
    w_wide, b_wide, a_wide, cv_wide = select_ensemble_weights_cv(
        X, y, method="nn_ridge", eval_space=0, alphas=alphas, fold_ids=wide, num_threads=1
    )
    assert a_wide == a_base
    np.testing.assert_allclose(w_wide, w_base, rtol=1e-12, atol=1e-12)
    assert b_wide == pytest.approx(b_base, rel=1e-12, abs=1e-12)
    assert cv_wide == pytest.approx(cv_base, rel=1e-12, abs=1e-12)

    m_base = select_and_merge_ensemble(
        X, y, task="regression", method="nn_ridge", fold_ids=f, alphas=alphas, num_threads=1
    )
    m_wide = select_and_merge_ensemble(
        X, y, task="regression", method="nn_ridge", fold_ids=wide, alphas=alphas, num_threads=1
    )
    assert m_wide["alpha"] == m_base["alpha"]
    np.testing.assert_allclose(m_wide["weights"], m_base["weights"], rtol=1e-12, atol=1e-12)
    assert m_wide["oof_metric"] == pytest.approx(m_base["oof_metric"], rel=1e-12, abs=1e-12)

    invalid_cases = [
        (f + 0.25, "finite integral"),
        (np.where(f == 0, np.nan, f.astype(np.float64)), "finite integral"),
        (np.where(f == 0, np.inf, f.astype(np.float64)), "finite integral"),
        (np.where(f == 0, -np.inf, f.astype(np.float64)), "finite integral"),
        ((f % 2).astype(bool), "not bool"),
        ([False, True] + [2] * (n_rows - 2), "not bool"),
        (np.array([f"fold_{i}" for i in f]), "integer dtype"),
        (np.arange(n_rows - 1, dtype=np.int64), "length"),
        ([], "length"),
        (f.reshape(n_rows // 2, 2), "1-D"),
        (np.ma.array(f, mask=[i == 0 for i in range(n_rows)]), "masked"),
    ]
    for bad, msg in invalid_cases:
        with pytest.raises(ValueError, match=msg):
            flc.select_ensemble_weights(
                X, y, task="regression", method="nn_ridge", fold_ids=bad, alphas=alphas, num_threads=1
            )
        with pytest.raises(ValueError, match=msg):
            select_and_merge_ensemble(
                X, y, task="regression", method="nn_ridge", fold_ids=bad, alphas=alphas, num_threads=1
            )
        with pytest.raises(ValueError, match=msg):
            select_ensemble_weights_cv(
                X, y, method="nn_ridge", eval_space=0, alphas=alphas, fold_ids=bad, num_threads=1
            )

    # More than 256 distinct folds must raise before narrowing across all three selectors.
    X_257 = rng.normal(size=(257, 2))
    y_257 = rng.normal(size=257)
    for many_folds in (
        np.arange(257, dtype=np.int64),
        np.arange(257, dtype=np.int64) + 2**32,
    ):
        with pytest.raises(ValueError, match="256"):
            flc.select_ensemble_weights(
                X_257, y_257, task="regression", method="nn_ridge", fold_ids=many_folds, alphas=alphas, num_threads=1
            )
        with pytest.raises(ValueError, match="256"):
            select_and_merge_ensemble(
                X_257, y_257, task="regression", method="nn_ridge", fold_ids=many_folds, alphas=alphas, num_threads=1
            )
        with pytest.raises(ValueError, match="256"):
            select_ensemble_weights_cv(
                X_257, y_257, method="nn_ridge", eval_space=0, alphas=alphas, fold_ids=many_folds, num_threads=1
            )


def test_member_fold_ids_and_cat_ctr_reject_narrowing_and_fractional():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(32, 3)).astype(np.float32)
    y = rng.normal(size=32).astype(np.float32)
    f = (np.arange(32) % 2).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"verbose": -1}).construct()

    for bad_member_fids in ([0, 2**32 + 1], [0, 1.9], [0, True]):
        with pytest.raises(ValueError, match="member_fold_ids"):
            train_fold_members(
                train_set=ds,
                base_params={"objective": "regression", "device_type": "cpu", "verbose": -1},
                member_overrides=[{}, {}],
                member_fold_ids=bad_member_fids,  # type: ignore[arg-type]
                member_max_iterations=[2, 2],
                member_early_stopping_rounds=[0, 0],
                member_oof_groups=[0, 0],
                num_oof_groups=1,
                fold_ids=f,
                num_boost_round=2,
                early_stopping_rounds=0,
            )

    with pytest.raises(ValueError, match="integer dtype"):
        flc.CatCTRPool().fit_transform(
            np.column_stack([rng.integers(0, 4, size=32).astype(np.float32), X]),
            y,
            categorical_cols=[0],
            fold_ids=(np.arange(32) % 4) + 0.25,
        )

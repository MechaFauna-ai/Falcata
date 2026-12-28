# coding: utf-8
"""Tests for native C++ OOF loss evaluation, column rank normalization, archetype interleaving, and rank_mean."""

import sys

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError
from falcata.ensemble import eval_oof_loss, interleave_by_archetype, rank_normalize_cols, select_and_merge_ensemble


def test_rank_normalize_cols_edge_cases_and_validation():
    """FLC_RankNormalizeCols handles ties, constant cols, single-row, empty, NaNs, -0.0, and large N."""
    mat = np.array(
        [
            [2.0, 5.0, -0.0, 2.0],
            [1.0, 5.0, 0.0, np.nan],
            [2.0, 5.0, -np.inf, 1.0],
            [3.0, 5.0, np.inf, np.nan],
            [2.0, 5.0, -0.0, 2.0],
        ],
        dtype=np.float64,
    )
    got = rank_normalize_cols(mat, num_threads=2)
    expected = np.array(
        [
            [0.5, 0.5, 0.5, 0.375],
            [0.0, 0.5, 0.5, 0.75],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.5, 1.0, 1.0],
            [0.5, 0.5, 0.5, 0.375],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-15)

    # Single-row input returns 0.0 across all columns (consistent with FLC_EnsembleAggregatePredictions).
    np.testing.assert_array_equal(rank_normalize_cols(np.array([[42.0, np.nan]]), num_threads=1), [[0.0, 0.0]])

    # Empty matrices return empty arrays with matching shape.
    assert rank_normalize_cols(np.empty((0, 3))).shape == (0, 3)
    assert rank_normalize_cols(np.empty((3, 0))).shape == (3, 0)

    # Non-2D input raises ValueError.
    with pytest.raises(ValueError, match="2-D"):
        rank_normalize_cols(np.array([1.0, 2.0, 3.0]))


def test_eval_oof_loss_all_metrics_and_validation():
    """FLC_EnsembleEvalOOFLoss covers RMSE, binary raw/prob/ROC-AUC/PR-AUC, multiclass, and rejects invalid inputs."""
    # Regression RMSE (weighted with zero-weight row)
    pred_r = np.array([1.0, 2.0, 5.0, 100.0])
    y_r = np.array([1.0, 4.0, 2.0, 0.0])
    sw = np.array([1.0, 2.0, 1.0, 0.0])
    assert eval_oof_loss(pred_r, y_r, task="regression", sample_weight=sw) == pytest.approx(
        np.sqrt((0.0 + 8.0 + 9.0) / 4.0), rel=1e-12
    )

    # Binary raw logloss with extreme +/-1000 logits
    z = np.array([1000.0, -1000.0, 1000.0, -1000.0])
    y_b = np.array([1.0, 0.0, 0.0, 1.0])
    assert eval_oof_loss(z, y_b, task="binary", space="raw") == pytest.approx(500.0, rel=1e-12)

    # Binary probability logloss with clipping
    p = np.array([1.5, -0.2, 0.75, 0.25])
    sw_b = np.array([1.0, 2.0, 3.0, 4.0])
    exp_ll = (
        1.0 * (-np.log(1.0 - 1e-15)) + 2.0 * (-np.log(1.0 - 1e-15)) + 3.0 * (-np.log(0.25)) + 4.0 * (-np.log(0.25))
    ) / 10.0
    assert eval_oof_loss(p, y_b, task="binary", space="prob", sample_weight=sw_b) == pytest.approx(exp_ll, rel=1e-12)

    # Binary ROC-AUC and PR-AUC (weighted ties)
    sc = np.array([0.9, 0.5, 0.5, 0.1])
    y_rk = np.array([1.0, 1.0, 0.0, 0.0])
    sw_rk = np.array([2.0, 3.0, 1.0, 4.0])
    assert eval_oof_loss(sc, y_rk, task="binary", metric="roc_auc", sample_weight=sw_rk) == pytest.approx(
        0.06, abs=1e-12
    )
    assert eval_oof_loss(sc, y_rk, task="binary", metric="pr_auc", sample_weight=sw_rk) == pytest.approx(
        0.10, abs=1e-12
    )

    # Multiclass raw-logit logloss
    logits = np.array([[1000.0, -1000.0, -1000.0], [0.0, 0.0, 0.0], [-1000.0, 1000.0, -1000.0]])
    y_mc = np.array([0.0, 1.0, 2.0])
    assert eval_oof_loss(logits, y_mc, task="multiclass", sample_weight=[2.0, 3.0, 0.0]) == pytest.approx(
        3.0 * np.log(3.0) / 5.0, rel=1e-12
    )

    # Non-finite prediction yields +inf (including on prob space)
    assert np.isinf(eval_oof_loss(np.array([0.5, np.nan]), np.array([1.0, 0.0]), task="binary", space="prob"))

    # space="prob" must be rejected for regression and multiclass instead of silently falling back to raw.
    with pytest.raises(ValueError, match="space='prob'"):
        eval_oof_loss(pred_r, y_r, task="regression", space="prob")
    with pytest.raises(ValueError, match="space='prob'"):
        eval_oof_loss(np.array([[0.9, 0.1], [0.1, 0.9]]), np.array([0.0, 1.0]), task="multiclass", space="prob")
    with pytest.raises(ValueError, match="sample_weight"):
        eval_oof_loss(pred_r, y_r, task="regression", sample_weight=np.zeros(4))


def test_interleave_by_archetype_wide_ids_and_deferred():
    """FLC_EnsembleInterleaveByArchetype preserves first-seen order, defers flagged items, and handles wide ints."""
    assert interleave_by_archetype(
        [0, 0, 2, 1, 3, 2, 0], is_deferred=[False, False, False, False, True, False, False]
    ) == [
        0,
        2,
        3,
        1,
        5,
        6,
        4,
    ]
    assert interleave_by_archetype([]) == []

    # Wide 64-bit integer IDs must not collide via int32 truncation.
    assert interleave_by_archetype([0, 0, 2**32, 2**32]) == [0, 2, 1, 3]
    assert interleave_by_archetype([-(10**12), -(10**12), 10**12, 10**12]) == [0, 2, 1, 3]

    with pytest.raises(ValueError, match="integers"):
        interleave_by_archetype([False, True])  # type: ignore[list-item]


def test_select_ensemble_weights_rank_mean_exact_ties_and_top_k_clamping():
    """select_ensemble_weights preserves exact ties in rank_mean and clamps large top_k before C ABI narrowing."""
    x = np.arange(5, dtype=np.float64)
    z = np.zeros(5, dtype=np.float64)
    y = np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    # Every row has exact summed doubled rank = 20 regardless of column permutation -> ROC-AUC loss == 0.5.
    res1 = flc.select_ensemble_weights(np.column_stack([x, z, z, z, -x]), y, task="binary", method="rank_mean")
    res2 = flc.select_ensemble_weights(np.column_stack([z, z, z, x, -x]), y, task="binary", method="rank_mean")
    assert res1.prediction_space == "rank"
    assert res1.alpha is None
    assert res1.intercept == 0.0
    np.testing.assert_allclose(res1.weights, np.full(5, 0.2), atol=1e-15)
    assert res1.oof_metric == pytest.approx(0.5, abs=1e-15)
    assert res2.oof_metric == pytest.approx(0.5, abs=1e-15)

    with pytest.raises(ValueError, match="binary"):
        flc.select_ensemble_weights(np.column_stack([x, -x]), x, task="regression", method="rank_mean")

    # top_k=sys.maxsize must select all 8 candidates rather than wrapping to -1 in ctypes.c_int.
    rng = np.random.default_rng(7)
    X8 = rng.normal(size=(40, 8))
    y8 = rng.normal(size=40)
    res_all = flc.select_ensemble_weights(X8, y8, task="regression", method="top_k", top_k=sys.maxsize)
    assert res_all.n_selected == 8
    np.testing.assert_allclose(res_all.weights, np.full(8, 1.0 / 8.0), atol=1e-14)


def test_select_ensemble_weights_forwards_guard_and_non_finite_switches():
    """select_ensemble_weights forwards regression_guard=False and allow_non_finite=True to C++."""
    # Extreme regression prediction outside [y_min - 1.5*span, y_max + 1.5*span]:
    # direct wrapper keeps it (regression_guard=False), default native wrapper drops it.
    y_reg = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    X_guard = np.array([[100.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    res_direct = flc.select_ensemble_weights(X_guard, y_reg, task="regression", method="top_k", top_k=2)
    np.testing.assert_allclose(res_direct.weights, np.array([0.5, 0.5]), atol=1e-15)
    res_guarded = select_and_merge_ensemble(X_guard, y_reg, task="regression", method="top_k", top_k=2)
    np.testing.assert_allclose(res_guarded["weights"], np.array([0.0, 1.0]), atol=1e-15)

    # Infinite binary margins: direct wrapper maps +/-inf to 0/1 (allow_non_finite=True),
    # default native wrapper rejects non-finite OOF predictions.
    y_bin = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    X_inf = np.array([[-np.inf, 1.0, 0.0], [np.inf, -1.0, 0.0], [-2.0, 1.0, 0.0], [2.0, -1.0, 0.0]], dtype=np.float64)
    res_inf = flc.select_ensemble_weights(X_inf, y_bin, task="binary", method="nn_ridge")
    assert np.isfinite(res_inf.oof_metric)
    assert np.all(np.isfinite(res_inf.weights))
    with pytest.raises(FalcataError, match="finite"):
        select_and_merge_ensemble(X_inf, y_bin, task="binary", method="nn_ridge")

    # Link-family regression member with NaN raw OOF: allow_non_finite=True allows top_k=1 to pick finite sibling,
    # while allow_non_finite=False rejects it cleanly.
    rng = np.random.default_rng(19)
    X_tr = rng.normal(size=(40, 3)).astype(np.float32)
    y_pos = np.exp(0.3 * X_tr[:, 0] + 0.5).astype(np.float64)
    ds = flc.Dataset(X_tr, label=y_pos)
    bp = {"num_leaves": 4, "verbosity": -1, "num_threads": 2, "deterministic": True}
    b_pois = flc.train({**bp, "objective": "poisson"}, ds, num_boost_round=3)
    b_l2 = flc.train({**bp, "objective": "regression"}, ds, num_boost_round=3)
    oof_link = np.column_stack([b_pois.predict(X_tr, raw_score=True), b_l2.predict(X_tr, raw_score=True)])
    oof_link[0, 0] = np.nan
    with pytest.raises(FalcataError, match="finite"):
        select_and_merge_ensemble(
            oof_link,
            y_pos,
            task="regression",
            method="top_k",
            top_k=1,
            member_boosters=[b_pois, b_l2],
            member_family_ids=[0, 1],
            merge=False,
            regression_guard=False,
            allow_non_finite=False,
        )
    res_link_tol = select_and_merge_ensemble(
        oof_link,
        y_pos,
        task="regression",
        method="top_k",
        top_k=1,
        member_boosters=[b_pois, b_l2],
        member_family_ids=[0, 1],
        merge=False,
        regression_guard=False,
        allow_non_finite=True,
    )
    np.testing.assert_allclose(res_link_tol["weights"], np.array([0.0, 1.0]), atol=1e-15)
    assert np.isfinite(res_link_tol["oof_metric"])

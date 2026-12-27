# coding: utf-8
"""Tests for PR 30 selector-aware ASL gating and fast-preset Phase-1 binary additions."""

import os

import numpy as np
import pytest

from falcata.diverse_ensemble import DiverseEnsemble, default_diverse_specs

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"

ASL_FAMILY_NAMES = {
    "gbdt_asl_neg2",
    "et_gbdt_asl_neg2",
    "oblivious_d5_asl_neg2",
    "gbdt_asl_neg3",
    "gbdt_asl_neg2_deep",
    "oblivious_d6_asl_neg2",
}

EXPECTED_ASL_COUNTS = {
    "fast": 1,
    "standard": 3,
    "automl": 3,
    "max": 6,
    "tabarena": 6,
}


@pytest.mark.parametrize("preset", ["fast", "standard", "automl", "max", "tabarena"])
def test_selector_aware_asl_gating_catalog(preset):
    ref_none = default_diverse_specs(
        task="binary", preset=preset, include_imbalanced=True, include_oblique=False, selector=None
    )
    asl_ref = [s for s in ref_none if s.name in ASL_FAMILY_NAMES]
    assert len(asl_ref) == EXPECTED_ASL_COUNTS[preset]

    # PR-AUC selectors, None, and empty selector retain exact ModelSpecs (names, params, budgets, order).
    for pr_sel in ("", "pr_auc_blend", "caruana_pr_auc", "caruana_pr_auc_calibrated"):
        specs = default_diverse_specs(
            task="binary", preset=preset, include_imbalanced=True, include_oblique=False, selector=pr_sel
        )
        assert specs == ref_none

    # Non-PR selectors (and unknown non-empty selectors) drop ONLY ASL families while preserving exact order.
    expected_no_asl = [s for s in ref_none if s.name not in ASL_FAMILY_NAMES]
    for non_pr_sel in (
        "auc_blend",
        "roc_auc_optimal",
        "nn_logistic",
        "nn_logistic_simplex",
        "caruana_auc_calibrated",
        "unknown_selector",
    ):
        specs = default_diverse_specs(
            task="binary", preset=preset, include_imbalanced=True, include_oblique=False, selector=non_pr_sel
        )
        assert specs == expected_no_asl
        assert not any("asl_gamma_neg" in s.params for s in specs)


def test_fast_preset_phase1_binary_only_additions():
    fast_bin = [
        s.name
        for s in default_diverse_specs(task="binary", preset="fast", has_categoricals=True, include_oblique=False)
    ]
    assert fast_bin == [
        "gbdt_shallow",
        "gbdt_balanced",
        "gbdt_deep",
        "et_gbdt_med",
        "gbdt_path_smooth_pruned",
        "gbdt_heavy_reg",
        "ert_deep",
        "gbdt_cat_rand",
        "gbdt_smooth_d5",
        "gbdt_stumps_d3",
    ]
    # Regression fast must remain strictly unchanged (no unintended binary additions).
    fast_reg = [
        s.name
        for s in default_diverse_specs(task="regression", preset="fast", has_categoricals=True, include_oblique=False)
    ]
    assert fast_reg == [
        "gbdt_shallow",
        "gbdt_balanced",
        "gbdt_deep",
        "et_gbdt_med",
        "gbdt_path_smooth_pruned",
        "gbdt_heavy_reg",
        "ert_deep",
        "gbdt_cat_rand",
        "gbdt_fine_fast",
    ]


@pytest.mark.parametrize(
    "device_type",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))],
)
def test_diverse_ensemble_selector_aware_asl_end_to_end(device_type):
    rng = np.random.default_rng(123)
    n = 600
    X = rng.standard_normal((n, 10)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1] - 3.2
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    assert float(y.mean()) < 0.15

    de_auc = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        selector="auc_blend",
        device_type=device_type,
        base_params={"num_threads": 2},
    ).fit(X, y)
    assert de_auc.imbalance_applied_ is True
    assert not any(sp.name in ASL_FAMILY_NAMES for sp in de_auc.specs_)
    p_auc = de_auc.predict(X[:30])
    assert np.all(np.isfinite(p_auc))

    de_pr = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        selector="pr_auc_blend",
        device_type=device_type,
        base_params={"num_threads": 2},
    ).fit(X, y)
    assert de_pr.imbalance_applied_ is True
    assert any(sp.name in ASL_FAMILY_NAMES for sp in de_pr.specs_)
    p_pr = de_pr.predict(X[:30])
    assert np.all(np.isfinite(p_pr))

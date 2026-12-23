# coding: utf-8
"""Tests for Wave 6 PR 32: radix-sort ranking selectors, AutoNFold minority guard, and interaction-masked families."""

import os
import pickle

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from falcata.diverse_ensemble import (
    DiverseEnsemble,
    ModelSpec,
    _auto_nfold_native,
    _no_interaction_specs_native,
    _spec_archetype_id,
    select_ensemble_weights,
)
from falcata.ensemble import fit_caruana_greedy

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))]


def test_radix_ranking_selectors_exact_parity_with_ties_neg_zero_and_weights():
    rng = np.random.default_rng(3201)
    n = 4096  # >= 2048 triggers 11-bit LSD radix sort path
    y = (rng.uniform(size=n) < 0.08).astype(np.float64)
    s0 = np.round(rng.standard_normal(n) + 1.4 * y, 1)
    s0[:100] = -0.0
    s0[100:200] = 0.0
    s0[200:250] = -1e50
    s0[250:300] = 1e50
    s1 = rng.standard_normal(n) + 1.1 * y
    s2 = rng.standard_normal(n) * 0.5  # noise column
    oof = np.column_stack([s0, s1, s2])
    sw = np.where((np.arange(n) % 2) == 0, 2.0, 0.5).astype(np.float64)

    for sample_weight in (None, sw):
        w_auc, loss_auc = fit_caruana_greedy(
            oof, y, metric="roc_auc", max_steps=10, init_top_k=1, sample_weight=sample_weight
        )
        z_auc = oof @ w_auc
        expected_auc = 1.0 - roc_auc_score(y, z_auc, sample_weight=sample_weight)
        assert np.isclose(loss_auc, expected_auc, atol=1e-12, rtol=1e-12)

        w_ap, loss_ap = fit_caruana_greedy(
            oof, y, metric="pr_auc", max_steps=10, init_top_k=1, sample_weight=sample_weight
        )
        z_ap = oof @ w_ap
        expected_ap = 1.0 - average_precision_score(y, z_ap, sample_weight=sample_weight)
        assert np.isclose(loss_ap, expected_ap, atol=1e-12, rtol=1e-12)
        assert w_ap[0] + w_ap[1] > 0.70

        # Also verify select_ensemble_weights end-to-end on caruana_auc / caruana_pr_auc.
        res_sel = select_ensemble_weights(
            oof, y, method="caruana_pr_auc", task="binary", sample_weight=sample_weight, caruana_steps=10
        )
        assert np.allclose(res_sel.weights, w_ap, atol=1e-12)


def test_auto_nfold_minority_and_fast_classification_boundaries():
    # Regression fast small-N keeps 8-fold; classification fast stays 5-fold.
    assert _auto_nfold_native("fast", 1000, 0) == 8
    assert _auto_nfold_native("fast", 3000, 0) == 8
    assert _auto_nfold_native("fast", 3001, 0) == 5
    assert _auto_nfold_native("fast", 1000, 200) == 5
    assert _auto_nfold_native("fast", 1000, 500) == 5
    assert _auto_nfold_native("fast", 1000, 3) == 3

    # standard/automl/max require >= 250 minority samples before expanding classification CV to 8-fold.
    for preset in ("standard", "automl", "max", "tabarena"):
        assert _auto_nfold_native(preset, 2000, 0) == 8
        assert _auto_nfold_native(preset, 2000, 249) == 5
        assert _auto_nfold_native(preset, 2000, 250) == 8
        assert _auto_nfold_native(preset, 2000, 4) == 4


def test_no_interaction_catalog_and_archetype_parity():
    specs = _no_interaction_specs_native("binary", "fast", n_rows=1000, nfold=5, min_class_count=150)
    assert [s.name for s in specs] == ["gbdt_no_fi_reg", "et_gbdt_no_fi"]
    for sp in specs:
        assert sp.mask_interactions is True
        assert sp.archetype == 10
        assert _spec_archetype_id(ModelSpec(sp.name, dict(sp.params), mask_interactions=True), {}) == 10
    # Positional ModelSpec compatibility: 10th positional arg must remain archetype.
    sp_pos = ModelSpec("pos_test", {}, None, False, None, None, False, None, False, 7)
    assert sp_pos.archetype == 7
    assert sp_pos.mask_interactions is False
    # Fast regression rounds stay capped at 1000 and non-default early_stopping_rounds is respected.
    specs_reg_fast = _no_interaction_specs_native(
        "regression", "fast", n_rows=5000, nfold=5, min_class_count=0, num_boost_round=500, early_stopping_rounds=50
    )
    assert all(s.num_boost_round == 1000 and s.early_stopping_rounds is None for s in specs_reg_fast)
    specs_reg_custom_es = _no_interaction_specs_native(
        "regression", "standard", n_rows=5000, nfold=5, min_class_count=0, num_boost_round=500, early_stopping_rounds=10
    )
    assert all(s.early_stopping_rounds is None for s in specs_reg_custom_es)


@pytest.mark.parametrize("device_type", DEVICES)
def test_mask_interactions_enforced_in_splits_and_log1p_only(device_type):
    rng = np.random.default_rng(3202)
    n = 600
    X = rng.standard_normal((n, 6)).astype(np.float32)
    signal = 2.0 * (X[:, 0] * X[:, 1]) + 1.5 * X[:, 2] - X[:, 3]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-signal))).astype(np.float32)

    de = DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold="auto",
        num_boost_round=30,
        early_stopping_rounds=10,
        selector="auc_blend",
        feature_interactions=True,
        groupby_aggs=False,
        include_linear_trees=False,
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y)

    assert de.nfold_ == 5
    assert de.feature_pool_ is not None
    n_inter = int(de.feature_pool_.num_interactions_)
    assert n_inter > 0
    ctr_start = int(de._n_after_ctr_features or 0)
    masked_cols = set(range(ctr_start, ctr_start + n_inter))

    names = [s.name for s in de.specs_]
    assert "gbdt_no_fi_reg" in names
    assert "et_gbdt_no_fi" in names
    # Verify masked boosters actually have ZERO splits on interaction columns.
    for idx, sp in enumerate(de.specs_):
        if sp.mask_interactions:
            for bst_f in de.family_boosters_[idx]:
                imp = bst_f.feature_importance(importance_type="split")
                for col_i in masked_cols:
                    assert int(imp[col_i]) == 0

    bst = de.to_booster()
    p_de = de.predict(X[:40])
    p_bst = bst.predict(X[:40])
    np.testing.assert_allclose(p_de, p_bst, rtol=1e-6, atol=1e-6)
    p_pkl = pickle.loads(pickle.dumps(de)).predict(X[:40])
    np.testing.assert_allclose(p_de, p_pkl, rtol=1e-12, atol=1e-12)

    # Custom log1p-only regression ensemble with mask_interactions=True must also enforce the mask.
    y_pos = np.exp(0.3 * signal + 1.5).astype(np.float32)
    specs_log = [
        ModelSpec(
            "log_masked",
            {"max_depth": 4, "num_leaves": 15, "learning_rate": 0.08},
            num_boost_round=25,
            target_transform="log1p",
            mask_interactions=True,
        ),
    ]
    de_log = DiverseEnsemble(
        task="regression",
        specs=specs_log,
        nfold=3,
        feature_interactions=True,
        groupby_aggs=False,
        include_oblique=False,
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y_pos)
    assert de_log.feature_pool_ is not None
    n_inter_l = int(de_log.feature_pool_.num_interactions_)
    assert n_inter_l > 0
    ctr_l = int(de_log._n_after_ctr_features or 0)
    for bst_f in de_log.family_boosters_[0]:
        imp = bst_f.feature_importance(importance_type="split")
        for col_i in range(ctr_l, ctr_l + n_inter_l):
            assert int(imp[col_i]) == 0


def test_large_n_pr_auc_blend_selects_signal_models():
    rng = np.random.default_rng(3203)
    n, m = 105_000, 24
    y = (rng.uniform(size=n) < 0.02).astype(np.float64)
    oof = rng.standard_normal((n, m))
    oof[:, 0] += 2.5 * y
    oof[:, 1] += 2.3 * y
    fids = (np.arange(n) % 3).astype(np.uint8)
    res = select_ensemble_weights(oof, y, method="pr_auc_blend", task="binary", fold_ids=fids, caruana_steps=30)
    assert np.all(np.isfinite(res.weights))
    assert res.weights[0] + res.weights[1] > 0.75
    assert np.isfinite(res.oof_metric)

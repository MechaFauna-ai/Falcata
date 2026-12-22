# coding: utf-8
"""Tests for PR 31 Hybrid L2 residual stacking and Stage-1 ASL/imbalanced archetype protection."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import DiverseEnsemble, ModelSpec, _spec_archetype_id, default_diverse_specs

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA only"))]


def test_stage1_asl_and_shallow_imb_archetypes_distinct_and_precedence():
    specs = default_diverse_specs(
        task="binary", preset="max", has_categoricals=True, include_oblique=True, include_imbalanced=True
    )
    by_name = {s.name: s for s in specs}
    for asl_name in (
        "gbdt_asl_neg2",
        "et_gbdt_asl_neg2",
        "oblivious_d5_asl_neg2",
        "gbdt_asl_neg3",
        "gbdt_asl_neg2_deep",
        "oblivious_d6_asl_neg2",
    ):
        assert by_name[asl_name].archetype == 8
        # Python fallback (archetype=None) must agree with C++ catalog archetype ID.
        assert _spec_archetype_id(ModelSpec(asl_name, dict(by_name[asl_name].params)), {}) == 8
    for imb_reg_name in ("gbdt_imb_shallow_reg", "gbdt_imb_d2_reg", "gbdt_imb_d3_lr02"):
        assert by_name[imb_reg_name].archetype == 9
        assert _spec_archetype_id(ModelSpec(imb_reg_name, dict(by_name[imb_reg_name].params)), {}) == 9
    for imb_core in ("gbdt_rus", "gbdt_ros", "gbdt_focal", "gbdt_ldam", "rf_rus"):
        assert by_name[imb_core].archetype == 6
    assert by_name["gbdt_balanced"].archetype == 0
    assert by_name["et_gbdt_med"].archetype == 1
    # Row sampling / Tomek takes precedence over ASL (matching C++ FamilyArchetypeId).
    assert _spec_archetype_id(ModelSpec("custom_tomek_asl", {"asl_gamma_neg": 2.0}, tomek=True), {}) == 6


@pytest.mark.parametrize("device_type", DEVICES)
def test_hybrid_l2_residual_stacking_mandatory_activation_sigmoid_and_pickle(device_type):
    rng = np.random.default_rng(77)
    n = 600
    X = rng.standard_normal((n, 8)).astype(np.float32)
    # Deliberately depth-1 tree weak L1 + RFF/Neural + strong pairwise XOR interaction so L2 MUST activate!
    xor_signal = 2.2 * np.sign(X[:, 0] * X[:, 1]) + 0.8 * X[:, 2] - 0.6 * X[:, 3]
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-xor_signal))).astype(np.float32)
    step_xor = 4.0 * ((X[:, 0] > 0.2).astype(np.float32) != (X[:, 1] > -0.2).astype(np.float32)).astype(np.float32)
    y_reg = np.maximum(2.0 + step_xor + 1.5 * X[:, 2] - 1.0 * X[:, 3] + 0.1 * rng.standard_normal(n), 0.1).astype(
        np.float32
    )

    # Binary with non-unit sigmoid=2.0 + RFF + TabM-mini + depth-1 weak trees.
    specs_bin = [
        ModelSpec("stump_0", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}, num_boost_round=35),
        ModelSpec(
            "stump_1", {"max_depth": 1, "num_leaves": 2, "extra_trees": True, "learning_rate": 0.1}, num_boost_round=35
        ),
    ]
    de_bin = DiverseEnsemble(
        task="binary",
        specs=specs_bin,
        nfold=3,
        n_repeats=1,
        rff_kernel=True,
        rff_n_features=64,
        neural_tabular=True,
        neural_k=2,
        neural_hidden_dim=32,
        neural_max_epochs=2,
        meta_learner="gbdt_residual",
        device_type=device_type,
        base_params={"num_threads": 2, "sigmoid": 2.0},
        seed=42,
    ).fit(X, y_bin)
    assert de_bin.l2_applied_ is True
    assert de_bin._l2_is_hybrid_ is True
    p_bin = de_bin.predict(X[:40])
    p_raw = de_bin.predict(X[:40], raw_score=True)
    assert p_bin.shape == (40,)
    assert np.all(np.isfinite(p_bin))
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))
    # Verify non-unit sigmoid=2.0 consistency between raw_score=True and probabilities.
    np.testing.assert_allclose(p_bin, 1.0 / (1.0 + np.exp(-2.0 * p_raw)), rtol=1e-10, atol=1e-10)

    # Pickle round-trip must preserve exact hybrid L2 predictions.
    restored = pickle.loads(pickle.dumps(de_bin))
    np.testing.assert_allclose(restored.predict(X[:40]), p_bin, rtol=1e-12, atol=1e-12)
    with pytest.raises(flc.basic.FalcataError, match="Hybrid L2|native RFF|native TabM|log1p"):
        de_bin.to_booster()
    with pytest.raises(flc.basic.FalcataError, match="Hybrid L2"):
        de_bin.compress("int8")

    # Regression with log1p + linear_tree + RFF + TabM-mini + depth-1 weak tree -> hybrid L2 MUST activate.
    specs_reg = [
        ModelSpec("stump_r", {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}, num_boost_round=35),
        ModelSpec(
            "log_r",
            {"max_depth": 1, "num_leaves": 2, "learning_rate": 0.1},
            num_boost_round=35,
            target_transform="log1p",
        ),
        ModelSpec(
            "lin_r", {"linear_tree": True, "max_depth": 1, "num_leaves": 2, "learning_rate": 0.1}, num_boost_round=25
        ),
    ]
    de_reg = DiverseEnsemble(
        task="regression",
        specs=specs_reg,
        nfold=3,
        n_repeats=1,
        rff_kernel=True,
        rff_n_features=32,
        neural_tabular=True,
        neural_k=2,
        neural_hidden_dim=32,
        neural_max_epochs=2,
        meta_learner="gbdt_residual",
        device_type=device_type,
        base_params={"num_threads": 2},
        seed=42,
    ).fit(X, y_reg)
    assert de_reg.l2_applied_ is True
    assert de_reg._l2_is_hybrid_ is True
    p_reg = de_reg.predict(X[:40])
    assert p_reg.shape == (40,)
    assert np.all(np.isfinite(p_reg))
    restored_r = pickle.loads(pickle.dumps(de_reg))
    np.testing.assert_allclose(restored_r.predict(X[:40]), p_reg, rtol=1e-12, atol=1e-12)

    # Legacy pre-PR-31 pickle state without _l2_is_hybrid_ fields must still restore and predict cleanly.
    st_legacy = de_bin.__getstate__()
    for new_k in (
        "_l2_is_hybrid_",
        "_l2_tree_positions",
        "_l2_linear_entries",
        "_l2_log_entries",
        "_l2_rff_pos",
        "_l2_neural_pos",
    ):
        st_legacy.pop(new_k, None)
    st_legacy["l2_applied_"] = False
    de_leg = DiverseEnsemble.__new__(DiverseEnsemble)
    de_leg.__setstate__(st_legacy)
    assert de_leg._l2_is_hybrid_ is False
    assert np.all(np.isfinite(de_leg.predict(X[:20])))


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
def test_max_stage1_preserves_asl_and_shallow_imbalanced_champions_cuda():
    rng = np.random.default_rng(109)
    n = 1200
    X = rng.standard_normal((n, 16)).astype(np.float32)
    logits = 1.6 * X[:, 0] - 1.2 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] - 3.3
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    assert float(y.mean()) < 0.15

    de = DiverseEnsemble(
        task="binary",
        preset="max",
        nfold=3,
        selector="pr_auc_blend",
        stage1_rounds=40,
        stage2_top_k=18,
        num_boost_round=40,
        early_stopping_rounds=15,
        rff_kernel=False,
        neural_tabular=False,
        device_type="cuda",
        seed=42,
    ).fit(X, y)
    assert de.successive_halving_applied_ is True
    promoted_names = {sp.name for sp in de.specs_}
    asl_names = {
        "gbdt_asl_neg2",
        "et_gbdt_asl_neg2",
        "oblivious_d5_asl_neg2",
        "gbdt_asl_neg3",
        "gbdt_asl_neg2_deep",
        "oblivious_d6_asl_neg2",
    }
    imb_reg_names = {"gbdt_imb_shallow_reg", "gbdt_imb_d2_reg", "gbdt_imb_d3_lr02"}
    assert promoted_names & asl_names, f"Stage-1 failed to protect any ASL champion: {promoted_names}"
    assert promoted_names & imb_reg_names, f"Stage-1 failed to protect any shallow-reg imb champion: {promoted_names}"
    probs = de.predict(X[:50])
    assert np.all(np.isfinite(probs))

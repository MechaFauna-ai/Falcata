# coding: utf-8
"""Regression and parity tests for the native C++ DiverseEnsemble planner, classifier, and mask builder."""

import numpy as np
import pytest

from falcata import DiverseEnsemble, ModelSpec
from falcata.basic import FalcataError
from falcata.diverse_ensemble import (
    _COMPAT_DISALLOW_GBDT_PL,
    _COMPAT_DISALLOW_OBLIVIOUS,
    _COMPAT_DISALLOW_SPARSE_OBLIQUE,
    _MASK_INCLUDE_CTR,
    _MASK_INCLUDE_FP,
    _MASK_INCLUDE_NA,
    _MASK_IS_LINEAR,
    _MASK_IS_NO_INTERACTION,
    _MASK_IS_OBLIQUE,
    _MASK_IS_SPARSE_OBLIQUE,
    _MASK_IS_SPARSE_PRUNED,
    _SPEC_OUT_HAS_ALT_REG_OBJ,
    _SPEC_OUT_IS_LINEAR,
    _SPEC_OUT_IS_SPARSE_OBLIQUE,
    _base_params_disallow_gbdt_pl,
    _base_params_disallow_sparse_oblique,
    _build_spec_feature_masks_native,
    _classify_specs_native,
    _plan_auto_gating_native,
    _resolve_boosting_kind,
    _spec_archetype_id,
    _tri_state,
)


def test_tri_state_numeric_flags_and_numpy_bools():
    assert _tri_state("auto") == -1
    assert _tri_state(True) == 1
    assert _tri_state(np.True_) == 1
    assert _tri_state(False) == 0
    assert _tri_state(np.False_) == 0
    # Numeric 0/1 must NOT silently map to -1 (auto).
    assert _tri_state(0) == 0
    assert _tri_state(1) == 0


def test_imbalance_zero_stays_disabled_end_to_end():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    y = (np.arange(200) < 10).astype(np.float32)  # 5% minority -> auto would enable imbalance
    ens = DiverseEnsemble(
        task="binary",
        preset="fast",
        imbalance=0,
        nfold=2,
        num_boost_round=5,
        early_stopping_rounds=3,
        include_oblique=False,
        include_linear_trees=False,
        include_sparse_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        freq_encoding=False,
        row_stats=False,
        cat_ctr=False,
        cat_ctr_rsfc=False,
        rff_kernel=False,
        neural_tabular=False,
        device_type="cpu",
        seed=0,
    )
    ens.fit(X, y)
    assert ens.imbalance_applied_ is False


def test_oblique_density_handles_infinity_and_nan():
    ens = DiverseEnsemble(oblique_density=(0.5, float("inf")), device_type="cpu")
    assert ens._resolved_oblique_density(5) == (1.0, 5.0)
    ens_single = DiverseEnsemble(oblique_density=float("inf"), device_type="cpu")
    assert ens_single._resolved_oblique_density(3) == 3.0


def test_compat_aliases_gpu_goss_and_device_none_fallback():
    # CUDA/GPU + GOSS supports GBDT-PL; CUDA/GPU + deterministic supports sparse_oblique.
    assert _base_params_disallow_gbdt_pl({"device": "gpu", "data_sample_strategy": "goss"}, "cpu") is False
    assert _base_params_disallow_gbdt_pl({"reg_alpha": 0.25}, "cpu") is True
    assert _base_params_disallow_sparse_oblique({"device": "gpu", "deterministic": True}, "cpu") is False
    assert (
        _base_params_disallow_sparse_oblique({"device": "cuda", "deterministic": True, "quant_mode": "auto"}, "cpu")
        is False
    )
    assert _base_params_disallow_sparse_oblique({"era_splitting": "temporal"}, "cpu") is True

    plan = _plan_auto_gating_native(
        {"task": "binary", "default_device_type": "cuda", "n_rows": 1000, "n_raw_features": 20},
        {"device_type": None},
    )
    assert plan["effective_device_type"] == "cuda"
    assert plan["is_cuda_dev"] is True


def test_classify_specs_aliases_archetypes_and_gbrt():
    specs = [
        ModelSpec("gbdt_alias", {"boosting_type": "gbrt"}),
        ModelSpec("rf_alias", {"boost": "random_forest"}),
        ModelSpec("lin_alias", {"linear_trees": True}),
        ModelSpec("so_alias", {"split_axis": "sparse-oblique"}),
        ModelSpec("huber_alias", {"app": "huber"}),
        ModelSpec("obliv_alias", {"growing_strategy": "oblivious"}),
    ]
    archs, kinds, sflags, cflags = _classify_specs_native(
        specs,
        {"min_split_loss": 0.1, "device": "gpu", "data_sample_strategy": "goss"},
        task="regression",
        default_device_type="cpu",
    )
    assert _resolve_boosting_kind({}, {"boosting": "gbrt"}) == "gbdt"
    assert _resolve_boosting_kind({}, {"boost": "random_forest"}) == "rf"
    assert int(archs[0]) == 0
    assert int(archs[1]) == 4
    assert int(archs[3]) == 11
    assert int(archs[5]) == 2
    assert _spec_archetype_id(specs[5], {}) == 2
    assert bool(int(sflags[2]) & _SPEC_OUT_IS_LINEAR)
    assert bool(int(sflags[3]) & _SPEC_OUT_IS_SPARSE_OBLIQUE)
    assert bool(int(sflags[4]) & _SPEC_OUT_HAS_ALT_REG_OBJ)
    assert not bool(cflags & _COMPAT_DISALLOW_GBDT_PL)
    assert bool(cflags & _COMPAT_DISALLOW_OBLIVIOUS)
    assert not bool(cflags & _COMPAT_DISALLOW_SPARSE_OBLIQUE)


def test_build_spec_feature_masks_native_parity():
    inc_all = _MASK_INCLUDE_CTR | _MASK_INCLUDE_FP | _MASK_INCLUDE_NA
    sp_mask = np.array([1, 0, 1, 1], dtype=np.uint8)
    flags = [
        inc_all,
        inc_all | _MASK_IS_OBLIQUE,
        inc_all | _MASK_IS_SPARSE_PRUNED,
        inc_all | _MASK_IS_NO_INTERACTION,
        inc_all | _MASK_IS_SPARSE_OBLIQUE,
        inc_all | _MASK_IS_LINEAR,
    ]
    mat, any_masked = _build_spec_feature_masks_native(
        n_raw=4,
        n_after_ctr=6,
        n_after_fp_inter=8,
        n_after_fp=13,
        n_after_oblique=16,
        n_total_cols=18,
        spec_mask_flags=flags,
        sparse_mask=sp_mask,
        oblique_uses_orig_num=True,
        fp_num_groupby=1,
        fp_groupby_stride=5,
    )
    assert any_masked is True
    assert mat.shape == (6, 18)
    # Raw spec masks oblique [13:16]
    assert np.all(mat[0, 13:16] == 0)
    assert np.all(mat[0, :13] == 1)
    assert np.all(mat[0, 16:] == 1)
    # Oblique spec masks CTR [4:6]
    assert np.all(mat[1, 4:6] == 0)
    assert np.all(mat[1, :4] == 1)
    assert np.all(mat[1, 6:] == 1)
    # Sparse-pruned masks col 1 and oblique [13:16]
    assert mat[2, 1] == 0
    assert mat[2, 0] == 1
    assert np.all(mat[2, 13:16] == 0)
    # No-interaction masks [6:8] and oblique [13:16]
    assert np.all(mat[3, 6:8] == 0)
    assert np.all(mat[3, 13:16] == 0)
    # Sparse-oblique masks [6:8] and oblique [13:16]
    assert np.all(mat[4, 6:8] == 0)
    assert np.all(mat[4, 13:16] == 0)
    # Linear masks [6:8], groupby rel-ratio col 12, and oblique [13:16]
    assert np.all(mat[5, 6:8] == 0)
    assert mat[5, 12] == 0
    assert np.all(mat[5, 13:16] == 0)


def test_planner_rejects_invalid_requests_and_malformed_numbers():
    with pytest.raises(FalcataError, match="exact int32 integer"):
        _plan_auto_gating_native({"cat_ctr": 1.5})
    with pytest.raises(FalcataError, match="unknown request field"):
        _plan_auto_gating_native({"bogus_key": 1})
    with pytest.raises(FalcataError, match="valid number"):
        _plan_auto_gating_native({}, {"lambda_l1": "not_a_number"})

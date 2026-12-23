# coding: utf-8
"""Tests for PR 28 TabArena fast preset overhaul (pure-tree zoo, regression convergence, small-N 8-fold, export)."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.diverse_ensemble import _auto_nfold_native

CUDA_ENABLED = os.environ.get("TASK") == "cuda"
cuda_only = pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda_only)]


def test_fast_preset_catalog_overhaul_and_standard_ordered_invariance():
    # Binary fast: drops slow dart_med / rf_deep in favor of Phase-1 parallel pure-tree champions + ert_deep.
    bin_fast_specs = flc.default_diverse_specs(
        task="binary", preset="fast", has_categoricals=True, include_oblique=False
    )
    bin_fast = {s.name: s for s in bin_fast_specs}
    for promoted in ("gbdt_path_smooth_pruned", "gbdt_heavy_reg", "ert_deep", "gbdt_cat_rand"):
        assert promoted in bin_fast
    for removed in ("dart_med", "rf_deep", "oblivious_d6"):
        assert removed not in bin_fast

    # Pin EXACT ordered family names on standard/automl/max so member indices & RNG seeds never shift!
    bin_std_names = [
        s.name
        for s in flc.default_diverse_specs(
            task="binary", preset="standard", has_categoricals=True, include_oblique=False
        )
    ]
    assert bin_std_names == [
        "gbdt_shallow",
        "gbdt_balanced",
        "gbdt_deep",
        "et_gbdt_med",
        "dart_med",
        "rf_deep",
        "ert_deep",
        "oblivious_d6",
        "gbdt_path_smooth_pruned",
        "gbdt_smooth_d5",
        "gbdt_stumps_d3",
        "gbdt_heavy_reg",
        "et_gbdt_deep",
        "dart_et",
        "gbdt_cat_rand",
        "gbdt_cat_smooth_hi",
    ]
    mc_std_names = [
        s.name
        for s in flc.default_diverse_specs(
            task="multiclass", preset="standard", has_categoricals=True, include_oblique=False
        )
    ]
    assert mc_std_names == [
        "gbdt_shallow",
        "gbdt_balanced",
        "gbdt_deep",
        "et_gbdt_med",
        "gbdt_path_smooth_pruned",
        "gbdt_smooth_d5",
        "et_gbdt_deep",
        "oblivious_d6",
        "gbdt_stumps_d3",
        "gbdt_heavy_reg",
        "gbdt_lr02_leaves127",
        "gbdt_cat_rand",
        "gbdt_cat_smooth_hi",
    ]
    imb_std_names = [s.name for s in flc.imbalanced_diverse_specs("standard")]
    assert imb_std_names == [
        "gbdt_rus",
        "gbdt_ros",
        "gbdt_focal",
        "gbdt_fine_tail",
        "rf_rus",
        "et_gbdt_rus",
        "ert_rus",
        "gbdt_tomek_focal",
        "gbdt_is_unbalance",
        "gbdt_imb_shallow_reg",
        "gbdt_imb_d2_reg",
        "gbdt_asl_neg2",
        "et_gbdt_asl_neg2",
        "oblivious_d5_asl_neg2",
        "gbdt_ldam",
    ]

    # Regression fast: adds lean 127-leaf gbdt_fine_fast and lifts default 500-round budget to 1000 (800 gbdt_deep).
    reg_fast = {
        s.name: s
        for s in flc.default_diverse_specs(
            task="regression", preset="fast", n_rows=10000, nfold=5, num_boost_round=500, early_stopping_rounds=50
        )
    }
    assert "gbdt_fine_fast" in reg_fast
    assert "gbdt_fine_deep" not in reg_fast
    assert reg_fast["gbdt_balanced"].num_boost_round == 1000
    assert reg_fast["gbdt_fine_fast"].num_boost_round == 1000
    assert reg_fast["gbdt_deep"].num_boost_round == 800

    # Custom budget and early_stopping_rounds=0 stay strictly respected on BOTH large-N and small-N fast!
    reg_custom = {
        s.name: s
        for s in flc.default_diverse_specs(
            task="regression", preset="fast", n_rows=10000, nfold=5, num_boost_round=80, early_stopping_rounds=20
        )
    }
    assert reg_custom["gbdt_balanced"].num_boost_round is None
    assert reg_custom["gbdt_fine_fast"].num_boost_round is None
    for n_check in (10000, 800):
        reg_no_es = {
            s.name: s
            for s in flc.default_diverse_specs(
                task="regression", preset="fast", n_rows=n_check, nfold=5, num_boost_round=500, early_stopping_rounds=0
            )
        }
        assert reg_no_es["gbdt_balanced"].num_boost_round is None
        assert reg_no_es["gbdt_deep"].num_boost_round is None
        assert reg_no_es["gbdt_fine_fast"].num_boost_round is None
        if n_check == 800:
            assert reg_no_es["gbdt_small_n_fine"].num_boost_round == 500

    # Small-N fast imbalanced GBDTs (gbdt_imb_shallow_reg, gbdt_asl_neg2) lift to 1000 alongside sibling GBDTs.
    imb_small_n = {
        s.name: s
        for s in flc.default_diverse_specs(
            task="binary",
            preset="fast",
            include_imbalanced=True,
            n_rows=800,
            nfold=8,
            num_boost_round=500,
            early_stopping_rounds=50,
        )
    }
    assert imb_small_n["gbdt_imb_shallow_reg"].num_boost_round == 1000
    assert imb_small_n["gbdt_asl_neg2"].num_boost_round == 1000
    imb_small_n_no_es = {
        s.name: s
        for s in flc.default_diverse_specs(
            task="binary",
            preset="fast",
            include_imbalanced=True,
            n_rows=800,
            nfold=8,
            num_boost_round=500,
            early_stopping_rounds=0,
        )
    }
    assert imb_small_n_no_es["gbdt_asl_neg2"].num_boost_round is None
    assert imb_small_n_no_es["gbdt_small_n_fine"].num_boost_round == 500

    # Multiclass fast stays lean (no oblivious Phase-2 stall) and adds gbdt_cat_rand when categoricals exist.
    mc_fast = {
        s.name: s
        for s in flc.default_diverse_specs(
            task="multiclass", preset="fast", has_categoricals=True, include_oblique=False
        )
    }
    assert "gbdt_cat_rand" in mc_fast
    assert "oblivious_d6" not in mc_fast

    # Imbalanced fast has 7 fast specialists (preserving rf_rus + adding gbdt_asl_neg2 & gbdt_imb_shallow_reg).
    imb_fast = {s.name: s for s in flc.imbalanced_diverse_specs("fast")}
    assert len(imb_fast) == 7
    assert "rf_rus" in imb_fast
    assert "gbdt_asl_neg2" in imb_fast
    assert "gbdt_imb_shallow_reg" in imb_fast
    assert imb_fast["gbdt_asl_neg2"].num_boost_round == 800
    assert imb_fast["gbdt_asl_neg2"].early_stopping_rounds == 50
    imb_std = {s.name: s for s in flc.imbalanced_diverse_specs("standard")}
    assert len(imb_std) == 15
    assert imb_std["gbdt_asl_neg2"].num_boost_round == 1500
    assert imb_std["gbdt_asl_neg2"].early_stopping_rounds == 75


def test_fast_preset_auto_nfold_small_n_boundaries():
    assert _auto_nfold_native("fast", 39, 0) == 5
    assert _auto_nfold_native("fast", 40, 0) == 8
    assert _auto_nfold_native("fast", 1500, 0) == 8
    assert _auto_nfold_native("fast", 3000, 0) == 8
    assert _auto_nfold_native("fast", 3001, 0) == 5
    # Classification on preset="fast" stays at 5-fold (clamped by min_class_count) to avoid tiny-fold noise.
    assert _auto_nfold_native("fast", 3000, 8) == 5
    assert _auto_nfold_native("fast", 3001, 8) == 5
    assert _auto_nfold_native("fast", 1500, 7) == 5
    assert _auto_nfold_native("fast", 1500, 4) == 4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_fast_preset_raw_space_single_booster_and_auto_freq_encoding(device, task):
    """Raw-space fast preset stays single-Booster exportable with embedded auto freq_encoding and reload parity."""
    rng = np.random.default_rng(42)
    n = 400
    X_num = rng.normal(size=(n, 6)).astype(np.float32)
    cat_vals = [f"c_{i % 24}" for i in rng.integers(0, 24, size=n)]
    df = pd.DataFrame(X_num, columns=[f"f{j}" for j in range(6)])
    df["cat_hi"] = pd.Categorical(cat_vals)

    if task == "regression":
        y = (2.0 * X_num[:, 0] - X_num[:, 1] + (rng.integers(0, 2, size=n) * 0.5)).astype(np.float32)
    elif task == "binary":
        logits = 1.5 * X_num[:, 0] - 1.2 * X_num[:, 1] + rng.normal(0, 0.5, size=n)
        y = (logits > np.quantile(logits, 0.90)).astype(np.float32)
    else:
        scores = np.column_stack([X_num[:, 0], X_num[:, 1], -X_num[:, 0] - X_num[:, 1]])
        y = np.argmax(scores + rng.normal(0, 0.4, size=scores.shape), axis=1).astype(np.int32)

    de = flc.DiverseEnsemble(
        task=task,
        num_class=3 if task == "multiclass" else None,
        preset="fast",
        nfold="auto",
        num_boost_round=20,
        early_stopping_rounds=8,
        device_type=device,
        seed=7,
    ).fit(df.iloc[:320], y[:320])

    assert de.nfold_ == (8 if task == "regression" else 5)
    assert de.feature_pool_ is not None
    assert de.feature_pool_.num_freq_ == 1
    bst = de.to_booster()
    assert bst.has_feature_pool
    reloaded = flc.Booster(model_str=bst.model_to_string())
    assert reloaded.has_feature_pool
    p_de = de.predict(df.iloc[320:])
    p_bst = bst.predict(df.iloc[320:])
    p_rel = reloaded.predict(df.iloc[320:])
    np.testing.assert_allclose(p_de, p_bst, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p_de, p_rel, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_fast_preset_auto_row_stats_export_and_repeated_cv_guard(device):
    """Auto row_stats activates on fast for N>=2500, D>=20, exports cleanly, and guards repeated CV."""
    rng = np.random.default_rng(123)
    n = 2600
    X = rng.normal(size=(n, 20)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X.mean(axis=1) + rng.normal(0, 0.3, size=n)).astype(np.float32)
    X_tr, X_te = X[:2520], X[2520:]
    y_tr = y[:2520]

    de = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        n_repeats=2,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        num_boost_round=12,
        early_stopping_rounds=6,
        device_type=device,
        base_params={"num_threads": 2} if device == "cpu" else {},
        seed=11,
    ).fit(X_tr, y_tr)

    assert de.feature_pool_ is not None
    assert de.feature_pool_.num_row_stats_ > 0
    assert de.repeated_cv_mode_ == "seed_bagging"
    bst = de.to_booster()
    assert bst.has_feature_pool
    reloaded = flc.Booster(model_str=bst.model_to_string())
    p_de = de.predict(X_te)
    np.testing.assert_allclose(p_de, bst.predict(X_te), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(p_de, reloaded.predict(X_te), rtol=1e-6, atol=1e-6)


def test_fast_preset_fixed_width_per_feature_params_suppress_auto_expansion():
    """User-supplied per-feature vector constraints suppress auto feature-width expansion cleanly."""
    rng = np.random.default_rng(55)
    n_small = 300
    df_small = pd.DataFrame(
        {
            "num0": rng.normal(size=n_small).astype(np.float32),
            "cat_hi": pd.Categorical([f"c_{i % 20}" for i in rng.integers(0, 20, size=n_small)]),
        }
    )
    y_small = (df_small["num0"].to_numpy() + rng.normal(0, 0.5, size=n_small) > 0.0).astype(np.float32)
    for param_key, param_val in [
        ("monotone_constraints", [1, 0]),
        ("feature_contri", [1.0, 0.5]),
    ]:
        de = flc.DiverseEnsemble(
            task="binary",
            preset="fast",
            nfold=2,
            include_oblique=False,
            num_boost_round=8,
            early_stopping_rounds=4,
            device_type="cpu",
            base_params={"num_threads": 2, param_key: param_val},
            seed=3,
        ).fit(df_small, y_small)
        assert de.feature_pool_ is None
        assert de.cat_ctr_pool_ is None
        assert np.all(np.isfinite(de.predict(df_small)))

    # Wide numeric table triggering auto row_stats must also respect max_bin_by_feature.
    n_big = 2520
    X_big = rng.normal(size=(n_big, 20)).astype(np.float32)
    y_big = (X_big[:, 0] - X_big[:, 1] + rng.normal(0, 0.2, size=n_big)).astype(np.float32)
    de_mb = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=2,
        include_oblique=False,
        num_boost_round=8,
        early_stopping_rounds=4,
        device_type="cpu",
        base_params={"num_threads": 2, "max_bin_by_feature": [63] * 20},
        seed=5,
    ).fit(X_big, y_big)
    assert de_mb.feature_pool_ is None
    assert np.all(np.isfinite(de_mb.predict(X_big[:32])))

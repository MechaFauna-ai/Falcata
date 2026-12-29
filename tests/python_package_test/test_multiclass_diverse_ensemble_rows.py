# coding: utf-8
"""DiverseEnsemble applies rows=Bootstrap() and rows=Subsample(...) for task='multiclass' (#1446)."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")

DETERMINISTIC = {"cuda_plan": "auto,nonquant_deterministic:on"}


def _multiclass_data(n: int = 1800, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = np.digitize(X[:, 0] * X[:, 1] + rng.normal(size=n), [-0.5, 0.6]).astype(int)
    return X, y


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("boosting", ["gbdt", "rf", "dart"])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(flc.Bootstrap(), id="bootstrap"),
        pytest.param(flc.Subsample(0.5), id="subsample_0.5"),
    ],
)
def test_multiclass_diverse_ensemble_applies_row_policy(rows, boosting, device):
    X, y = _multiclass_data()
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    extra = {"bagging_fraction": 0.8, "bagging_freq": 1} if boosting == "rf" else {}
    bp = {**DETERMINISTIC} if device == "cuda" else {"num_threads": 2}

    def fit_oof(r_pol, extra_params=None, ens_seed=1, base_extra=None):
        p = {"num_leaves": 7, "boosting": boosting, **extra, **(extra_params or {})}
        return (
            flc.DiverseEnsemble(
                specs=[flc.ModelSpec("m", p, rows=r_pol)],
                task="multiclass",
                nfold=3,
                num_boost_round=8,
                early_stopping_rounds=0,
                seed=ens_seed,
                include_oblique=False,
                feature_interactions=False,
                neural_tabular=False,
                rff_kernel=False,
                groupby_aggs=False,
                device_type=device,
                base_params={**bp, **(base_extra or {})},
            )
            .fit(X, y, fold_ids=fids)
            .oof_raw_
        )

    oof_none = fit_oof(None)
    oof_pol = fit_oof(rows)
    assert np.abs(oof_pol - oof_none).max() > 1e-3

    # Subsample(1.0) is a true no-op even with fixedpoint quantization and per-iteration bagging.
    if isinstance(rows, flc.Subsample):
        bag_bp = {"quant_mode": "fixedpoint", "bagging_fraction": 0.8, "bagging_freq": 1}
        np.testing.assert_array_equal(fit_oof(flc.Subsample(1.0), base_extra=bag_bp), fit_oof(None, base_extra=bag_bp))

    # Family's own bagging_seed (and alias) selects the drawn rows; empty/None counts as unset.
    oof_s9 = fit_oof(rows, {"bagging_seed": 9})
    oof_s10 = fit_oof(rows, {"bagging_seed": 10})
    assert np.abs(oof_s9 - oof_s10).max() > 1e-3
    np.testing.assert_array_equal(oof_s9, fit_oof(rows, {"bagging_fraction_seed": 9}))
    np.testing.assert_array_equal(oof_pol, fit_oof(rows, {"bagging_seed": ""}))
    np.testing.assert_array_equal(oof_pol, fit_oof(rows, {"bagging_seed": None}))

    # Unspecified bagging_seed varies with ensemble seed even under fixed fold_ids.
    assert np.abs(oof_pol - fit_oof(rows, ens_seed=2)).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(flc.Bootstrap(), id="bootstrap"),
        pytest.param(flc.Subsample(0.5), id="subsample_0.5"),
    ],
)
def test_multiclass_base_bagging_seed_does_not_collapse_distinct_families(rows, device):
    """A shared bagging_seed in base_params must not give every multiclass family identical row draws."""
    X, y = _multiclass_data(n=1200)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    bp = {"bagging_seed": 42, **(DETERMINISTIC if device == "cuda" else {"num_threads": 2})}
    specs = [
        flc.ModelSpec("f0", {"num_leaves": 7}, rows=rows),
        flc.ModelSpec("f1", {"num_leaves": 7}, rows=rows),
    ]
    ens = flc.DiverseEnsemble(
        specs=specs,
        task="multiclass",
        nfold=3,
        num_boost_round=8,
        early_stopping_rounds=0,
        seed=1,
        include_oblique=False,
        feature_interactions=False,
        neural_tabular=False,
        rff_kernel=False,
        groupby_aggs=False,
        device_type=device,
        base_params=bp,
    ).fit(X, y, fold_ids=fids)
    assert np.abs(ens.oof_raw_[:, 0, :] - ens.oof_raw_[:, 1, :]).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(flc.Bootstrap(), id="bootstrap"),
        pytest.param(flc.Subsample(0.5), id="subsample_0.5"),
    ],
)
def test_multiclass_diverse_ensemble_nested_cat_ctr_and_stage1_rows(rows, device):
    rng = np.random.default_rng(7)
    n = 1200
    X_num = rng.normal(size=(n, 4)).astype(np.float32)
    cat = rng.integers(0, 6, size=(n, 1)).astype(np.float32)
    X = np.hstack([X_num, cat])
    y = np.digitize(X[:, 0] - 0.5 * X[:, 1] + 0.3 * cat[:, 0] + rng.normal(size=n), [-0.4, 0.8]).astype(int)
    fids = (np.arange(n) % 3).astype(np.uint8)
    bp = {
        "categorical_feature": [4],
        **(DETERMINISTIC if device == "cuda" else {"num_threads": 2}),
    }

    def fit_ens(r_pol, specs, **kw):
        return flc.DiverseEnsemble(
            specs=specs,
            task="multiclass",
            nfold=3,
            num_boost_round=12,
            early_stopping_rounds=0,
            seed=3,
            include_oblique=False,
            feature_interactions=False,
            neural_tabular=False,
            rff_kernel=False,
            groupby_aggs=False,
            device_type=device,
            base_params=bp,
            **kw,
        ).fit(X, y, fold_ids=fids)

    nested_specs_none = [flc.ModelSpec("m0", {"num_leaves": 7}, rows=None)]
    nested_specs_pol = [flc.ModelSpec("m0", {"num_leaves": 7}, rows=rows)]
    ens_nested_none = fit_ens(None, nested_specs_none, cat_ctr=True, cat_ctr_nested=True)
    ens_nested_pol = fit_ens(rows, nested_specs_pol, cat_ctr=True, cat_ctr_nested=True)
    assert ens_nested_none.cat_ctr_nested_applied_
    assert ens_nested_pol.cat_ctr_nested_applied_
    assert np.abs(ens_nested_pol.oof_raw_ - ens_nested_none.oof_raw_).max() > 1e-3

    # Stage-1 halving: 3 candidates -> top 2, compare Stage-1 pilot losses directly.
    s1_specs_none = [
        flc.ModelSpec("m0", {"num_leaves": 7}, rows=None),
        flc.ModelSpec("m1", {"num_leaves": 5}, rows=None),
        flc.ModelSpec("m2", {"num_leaves": 9}, rows=None),
    ]
    s1_specs_pol = [
        flc.ModelSpec("m0", {"num_leaves": 7}, rows=rows),
        flc.ModelSpec("m1", {"num_leaves": 5}, rows=rows),
        flc.ModelSpec("m2", {"num_leaves": 9}, rows=rows),
    ]
    ens_s1_none = fit_ens(None, s1_specs_none, successive_halving=True, stage1_rounds=10, stage2_top_k=2)
    ens_s1_pol = fit_ens(rows, s1_specs_pol, successive_halving=True, stage1_rounds=10, stage2_top_k=2)
    assert ens_s1_none.successive_halving_applied_
    assert ens_s1_pol.successive_halving_applied_
    losses_none = [s["stage1_loss"] for s in ens_s1_none.stage1_screened_stats_]
    losses_pol = [s["stage1_loss"] for s in ens_s1_pol.stage1_screened_stats_]
    assert max(abs(a - b) for a, b in zip(losses_none, losses_pol, strict=True)) > 1e-4


def test_multiclass_diverse_ensemble_rejects_balanced_rus_ros():
    X, y = _multiclass_data(n=300)
    for bad_rows in (flc.BalancedRUS(), flc.BalancedROS()):
        with pytest.raises(ValueError, match="task='binary'"):
            flc.DiverseEnsemble(
                specs=[flc.ModelSpec("m", {"num_leaves": 7}, rows=bad_rows)],
                task="multiclass",
                nfold=3,
                num_boost_round=4,
                early_stopping_rounds=0,
                include_oblique=False,
                feature_interactions=False,
                neural_tabular=False,
                rff_kernel=False,
                groupby_aggs=False,
                device_type="cpu",
            ).fit(X, y)

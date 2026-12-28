# coding: utf-8
"""model_shrink_rate and nesterov rescale earlier trees each round, so a stopped model needs the scales of its best round."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]
RESCALING = {
    "shrink": {"model_shrink_rate": 0.05},
    "shrink_decreasing": {"model_shrink_rate": 0.5, "model_shrink_mode": "decreasing"},
    "nesterov": {"nesterov": True},
}


def _data(task):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 6)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + rng.normal(size=1200)
    if task == "binary":
        return X, (y > 0).astype(int)
    if task == "multiclass":
        return X, np.digitize(y, [-0.6, 0.6])
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", list(RESCALING))
@pytest.mark.parametrize(
    ("task", "extra"),
    [
        ("regression", {}),
        ("regression", {"objective": "huber"}),
        ("binary", {}),
        ("multiclass", {}),
    ],
)
@pytest.mark.parametrize("batch_mode", ["all_at_once", "by_family"])
def test_stopped_fold_models_reproduce_their_out_of_fold_predictions(batch_mode, task, extra, option, device):
    if device == "cuda" and task != "multiclass" and not extra:
        pytest.skip("the batched CUDA trainer refuses these options")
    X, y = _data(task)
    params = {"num_leaves": 15, "learning_rate": 0.15, **RESCALING[option], **extra}
    ens = flc.DiverseEnsemble(
        specs=[flc.ModelSpec("m", params), flc.ModelSpec("plain", {"num_leaves": 7, "learning_rate": 0.1})],
        task=task,
        nfold=3,
        num_boost_round=150,
        early_stopping_rounds=10,
        seed=1,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
        batch_mode=batch_mode,
        device_type=device,
    ).fit(X, y)
    for family in range(2):
        # the statistics count the rounds after the best one too, although the fold models leave them out
        best = [booster.best_iteration for booster in ens.family_boosters_[family]]
        trees_per_round = ens.family_boosters_[family][0].num_model_per_iteration()
        assert ens.family_stats_[family]["trees_trained"] == trees_per_round * sum(min(b + 10, 150) for b in best)
        for fold, booster in enumerate(ens.family_boosters_[family]):
            assert 0 < booster.best_iteration < 150
            rows = ens.fold_ids_ == fold
            np.testing.assert_allclose(
                booster.predict(X[rows], raw_score=True), ens.oof_raw_[rows, family], rtol=1e-5, atol=1e-5
            )


@pytest.mark.parametrize("option", ["shrink", "nesterov"])
def test_time_limit_pruning_uses_pre_truncation_trained_counts(option):
    """A rescaled family whose fold stops early at iteration 1 must not be falsely pruned under time_limit."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(900, 6)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + 0.5 * rng.normal(size=900)).astype(np.float32)
    # Make fold 0 constant zeros so fold 0 has best_iteration=1 (after ~31 trained rounds) while folds 1 and 2 train ~50-80 rounds.
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    y[fids == 0] = 0.0

    params = {"num_leaves": 15, "learning_rate": 0.15, **RESCALING[option]}
    ens = flc.DiverseEnsemble(
        specs=[flc.ModelSpec("rescaled", params), flc.ModelSpec("plain", {"num_leaves": 7, "learning_rate": 0.1})],
        task="regression",
        nfold=3,
        num_boost_round=100,
        early_stopping_rounds=30,
        seed=1,
        time_limit=300.0,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
        device_type="cpu",
    ).fit(X, y, fold_ids=fids)
    names = [sp.name for sp in ens.specs_]
    assert "rescaled" in names
    assert not ens.time_limit_reached_
    idx = names.index("rescaled")
    # Fold 0 stopped at a very small best_iteration while still training >= 31 rounds.
    kept_counts = [b.num_trees() for b in ens.family_boosters_[idx]]
    assert min(kept_counts) < 0.25 * float(np.median(kept_counts))
    for fold, booster in enumerate(ens.family_boosters_[idx]):
        rows = fids == fold
        np.testing.assert_allclose(
            booster.predict(X[rows], raw_score=True), ens.oof_raw_[rows, idx], rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("option", list(RESCALING))
@pytest.mark.parametrize("mode", ["per_fold", "mean"])
def test_stopped_ensemble_members_reproduce_their_out_of_fold_predictions(mode, option):
    X, y = _data("regression")
    fold = (np.arange(len(y)) % 3).astype(np.uint8)
    params = {"objective": "regression", "num_leaves": 15, "learning_rate": 0.2, "verbosity": -1, "device_type": "cpu"}
    params.update(RESCALING[option])
    ens = flc.Ensemble(params=params, members=flc.Bags(k=3), num_boost_round=100)
    ens.fit(
        flc.Dataset(X, y, params=params),
        fold_ids=fold,
        member_fold_ids=[0, 1, 2],
        early_stopping_rounds=10,
        early_stopping_mode=mode,
        return_oof=True,
        oof_raw_score=True,
    )
    for k, booster in enumerate(ens.boosters_):
        assert 0 < booster.best_iteration < 100
        rows = fold == k
        np.testing.assert_allclose(booster.predict(X[rows]), ens.oof_predictions_[rows].ravel(), rtol=1e-6, atol=1e-6)

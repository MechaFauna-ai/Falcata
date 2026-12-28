# coding: utf-8
"""bagging_seed selects the rows that dynamic BalancedRUS draws in each round."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")


# equal seeds must give equal models, which needs deterministic histograms on CUDA
DETERMINISTIC = {"cuda_plan": "auto,nonquant_deterministic:on"}


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6)).astype(np.float32)
    return X, (X[:, 0] * X[:, 1] + rng.normal(size=3000) > 2.0).astype(int)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("packed", [False, True])
def test_a_family_can_set_the_bagging_seed_of_dynamic_rus(packed, device):
    X, y = _data()

    def oof(bagging_seed):
        params = {"num_leaves": 7, "learning_rate": 0.1, "bagging_seed": bagging_seed}
        specs = [flc.ModelSpec("rus", params, rows=flc.BalancedRUS(dynamic=True))]
        if packed:
            specs.append(flc.ModelSpec("plain", {"num_leaves": 5}))
        ens = flc.DiverseEnsemble(
            specs=specs,
            task="binary",
            nfold=3,
            num_boost_round=15,
            early_stopping_rounds=0,
            seed=1,
            include_oblique=False,
            feature_interactions=False,
            groupby_aggs=False,
            rff_kernel=False,
            neural_tabular=False,
            device_type=device,
            base_params=DETERMINISTIC if device == "cuda" else None,
        )
        return ens.fit(X, y).oof_raw_[:, 0]

    first = oof(9)
    np.testing.assert_array_equal(first, oof(9))
    assert np.abs(first - oof(10)).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_bags_draw_different_rows_unless_their_seeds_are_equal(device):
    X, y = _data()
    params = {"objective": "binary", "num_leaves": 7, "verbosity": -1, "device_type": device}
    if device == "cuda":
        params.update(DETERMINISTIC)

    def predictions(member_seeds=None, **overrides):
        members = flc.Bags(k=3, rows=flc.BalancedRUS(dynamic=True), base_seed=5)
        ens = flc.Ensemble(params=params, members=members, num_boost_round=10, overrides=overrides)
        ens.fit(flc.Dataset(X, y, params=params), member_seeds=member_seeds)
        return [b.predict(X) for b in ens.boosters_]

    a, b, c = predictions()
    assert min(np.abs(a - b).max(), np.abs(a - c).max(), np.abs(b - c).max()) > 1e-3
    own_seeds = predictions(bagging_seed=[9, 9, 10])
    np.testing.assert_array_equal(own_seeds[0], own_seeds[1])
    assert np.abs(own_seeds[0] - own_seeds[2]).max() > 1e-3
    np.testing.assert_array_equal(own_seeds, predictions(bagging_fraction_seed=[9, 9, 10]))
    np.testing.assert_array_equal(own_seeds, predictions(member_seeds=[9, 9, 10]))
    np.testing.assert_array_equal(own_seeds, predictions(member_seeds=[1, 2, 3], bagging_seed=[9, 9, 10]))
    # None is an unset seed
    np.testing.assert_array_equal(own_seeds, predictions([9, 9, 10], bagging_fraction_seed=[None, None, 10]))
    predictions(member_seeds=[2**32 - 1, 2**31, 0])

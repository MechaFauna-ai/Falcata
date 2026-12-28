# coding: utf-8
"""bagging_seed selects the rows that dynamic BalancedRUS draws in each round."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import _POLICY_BALANCED_RUS_DYNAMIC, _run_ensemble_train_cuda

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
    # None and empty strings count as unset seeds
    np.testing.assert_array_equal(own_seeds, predictions([9, 9, 10], bagging_fraction_seed=[None, None, 10]))
    np.testing.assert_array_equal(own_seeds, predictions([9, 9, 10], bagging_fraction_seed=["", " ", 10]))
    np.testing.assert_array_equal(
        predictions(member_seeds=[2**32 - 1, 2**31, 0]),
        predictions(bagging_seed=[-1, -(2**31), 0]),
    )

    # A shared bagging_seed in base params must not collapse distinct Bags members.
    base_with_seed = {**params, "bagging_seed": 42}
    ens_shared = flc.Ensemble(
        params=base_with_seed,
        members=flc.Bags(k=3, rows=flc.BalancedRUS(dynamic=True), base_seed=5),
        num_boost_round=10,
    )
    ens_shared.fit(flc.Dataset(X, y, params=base_with_seed))
    sa, sb, sc = [b.predict(X) for b in ens_shared.boosters_]
    assert min(np.abs(sa - sb).max(), np.abs(sa - sc).max(), np.abs(sb - sc).max()) > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_native_c_api_dynamic_rus_seed_precedence(device):
    """Direct native ensemble trainer applies member_seed unless overridden by non-empty bagging_seed."""
    X, y = _data()
    base = {"objective": "binary", "num_leaves": 7, "verbosity": -1, "device_type": device, "bagging_seed": 77}
    if device == "cuda":
        base.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=base).construct()

    def run(overrides, member_seeds):
        res = _run_ensemble_train_cuda(
            train_set=ds,
            base_params=base,
            member_overrides=overrides,
            member_row_policies=[_POLICY_BALANCED_RUS_DYNAMIC, _POLICY_BALANCED_RUS_DYNAMIC],
            member_fold_ids=[-1, -1],
            member_row_params=[0.0, 0.0],
            member_row_stochastic=[1, 1],
            member_seeds=member_seeds,
            member_max_iterations=[-1, -1],
            fold_ids=None,
            base_row_mult=None,
            shared_feature_sampling=False,
            num_boost_round=10,
            early_stopping_rounds=0,
            early_stopping_mode=0,
            return_oof=False,
            oof_raw_score=False,
            valid_metric_kind=2,
            use_cpu=(device == "cpu"),
        )
        return [b.predict(X) for b in res["boosters"]]

    # Without per-member bagging_seed override, distinct member_seeds must produce distinct models on both CPU and CUDA.
    p0, p1 = run([{}, {}], [9, 10])
    assert np.abs(p0 - p1).max() > 1e-3
    # Empty string override counts as unset, so member_seeds still apply.
    e0, e1 = run([{"bagging_seed": ""}, {"bagging_fraction_seed": " "}], [9, 10])
    np.testing.assert_array_equal(p0, e0)
    np.testing.assert_array_equal(p1, e1)
    # Explicit per-member bagging_seed override wins over member_seeds.
    o0, o1 = run([{"bagging_seed": 9}, {"bagging_seed": 9}], [11, 12])
    np.testing.assert_array_equal(o0, o1)
    np.testing.assert_array_equal(o0, p0)

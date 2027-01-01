# coding: utf-8
"""A static row policy and per-iteration bagging draw independently, also in the first iteration."""

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")
DEVICES = ["cpu", pytest.param("cuda", marks=skip_unless_cuda)]
NUM_DATA = 8000


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(NUM_DATA, 5)).astype(np.float32)
    return X, (X[:, 0] * X[:, 1] + rng.normal(size=NUM_DATA) > 1.2).astype(np.float32)


# the policy and the share of the negative and of the positive rows that it keeps; None keeps as many as there are positives
POLICIES = {
    "none": (None, 1.0),
    "subsample": (flc.Subsample(0.5), 0.5),
    "subsample_small": (flc.Subsample(0.3), 0.3),
    "bootstrap": (flc.Bootstrap(), 1.0 - np.exp(-1.0)),
    "rus": (flc.BalancedRUS(), None),
    "rus_dynamic": (flc.BalancedRUS(dynamic=True), None),
    "ros": (flc.BalancedROS(), 1.0),
}


def _first_boosters(trainer, device, rows, bagging):
    """Train 3 iterations and return a booster per fold or member, with the training rows of each."""
    X, y = _data()
    if trainer == "ensemble":
        params = {"objective": "binary", "num_leaves": 7, "verbosity": -1, "device_type": device, **bagging}
        members = flc.Bags(k=2) if rows is None else flc.Bags(k=2, rows=rows)
        ens = flc.Ensemble(params, members=members, num_boost_round=3)
        ens.fit(flc.Dataset(X, y, params=params))
        return ens.boosters_, 1.0
    ens = flc.DiverseEnsemble(
        specs=[flc.ModelSpec("rows", {"num_leaves": 7, **bagging}, rows=rows)],
        task="binary",
        nfold=2,
        num_boost_round=3,
        early_stopping_rounds=0,
        seed=1,
        include_oblique=False,
        feature_interactions=False,
        groupby_aggs=False,
        rff_kernel=False,
        neural_tabular=False,
        device_type=device,
    ).fit(X, y)
    return ens.family_boosters_[0], 0.5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("trainer", ["ensemble", "diverse"])
@pytest.mark.parametrize("policy", list(POLICIES))
def test_every_tree_has_the_expected_number_of_rows(policy, trainer, device):
    rows, share = POLICIES[policy]
    _, y = _data()
    boosters, fold_share = _first_boosters(trainer, device, rows, {"bagging_fraction": 0.5, "bagging_freq": 1})
    kept = 2 * np.sum(y) if share is None else share * NUM_DATA
    num_train = NUM_DATA * fold_share
    p = 0.5 * kept / NUM_DATA
    # five standard deviations of a binomial distribution
    bound = 5 * np.sqrt(num_train * p * (1 - p))
    for booster in boosters:
        for tree in booster.dump_model()["tree_info"]:
            assert abs(tree["tree_structure"]["internal_count"] - num_train * p) < bound


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stream_id", [0, 2])
def test_standalone_build_row_mult_subsample_with_matching_bagging_seed(device, stream_id):
    """Standalone flc.train with build_row_mult(Subsample) + equal bagging_seed draws independently at iter==stream_id."""
    X, y = _data()
    seed = 7
    rm = flc.build_row_mult(
        num_data=NUM_DATA,
        rows=flc.Subsample(0.5),
        seed=seed,
        stream_id=stream_id,
        device=device,
    )
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "verbosity": -1,
        "device_type": device,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    ds = flc.Dataset(X, y, params=params).construct()
    standalone = flc.train(params, ds, num_boost_round=3, row_mult=rm)

    p = 0.25
    bound = 5 * np.sqrt(NUM_DATA * p * (1 - p))
    for tree in standalone.dump_model()["tree_info"]:
        assert abs(tree["tree_structure"]["internal_count"] - NUM_DATA * p) < bound

    if device == "cuda" and stream_id == 0:
        ens = flc.Ensemble(
            params,
            members=flc.Bags(k=1, rows=flc.Subsample(0.5), base_seed=seed),
            overrides={"bagging_seed": [seed], "feature_fraction_seed": [seed]},
            num_boost_round=3,
        ).fit(ds)
        np.testing.assert_array_equal(ens.boosters_[0].predict(X), standalone.predict(X))


@pytest.mark.parametrize("device", DEVICES)
def test_subsample_bagging_freq_gt_1_and_determinism(device):
    """bagging_freq > 1 reuses each independent draw across its window and is deterministic."""
    X, y = _data()
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "verbosity": -1,
        "device_type": device,
        "bagging_fraction": 0.5,
        "bagging_freq": 2,
    }
    if device == "cuda":
        params["cuda_plan"] = "auto,nonquant_deterministic:on"
    ds = flc.Dataset(X, y, params=params).construct()

    def fit(bseed):
        return flc.Ensemble(
            params,
            members=flc.Bags(k=1, rows=flc.Subsample(0.5), base_seed=bseed),
            overrides={"bagging_seed": [bseed]},
            num_boost_round=4,
        ).fit(ds)

    e1 = fit(11)
    e2 = fit(11)
    e3 = fit(12)
    counts = [t["tree_structure"]["internal_count"] for t in e1.boosters_[0].dump_model()["tree_info"]]
    p = 0.25
    bound = 5 * np.sqrt(NUM_DATA * p * (1 - p))
    for c in counts:
        assert abs(c - NUM_DATA * p) < bound
    # bagging_freq=2 reuses tree 0's bag on tree 1, refreshes on tree 2, and reuses on tree 3.
    assert counts[0] == counts[1]
    assert counts[1] != counts[2]
    assert counts[2] == counts[3]
    np.testing.assert_array_equal(e1.boosters_[0].predict(X), e2.boosters_[0].predict(X))
    assert not np.allclose(e1.boosters_[0].predict(X), e3.boosters_[0].predict(X))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "bagging", [{"bagging_fraction": 0.5}, {"pos_bagging_fraction": 0.5, "neg_bagging_fraction": 0.4}]
)
def test_relabelled_forest_ignores_previous_bag(bagging, device):
    """The new gradients of rows outside the previous bag were those of another row."""
    x = np.arange(4096) % 2.0
    balanced = "pos_bagging_fraction" in bagging
    params = {
        "objective": "binary" if balanced else "regression",
        "boosting": "rf",
        "bagging_freq": 1,
        "device_type": device,
        "deterministic": True,
        "num_leaves": 2,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "verbosity": -1,
        **({"rf_breiman_leaves": False} if balanced else {}),
        **bagging,
    }
    train = flc.Dataset(x[:, None], label=1.0 - x, params=params, free_raw_data=False)
    booster = flc.Booster(params, train)
    booster.set_row_mult(np.ones(len(x), dtype=np.uint8))
    booster.update()
    train.set_label(x)
    for _ in range(3):
        booster.update()
    for i in range(1, 4):
        pred = booster.predict(x[:, None], start_iteration=i, num_iteration=1, raw_score=True)
        # labels 0 and 1: residuals of -0.5 and 0.5 around the average, a Newton step of 2 for binary
        np.testing.assert_allclose(pred, 4.0 * x - 2.0 if balanced else x, rtol=0, atol=1e-3)

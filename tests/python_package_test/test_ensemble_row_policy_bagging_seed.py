# coding: utf-8
"""bagging_seed selects the rows drawn by BalancedRUS, BalancedROS, Bootstrap, and Subsample (#1442)."""

import os
from enum import IntEnum

import numpy as np
import pytest

import falcata as flc
from falcata.ensemble import _run_ensemble_train_cuda
from falcata.imbalance import (
    _POLICY_BALANCED_ROS,
    _POLICY_BALANCED_RUS,
    _POLICY_BALANCED_RUS_DYNAMIC,
    _POLICY_BOOTSTRAP,
    _POLICY_SUBSAMPLE,
)

skip_unless_cuda = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA tests require TASK=cuda")

DETERMINISTIC = {"cuda_plan": "auto,nonquant_deterministic:on"}

ALL_ROW_POLICIES = [
    pytest.param(flc.BalancedRUS(), id="balanced_rus"),
    pytest.param(flc.BalancedROS(), id="balanced_ros"),
    pytest.param(flc.Bootstrap(), id="bootstrap"),
    pytest.param(flc.Subsample(0.5), id="subsample"),
    pytest.param(flc.BalancedRUS(dynamic=True), id="balanced_rus_dynamic"),
]

STATIC_ROW_POLICIES = [
    pytest.param(flc.BalancedRUS(), _POLICY_BALANCED_RUS, 1.0, id="balanced_rus"),
    pytest.param(flc.BalancedROS(), _POLICY_BALANCED_ROS, 1.0, id="balanced_ros"),
    pytest.param(flc.Bootstrap(), _POLICY_BOOTSTRAP, 1.0, id="bootstrap"),
    pytest.param(flc.Subsample(0.5), _POLICY_SUBSAMPLE, 0.5, id="subsample"),
]


def _binary_data(n: int = 3000):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + rng.normal(size=n) > 2.0).astype(int)
    return X, y


def _regression_data(n: int = 2000):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] * 1.5 - 0.8 * X[:, 1] ** 2 + 0.5 * rng.normal(size=n)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("rows", ALL_ROW_POLICIES)
def test_diverse_ensemble_family_bagging_seed_selects_rows(rows, device):
    X, y = _binary_data()
    base_params = DETERMINISTIC if device == "cuda" else None

    def fit_oof(spec_params, *, packed=False, batch_mode="all_at_once", ens_seed=1):
        specs = [flc.ModelSpec("m", {"num_leaves": 7, "learning_rate": 0.1, **spec_params}, rows=rows)]
        if packed:
            specs.append(flc.ModelSpec("other", {"num_leaves": 5, "learning_rate": 0.1}))
        ens = flc.DiverseEnsemble(
            specs=specs,
            task="binary",
            nfold=3,
            num_boost_round=15,
            early_stopping_rounds=0,
            seed=ens_seed,
            batch_mode=batch_mode,
            include_oblique=False,
            feature_interactions=False,
            groupby_aggs=False,
            rff_kernel=False,
            neural_tabular=False,
            device_type=device,
            base_params=base_params,
        )
        return ens.fit(X, y).oof_raw_[:, 0]

    s9 = fit_oof({"bagging_seed": 9})
    s10 = fit_oof({"bagging_seed": 10})
    assert np.abs(s9 - s10).max() > 1e-3

    # Identical across packed / by_family / alias bagging_fraction_seed.
    np.testing.assert_array_equal(s9, fit_oof({"bagging_seed": 9}, packed=True, batch_mode="all_at_once"))
    np.testing.assert_array_equal(s9, fit_oof({"bagging_seed": 9}, packed=True, batch_mode="by_family"))
    np.testing.assert_array_equal(s9, fit_oof({"bagging_fraction_seed": 9}))

    # Unspecified / None / empty bagging_seed still varies with ensemble seed.
    def_s1 = fit_oof({}, ens_seed=1)
    def_s2 = fit_oof({}, ens_seed=2)
    assert np.abs(def_s1 - def_s2).max() > 1e-3
    np.testing.assert_array_equal(def_s1, fit_oof({"bagging_seed": None}, ens_seed=1))
    np.testing.assert_array_equal(def_s1, fit_oof({"bagging_seed": ""}, ens_seed=1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    "rows", [pytest.param(flc.Bootstrap(), id="bootstrap"), pytest.param(flc.Subsample(0.5), id="subsample")]
)
def test_diverse_ensemble_regression_rows_bagging_seed(rows, device):
    X, y = _regression_data()
    base_params = DETERMINISTIC if device == "cuda" else None

    def fit_oof(bagging_seed):
        spec = flc.ModelSpec("m", {"num_leaves": 7, "learning_rate": 0.1, "bagging_seed": bagging_seed}, rows=rows)
        ens = flc.DiverseEnsemble(
            specs=[spec],
            task="regression",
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
            base_params=base_params,
        )
        return ens.fit(X, y).oof_raw_[:, 0]

    s9 = fit_oof(9)
    np.testing.assert_array_equal(s9, fit_oof(9))
    assert np.abs(s9 - fit_oof(10)).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("rows", ALL_ROW_POLICIES)
def test_ensemble_overrides_and_member_seeds_precedence(rows, device):
    X, y = _binary_data()
    params = {"objective": "binary", "num_leaves": 7, "verbosity": -1, "device_type": device}
    if device == "cuda":
        params.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=params).construct()

    def predictions(member_seeds=None, **overrides):
        members = flc.Bags(k=3, rows=rows, base_seed=5)
        ens = flc.Ensemble(params=params, members=members, num_boost_round=10, overrides=overrides)
        ens.fit(ds, member_seeds=member_seeds)
        return [b.predict(X) for b in ens.boosters_]

    # Default Bags(seeds="per_member") draws distinct rows for each member.
    a, b, c = predictions()
    assert min(np.abs(a - b).max(), np.abs(a - c).max(), np.abs(b - c).max()) > 1e-3

    # Explicit bagging_seed overrides select the rows and take precedence over member_seeds.
    own_seeds = predictions(bagging_seed=[9, 9, 10])
    np.testing.assert_array_equal(own_seeds[0], own_seeds[1])
    assert np.abs(own_seeds[0] - own_seeds[2]).max() > 1e-3
    np.testing.assert_array_equal(own_seeds, predictions(bagging_fraction_seed=[9, 9, 10]))
    np.testing.assert_array_equal(own_seeds, predictions(member_seeds=[9, 9, 10]))
    np.testing.assert_array_equal(own_seeds, predictions(member_seeds=[1, 2, 3], bagging_seed=[9, 9, 10]))

    # None and empty strings count as unset seeds, falling back to member_seeds.
    np.testing.assert_array_equal(own_seeds, predictions([9, 9, 10], bagging_fraction_seed=[None, None, 10]))
    np.testing.assert_array_equal(own_seeds, predictions([9, 9, 10], bagging_fraction_seed=["", " ", 10]))

    # 32-bit unsigned member_seeds match bit-equivalent signed bagging_seed values, including 0.
    np.testing.assert_array_equal(
        predictions(member_seeds=[2**32 - 1, 2**31, 0]),
        predictions(bagging_seed=[-1, -(2**31), 0]),
    )

    # A shared bagging_seed in base params must not collapse distinct Bags members.
    base_with_seed = {**params, "bagging_seed": 42}
    ens_shared = flc.Ensemble(
        params=base_with_seed,
        members=flc.Bags(k=3, rows=rows, base_seed=5),
        num_boost_round=10,
    )
    ens_shared.fit(flc.Dataset(X, y, params=base_with_seed))
    sa, sb, sc = [b.predict(X) for b in ens_shared.boosters_]
    assert min(np.abs(sa - sb).max(), np.abs(sa - sc).max(), np.abs(sb - sc).max()) > 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(("rows", "policy_code", "row_param"), STATIC_ROW_POLICIES)
def test_ensemble_bagging_seed_matches_standalone_build_row_mult(rows, policy_code, row_param, device):
    """Ensemble member with explicit bagging_seed matches flc.train(..., row_mult=build_row_mult(seed=...))."""
    del policy_code, row_param
    X, y = _binary_data(n=2400)
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "verbosity": -1,
        "device_type": device,
    }
    if device == "cuda":
        params.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=params, free_raw_data=False).construct()

    chosen_seeds = [17, 17, 42]
    ens = flc.Ensemble(
        params=params,
        members=flc.Bags(k=3, rows=rows, base_seed=99),
        overrides={"bagging_seed": chosen_seeds},
        num_boost_round=10,
    ).fit(ds)

    for idx, seed in enumerate(chosen_seeds):
        rm = flc.build_row_mult(y, rows=rows, seed=seed, stream_id=0, device=device)
        p = {**params, "bagging_seed": seed, "feature_fraction_seed": 99 + idx, "extra_seed": 99 + idx}
        ref = flc.train(p, ds, num_boost_round=10, row_mult=rm)
        np.testing.assert_allclose(ens.boosters_[idx].predict(X[:200]), ref.predict(X[:200]), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    ("policy_code", "row_param"),
    [
        pytest.param(_POLICY_BALANCED_RUS, 1.0, id="balanced_rus"),
        pytest.param(_POLICY_BALANCED_ROS, 1.0, id="balanced_ros"),
        pytest.param(_POLICY_BOOTSTRAP, 1.0, id="bootstrap"),
        pytest.param(_POLICY_SUBSAMPLE, 0.5, id="subsample"),
        pytest.param(_POLICY_BALANCED_RUS_DYNAMIC, 1.0, id="balanced_rus_dynamic"),
    ],
)
def test_native_c_api_row_policy_seed_precedence(policy_code, row_param, device):
    """Direct native ensemble trainer applies member_seed (including 0) unless overridden by non-empty bagging_seed."""
    X, y = _binary_data(n=2000)
    base = {"objective": "binary", "num_leaves": 7, "verbosity": -1, "device_type": device, "bagging_seed": 77}
    if device == "cuda":
        base.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=base).construct()

    def run(overrides, member_seeds):
        res = _run_ensemble_train_cuda(
            train_set=ds,
            base_params=base,
            member_overrides=overrides,
            member_row_policies=[policy_code, policy_code],
            member_fold_ids=[-1, -1],
            member_row_params=[row_param, row_param],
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

    # Seed 0 must not fall back to base bagging_seed=77.
    p0, p1 = run([{}, {}], [0, 9])
    assert np.abs(p0 - p1).max() > 1e-3

    # Empty string override counts as unset, so member_seeds still apply.
    e0, e1 = run([{"bagging_seed": ""}, {"bagging_fraction_seed": " "}], [0, 9])
    np.testing.assert_array_equal(p0, e0)
    np.testing.assert_array_equal(p1, e1)

    # For dynamic RUS, explicit per-member bagging_seed wins over member_seeds; for static policies,
    # direct C API member_seeds remain independent of per-iteration bagging_seed.
    o0, o1 = run([{"bagging_seed": 0}, {"bagging_fraction_seed": 9}], [11, 12])
    if policy_code == _POLICY_BALANCED_RUS_DYNAMIC:
        np.testing.assert_array_equal(o0, p0)
        np.testing.assert_array_equal(o1, p1)
    else:
        r0, r1 = run([{}, {}], [11, 12])
        np.testing.assert_array_equal(o0, r0)
        np.testing.assert_array_equal(o1, r1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_ensemble_member_seeds_does_not_reseed_ordinary_bagging_for_static_rows(device):
    """member_seeds on a static row policy must not clobber per-iteration bagging_seed."""
    X, y = _binary_data(n=2000)
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "verbosity": -1,
        "device_type": device,
    }
    if device == "cuda":
        params.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=params).construct()

    ens_none = flc.Ensemble(params=params, members=flc.Bags(k=2, rows=None, base_seed=5), num_boost_round=8).fit(
        ds, member_seeds=[9, 9]
    )
    ens_sub1 = flc.Ensemble(
        params=params, members=flc.Bags(k=2, rows=flc.Subsample(1.0), base_seed=5), num_boost_round=8
    ).fit(ds, member_seeds=[9, 9])

    p0_none, p1_none = ens_none.boosters_[0].predict(X), ens_none.boosters_[1].predict(X)
    p0_sub1, p1_sub1 = ens_sub1.boosters_[0].predict(X), ens_sub1.boosters_[1].predict(X)
    assert np.abs(p0_none - p1_none).max() > 1e-3
    np.testing.assert_array_equal(p0_none, p0_sub1)
    np.testing.assert_array_equal(p1_none, p1_sub1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_subsample_and_per_iter_bagging_draws_are_independent_at_iter0(device):
    """Subsample(0.5) + bagging_fraction=0.5 with equal bagging_seed keeps ~25% of rows in tree 0, not ~50%."""
    X, y = _binary_data(n=4000)
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "verbosity": -1,
        "device_type": device,
    }
    if device == "cuda":
        params.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=params).construct()

    ens = flc.Ensemble(
        params=params,
        members=flc.Bags(k=2, rows=flc.Subsample(0.5), base_seed=5),
        overrides={"bagging_seed": [9, 9]},
        num_boost_round=1,
    ).fit(ds)
    root_count = ens.boosters_[0].dump_model()["tree_info"][0]["tree_structure"]["internal_count"]
    # Independent 0.5 * 0.5 = 0.25 of 4000 rows => ~1000 rows (colliding iter-0 draws gave ~2000).
    assert 850 <= root_count <= 1150, f"expected ~1000 rows (25%), got {root_count}"


@skip_unless_cuda
@pytest.mark.parametrize(("rows", "policy_code", "row_param"), STATIC_ROW_POLICIES)
def test_cpu_cuda_parity_for_bagging_seed_row_policies(rows, policy_code, row_param):
    """Explicit bagging_seed selects identical rows on CPU and CUDA for all static row policies."""
    del policy_code, row_param
    X, y = _binary_data(n=2000)

    def fit(device):
        spec = flc.ModelSpec("m", {"num_leaves": 7, "learning_rate": 0.1, "bagging_seed": 13}, rows=rows)
        ens = flc.DiverseEnsemble(
            specs=[spec],
            task="binary",
            nfold=3,
            num_boost_round=12,
            early_stopping_rounds=0,
            seed=1,
            include_oblique=False,
            feature_interactions=False,
            groupby_aggs=False,
            rff_kernel=False,
            neural_tabular=False,
            device_type=device,
            base_params={**DETERMINISTIC, "cuda_precision": "fp64"} if device == "cuda" else {"num_threads": 2},
        )
        return ens.fit(X, y).oof_raw_[:, 0]

    np.testing.assert_allclose(fit("cpu"), fit("cuda"), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(("rows", "policy_code", "row_param"), STATIC_ROW_POLICIES)
def test_ensemble_bagging_seed_single_element_containers_and_col_arrays(rows, policy_code, row_param, device):
    """One-element lists/tuples/sets and (k, 1) arrays for bagging_seed and aliases select static row policy seeds (#1458)."""
    del policy_code, row_param
    X, y = _binary_data(n=2400)
    params = {"objective": "binary", "num_leaves": 5, "verbosity": -1, "device_type": device}
    if device == "cuda":
        params.update(DETERMINISTIC)
    ds = flc.Dataset(X, y, params=params).construct()

    def fit_preds(overrides, *, member_seeds=None):
        ens = flc.Ensemble(
            params=params,
            members=flc.Bags(k=2, rows=rows, base_seed=5),
            overrides=overrides,
            num_boost_round=5,
        ).fit(ds, member_seeds=member_seeds)
        return [b.predict(X[:200]) for b in ens.boosters_], [
            b.dump_model()["tree_info"][0]["tree_structure"]["internal_count"] for b in ens.boosters_
        ]

    ref_preds, ref_counts = fit_preds({"bagging_seed": [9, 10]})
    expected_counts = [int(np.count_nonzero(flc.build_row_mult(y, rows=rows, seed=s, device=device))) for s in (9, 10)]
    if isinstance(rows, (flc.Subsample, flc.BalancedRUS)):
        assert ref_counts == expected_counts

    class _SeedEnum(IntEnum):
        A = 9
        B = 10

    for override in (
        {"bagging_seed": [[9], [10]]},
        {"bagging_seed": np.array([[9], [10]])},
        {"bagging_seed": [(9,), (10,)]},
        {"bagging_seed": [{9}, {10}]},
        {"bagging_seed": [["9"], ["10"]]},
        {"bagging_seed": np.array([[9], [10]], dtype=np.int32)},
        {"bagging_fraction_seed": [[9], [10]]},
        {"bagging_fraction_seed": np.array([[9], [10]])},
        {"bagging_seed": [" 9", "\t10"]},
        {"bagging_seed": ["9\f", "\v10"]},
        {"bagging_seed": ["'9'", ['"10"']]},
        {"bagging_seed": ["0" * 4500 + "9", "00010"]},
        {"bagging_seed": [_SeedEnum.A, _SeedEnum.B]},
    ):
        preds, counts = fit_preds(override)
        assert counts == ref_counts
        np.testing.assert_array_equal(preds, ref_preds)

    # Empty containers count as unset, falling back to member_seeds (matching None / "").
    unset_preds, unset_counts = fit_preds({"bagging_seed": [[], [""]]}, member_seeds=[9, 10])
    assert unset_counts == ref_counts
    np.testing.assert_array_equal(unset_preds, ref_preds)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    "bad_seeds",
    [
        [9.0, 10.0],
        [[9.0], [10.0]],
        ["9x", "10"],
        [["9x"], ["10"]],
        [True, False],
        [[True], [False]],
        [[9, 10], [11, 12]],
        [np.array([9, 10]), np.array([11, 12])],
        [[[9]], [[10]]],
        ["9_0", "10"],
        [2**31, 10],
        ["9" * 4500, "10"],
    ],
)
def test_ensemble_bagging_seed_invalid_values_still_rejected(bad_seeds, device):
    """Invalid bagging_seed values (floats, bools, malformed strings, multi-element lists, overflow) are rejected."""
    X, y = _binary_data(n=500)
    params = {"objective": "binary", "num_leaves": 5, "verbosity": -1, "device_type": device}
    ds = flc.Dataset(X, y, params=params).construct()
    ens = flc.Ensemble(
        params=params,
        members=flc.Bags(k=2, rows=flc.Subsample(0.5), base_seed=5),
        overrides={"bagging_seed": bad_seeds},
        num_boost_round=1,
    )
    with pytest.raises(flc.basic.FalcataError, match="bagging_seed"):
        ens.fit(ds)

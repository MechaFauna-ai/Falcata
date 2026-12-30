# coding: utf-8
"""Real multi-GPU (num_gpu >= 2) parity tests for PR 3a: MVS, GOSS, Breiman RF, RF init_model,
honest trees, oblivious trees, and row-partitioned bagging_by_query."""

import os
import subprocess

import numpy as np
import pytest

import falcata as flc


def _cuda_gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda" or _cuda_gpu_count() < 2,
    reason="CUDA multi-GPU PR 3a parity tests require TASK=cuda and >= 2 GPUs",
)


def _make_data(seed=42, n=768, p=12):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y_reg = (
        1.7 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.3 * np.sin(X[:, 4]) + rng.normal(0.0, 0.25, size=n)
    ).astype(np.float32)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    return X[:640], y_reg[:640], y_bin[:640], X[640:], y_reg[640:], y_bin[640:]


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    "extra",
    [
        {"data_sample_strategy": "mvs", "bagging_fraction": 0.6, "mvs_reg": -1.0},
        {"data_sample_strategy": "mvs", "bagging_fraction": 0.6, "mvs_reg": 0.5, "nesterov": True},
        {"data_sample_strategy": "goss", "top_rate": 0.2, "other_rate": 0.1, "learning_rate": 0.5},
    ],
)
def test_multigpu_mvs_and_goss_parity(tree_learner, extra):
    """MVS and GOSS run on GPU across ranks and match single-GPU predictions."""
    X_tr, y_tr, _, X_va, _, _ = _make_data(seed=101)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 17,
        "bagging_seed": 23,
        "verbose": -1,
        **extra,
    }
    m1 = flc.train(
        {**base, "num_gpu": 1}, flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}), 10
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        10,
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


def test_multigpu_rf_goss_parity():
    """RF+GOSS runs natively on multi-GPU CUDA and matches between serial and feature-parallel."""
    X_tr, y_tr, _, X_va, y_va, _ = _make_data(seed=111)
    base = {
        "device_type": "cuda",
        "boosting": "rf",
        "objective": "regression",
        "data_sample_strategy": "goss",
        "top_rate": 0.25,
        "other_rate": 0.15,
        "learning_rate": 0.5,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "seed": 17,
        "bagging_seed": 23,
        "num_gpu": 2,
        "verbose": -1,
    }
    m_dp = flc.train(
        {**base, "tree_learner": "serial"},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        10,
    )
    m_fp = flc.train(
        {**base, "tree_learner": "feature"},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        10,
    )
    p_dp, p_fp = m_dp.predict(X_va), m_fp.predict(X_va)
    assert np.all(np.isfinite(p_dp))
    np.testing.assert_allclose(p_dp, p_fp, rtol=1e-4, atol=1e-4)
    assert np.corrcoef(p_dp, y_va)[0, 1] > 0.7


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("use_weights", [False, True])
def test_multigpu_rf_breiman_leaves_parity(tree_learner, use_weights):
    """rf_breiman_leaves=True matches single-GPU parity across serial and feature-parallel."""
    X_tr, _, y_bin, X_va, _, _ = _make_data(seed=202)
    rng = np.random.default_rng(203)
    w_tr = rng.uniform(0.5, 2.5, size=len(y_bin)).astype(np.float32) if use_weights else None
    base = {
        "device_type": "cuda",
        "boosting": "rf",
        "objective": "binary",
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": 5.0,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "seed": 31,
        "bagging_seed": 37,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_bin, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10)

    d2 = flc.Dataset(X_tr, label=y_bin, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, d2, num_boost_round=10)

    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("objective", ["regression", "regression_l1"])
@pytest.mark.parametrize("fixed_sep", [False, True])
def test_multigpu_honest_trees_parity(tree_learner, objective, fixed_sep):
    """honest=True matches single-GPU parity for both L2 and leaf-renewing L1 objectives."""
    X_tr, y_tr, _, X_va, _, _ = _make_data(seed=303)
    base = {
        "device_type": "cuda",
        "objective": objective,
        "honest": True,
        "honest_ratio_leaf_examples": 0.45,
        "honest_fixed_separation": fixed_sep,
        "honest_seed": 41,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "deterministic": True,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 43,
        "verbose": -1,
    }
    m1 = flc.train(
        {**base, "num_gpu": 1}, flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}), 8
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        8,
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_multigpu_oblivious_trees_parity(tree_learner, quant_mode):
    """tree_growth='oblivious' matches single-GPU parity across both quant modes and categorical features."""
    X_tr, y_tr, _, X_va, _, _ = _make_data(seed=404)
    rng = np.random.default_rng(405)
    X_tr = X_tr.copy()
    X_va = X_va.copy()
    X_tr[:, 5] = rng.integers(0, 6, size=len(X_tr)).astype(np.float32)
    X_va[:, 5] = rng.integers(0, 6, size=len(X_va)).astype(np.float32)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "tree_growth": "oblivious",
        "quant_mode": quant_mode,
        "quant_bins": 64,
        "quant_train_renew_leaf": True,
        "max_depth": 5,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "deterministic": (quant_mode != "none"),
        "seed": 53,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, categorical_feature=[5], params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10)
    d2 = flc.Dataset(X_tr, label=y_tr, categorical_feature=[5], params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, d2, num_boost_round=10)
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_oblivious_cegb_parity(tree_learner):
    """tree_growth='oblivious' with CEGB split + lazy penalties matches single-GPU parity."""
    X_tr, y_tr, _, X_va, _, _ = _make_data(seed=414)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "tree_growth": "oblivious",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "cegb_tradeoff": 1.0,
        "cegb_penalty_split": 0.05,
        "cegb_penalty_feature_lazy": [0.02] * X_tr.shape[1],
        "deterministic": True,
        "seed": 59,
        "bagging_seed": 61,
        "verbose": -1,
    }
    m1 = flc.train(
        {**base, "num_gpu": 1}, flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}), 8
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        8,
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("objective", ["regression", "lambdarank"])
def test_multigpu_bagging_by_query_parity(tree_learner, objective):
    """bagging_by_query=True with query-aligned row partitioning matches single-GPU parity."""
    X_tr, y_tr, _, X_va, _, _ = _make_data(seed=505)
    groups = [20] * (len(X_tr) // 20)
    if objective == "lambdarank":
        y_tr = np.digitize(y_tr, np.quantile(y_tr, [0.25, 0.5, 0.75])).astype(np.float32)
    base = {
        "device_type": "cuda",
        "objective": objective,
        "bagging_by_query": True,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 61,
        "bagging_seed": 67,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, group=groups, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=8)
    d2 = flc.Dataset(X_tr, label=y_tr, group=groups, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, d2, num_boost_round=8)
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("objective", ["poisson", "tweedie"])
def test_shard_whose_labels_are_all_zero_trains(objective):
    """Sorted count data leaves one GPU with only zero labels: legal, as the sum over all rows is positive."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((4000, 5))
    y = np.sort(rng.poisson(0.3, size=4000)).astype(np.float64)
    assert y[:2000].sum() == 0
    assert y.sum() > 0
    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "deterministic": True,
        "seed": 3,
        "verbose": -1,
    }
    one = flc.train(params, flc.Dataset(X, label=y), num_boost_round=5)
    two = flc.train({**params, "num_gpu": 2}, flc.Dataset(X, label=y), num_boost_round=5)
    np.testing.assert_allclose(two.predict(X), one.predict(X), rtol=1e-6)


def test_all_zero_labels_are_still_refused_on_two_gpus():
    X = np.random.default_rng(5).standard_normal((400, 3))
    params = {"objective": "poisson", "device_type": "cuda", "num_gpu": 2, "verbose": -1}
    with pytest.raises(flc.basic.FalcataError, match="sum of labels is zero"):
        flc.train(params, flc.Dataset(X, label=np.zeros(400)), num_boost_round=2)


def test_shard_whose_weights_are_all_zero_trains():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((4000, 5))
    y = rng.uniform(size=4000)
    w = np.r_[np.zeros(2000), np.ones(2000)]
    params = {
        "objective": "cross_entropy",
        "device_type": "cuda",
        "deterministic": True,
        "num_leaves": 15,
        "verbose": -1,
    }
    one = flc.train(params, flc.Dataset(X, label=y, weight=w), num_boost_round=5)
    two = flc.train({**params, "num_gpu": 2}, flc.Dataset(X, label=y, weight=w), num_boost_round=5)
    np.testing.assert_allclose(two.predict(X), one.predict(X), rtol=1e-6)


def _negbin_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8000, 6))
    mu = np.exp(0.6 * X[:, 0] + 0.3 * X[:, 1])
    y = np.sort(rng.negative_binomial(1.7, 1.7 / (1.7 + mu))).astype(np.float64)  # the GPUs hold different labels
    return X, y


def _dispersion(booster):
    line = next(s for s in booster.model_to_string().splitlines() if s.startswith("objective="))
    return float(line.split("dispersion:")[1])


_NEGBIN = {
    "objective": "negative_binomial",
    "negbin_estimate_dispersion": True,
    "device_type": "cuda",
    "num_leaves": 15,
    "deterministic": True,
    "verbose": -1,
}


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    "extra", [{}, {"boosting": "dart", "drop_rate": 0.3}, {"boosting": "dart", "skip_drop": 1.0}, {"nesterov": True}]
)
def test_negative_binomial_dispersion_is_estimated_over_all_gpus(tree_learner, extra):
    """Each GPU estimated the dispersion of its own rows, and the saved model kept the first estimate."""
    X, y = _negbin_data()
    params = {**_NEGBIN, **extra}
    one = flc.train(params, flc.Dataset(X, label=y), num_boost_round=25)
    two = flc.train({**params, "num_gpu": 2, "tree_learner": tree_learner}, flc.Dataset(X, label=y), num_boost_round=25)
    assert _dispersion(two) == pytest.approx(_dispersion(one), rel=1e-8)
    np.testing.assert_allclose(two.predict(X), one.predict(X), rtol=1e-6)


def test_negative_binomial_dispersion_follows_the_booster_on_two_gpus():
    """Rollback, new labels, a retained first stump and estimation switched on late: as on one GPU."""
    X, y = _negbin_data()

    def run(num_gpu):
        out = []
        params = {**_NEGBIN, "num_gpu": num_gpu}
        train = flc.Dataset(X, label=y, params=params, free_raw_data=False)
        booster = flc.Booster(params, train)

        def record():
            out.append((_dispersion(booster), booster.predict(X)))

        for _ in range(12):
            booster.update()
        for _ in range(4):
            booster.rollback_one_iter()
        record()
        train.set_label(y[::-1].copy())
        booster.update()
        record()
        booster.rollback_one_iter()
        record()

        booster = flc.Booster({**params, "negbin_estimate_dispersion": False}, flc.Dataset(X, label=y, params=params))
        for _ in range(3):
            booster.update()
        booster.reset_parameter({"negbin_estimate_dispersion": True})
        for _ in range(9):
            booster.update()
        record()

        booster = flc.Booster({**params, "min_gain_to_split": 1e9}, flc.Dataset(X, label=y, params=params))
        booster.update()
        booster.reset_parameter({"min_gain_to_split": 0.0})
        for _ in range(11):
            booster.update()
        record()
        return out

    for step, ((disp_one, pred_one), (disp_two, pred_two)) in enumerate(zip(run(1), run(2), strict=True)):
        assert disp_two == pytest.approx(disp_one, rel=1e-8), step
        np.testing.assert_allclose(pred_two, pred_one, rtol=1e-6, err_msg=str(step))


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_random_forest_follows_new_labels_on_two_gpus(tree_learner):
    """The forest kept the gradients of the old labels on the GPUs."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(6000, 5))
    y = X[:, 0] + rng.normal(size=6000) * 0.1

    def fit(num_gpu):
        params = {
            "objective": "regression",
            "boosting": "rf",
            "bagging_fraction": 0.6,
            "bagging_freq": 1,
            "device_type": "cuda",
            "num_leaves": 15,
            "deterministic": True,
            "verbosity": -1,
            "num_gpu": num_gpu,
        }
        if num_gpu > 1:
            params["tree_learner"] = tree_learner
        train = flc.Dataset(X, label=y, params=params, free_raw_data=False)
        booster = flc.Booster(params, train)
        for _ in range(3):
            booster.update()
        train.set_label(3.0 - y)
        for _ in range(3):
            booster.update()
        return booster.predict(X)

    np.testing.assert_allclose(fit(2), fit(1), rtol=0, atol=1e-5)


def _relabelled_forest(X, y, new_y, num_rounds, group=None, row_mult=None, **params):
    params = {
        "boosting": "rf",
        "device_type": "cuda",
        "deterministic": True,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "verbosity": -1,
        **params,
    }
    train = flc.Dataset(X, label=y, group=group, params=params, free_raw_data=False)
    booster = flc.Booster(params, train)
    if row_mult is not None:
        booster.set_row_mult(row_mult)
    booster.update()
    train.set_label(new_y)
    for _ in range(num_rounds):
        booster.update()
    return booster


@pytest.mark.parametrize("tree_learner", ["data", "feature"])
def test_relabelled_forest_with_row_mult_on_two_gpus(tree_learner):
    """The new gradients of rows outside the previous bag were those of another row."""
    x = np.arange(4096) % 2.0
    booster = _relabelled_forest(
        x[:, None],
        1.0 - x,
        x,
        3,
        row_mult=np.ones(len(x), dtype=np.uint8),
        objective="regression",
        bagging_fraction=0.5,
        bagging_freq=1,
        num_leaves=2,
        num_gpu=2,
        tree_learner=tree_learner,
    )
    for i in range(1, 4):
        pred = booster.predict(x[:, None], start_iteration=i, num_iteration=1)
        np.testing.assert_allclose(pred, x, rtol=0, atol=1e-5)


@pytest.mark.parametrize("tree_learner", ["data", "feature"])
def test_relabelled_forest_drops_cached_gradient_codes_on_two_gpus(tree_learner):
    """Feature-parallel learners kept histogram codes of the old gradients, which are at the same address."""
    X = np.stack(np.meshgrid(np.arange(64.0), np.arange(64.0)), axis=-1).reshape(-1, 2)
    booster = _relabelled_forest(
        X,
        (X[:, 0] >= 32).astype(np.float64),
        (X[:, 1] >= 32).astype(np.float64),
        1,
        objective="binary",
        quant_mode="none",
        bagging_fraction=0.9999,
        bagging_freq=1,
        num_leaves=2,
        num_gpu=2,
        tree_learner=tree_learner,
    )
    assert [t["tree_structure"]["split_feature"] for t in booster.dump_model()["tree_info"]] == [0, 1]


def test_relabelled_goss_forest_keeps_objective_draws_on_two_gpus():
    """The gradients were computed once more than on one GPU, which advanced the random numbers of the objective."""
    X = np.random.default_rng(1).normal(size=(256, 3))
    y = np.tile([0.0, 1.0], 128)
    params = {
        "group": [2] * 128,
        "objective": "rank_xendcg",
        "data_sample_strategy": "goss",
        "objective_seed": 5,
        "learning_rate": 0.1,
        "num_leaves": 7,
    }
    one = _relabelled_forest(X, y, 1.0 - y, 1, **params)
    two = _relabelled_forest(X, y, 1.0 - y, 1, num_gpu=2, tree_learner="feature", **params)
    # only the tree after the new labels: several GPUs draw again for every tree, one GPU does not
    pred_one, pred_two = (b.predict(X, start_iteration=1, num_iteration=1) for b in (one, two))
    np.testing.assert_allclose(pred_two, pred_one, rtol=0, atol=0.02)

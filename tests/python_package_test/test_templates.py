"""Tests for versioned hyperparameter templates and heterogeneous ensemble recipes."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_binary(n=2000, p=14, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    logits = (
        1.4 * X[:, 0] * X[:, 1]
        + np.sin(2.0 * X[:, 2])
        - 1.1 * X[:, 3]
        + 0.7 * np.maximum(X[:, 4], 0.0)
        - 0.6 * X[:, 5] ** 2
        + 0.4 * rng.standard_normal(n)
    )
    y = (logits > 0.0).astype(np.float32)
    return X, y


def _make_regression(n=2000, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (
        2.0 * np.sin(X[:, 0] + X[:, 1]) + 1.5 * X[:, 2] * X[:, 3] - 0.8 * X[:, 4] ** 2 + 0.5 * rng.standard_normal(n)
    ).astype(np.float32)
    return X, y


def test_list_templates_and_filtering():
    all_t = flc.list_templates()
    single_t = flc.list_templates(kind="single")
    ens_t = flc.list_templates(kind="ensemble")
    assert "better_default@v1" in single_t
    assert "benchmark_rank1@v1" in single_t
    assert "diverse_ensemble@v1" in ens_t
    assert sorted(single_t + ens_t) == all_t
    with pytest.raises(ValueError, match="kind"):
        flc.list_templates(kind="unknown")


def test_get_template_tasks_immutability_and_validation():
    p_bin = flc.get_template("better_default@v1", task="binary", device="cpu")
    assert p_bin["objective"] == "binary"
    assert p_bin["device_type"] == "cpu"
    assert p_bin["num_leaves"] == 63

    # Mutating returned dict must not affect subsequent calls.
    p_bin["num_leaves"] = 999
    assert flc.get_template("better_default@v1")["num_leaves"] == 63

    p_reg = flc.get_template("benchmark_rank1@v1", task="regression", learning_rate=0.02)
    assert p_reg["objective"] == "regression"
    assert p_reg["learning_rate"] == 0.02

    # Aliases supplied by callers must canonicalize in C++ and override template defaults.
    p_alias = flc.get_template("better_default@v1", task="binary", eta=0.01, colsample_bytree=0.5)
    assert p_alias["learning_rate"] == 0.01
    assert "eta" not in p_alias
    assert p_alias["feature_fraction"] == 0.5
    assert "colsample_bytree" not in p_alias

    p_mc = flc.get_template("better_default@v1", task="multiclass", num_class=5)
    assert p_mc["objective"] == "multiclass"
    assert p_mc["num_class"] == 5

    p_foc = flc.get_template("better_default@v1", task="focal")
    assert p_foc["objective"] == "binary_focal"

    with pytest.raises(ValueError, match="Unknown template"):
        flc.get_template("does_not_exist@v1")
    with pytest.raises(ValueError, match="ensemble recipe"):
        flc.get_template("diverse_ensemble@v1")
    with pytest.raises(ValueError, match="Unsupported task"):
        flc.get_template("better_default@v1", task="ranking")
    with pytest.raises(ValueError, match="num_class >= 2"):
        flc.get_template("better_default@v1", task="multiclass")
    with pytest.raises(ValueError, match="num_class"):
        flc.get_template("better_default@v1", task="binary", num_class=3)


def test_get_ensemble_recipe_k_scaling_and_validation():
    r8 = flc.get_ensemble_recipe("diverse_ensemble@v1", task="binary")
    assert r8.members.k == 8
    assert r8.num_boost_round == 300
    assert r8.params["feature_pre_filter"] is False
    assert "extra_trees" in r8.overrides
    assert any(r8.overrides["extra_trees"])
    assert not all(r8.overrides["extra_trees"])
    assert len(set(r8.overrides["num_leaves"])) >= 4

    r4 = flc.get_ensemble_recipe("diverse_ensemble@v1", task="regression", k=4, num_boost_round=50)
    assert r4.members.k == 4
    assert r4.num_boost_round == 50
    assert all(len(v) == 4 for v in r4.overrides.values())

    r12 = flc.get_ensemble_recipe("diverse_ensemble@v1", task="binary", k=12, subsample=1.0)
    assert r12.members.k == 12
    assert r12.members.rows is None
    assert all(len(v) == 12 for v in r12.overrides.values())

    # Caller base params override recipe per-member schedule, aliases canonicalize, numpy arrays serialize,
    # and large k exercises the >4096-byte JSON C ABI buffer reallocation retry path.
    r_alias = flc.get_ensemble_recipe(
        "diverse_ensemble@v1",
        k=2,
        params={"n_estimators": 25, "eta": 0.1},
        overrides={"colsample_bytree": np.array([0.4, 0.9])},
    )
    assert r_alias.num_boost_round == 25
    assert r_alias.params["learning_rate"] == 0.1
    assert "learning_rate" not in r_alias.overrides
    assert r_alias.overrides["feature_fraction"] == [0.4, 0.9]
    assert "colsample_bytree" not in r_alias.overrides

    r_large = flc.get_ensemble_recipe("diverse_ensemble@v1", k=300)
    assert r_large.members.k == 300
    assert len(r_large.overrides["num_leaves"]) == 300

    with pytest.raises(ValueError, match="Unknown ensemble recipe"):
        flc.get_ensemble_recipe("unknown_ensemble@v1")
    with pytest.raises(ValueError, match="single-output"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", task="multiclass", num_class=3)
    with pytest.raises(ValueError, match="single-output"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", params={"objective": "multiclass"})
    with pytest.raises(ValueError, match="k must be >= 1"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", k=0)
    with pytest.raises(ValueError, match="k must be >= 1"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", k=-1)
    with pytest.raises(ValueError, match="subsample"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", subsample=0.0)
    with pytest.raises(ValueError, match="subsample"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", subsample=-0.5)
    with pytest.raises(ValueError, match="integer"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", params={"n_estimators": "25"})
    with pytest.raises(ValueError, match="length 4"):
        flc.get_ensemble_recipe("diverse_ensemble@v1", k=4, overrides={"num_leaves": [15, 31]})


@pytest.mark.parametrize("name", ["better_default@v1", "benchmark_rank1@v1"])
def test_single_templates_train_cpu(name):
    X, y = _make_binary(n=800, p=10, seed=11)
    params = flc.get_template(name, task="binary", device="cpu", verbosity=-1, num_iterations=20)
    bst = flc.train(params, flc.Dataset(X[:600], label=y[:600]), num_boost_round=20)
    preds = bst.predict(X[600:])
    acc = float(np.mean((preds >= 0.5) == y[600:]))
    assert acc > 0.72


@cuda_only
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_ensemble_from_template_cuda_diversity_and_parity(task):
    if task == "binary":
        X, y = _make_binary(n=3000, p=14, seed=101)
    else:
        X, y = _make_regression(n=3000, p=12, seed=101)
    X_tr, y_tr = X[:2200], y[:2200]
    X_te, y_te = X[2200:], y[2200:]

    ens_div = flc.Ensemble.from_template(
        "diverse_ensemble@v1",
        task=task,
        k=8,
        base_seed=42,
        num_boost_round=80,
    ).fit(X_tr, y_tr)
    assert len(ens_div.boosters_) == 8

    # Compare pairwise inter-member correlation against a homogeneous 8-seed ensemble.
    homog_params = {
        "device_type": "cuda",
        "objective": "binary" if task == "binary" else "regression",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_data_in_leaf": 20,
        "verbosity": -1,
    }
    ens_homog = flc.Ensemble(
        homog_params,
        members=flc.Bags(k=8, rows=flc.Subsample(0.8), seeds="per_member", base_seed=42),
        num_boost_round=80,
    ).fit(X_tr, y_tr)

    def _mean_offdiag_corr(mat: np.ndarray) -> float:
        c = np.corrcoef(mat.T)
        k = c.shape[0]
        mask = ~np.eye(k, dtype=bool)
        return float(np.mean(c[mask]))

    p_div_members = ens_div.predict(X_te, members=True)
    p_homog_members = ens_homog.predict(X_te, members=True)
    assert _mean_offdiag_corr(p_div_members) < _mean_offdiag_corr(p_homog_members)

    # Merged booster export matches ensemble predict() tightly.
    p_ens = ens_div.predict(X_te)
    p_merged = ens_div.to_booster().predict(X_te)
    np.testing.assert_allclose(p_ens, p_merged, rtol=1e-6, atol=1e-6)

    if task == "binary":
        acc = float(np.mean((p_ens >= 0.5) == y_te))
        assert acc > 0.78
    else:
        rmse = float(np.sqrt(np.mean((p_ens - y_te) ** 2)))
        assert rmse < float(np.std(y_te)) * 0.80


@cuda_only
def test_ensemble_from_template_shared_per_iter_feature_sampling():
    X, y = _make_binary(n=1000, p=10, seed=55)
    ens = flc.Ensemble.from_template(
        "diverse_ensemble@v1",
        task="binary",
        k=4,
        feature_sampling="shared_per_iter",
        num_boost_round=15,
    ).fit(X[:800], y[:800])
    assert len(ens.boosters_) == 4
    assert "feature_fraction" in ens.params
    assert "feature_fraction" not in ens.overrides
    preds = ens.predict(X[800:])
    assert preds.shape == (200,)
    assert np.all(np.isfinite(preds))

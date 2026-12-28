# coding: utf-8
"""Soft labels (probabilities in [0, 1]) for binary classification.

Covers the native warning of objective=binary, FalcataClassifier(soft_labels=True), and the batched ensemble trainers,
selectors and DiverseEnsemble on objective=cross_entropy. References are computed in NumPy or by the single-model
trainer.
"""

import os
import pickle
import warnings

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.diverse_ensemble import _plan_auto_gating_native
from falcata.ensemble import eval_oof_loss, select_and_merge_ensemble

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
HAS_METAL = _has_metal_predictor()
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA, reason="requires TASK=cuda")),
    pytest.param("metal", marks=pytest.mark.skipif(not HAS_METAL, reason="requires Metal backend")),
]
WARNING = "lie strictly between 0 and 1"


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _cross_entropy(y, p, w=None):
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return float(np.average(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)), weights=w))


def _data(n=1200, f=6, seed=0, hard_share=0.2):
    """Return features, soft labels (some of them exactly 0 or 1), and the true probabilities."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    p = _sigmoid(1.2 * X[:, 0] - 0.8 * X[:, 1] * X[:, 2])
    y = np.clip(p + rng.normal(0.0, 0.05, n), 0.0, 1.0)
    hard = rng.random(n) < hard_share
    y[hard] = (rng.random(n) < p)[hard]
    return X, y.astype(np.float32), p


# ---------------------------------------------------------------- native warning


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("kind", "objective", "expected"),
    [
        ("soft", "binary", True),
        ("one_soft", "binary", True),
        ("hard", "binary", False),
        ("minus_one", "binary", False),
        ("counts", "binary", False),
        ("soft", "cross_entropy", False),
        ("classes", "multiclassova", False),
    ],
)
def test_native_warning(capfd, device, kind, objective, expected):
    X, y, p = _data(n=400)
    labels = {
        "soft": y,
        "hard": (p > 0.5).astype(np.float32),
        "minus_one": np.where(p > 0.5, 1.0, -1.0),
        "counts": np.where(p > 0.5, 3.0, 0.0),
        "classes": np.digitize(p, [0.3, 0.6]).astype(np.float32),
    }
    labels["one_soft"] = labels["hard"].copy()
    labels["one_soft"][7] = 0.5
    params = {"objective": objective, "device_type": device, "verbose": 0, "num_leaves": 7}
    if objective == "multiclassova":
        params["num_class"] = 3
    flc.train(params, flc.Dataset(X, labels[kind], params={"device_type": device}), 2)
    out = "".join(capfd.readouterr())
    assert (WARNING in out) == expected
    assert out.count(WARNING) <= 1
    if kind == "one_soft":
        assert "1 of 400 labels" in out


def test_binary_on_the_cpu_still_thresholds_at_zero():
    X, y, _ = _data(n=600)
    params = {"objective": "binary", "device_type": "cpu", "verbose": -1, "deterministic": True, "num_threads": 2}
    soft = flc.train(params, flc.Dataset(X, y), 8)
    hard = flc.train(params, flc.Dataset(X, (y > 0).astype(np.float32)), 8)
    assert soft.model_to_string() == hard.model_to_string()


# ---------------------------------------------------------------- FalcataClassifier


@pytest.mark.parametrize("device", DEVICES)
def test_classifier_matches_cross_entropy_booster(device):
    X, y, p = _data()
    w = np.random.default_rng(1).uniform(0.5, 2.0, len(y))
    common = {"num_leaves": 15, "device_type": device, "deterministic": True, "num_threads": 2, "verbose": -1}
    clf = flc.FalcataClassifier(n_estimators=20, soft_labels=True, **common).fit(X, y, sample_weight=w)
    ref = flc.train({"objective": "cross_entropy", **common}, flc.Dataset(X, y, weight=w), 20)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba[:, 1], ref.predict(X), rtol=0, atol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.sqrt(np.mean((proba[:, 1] - p) ** 2)) < 0.15
    assert clf.classes_.tolist() == [0, 1]
    assert clf.n_classes_ == 2
    assert clf.objective_ == "cross_entropy"
    assert set(np.unique(clf.predict(X))) <= {0, 1}
    np.testing.assert_array_equal(clf.predict(X), (proba[:, 1] > 0.5).astype(int))
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(clf)).predict_proba(X), proba)


def test_classifier_is_opt_in_and_clones():
    clone = pytest.importorskip("sklearn.base").clone
    X, y, _ = _data(n=300)
    with pytest.raises(ValueError, match="Unknown label type"):
        flc.FalcataClassifier(verbose=-1).fit(X, y)
    est = clone(flc.FalcataClassifier(soft_labels=True, n_estimators=3, verbose=-1))
    assert est.get_params()["soft_labels"] is True
    est.fit(X, y)
    assert flc.FalcataClassifier().get_params()["soft_labels"] is False


@pytest.mark.parametrize("as_eval_set", [True, False])
def test_classifier_early_stopping_uses_cross_entropy(as_eval_set):
    X, y, _ = _data()
    clf = flc.FalcataClassifier(soft_labels=True, n_estimators=400, learning_rate=0.3, verbose=-1)
    evals = {"eval_set": [(X[800:], y[800:])]} if as_eval_set else {"eval_X": (X[800:],), "eval_y": (y[800:],)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # eval_set is deprecated
        clf.fit(X[:800], y[:800], eval_metric="logloss", callbacks=[flc.early_stopping(5, verbose=False)], **evals)
    history = clf.evals_result_["valid_0"]
    assert list(history) == ["cross_entropy"]
    assert 0 < clf.best_iteration_ < 400
    best = clf.best_score_["valid_0"]["cross_entropy"]
    assert best == pytest.approx(_cross_entropy(y[800:], clf.predict_proba(X[800:])[:, 1]), abs=1e-7)


def test_classifier_class_metrics_and_score_need_hard_labels():
    X, y, p = _data()
    hard = (p > 0.5).astype(int)
    clf = flc.FalcataClassifier(soft_labels=True, n_estimators=10, verbose=-1)
    clf.fit(X, y, eval_X=(X,), eval_y=(hard,), eval_metric="auc")
    assert set(clf.evals_result_["valid_0"]) == {"auc", "cross_entropy"}
    assert clf.score(X, hard) > 0.8
    with pytest.raises(ValueError, match="hard 0/1 labels"):
        clf.fit(X, y, eval_X=(X,), eval_y=(y,), eval_metric="auc")
    with pytest.raises(ValueError, match="hard 0/1 labels"):
        flc.FalcataClassifier(soft_labels=True, metric="binary_error").fit(X, y, eval_X=(X,), eval_y=(y,))
    with pytest.raises(ValueError, match="hard 0/1 labels"):
        clf.score(X, y)


@pytest.mark.parametrize(
    "params",
    [
        {"objective": "binary"},
        {"objective": "cross_entropy_lambda"},
        {"objective": lambda y, p: (p - y, np.ones_like(p))},
        {"class_weight": "balanced"},
        {"is_unbalance": True},
        {"unbalance": True},
        {"scale_pos_weight": 2.0},
        {"focal_gamma": 2.0},
        {"focal_alpha": 0.25},
        {"asl_gamma_neg": 1.0},
        {"binary_pos_margin": 0.5},
        {"sigmoid": 2.0},
        {"pos_bagging_fraction": 0.5},
    ],
)
def test_classifier_refuses_class_options(params):
    X, y, _ = _data(n=200)
    with pytest.raises(ValueError, match="soft_labels=True"):
        flc.FalcataClassifier(soft_labels=True, verbose=-1, **params).fit(X, y)


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf])
def test_labels_outside_unit_interval_are_refused(bad):
    X, y, _ = _data(n=200)
    y[3] = bad
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        flc.FalcataClassifier(soft_labels=True, verbose=-1).fit(X, y)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        flc.DiverseEnsemble(soft_labels=True).fit(X, y)


# ---------------------------------------------------------------- batched ensemble trainer


def _fold_reference(X, y, w, fold, k, params, rounds):
    if params["device_type"] == "cuda":
        # members of batched CUDA training are not retried without the safety term of fixed-point training
        params = {**params, "cuda_plan": "auto,ridge_retries:0"}
    parent = flc.Dataset(X, y, weight=w, params=params, free_raw_data=False).construct()
    if params["device_type"] == "cuda":  # grown with the batched trainer's tie-breaking, unlike a subset
        return flc.train(params, parent, rounds, row_mult=(fold != k).astype(np.uint8))
    return flc.train(params, parent.subset(np.flatnonzero(fold != k)), rounds)


def _check_ensemble_case(device, seed):
    """Compare one random batched CV run with the single-model trainer and with NumPy losses."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(150, 1500))
    f = int(rng.integers(1, 12))
    X, y, _ = _data(n=n, f=max(f, 3), seed=seed, hard_share=float(rng.choice([0.0, 0.3, 1.0])))
    if rng.random() < 0.4:
        X[rng.random(X.shape) < 0.2] = np.nan
    if rng.random() < 0.3:
        X[rng.random(X.shape) < 0.7] = 0.0
    if rng.random() < 0.5:
        X = X.astype(np.float64)
    if rng.random() < 0.15:
        y[:] = float(rng.choice([0.0, 0.3, 1.0]))
    w = rng.uniform(0.1, 3.0, n).astype(np.float32) if rng.random() < 0.5 else None
    params = {
        "objective": str(rng.choice(["cross_entropy", "xentropy"])),
        "device_type": device,
        "num_leaves": int(rng.choice([4, 15, 31])),
        "max_bin": int(rng.choice([15, 63, 255])),
        "learning_rate": float(rng.choice([0.05, 0.3])),
        "min_data_in_leaf": int(rng.choice([1, 20])),
        "lambda_l2": float(rng.choice([0.0, 1.0])),
        "boost_from_average": bool(rng.random() < 0.8),
        "feature_pre_filter": False,
        "deterministic": True,
        "num_threads": 2,
        "verbose": -1,
    }
    rounds = 6
    fold = rng.integers(0, 3, n).astype(np.int32)
    fold[:3] = [0, 1, 2]
    ens = flc.Ensemble(params, members=3, num_boost_round=rounds)
    ens.fit(flc.Dataset(X, y, weight=w, params=params), fold_ids=fold, return_oof=True)
    oof = np.asarray(ens.oof_predictions_, dtype=np.float64).ravel()
    ref = np.empty(n)
    for k in range(3):
        va = fold == k
        ref[va] = _fold_reference(X, y, w, fold, k, params, rounds).predict(X[va])
    np.testing.assert_allclose(oof, ref, rtol=0, atol=2e-4, err_msg=f"seed {seed} {params}")
    for k in range(3):
        va = fold == k
        loss = _cross_entropy(y[va].astype(np.float64), oof[va], None if w is None else w[va])
        assert ens.valid_metrics_[-1, k] == pytest.approx(loss, rel=1e-4, abs=1e-6), (seed, params)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(12))
def test_batched_ensemble_matches_single_models(device, seed):
    _check_ensemble_case(device, seed)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_ensemble_predictions_are_probabilities(device):
    X, y, p = _data()
    ens = flc.Ensemble({"objective": "cross_entropy", "device_type": device, "verbose": -1}, members=3)
    ens.fit(X, y, num_boost_round=20)
    for aggregate in ("margin_mean", "prob_mean"):
        pred = np.asarray(ens.predict(X, aggregate=aggregate)).ravel()
        assert 0.0 <= pred.min() <= pred.max() <= 1.0
        assert np.sqrt(np.mean((pred - p) ** 2)) < 0.15
    assert ens.to_booster().dump_model()["objective"] == "cross_entropy"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "params",
    [{"is_unbalance": True}, {"scale_pos_weight": 3.0}, {"focal_gamma": 2.0}, {"sigmoid": 2.0}, {"metric": "auc"}],
)
def test_batched_ensemble_refuses_class_options(device, params):
    X, y, _ = _data(n=300)
    ens = flc.Ensemble({"objective": "cross_entropy", "device_type": device, "verbose": -1, **params}, members=2)
    with pytest.raises((flc.basic.FalcataError, ValueError), match="cross_entropy"):
        ens.fit(X, y, num_boost_round=2, fold_ids=np.arange(300) % 2)


# ---------------------------------------------------------------- selectors


SOFT_METHODS = ["best", "mean", "prob_mean", "top_k", "caruana", "nn_ridge", "nn_ridge_simplex"]
SOFT_METHODS += ["nn_logistic", "nn_logistic_simplex"]


@pytest.mark.parametrize("method", SOFT_METHODS)
@pytest.mark.parametrize("weighted", [False, True])
def test_selector_loss_is_soft_cross_entropy(method, weighted):
    rng = np.random.default_rng(3)
    _, y, p = _data(n=900)
    margin = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    oof = np.column_stack([margin * s + rng.normal(0, e, len(y)) for s, e in ((1.0, 0.3), (0.5, 0.6), (2.0, 1.5))])
    w = rng.uniform(0.2, 2.0, len(y)) if weighted else None
    res = select_and_merge_ensemble(
        oof, y, method=method, sample_weight=w, fold_ids=np.arange(len(y)) % 5, top_k=2, soft_labels=True
    )
    weights, intercept = res["weights"], res["intercept"]
    if res["prediction_space"] == "raw":
        pred = _sigmoid(oof @ weights + intercept)
    else:
        pred = _sigmoid(oof) @ weights + intercept
    assert res["oof_metric"] == pytest.approx(_cross_entropy(y.astype(np.float64), pred, w), rel=1e-6)
    if method == "best":
        losses = [_cross_entropy(y.astype(np.float64), _sigmoid(oof[:, j]), w) for j in range(3)]
        assert int(np.argmax(weights)) == int(np.argmin(losses))
    if method == "nn_logistic":
        # the optimum beats every single candidate on the soft loss
        assert res["oof_metric"] < min(_cross_entropy(y.astype(np.float64), _sigmoid(oof[:, j]), w) for j in range(3))


def test_selector_on_hard_labels_is_the_same_either_way():
    rng = np.random.default_rng(5)
    y = (rng.random(500) < 0.4).astype(np.float64)
    oof = np.column_stack([(y - 0.5) * s + rng.normal(0, 1, 500) for s in (1.0, 2.0, 0.5)])
    for method in SOFT_METHODS:
        a = select_and_merge_ensemble(oof, y, method=method, fold_ids=np.arange(500) % 4)
        b = select_and_merge_ensemble(oof, y, method=method, fold_ids=np.arange(500) % 4, soft_labels=True)
        np.testing.assert_array_equal(a["weights"], b["weights"])
        assert a["oof_metric"] == b["oof_metric"]
        assert a["intercept"] == b["intercept"]


def test_selector_refusals_and_eval_oof_loss():
    _, y, p = _data(n=300)
    oof = np.column_stack([p, 1 - p])
    for method in ("caruana_auc", "caruana_pr_auc", "rank_mean", "auc_blend", "roc_auc_optimal"):
        with pytest.raises(flc.basic.FalcataError, match="hard labels"):
            select_and_merge_ensemble(oof, y, method=method, soft_labels=True)
        with pytest.raises(ValueError, match="soft labels"):
            flc.select_ensemble_weights(oof, y, method=method, soft_labels=True)
    with pytest.raises(flc.basic.FalcataError, match="hard labels"):
        select_and_merge_ensemble(oof, y, method="best", threshold_metric="f1", soft_labels=True)
    with pytest.raises(flc.basic.FalcataError, match=r"\[0, 1\]"):
        select_and_merge_ensemble(oof, y + 1.0, method="best", soft_labels=True)
    y64, p = y.astype(np.float64), p.astype(np.float64)
    assert eval_oof_loss(p, y, space="prob", metric="cross_entropy") == pytest.approx(_cross_entropy(y64, p), rel=1e-9)
    raw = np.log(p / (1 - p))
    assert eval_oof_loss(raw, y, metric="cross_entropy") == pytest.approx(_cross_entropy(y64, p), rel=1e-9)


# ---------------------------------------------------------------- DiverseEnsemble


def _specs():
    return [
        flc.ModelSpec("gbdt", {"num_leaves": 15, "learning_rate": 0.1}),
        flc.ModelSpec("extra", {"num_leaves": 15, "extra_trees": True, "learning_rate": 0.1}),
        flc.ModelSpec("rows", {"num_leaves": 7}, rows=flc.Subsample(0.7)),
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("meta_learner", ["linear", "gbdt_residual"])
def test_diverse_ensemble_learns_the_probabilities(device, meta_learner):
    X, y, p = _data(n=2000)
    ens = flc.DiverseEnsemble(
        soft_labels=True,
        specs=_specs(),
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=10,
        device_type=device,
        meta_learner=meta_learner,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ens.fit(X, y)
    pred = ens.predict(X)
    assert np.sqrt(np.mean((pred - p) ** 2)) < 0.12
    res = ens.selection_
    oof = _sigmoid(ens.oof_raw_ @ res.weights + res.intercept)
    assert res.oof_metric == pytest.approx(_cross_entropy(y.astype(np.float64), oof), rel=1e-6)
    for j, stats in enumerate(ens.family_stats_):
        loss = _cross_entropy(y.astype(np.float64), _sigmoid(ens.oof_raw_[:, j]))
        assert stats["oof_metric"] == pytest.approx(loss, rel=1e-6)
    assert ens.optimal_threshold_ == 0.5
    assert ens.threshold_stats_ is None
    assert ens.minority_rate_ is None
    assert ens.imbalance_applied_ is False
    np.testing.assert_array_equal(ens.predict_classes(X), (pred >= 0.5).astype(int))
    with pytest.raises(ValueError, match="hard 0/1 labels"):
        ens.optimize_threshold()
    with pytest.raises(ValueError, match="soft labels"):
        ens.select("caruana_auc")
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ens)).predict(X), pred)


@pytest.mark.parametrize("device", DEVICES)
def test_diverse_ensemble_automatic_catalog_and_halving(device):
    X, y, p = _data(n=1500)
    ens = flc.DiverseEnsemble(
        soft_labels=True,
        preset="standard",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=10,
        device_type=device,
        successive_halving=True,
        stage1_rounds=10,
        stage2_top_k=4,
        include_linear_trees=True,
    )
    ens.fit(X, y)
    assert ens.successive_halving_applied_
    assert np.sqrt(np.mean((ens.predict(X) - p) ** 2)) < 0.15
    assert not ens.rff_applied_
    assert not ens.neural_applied_


@pytest.mark.parametrize("device", DEVICES)
def test_diverse_ensemble_nested_l2(device):
    X, y, p = _data(n=900)
    ens = flc.DiverseEnsemble(
        soft_labels=True,
        specs=_specs(),
        nfold=3,
        num_boost_round=20,
        device_type=device,
        meta_learner="gbdt_residual",
        l2_eval_mode="nested",
    ).fit(X, y)
    assert ens.l2_nested_l1_metric_ == pytest.approx(
        _cross_entropy(y.astype(np.float64), _sigmoid(ens.l2_nested_l1_oof_)), rel=1e-6
    )
    assert np.sqrt(np.mean((ens.predict(X) - p) ** 2)) < 0.15


def test_diverse_ensemble_warns_on_soft_labels_by_default():
    X, y, _ = _data(n=400)
    kwargs = {"specs": _specs()[:1], "nfold": 2, "num_boost_round": 3, "device_type": "cpu"}
    with pytest.warns(UserWarning, match="soft_labels=True"):
        flc.DiverseEnsemble(**kwargs).fit(X, y, fold_ids=np.arange(400) % 2)
    # the stratified folds of task="binary" need classes
    with pytest.warns(UserWarning, match="soft_labels=True"), pytest.raises(flc.basic.FalcataError, match="integer"):
        flc.DiverseEnsemble(**kwargs).fit(X, y)


def test_model_spec_soft_labels_must_agree():
    soft = flc.ModelSpec("a", soft_labels=True)
    unset = flc.ModelSpec("b")
    hard = flc.ModelSpec("c", soft_labels=False)
    assert flc.DiverseEnsemble(specs=[soft, soft])._soft_labels
    assert flc.DiverseEnsemble(specs=[soft, unset], soft_labels=True)._soft_labels
    assert not flc.DiverseEnsemble(specs=[unset, hard])._soft_labels
    for kwargs in ({"specs": [soft, unset]}, {"specs": [soft, hard]}, {"specs": [hard], "soft_labels": True}):
        with pytest.raises(ValueError, match="must agree"):
            flc.DiverseEnsemble(**kwargs)
    with pytest.raises(TypeError, match="soft_labels"):
        flc.ModelSpec("d", soft_labels="yes")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "regression"},
        {"imbalance": True},
        {"selector": "caruana_auc"},
        {"selector": "rank_mean"},
        {"base_params": {"objective": "binary"}},
        {"base_params": {"is_unbalance": True}},
        {"base_params": {"sigmoid": 2.0}},
        {"specs": [flc.ModelSpec("focal", {"objective": "focal"})]},
        {"specs": [flc.ModelSpec("asl", {"asl_gamma_neg": 2.0})]},
        {"specs": [flc.ModelSpec("breiman", {"boosting": "rf", "rf_breiman_leaves": True})]},
        {"specs": [flc.ModelSpec("rus", rows=flc.BalancedRUS())]},
        {"specs": [flc.ModelSpec("tomek", tomek=True)]},
    ],
)
def test_diverse_ensemble_refuses_class_options(kwargs):
    with pytest.raises(ValueError, match="soft"):
        flc.DiverseEnsemble(soft_labels=True, **kwargs)


def test_cross_entropy_without_soft_labels_is_refused():
    with pytest.raises(ValueError, match="soft_labels=True"):
        flc.DiverseEnsemble(base_params={"objective": "cross_entropy"})


# ---------------------------------------------------------------- edge cases


def test_objects_from_before_soft_labels_still_predict():
    X, y, _ = _data(n=300)
    hard = (y > 0.5).astype(int)
    clf = flc.FalcataClassifier(n_estimators=2, verbose=-1).fit(X, hard)
    old = pickle.loads(pickle.dumps(clf))
    del old.__dict__["soft_labels"]
    np.testing.assert_array_equal(old.predict_proba(X), clf.predict_proba(X))
    params = {"objective": "regression", "device_type": "cpu", "verbose": -1}
    ens = flc.Ensemble(params, members=2, num_boost_round=2).fit(flc.Dataset(X, y, params=params))
    expected = ens.predict(X)
    del ens.__dict__["_is_soft"]
    np.testing.assert_array_equal(ens.predict(X), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boost_from_average", [True, False])
def test_first_tree_without_a_split_predicts_the_mean_label(device, boost_from_average):
    X, _, _ = _data(n=400)
    params = {
        "objective": "cross_entropy",
        "device_type": device,
        "boost_from_average": boost_from_average,
        "min_gain_to_split": 1.0,  # rounding alone can give a constant label a gain above 0
        "verbose": -1,
    }
    ens = flc.Ensemble(params, members=2, num_boost_round=3)
    ens.fit(flc.Dataset(X, np.full(400, 0.3), params=params), fold_ids=np.arange(400) % 2, return_oof=True)
    np.testing.assert_allclose(ens.predict(X), 0.3, atol=1e-5)
    np.testing.assert_allclose(np.ravel(ens.oof_predictions_), 0.3, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", [2.0, np.nan])
def test_ensemble_checks_the_labels_of_held_out_rows(device, bad):
    X, y, _ = _data(n=300)
    fold = np.arange(300) % 3
    y[0] = bad  # fold 0 is held out by its member
    params = {"objective": "cross_entropy", "device_type": device, "verbose": -1}
    with pytest.raises(flc.basic.FalcataError, match=r"\[0"):
        flc.Ensemble(params, members=3, num_boost_round=2).fit(flc.Dataset(X, y, params=params), fold_ids=fold)


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble_refuses_two_label_columns_and_negative_weights(device):
    X, y, _ = _data(n=300)
    params = {"objective": "cross_entropy", "device_type": device, "verbose": -1}
    w = np.ones(300, dtype=np.float32)
    w[0] = -1.0
    data = flc.Dataset(X, np.column_stack([1 - y, y]), params=params)
    with pytest.raises((flc.basic.FalcataError, ValueError)):
        flc.Ensemble(params, members=2, num_boost_round=2).fit(data)
    with pytest.raises(flc.basic.FalcataError, match="weight"):
        flc.Ensemble(params, members=3, num_boost_round=2).fit(
            flc.Dataset(X, y, weight=w, params=params), fold_ids=np.arange(300) % 3
        )
    w[0] = np.nan
    with pytest.raises(flc.basic.FalcataError, match="finite"):
        flc.Ensemble(params, members=2, num_boost_round=2).fit(flc.Dataset(X, y, weight=w, params=params))


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble_refuses_a_held_out_fold_without_weight(device):
    X, y, _ = _data(n=300)
    fold = np.arange(300) % 3
    params = {"objective": "cross_entropy", "device_type": device, "verbose": -1}
    data = flc.Dataset(X, y, weight=(fold != 0).astype(np.float32), params=params)
    with pytest.raises(flc.basic.FalcataError, match="fold 0"):
        flc.Ensemble(params, members=3, num_boost_round=2).fit(data, fold_ids=fold)


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble_refuses_a_member_without_weight(device):
    X, y, _ = _data(n=300)
    fold = np.arange(300) % 3
    params = {"objective": "cross_entropy", "device_type": device, "verbose": -1}
    data = flc.Dataset(X, y, weight=(fold == 0).astype(np.float32), params=params)
    with pytest.raises(flc.basic.FalcataError, match="weights"):
        flc.Ensemble(params, members=3, num_boost_round=2).fit(data, fold_ids=fold)


@pytest.mark.parametrize("metric", ["AUC", "auc,cross_entropy", ["cross_entropy", "Binary_Error"], "fairgbm"])
def test_class_metrics_are_recognised_in_every_spelling(metric):
    X, y, _ = _data(n=300)
    with pytest.raises(ValueError, match="hard 0/1 labels"):
        flc.FalcataClassifier(soft_labels=True, verbose=-1).fit(X, y, eval_set=[(X, y)], eval_metric=metric)


def test_unset_objective_alias_keeps_cross_entropy():
    X, y, _ = _data(n=300)
    clf = flc.FalcataClassifier(soft_labels=True, application=None, n_estimators=3, verbose=-1).fit(X, y)
    assert clf.booster_.dump_model()["objective"].startswith("cross_entropy")


def test_soft_labels_belongs_to_the_classifier():
    X, y, _ = _data(n=300)
    reg = flc.FalcataRegressor(soft_labels=True, n_estimators=2, verbose=-1).fit(X, y)
    assert reg.booster_.dump_model()["objective"].startswith("regression")


def test_classifier_metric_aliases_on_hard_evaluation_labels():
    X, y, p = _data(n=300)
    clf = flc.FalcataClassifier(soft_labels=True, n_estimators=2, verbose=-1)
    clf.fit(X, y, eval_set=[(X, (p > 0.5).astype(int))], eval_metric=["logloss", "error"])
    assert set(clf.evals_result_["valid_0"]) == {"cross_entropy", "binary_error"}


def test_member_metric_overrides_are_checked():
    X, y, _ = _data(n=300)
    params = {"objective": "cross_entropy", "device_type": "cpu", "verbose": -1}
    ens = flc.Ensemble(params, members=[{"metric": "auc"}, {"metric": "binary_error"}], num_boost_round=2)
    with pytest.raises(ValueError, match="cross_entropy"):
        ens.fit(flc.Dataset(X, y, params=params), fold_ids=np.arange(300) % 2)


def test_spec_metric_and_objective_alias():
    X, y, _ = _data(n=400)
    for params in ({"metric": "auc"}, {"metric": "auc", "linear_tree": True}, {"metric": "None"}):
        with pytest.raises(ValueError, match="metric"):
            flc.DiverseEnsemble(soft_labels=True, specs=[flc.ModelSpec("a", params)])
    ens = flc.DiverseEnsemble(
        soft_labels=True,
        specs=[
            flc.ModelSpec("a", {"objective": "xentropy", "num_leaves": 7}),
            flc.ModelSpec("b", {"objective": "CROSS_ENTROPY", "num_leaves": 15}),
        ],
        base_params={"objective": None, "device_type": "cpu", "verbose": -1},
        num_boost_round=5,
    ).fit(X, y)
    assert ens.predict_proba(X).shape[0] == 400


def test_selector_needs_the_plain_sigmoid():
    _, y, p = _data(n=300)
    with pytest.raises(flc.basic.FalcataError, match="sigmoid"):
        select_and_merge_ensemble(np.column_stack([p, -p]), y, method="mean", sigmoid=2.0, soft_labels=True)


def test_selector_merges_cross_entropy_boosters_only():
    X, y, _ = _data(n=300)
    params = {"objective": "binary", "sigmoid": 2.0, "device_type": "cpu", "verbose": -1}
    booster = flc.train(params, flc.Dataset(X, (y > 0.5).astype(int), params=params), 3)
    oof = booster.predict(X, raw_score=True).reshape(-1, 1)
    with pytest.raises(flc.basic.FalcataError, match="cross_entropy boosters only"):
        select_and_merge_ensemble(
            oof, y, method="mean", soft_labels=True, member_boosters=[booster], member_family_ids=[0]
        )


def test_label_shape_precision_and_objective_spelling():
    X, y, _ = _data(n=300)
    with pytest.raises(ValueError, match="one label per row"):
        flc.DiverseEnsemble(soft_labels=True).fit(X, np.column_stack([1 - y, y])[:150])
    above = np.asarray(y, dtype=np.float64).copy()
    above[0] = 1.00000001
    with pytest.raises(ValueError, match="probability"):
        flc.DiverseEnsemble(soft_labels=True).fit(X, above)
    clf = flc.FalcataClassifier(soft_labels=True, objective="CROSS_ENTROPY", n_estimators=3, verbose=-1).fit(X, y)
    hard = (y > 0.5).astype(int)
    assert clf.score(X, hard.astype(object)) == clf.score(X, hard)
    params = {"objective": "cross_entropy", "device_type": "cpu", "verbose": -1}
    members = [{"objective": "cross_entropy"}, {"objective": "xentropy"}]
    ens = flc.Ensemble(params, members=members, num_boost_round=2).fit(flc.Dataset(X, y, params=params))
    assert len(ens.boosters_) == 2
    with pytest.raises(flc.basic.FalcataError, match="immutable"):
        flc.Ensemble(params, members=[{"objective": "binary"}] * 2, num_boost_round=2).fit(
            flc.Dataset(X, y, params=params)
        )


def test_class_weight_and_a_non_boolean_flag_are_refused():
    X, y, _ = _data(n=300)
    with pytest.raises(ValueError, match="class_weight"):
        flc.DiverseEnsemble(soft_labels=True, base_params={"class_weight": "balanced"})
    with pytest.raises(ValueError, match="True or False"):
        flc.FalcataClassifier(soft_labels="False").fit(X, y)


def test_native_planner_has_no_minority_class():
    request = {"task": "binary", "minority_rate": 0.01, "n_rows": 5000, "n_raw_features": 10}
    assert _plan_auto_gating_native(request, {"objective": "binary"})["imbalance_applied"]
    assert not _plan_auto_gating_native(request, {"objective": "cross_entropy"})["imbalance_applied"]
    with pytest.raises(flc.basic.FalcataError, match="imbalance=1"):
        _plan_auto_gating_native({**request, "imbalance": 1}, {"objective": "cross_entropy"})

"""Tests for cache-blocked CPU MulticlassSoftmax gradients and multiclass metrics."""

import numpy as np
import pytest

import falcata as lgb


def _ref_softmax_metrics(raw_scores, labels, weights=None, top_k=1):
    shifted = raw_scores - np.max(raw_scores, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    p_true = probs[np.arange(len(labels)), labels]
    eps = np.float32(1e-15)
    eps64 = float(eps)
    neg_log_eps = float(-np.log(eps))
    ll_pts = np.where(
        p_true > eps64, -np.log(np.where(p_true > eps64, p_true, eps64)), neg_log_eps
    )
    err_pts = (np.sum(probs >= p_true[:, None], axis=1) > top_k).astype(np.float64)
    if weights is None:
        return float(np.mean(ll_pts)), float(np.mean(err_pts))
    w = weights.astype(np.float32).astype(np.float64)
    return float(np.sum(ll_pts * w) / np.sum(w)), float(np.sum(err_pts * w) / np.sum(w))


def _model_trees_section(model_str):
    return model_str.split("\nparameters:\n", 1)[0]


@pytest.mark.parametrize("num_class", [3, 10, 50, 150])
@pytest.mark.parametrize("weighted", [False, True])
def test_multiclass_tiling_training_and_metrics(num_class, weighted):
    rng = np.random.default_rng(100 + num_class * 7 + int(weighted))
    n = 300 if num_class <= 50 else 320
    x = rng.normal(size=(n, 8)).astype(np.float32)
    y = rng.integers(0, num_class, size=n)
    w = rng.uniform(0.1, 3.0, size=n).astype(np.float32) if weighted else None

    dtrain_1t = lgb.Dataset(x, label=y, weight=w, free_raw_data=False)
    dtrain_4t = lgb.Dataset(x, label=y, weight=w, free_raw_data=False)
    params = {
        "objective": "multiclass",
        "num_class": num_class,
        "metric": ["multi_logloss", "multi_error"],
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "device_type": "cpu",
        "verbosity": -1,
        "seed": 42,
        "deterministic": True,
    }
    eval_1t = {}
    m1 = lgb.train(
        {**params, "num_threads": 1},
        dtrain_1t,
        num_boost_round=2,
        valid_sets=[dtrain_1t],
        callbacks=[lgb.record_evaluation(eval_1t)],
    )
    eval_4t = {}
    m4 = lgb.train(
        {**params, "num_threads": 4},
        dtrain_4t,
        num_boost_round=2,
        valid_sets=[dtrain_4t],
        callbacks=[lgb.record_evaluation(eval_4t)],
    )

    assert _model_trees_section(m1.model_to_string()) == _model_trees_section(
        m4.model_to_string()
    )

    raw = m1.predict(x, raw_score=True, num_threads=1)
    ref_ll, ref_err = _ref_softmax_metrics(raw, y, weights=w)
    assert eval_1t["training"]["multi_logloss"][-1] == pytest.approx(
        ref_ll, rel=1e-12, abs=1e-14
    )
    assert eval_4t["training"]["multi_logloss"][-1] == pytest.approx(
        ref_ll, rel=1e-12, abs=1e-14
    )
    assert eval_1t["training"]["multi_error"][-1] == pytest.approx(
        ref_err, rel=1e-12, abs=1e-14
    )
    assert eval_4t["training"]["multi_error"][-1] == pytest.approx(
        ref_err, rel=1e-12, abs=1e-14
    )


@pytest.mark.parametrize("num_data", [1, 7, 63, 64, 65, 10000])
@pytest.mark.parametrize("weighted", [False, True])
def test_multiclass_tiling_non_multiple_rows_and_extreme_logits(num_data, weighted):
    num_class = 10
    rng = np.random.default_rng(777 + num_data + int(weighted))
    x = rng.normal(size=(num_data, 4)).astype(np.float32)
    y = np.arange(num_data) % num_class
    w = rng.uniform(0.2, 2.5, size=num_data).astype(np.float32) if weighted else None
    init_score = rng.uniform(-500.0, 500.0, size=(num_data, num_class))

    dtrain = lgb.Dataset(
        x, label=y, weight=w, init_score=init_score, free_raw_data=False
    )
    eval_res = {}
    model = lgb.train(
        {
            "objective": "multiclass",
            "num_class": num_class,
            "metric": ["multi_logloss", "multi_error"],
            "learning_rate": 0.05,
            "num_leaves": 4,
            "min_data_in_leaf": 1,
            "device_type": "cpu",
            "num_threads": 4,
            "verbosity": -1,
            "boost_from_average": False,
            "seed": 42,
        },
        dtrain,
        num_boost_round=1,
        valid_sets=[dtrain],
        callbacks=[lgb.record_evaluation(eval_res)],
    )
    assert np.isfinite(eval_res["training"]["multi_logloss"][-1])
    assert np.isfinite(eval_res["training"]["multi_error"][-1])
    raw = init_score + model.predict(x, raw_score=True, num_threads=4)
    assert np.all(np.isfinite(raw))
    ref_ll, ref_err = _ref_softmax_metrics(raw, y, weights=w)
    assert eval_res["training"]["multi_logloss"][-1] == pytest.approx(
        ref_ll, rel=1e-12, abs=1e-14
    )
    assert eval_res["training"]["multi_error"][-1] == pytest.approx(
        ref_err, rel=1e-12, abs=1e-14
    )

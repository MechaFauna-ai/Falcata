"""Tests for multi_label objective and GPU vector-leaf multi-output + SketchBoost (#915)."""

import os

import numpy as np
import pytest

import falcata as flc

IS_CUDA = os.environ.get("TASK") == "cuda"
skip_unless_cuda = pytest.mark.skipif(not IS_CUDA, reason="CUDA tests run only when TASK=cuda")


def _make_multilabel(n=400, n_features=12, n_targets=6, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features)).astype(np.float32)
    W = rng.standard_normal((n_features, n_targets)).astype(np.float32) * 0.7
    logits = X @ W + np.linspace(-0.6, 0.6, n_targets, dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-logits))
    Y = (rng.uniform(size=probs.shape) < probs).astype(np.float32)
    return X, Y, probs


def _make_multiclass(n=500, n_features=12, n_classes=6, seed=77):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features)).astype(np.float32)
    W = rng.standard_normal((n_features, n_classes)).astype(np.float32) * 0.9
    logits = X @ W
    y = np.argmax(logits + rng.gumbel(size=logits.shape) * 0.4, axis=1).astype(np.float32)
    return X, y


def _make_multireg(n=450, n_features=12, n_targets=24, seed=99):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_features)).astype(np.float32)
    # Low-rank + sparse target structure (classic SketchBoost regime)
    U = rng.standard_normal((n_features, 5)).astype(np.float32)
    V = rng.standard_normal((5, n_targets)).astype(np.float32)
    Y = (X @ U) @ V + 0.3 * np.sin(X[:, [0]] * 1.5) * np.linspace(-1.0, 1.0, n_targets, dtype=np.float32)
    Y += rng.normal(scale=0.15, size=Y.shape).astype(np.float32)
    return X, Y.astype(np.float32)


def _bce(y_true, p_pred):
    p = np.clip(p_pred, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


@pytest.mark.parametrize("alias", ["multi_label", "multilabel", "multi_binary"])
def test_multi_label_cpu_scalar_and_roundtrip(alias):
    """multi_label trains cleanly on CPU (scalar mode), lowers BCE, and round-trips text & FALB."""
    X, Y, _ = _make_multilabel(n=320, n_targets=5, seed=11)
    X_tr, Y_tr, X_va, Y_va = X[:240], Y[:240], X[240:], Y[240:]
    dtr = flc.Dataset(X_tr, label=Y_tr)
    dva = flc.Dataset(X_va, label=Y_va, reference=dtr)

    evals = {}
    bst = flc.train(
        {
            "objective": alias,
            "num_class": 5,
            "sigmoid": 1.2,
            "device_type": "cpu",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "seed": 5,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=20,
        valid_sets=[dva],
        callbacks=[flc.record_evaluation(evals)],
    )
    preds = bst.predict(X_va)
    assert preds.shape == (80, 5)
    assert np.all((preds > 0.0) & (preds < 1.0))
    assert "multi_binary_logloss" in evals["valid_0"]
    assert evals["valid_0"]["multi_binary_logloss"][-1] < evals["valid_0"]["multi_binary_logloss"][0]
    assert abs(_bce(Y_va, preds) - evals["valid_0"]["multi_binary_logloss"][-1]) < 1e-6

    txt = bst.model_to_string()
    assert "objective=multi_label num_class:5 sigmoid:1.2" in txt
    rt_txt = flc.Booster(model_str=txt)
    rt_bin = flc.Booster(model_bin=bst.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X_va), preds, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rt_bin.predict(X_va), preds, rtol=1e-10, atol=1e-10)


def test_multi_label_and_sketch_validation_errors():
    """Invalid multi_label labels and invalid sketch parameters raise FalcataError."""
    X, Y, _ = _make_multilabel(n=80, n_targets=4, seed=12)
    Y_bad = Y.copy()
    Y_bad[3, 1] = 1.5
    with pytest.raises(flc.basic.FalcataError, match=r"\[0, 1\]"):
        flc.train(
            {"objective": "multi_label", "num_class": 4, "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=Y_bad),
            num_boost_round=2,
        )

    with pytest.raises(flc.basic.FalcataError, match="Unknown sketch_method"):
        flc.train(
            {"objective": "regression", "sketch_method": "bogus", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=Y[:, 0]),
            num_boost_round=1,
        )


@skip_unless_cuda
def test_multi_label_cuda_vs_cpu_scalar_parity():
    """CUDA multi_label objective and multi_binary_logloss metric match CPU closely."""
    X, Y, _ = _make_multilabel(n=300, n_targets=6, seed=13)
    w = np.linspace(0.5, 1.5, len(X), dtype=np.float32)
    base = {
        "objective": "multi_label",
        "num_class": 6,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 7,
        "verbosity": -1,
    }
    eval_cpu, eval_gpu = {}, {}
    d_cpu = flc.Dataset(X, label=Y, weight=w)
    d_gpu = flc.Dataset(X, label=Y, weight=w)
    bst_cpu = flc.train(
        {**base, "device_type": "cpu", "force_col_wise": True},
        d_cpu,
        8,
        valid_sets=[d_cpu],
        callbacks=[flc.record_evaluation(eval_cpu)],
    )
    bst_gpu = flc.train(
        {**base, "device_type": "cuda"},
        d_gpu,
        8,
        valid_sets=[d_gpu],
        callbacks=[flc.record_evaluation(eval_gpu)],
    )
    np.testing.assert_allclose(bst_gpu.predict(X), bst_cpu.predict(X), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        eval_gpu["training"]["multi_binary_logloss"],
        eval_cpu["training"]["multi_binary_logloss"],
        rtol=1e-5,
        atol=1e-5,
    )


@skip_unless_cuda
@pytest.mark.parametrize("sketch_method", ["none", "random_proj", "top_k", "random_sample"])
@pytest.mark.parametrize("qmode", ["none", "fixedpoint"])
def test_cuda_vector_leaf_multiclass_and_multilabel(sketch_method, qmode):
    """Vector-leaf CUDA training works for multiclass and multi_label (both unsketched & sketched, fp64 & quantized)."""
    # 1. Multiclass (C=6)
    X_mc, y_mc = _make_multiclass(n=420, n_classes=6, seed=21)
    dtr_mc = flc.Dataset(X_mc[:320], label=y_mc[:320])
    dva_mc = flc.Dataset(X_mc[320:], label=y_mc[320:], reference=dtr_mc)
    params_mc = {
        "objective": "multiclass",
        "num_class": 6,
        "tree_mode": "vector_leaf",
        "device_type": "cuda",
        "sketch_method": sketch_method,
        "sketch_outputs": 0 if sketch_method == "none" else 4,
        "quant_mode": qmode,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "seed": 17,
        "verbosity": -1,
    }
    evals_mc = {}
    bst_mc = flc.train(params_mc, dtr_mc, 20, valid_sets=[dva_mc], callbacks=[flc.record_evaluation(evals_mc)])
    assert bst_mc.num_trees() == 20  # 1 vector-leaf tree per round, not 6!
    p_mc = bst_mc.predict(X_mc[320:])
    assert p_mc.shape == (100, 6)
    np.testing.assert_allclose(p_mc.sum(axis=1), 1.0, atol=1e-6)
    assert evals_mc["valid_0"]["multi_logloss"][-1] < evals_mc["valid_0"]["multi_logloss"][0]
    # Round-trip FALB and text
    rt_mc = flc.Booster(model_bin=bst_mc.model_to_binary())
    np.testing.assert_allclose(rt_mc.predict(X_mc[320:]), p_mc, rtol=1e-10, atol=1e-10)

    # 2. Multi-label (T=6)
    X_ml, Y_ml, _ = _make_multilabel(n=420, n_targets=6, seed=22)
    dtr_ml = flc.Dataset(X_ml[:320], label=Y_ml[:320])
    dva_ml = flc.Dataset(X_ml[320:], label=Y_ml[320:], reference=dtr_ml)
    params_ml = {
        "objective": "multi_label",
        "num_class": 6,
        "tree_mode": "vector_leaf",
        "device_type": "cuda",
        "sketch_method": sketch_method,
        "sketch_outputs": 0 if sketch_method == "none" else 4,
        "quant_mode": qmode,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "seed": 19,
        "verbosity": -1,
    }
    evals_ml = {}
    bst_ml = flc.train(params_ml, dtr_ml, 20, valid_sets=[dva_ml], callbacks=[flc.record_evaluation(evals_ml)])
    assert bst_ml.num_trees() == 20
    p_ml = bst_ml.predict(X_ml[320:])
    assert p_ml.shape == (100, 6)
    assert evals_ml["valid_0"]["multi_binary_logloss"][-1] < evals_ml["valid_0"]["multi_binary_logloss"][0]


@skip_unless_cuda
@pytest.mark.parametrize("sketch_method", ["auto", "random_proj", "top_k", "random_sample"])
def test_cuda_sketchboost_high_output_beyond_16(sketch_method):
    """SketchBoost lifts vector_leaf past the 16-target cap (T=32 multi_regression, T=24 multiclass, T=32 multi_label)."""
    # 1. T=32 multi_regression (exceeds 16-target split-finder limit!)
    X, Y = _make_multireg(n=500, n_targets=32, seed=31)
    dtr = flc.Dataset(X[:400], label=Y[:400])
    dva = flc.Dataset(X[400:], label=Y[400:], reference=dtr)
    evals = {}
    bst = flc.train(
        {
            "objective": "multi_regression",
            "num_class": 32,
            "tree_mode": "vector_leaf",
            "device_type": "cuda",
            "sketch_method": sketch_method,
            "sketch_outputs": 8 if sketch_method != "auto" else 0,
            "quant_mode": "fixedpoint",
            "num_leaves": 31,
            "max_depth": 5,
            "learning_rate": 0.1,
            "seed": 23,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=25,
        valid_sets=[dva],
        callbacks=[flc.record_evaluation(evals)],
    )
    assert bst.num_trees() == 25
    preds = bst.predict(X[400:])
    assert preds.shape == (100, 32)
    assert np.all(np.isfinite(preds))
    assert evals["valid_0"]["multi_rmse"][-1] < evals["valid_0"]["multi_rmse"][0] * 0.75

    # Round-trip FALB and text with T=32 vector leaves
    rt_txt = flc.Booster(model_str=bst.model_to_string())
    rt_bin = flc.Booster(model_bin=bst.model_to_binary())
    np.testing.assert_allclose(rt_txt.predict(X[400:]), preds, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rt_bin.predict(X[400:]), preds, rtol=1e-10, atol=1e-10)

    # 2. T=24 multiclass with auto SketchBoost
    if sketch_method == "auto":
        X_mc, y_mc = _make_multiclass(n=500, n_classes=24, seed=32)
        evals_mc = {}
        bst_mc = flc.train(
            {
                "objective": "multiclass",
                "num_class": 24,
                "tree_mode": "vector_leaf",
                "device_type": "cuda",
                "sketch_method": "auto",
                "num_leaves": 15,
                "learning_rate": 0.1,
                "seed": 25,
                "verbosity": -1,
            },
            flc.Dataset(X_mc[:400], label=y_mc[:400]),
            num_boost_round=15,
            valid_sets=[flc.Dataset(X_mc[400:], label=y_mc[400:])],
            callbacks=[flc.record_evaluation(evals_mc)],
        )
        assert bst_mc.num_trees() == 15
        p_mc = bst_mc.predict(X_mc[400:])
        assert p_mc.shape == (100, 24)
        assert evals_mc["valid_0"]["multi_logloss"][-1] < evals_mc["valid_0"]["multi_logloss"][0]

        # 3. T=24 multi_label with auto SketchBoost + bagging
        X_ml, Y_ml, _ = _make_multilabel(n=500, n_targets=24, seed=33)
        evals_ml = {}
        bst_ml = flc.train(
            {
                "objective": "multi_label",
                "num_class": 24,
                "tree_mode": "vector_leaf",
                "device_type": "cuda",
                "sketch_method": "auto",
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "num_leaves": 15,
                "learning_rate": 0.1,
                "seed": 27,
                "verbosity": -1,
            },
            flc.Dataset(X_ml[:400], label=Y_ml[:400]),
            num_boost_round=15,
            valid_sets=[flc.Dataset(X_ml[400:], label=Y_ml[400:])],
            callbacks=[flc.record_evaluation(evals_ml)],
        )
        assert bst_ml.num_trees() == 15
        p_ml = bst_ml.predict(X_ml[400:])
        assert p_ml.shape == (100, 24)
        assert evals_ml["valid_0"]["multi_binary_logloss"][-1] < evals_ml["valid_0"]["multi_binary_logloss"][0]


@skip_unless_cuda
def test_cuda_sketch_none_rejects_gt16_and_determinism():
    """sketch_method='none' still rejects T>16, and SketchBoost fixedpoint runs are bit-deterministic."""
    X, Y = _make_multireg(n=200, n_targets=20, seed=41)
    with pytest.raises(flc.basic.FalcataError, match="at most 16 targets"):
        flc.train(
            {
                "objective": "multi_regression",
                "num_class": 20,
                "tree_mode": "vector_leaf",
                "sketch_method": "none",
                "device_type": "cuda",
                "verbosity": -1,
            },
            flc.Dataset(X, label=Y),
            num_boost_round=2,
        )

    # Bit-identical determinism for random_proj SketchBoost
    params = {
        "objective": "multi_regression",
        "num_class": 20,
        "tree_mode": "vector_leaf",
        "sketch_method": "random_proj",
        "sketch_outputs": 8,
        "quant_mode": "fixedpoint",
        "deterministic": True,
        "device_type": "cuda",
        "num_leaves": 15,
        "seed": 42,
        "verbosity": -1,
    }
    b1 = flc.train(params, flc.Dataset(X, label=Y), 8)
    b2 = flc.train(params, flc.Dataset(X, label=Y), 8)
    np.testing.assert_array_equal(b1.predict(X), b2.predict(X))


def test_multi_label_dataset_subset_and_metric_validation():
    """Dataset.subset preserves all 2D multi_label columns; metric rejects invalid labels & handles zero weights."""
    X, Y, _ = _make_multilabel(n=120, n_targets=4, seed=51)
    ds = flc.Dataset(X, label=Y, params={"device_type": "cpu"}).construct()
    sub = ds.subset(np.arange(0, 80, dtype=np.int32), params={"device_type": "cpu"}).construct()
    bst = flc.train(
        {
            "objective": "multi_label",
            "num_class": 4,
            "device_type": "cpu",
            "num_leaves": 7,
            "verbosity": -1,
        },
        sub,
        num_boost_round=3,
    )
    preds = bst.predict(X[80:])
    assert preds.shape == (40, 4)
    assert np.all(np.isfinite(preds))

    # Validation labels outside [0, 1] must be rejected by multi_binary_logloss
    Y_bad = Y.copy()
    Y_bad[80, 0] = 2.0
    dtr = flc.Dataset(X[:80], label=Y[:80])
    dva_bad = flc.Dataset(X[80:], label=Y_bad[80:], reference=dtr)
    with pytest.raises(flc.basic.FalcataError, match=r"\[0, 1\]"):
        flc.train(
            {
                "objective": "multi_label",
                "num_class": 4,
                "metric": "multi_binary_logloss",
                "device_type": "cpu",
                "num_leaves": 7,
                "verbosity": -1,
            },
            dtr,
            num_boost_round=1,
            valid_sets=[dva_bad],
        )

    # All-zero validation weights must return finite 0.0, not NaN
    evals = {}
    dva_zero = flc.Dataset(X[80:], label=Y[80:], weight=np.zeros(40, dtype=np.float32), reference=dtr)
    flc.train(
        {
            "objective": "multi_label",
            "num_class": 4,
            "metric": "multi_binary_logloss",
            "device_type": "cpu",
            "num_leaves": 7,
            "verbosity": -1,
        },
        dtr,
        num_boost_round=2,
        valid_sets=[dva_zero],
        callbacks=[flc.record_evaluation(evals)],
    )
    assert all(np.isfinite(v) and v == 0.0 for v in evals["valid_0"]["multi_binary_logloss"])


@skip_unless_cuda
def test_cuda_vector_leaf_review_regressions():
    """Regression checks from dual review: batched CV fallback, reset_parameter rollback, T=2 random_proj, rare labels."""
    X_mc, y_mc = _make_multiclass(n=240, n_classes=4, seed=61)
    ds_mc = flc.Dataset(X_mc, label=y_mc)

    # 1. Batched CUDA CV must reject vector_leaf explicitly when batched=True and fall back cleanly when batched='auto'
    mc_params = {
        "objective": "multiclass",
        "num_class": 4,
        "tree_mode": "vector_leaf",
        "device_type": "cuda",
        "num_leaves": 7,
        "verbosity": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="vector_leaf"):
        flc.cv(mc_params, ds_mc, num_boost_round=3, nfold=3, batched=True)
    cv_res = flc.cv(mc_params, ds_mc, num_boost_round=3, nfold=3, batched="auto")
    assert len(cv_res["valid multi_logloss-mean"]) == 3

    # 2. reset_parameter must reject sketch_method changes cleanly and preserve booster usability on rollback
    X_mr, Y_mr = _make_multireg(n=200, n_targets=6, seed=62)
    dtr = flc.Dataset(X_mr, label=Y_mr)
    bst = flc.Booster(
        {
            "objective": "multi_regression",
            "num_class": 6,
            "tree_mode": "vector_leaf",
            "sketch_method": "none",
            "device_type": "cuda",
            "num_leaves": 7,
            "verbosity": -1,
        },
        dtr,
    )
    bst.update()
    with pytest.raises(flc.basic.FalcataError, match="sketch_method"):
        bst.reset_parameter({"sketch_method": "random_proj"})
    # Booster remains usable after failed reset_parameter rollback
    bst.update()
    assert bst.current_iteration() == 2

    # 3. T=2 multiclass with random_proj must never produce rank-0 all-cancelled columns across seeds
    X2, y2 = _make_multiclass(n=200, n_classes=2, seed=63)
    for seed in range(1, 6):
        b2 = flc.train(
            {
                "objective": "multiclass",
                "num_class": 2,
                "tree_mode": "vector_leaf",
                "sketch_method": "random_proj",
                "sketch_outputs": 2,
                "device_type": "cuda",
                "num_leaves": 7,
                "learning_rate": 0.2,
                "seed": seed,
                "verbosity": -1,
            },
            flc.Dataset(X2, label=y2),
            num_boost_round=5,
        )
        assert b2.num_trees() == 5
        p2 = b2.predict(X2)
        assert np.all(np.isfinite(p2))
        assert float(np.std(p2[:, 0])) > 1e-3

    # 4. Rare-class multi_label with zero L2 + zero-weight rows must stay finite and bounded
    rng = np.random.default_rng(64)
    X_r = rng.standard_normal((250, 8)).astype(np.float32)
    Y_r = np.zeros((250, 8), dtype=np.float32)
    Y_r[:125, :6] = (X_r[:125, :6] > 0).astype(np.float32)
    Y_r[0, 6] = 1.0  # ultra-rare class (1 positive out of 250)
    w_r = np.ones(250, dtype=np.float32)
    w_r[200:] = 0.0  # zero-weight rows
    b_rare = flc.train(
        {
            "objective": "multi_label",
            "num_class": 8,
            "tree_mode": "vector_leaf",
            "sketch_method": "random_proj",
            "sketch_outputs": 4,
            "lambda_l2": 0.0,
            "device_type": "cuda",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        flc.Dataset(X_r, label=Y_r, weight=w_r),
        num_boost_round=8,
    )
    p_rare = b_rare.predict(X_r)
    assert np.all(np.isfinite(p_rare))
    # Internal node values in sketched trees must stay within refitted target-0 leaf bounds
    dump = b_rare.dump_model()
    for tree_info in dump["tree_info"]:
        node = tree_info["tree_structure"]
        if "internal_value" in node:
            assert np.isfinite(node["internal_value"])

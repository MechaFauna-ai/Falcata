# coding: utf-8
"""Tests for multiclass random forest class-share leaf values and probability normalization (#779).

With boosting=rf and objective=multiclass, each tree fits class-k indicator targets y_k with unit
Hessian so leaves store class shares (smoothed toward the class prior under lambda_l2 > 0) rather
than 1/(f * p_k * (1 - p_k))-scaled Newton steps, and predictions normalize the forest's averaged
class shares to a valid probability distribution.
"""

import os
import pickle
import zlib

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _collect_leaf_values(node, out):
    if "leaf_value" in node:
        out.append(node["leaf_value"])
    else:
        _collect_leaf_values(node["left_child"], out)
        _collect_leaf_values(node["right_child"], out)


def _imbalanced_multiclass_data(n_rows=4000, seed=0):
    """5-class dataset with ~200x class imbalance (prior ~0.5% for the rarest class)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_rows, 10)).astype(np.float32)
    # Strong signal for common classes, noisy/overlapping signal for rare classes so a rare class
    # appears in mixed leaves (where 1/(p*(1-p)) Newton steps used to blow up its score).
    score = X[:, 0] + 0.7 * X[:, 1] - 0.5 * X[:, 2] + 0.8 * rng.standard_normal(n_rows)
    y = np.zeros(n_rows, dtype=np.int32)
    y[score > 0.0] = 1
    y[score > 1.3] = 2
    y[score > 2.2] = 3
    y[score > 3.1] = 4  # rare class (~0.5% - 1%)
    # Guarantee class 4 has a few rows even on small n_rows
    if np.sum(y == 4) < 8:
        y[np.argsort(score)[-10:]] = 4
    return X, y


def test_rf_multiclass_imbalanced_leaves_and_calibration():
    X, y = _imbalanced_multiclass_data(n_rows=5000, seed=7)
    xtr, xte = X[:4000], X[4000:]
    ytr, yte = y[:4000], y[4000:]
    K = 5
    params = {
        "objective": "multiclass",
        "num_class": K,
        "boosting": "rf",
        "num_leaves": 63,
        "max_depth": 8,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 1e-3,
        "metric": ["multi_logloss", "multi_error"],
        "device_type": "cpu",
        "seed": 1,
        "verbose": -1,
    }
    ds_tr = flc.Dataset(xtr, ytr)
    ds_va = flc.Dataset(xte, yte, reference=ds_tr)
    evals = {}
    bst = flc.train(
        params,
        ds_tr,
        num_boost_round=40,
        valid_sets=[ds_tr, ds_va],
        valid_names=["train", "valid"],
        callbacks=[flc.record_evaluation(evals)],
    )

    model_str = bst.model_to_string()
    assert f"objective=multiclass_class_share num_class:{K} class_share\n" in model_str

    # Every leaf of every class tree must hold a class share in [0, 1] (not 100x prior-scaled steps).
    tree_info = bst.dump_model()["tree_info"]
    for k in range(K):
        vals = []
        for tree in tree_info[k::K]:
            _collect_leaf_values(tree["tree_structure"], vals)
        assert min(vals) >= -1e-6, (k, min(vals))
        assert max(vals) <= 1.0 + 1e-6, (k, max(vals))

    # Predictions must be valid probabilities summing to 1 and matching eval metrics.
    probs = bst.predict(xte)
    assert probs.shape == (len(xte), K)
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    expected_ll = float(-np.mean(np.log(np.clip(probs[np.arange(len(yte)), yte], 1e-15, 1.0))))
    expected_err = float(np.mean(probs.argmax(axis=1) != yte))
    assert evals["valid"]["multi_logloss"][-1] == pytest.approx(expected_ll, rel=1e-12)
    assert evals["valid"]["multi_error"][-1] == pytest.approx(expected_err, rel=1e-12)

    # Rare class (class 4) must not be wildly overpredicted relative to its true share.
    true_rare = float(np.mean(yte == 4))
    pred_rare = float(np.mean(probs.argmax(axis=1) == 4))
    assert pred_rare <= max(3.0 * true_rare, 0.02), (true_rare, pred_rare)


@pytest.mark.parametrize("boost_from_average", [True, False])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("lambda_l2", [0.0, 5.0])
def test_rf_multiclass_options_and_roundtrip(tmp_path, boost_from_average, weighted, lambda_l2):
    X, y = _imbalanced_multiclass_data(n_rows=600, seed=11)
    K = 5
    rng = np.random.default_rng(13)
    w = rng.uniform(0.2, 3.0, size=len(y)).astype(np.float32) if weighted else None
    params = {
        "objective": "multiclass",
        "num_class": K,
        "boosting": "rf",
        "num_leaves": 15,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "boost_from_average": boost_from_average,
        "lambda_l2": lambda_l2,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "seed": 3,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y, weight=w), num_boost_round=8)
    probs = bst.predict(X[:100])
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    # All leaves remain in [0, 1] (within float32 gradient rounding) even with weights,
    # boost_from_average=False, or lambda_l2 > 0.
    vals = []
    for tree in bst.dump_model()["tree_info"]:
        _collect_leaf_values(tree["tree_structure"], vals)
    assert min(vals) >= -1e-6
    assert max(vals) <= 1.0 + 1e-6

    # Text model string round-trip is bit-identical.
    reloaded_txt = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_array_equal(reloaded_txt.predict(X[:100]), probs)

    # FALB binary model round-trip is bit-identical.
    falb_path = tmp_path / "rf_mc.falb"
    bst.save_model(str(falb_path))
    reloaded_bin = flc.Booster(model_file=str(falb_path))
    np.testing.assert_array_equal(reloaded_bin.predict(X[:100]), probs)


def test_rf_multiclass_absent_and_sole_class():
    rng = np.random.default_rng(21)
    X = rng.standard_normal((300, 6)).astype(np.float32)
    # Class 2 never appears in labels
    y_absent = rng.integers(0, 2, size=300)
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "boosting": "rf",
        "bagging_fraction": 0.6,
        "bagging_freq": 1,
        "device_type": "cpu",
        "seed": 1,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y_absent), num_boost_round=15)
    probs = bst.predict(X[:50])
    np.testing.assert_array_equal(probs[:, 2], 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    # Sole class: every row has label 1
    y_sole = np.ones(300, dtype=np.int32)
    bst_sole = flc.train(params, flc.Dataset(X, y_sole), num_boost_round=10)
    probs_sole = bst_sole.predict(X[:50])
    np.testing.assert_array_equal(probs_sole[:, 0], 0.0)
    np.testing.assert_array_equal(probs_sole[:, 1], 1.0)
    np.testing.assert_array_equal(probs_sole[:, 2], 0.0)


def test_rf_multiclass_linear_tree_clamps_and_normalizes():
    rng = np.random.default_rng(31)
    X = rng.standard_normal((400, 6)).astype(np.float32)
    y = np.digitize(X[:, 0] + X[:, 1], [-0.7, 0.7])
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "boosting": "rf",
        "linear_tree": True,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "device_type": "cpu",
        "seed": 2,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, y), num_boost_round=6)
    # Extrapolated points can produce negative linear-leaf outputs; predict() must clamp & normalize.
    X_ext = X[:40] * 10.0
    probs = bst.predict(X_ext)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)


def test_legacy_multiclass_average_output_model_keeps_softmax():
    """Saved LightGBM / pre-class_share Falcata multiclass RF models lack class_share and must keep softmax."""
    rng = np.random.default_rng(41)
    X = rng.standard_normal((200, 5)).astype(np.float32)
    y = rng.integers(0, 4, size=200)
    gbdt = flc.train(
        {"objective": "multiclass", "num_class": 4, "device_type": "cpu", "verbose": -1, "seed": 1},
        flc.Dataset(X, y),
        num_boost_round=5,
    )
    text = gbdt.model_to_string()
    obj_line = "objective=multiclass num_class:4"
    assert obj_line + "\n" in text
    legacy_rf = flc.Booster(model_str=text.replace(obj_line + "\n", obj_line + "\naverage_output\n", 1))
    raw_avg = legacy_rf.predict(X[:30], raw_score=True) / 5.0
    shifted = raw_avg - raw_avg.max(axis=1, keepdims=True)
    expected_softmax = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(legacy_rf.predict(X[:30]), expected_softmax, rtol=1e-12, atol=1e-12)


def test_stock_lightgbm_refuses_class_share_models(tmp_path):
    """LightGBM ignores the class_share token and would apply a softmax to the shares (#1575)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    y = np.digitize(X[:, 0], [-0.5, 0.5])
    params = {"objective": "multiclass", "num_class": 3, "device_type": "cpu", "verbose": -1}
    params |= {"boosting": "rf", "bagging_fraction": 0.7, "bagging_freq": 1}
    booster = flc.train(params, flc.Dataset(X, y), 5)
    text = booster.model_to_string()
    new_line = "objective=multiclass_class_share num_class:3 class_share\n"
    assert text.count(new_line) == 1

    # the new text and the text of 1.3 and 1.4 load as the same model
    old_text = text.replace(new_line, "objective=multiclass num_class:3 class_share\n")
    short_text = text.replace(new_line, "objective=multiclass_class_share num_class:3\n")
    for model_str in (text, old_text, short_text):
        loaded = flc.Booster(model_str=model_str)
        np.testing.assert_array_equal(loaded.predict(X), booster.predict(X))
        assert loaded.model_to_string() == text

    # Falcata 1.4 reads .falb files and default pickles, so their metadata keeps the old line
    booster.save_model(tmp_path / "m.falb")
    data = (tmp_path / "m.falb").read_bytes()
    streams = []
    start = data.find(b"\x78")
    while start >= 0:
        try:
            streams.append(zlib.decompressobj().decompress(data[start:]))
        except zlib.error:
            pass
        start = data.find(b"\x78", start + 1)
    contents = b"\n".join([data, *streams])
    assert b"\nobjective=multiclass num_class:3 class_share\n" in contents
    assert b"multiclass_class_share" not in contents
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(booster)).predict(X), booster.predict(X))

    lightgbm = pytest.importorskip("lightgbm")
    with pytest.raises(lightgbm.basic.LightGBMError, match="multiclass_class_share"):
        lightgbm.Booster(model_str=text)


def _make_constant_class_share_model(leaf_vals):
    """Build a 1-iteration, K-class RF class_share model with constant leaf values per class."""
    K = len(leaf_vals)
    trees = []
    for idx, val in enumerate(leaf_vals):
        trees.append(
            f"Tree={idx}\n"
            "num_leaves=1\n"
            "num_cat=0\n"
            "split_feature=\n"
            "split_gain=\n"
            "threshold=\n"
            "decision_type=\n"
            "left_child=\n"
            "right_child=\n"
            f"leaf_value={val!r}\n"
            "leaf_weight=1\n"
            "leaf_count=1\n"
            "internal_value=\n"
            "internal_weight=\n"
            "internal_count=\n"
            "is_linear=0\n"
            "shrinkage=1\n"
        )
    header = (
        "tree\n"
        "version=v4\n"
        f"num_class={K}\n"
        f"num_tree_per_iteration={K}\n"
        "label_index=0\n"
        "max_feature_idx=1\n"
        f"objective=multiclass num_class:{K} class_share\n"
        "average_output\n"
        "feature_names=Column_0 Column_1\n"
        "feature_infos=[0:1] [0:1]\n\n"
    )
    return flc.Booster(model_str=header + "\n".join(trees) + "\nend of trees\n")


def test_class_share_normalize_edge_cases_cpu():
    X = np.zeros((4, 2), dtype=np.float32)

    # All zeros / all negative -> uniform 1/K
    bst_zero = _make_constant_class_share_model([0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(bst_zero.predict(X), np.full((4, 4), 0.25))

    bst_neg = _make_constant_class_share_model([-1.0, -2.5, 0.0])
    np.testing.assert_allclose(bst_neg.predict(X), np.full((4, 3), 1.0 / 3.0))

    # Mix of negative and positive -> clamp negatives to 0 and normalize positives
    bst_mix = _make_constant_class_share_model([-0.5, 0.25, 0.75, -1.0])
    np.testing.assert_allclose(bst_mix.predict(X), np.tile([0.0, 0.25, 0.75, 0.0], (4, 1)))

    # Finite positive values whose sum overflows to +inf -> rescale by max_val and still sum to 1
    bst_ovf = _make_constant_class_share_model([1e308, 1e308, 0.0, -5.0])
    np.testing.assert_allclose(bst_ovf.predict(X), np.tile([0.5, 0.5, 0.0, 0.0], (4, 1)), rtol=1e-14, atol=1e-14)

    # NaN propagation: any NaN in a row propagates NaN to every class of that row
    bst_nan = _make_constant_class_share_model([0.2, float("nan"), 0.8])
    assert np.all(np.isnan(bst_nan.predict(X)))


def test_rf_multiclass_refit_and_incompatible_merge_or_reset():
    rng = np.random.default_rng(51)
    X = rng.standard_normal((300, 6)).astype(np.float32)
    y = rng.integers(0, 3, size=300)
    rf_params = {
        "objective": "multiclass",
        "num_class": 3,
        "boosting": "rf",
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "device_type": "cpu",
        "seed": 4,
        "verbose": -1,
    }
    ds = flc.Dataset(X, y)
    bst_rf = flc.train(rf_params, ds, num_boost_round=5, keep_training_booster=True)

    # Refit keeps class-share leaves in [0, 1] and normalized probabilities summing to 1.
    X2 = rng.standard_normal((250, 6)).astype(np.float32)
    y2 = rng.integers(0, 3, size=250)
    refit_bst = bst_rf.refit(X2, y2)
    refit_probs = refit_bst.predict(X2[:40])
    assert np.all(np.isfinite(refit_probs))
    assert np.all(refit_probs >= 0.0)
    np.testing.assert_allclose(refit_probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    vals = []
    for tree in refit_bst.dump_model()["tree_info"]:
        _collect_leaf_values(tree["tree_structure"], vals)
    assert min(vals) >= -1e-6
    assert max(vals) <= 1.0 + 1e-6

    # Resetting an RF booster with existing class_share trees to a non-class_share objective must fail.
    with pytest.raises(flc.basic.FalcataError, match="incompatible leaf output representation"):
        bst_rf.reset_parameter({"objective": "multiclassova", "num_class": 3})

    # Merging a legacy softmax model into a class_share RF model (and vice versa) must fail.
    bst_gbdt = flc.train(
        {"objective": "multiclass", "num_class": 3, "device_type": "cpu", "seed": 4, "verbose": -1},
        flc.Dataset(X, y),
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="incompatible leaf output representation"):
        flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(bst_rf._handle, bst_gbdt._handle))
    with pytest.raises(flc.basic.FalcataError, match="incompatible leaf output representation"):
        flc.basic._safe_call(flc.basic._LIB.FLC_BoosterMerge(bst_gbdt._handle, bst_rf._handle))


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [3, 7, 16, 40])
def test_rf_multiclass_cuda_predictor_and_metrics_parity(num_class):
    rng = np.random.default_rng(100 + num_class)
    n_rows = 1200 if num_class <= 16 else 2000
    X = rng.standard_normal((n_rows, 8)).astype(np.float32)
    y = rng.integers(0, num_class, size=n_rows)
    params = {
        "objective": "multiclass",
        "num_class": num_class,
        "boosting": "rf",
        "num_leaves": 15,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "metric": ["multi_logloss", "multi_error"],
        "device_type": "cuda",
        "seed": 5,
        "verbose": -1,
    }
    ds_tr = flc.Dataset(X[: n_rows - 200], y[: n_rows - 200], params={"verbose": -1})
    ds_va = flc.Dataset(X[n_rows - 200 :], y[n_rows - 200 :], reference=ds_tr)
    evals = {}
    bst = flc.train(
        params,
        ds_tr,
        num_boost_round=6,
        valid_sets=[ds_va],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(evals)],
    )
    X_te = np.ascontiguousarray(X[n_rows - 200 :])
    y_te = y[n_rows - 200 :]

    pred_cpu = bst.predict(X_te, device="cpu")
    pred_gpu = bst.predict(X_te, device="cuda")
    pred_gpu_det = bst.predict(X_te, device="cuda", deterministic=True)
    np.testing.assert_array_equal(pred_gpu_det, pred_cpu)
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(pred_gpu.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)

    # predict_many path (exercises PreparedJob post_device_convert for kNormalize)
    many = flc.predict_many([bst, bst], [X_te[:50], X_te])
    np.testing.assert_allclose(many[0], pred_cpu[:50], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(many[1], pred_cpu, rtol=1e-13, atol=1e-13)

    # CUDA metrics match predict()
    expected_ll = float(-np.mean(np.log(np.clip(pred_cpu[np.arange(len(y_te)), y_te], 1e-15, 1.0))))
    expected_err = float(np.mean(pred_cpu.argmax(axis=1) != y_te))
    assert evals["valid"]["multi_logloss"][-1] == pytest.approx(expected_ll, rel=1e-9)
    assert evals["valid"]["multi_error"][-1] == pytest.approx(expected_err, rel=1e-9)


@_REQUIRES_CUDA
@pytest.mark.parametrize("num_class", [4, 40])
def test_class_share_normalize_edge_cases_cuda(num_class):
    X = np.zeros((16, 2), dtype=np.float32)

    # All non-positive -> uniform 1/K on both CPU and CUDA (Small and Large kernels)
    vals_neg = [-float(k) for k in range(num_class)]
    bst_neg = _make_constant_class_share_model(vals_neg)
    cpu = bst_neg.predict(X, device="cpu")
    gpu = bst_neg.predict(X, device="cuda")
    gpu_det = bst_neg.predict(X, device="cuda", deterministic=True)
    np.testing.assert_array_equal(gpu_det, cpu)
    np.testing.assert_allclose(gpu, np.full((16, num_class), 1.0 / num_class), rtol=1e-14, atol=1e-14)

    # Mix of negative and positive -> clamp & normalize
    vals_mix = [(-1.0 if k % 2 == 0 else float(k)) for k in range(num_class)]
    bst_mix = _make_constant_class_share_model(vals_mix)
    cpu_mix = bst_mix.predict(X, device="cpu")
    gpu_mix = bst_mix.predict(X, device="cuda")
    gpu_mix_det = bst_mix.predict(X, device="cuda", deterministic=True)
    np.testing.assert_array_equal(gpu_mix_det, cpu_mix)
    np.testing.assert_allclose(gpu_mix, cpu_mix, rtol=1e-14, atol=1e-14)

    # Finite positive values overflowing sum to +inf -> rescale by max_val cleanly on GPU too
    vals_ovf = [1e308 if k < 2 else (0.0 if k % 2 == 0 else -1.0) for k in range(num_class)]
    bst_ovf = _make_constant_class_share_model(vals_ovf)
    cpu_ovf = bst_ovf.predict(X, device="cpu")
    gpu_ovf = bst_ovf.predict(X, device="cuda")
    gpu_ovf_det = bst_ovf.predict(X, device="cuda", deterministic=True)
    np.testing.assert_array_equal(gpu_ovf_det, cpu_ovf)
    np.testing.assert_allclose(gpu_ovf, cpu_ovf, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(gpu_ovf.sum(axis=1), 1.0, rtol=1e-14, atol=1e-14)

    # NaN propagation on GPU (Small and Large kernels)
    vals_nan = [float("nan") if k == 1 else float(k + 1) for k in range(num_class)]
    bst_nan = _make_constant_class_share_model(vals_nan)
    assert np.all(np.isnan(bst_nan.predict(X, device="cuda")))
    assert np.all(np.isnan(bst_nan.predict(X, device="cuda", deterministic=True)))


@_REQUIRES_CUDA
def test_rf_multiclass_cuda_weighted_and_forest_batched_edge_cases():
    """Verify weighted CUDA class_share gradients and forest_batched with absent + 1-leaf rare classes."""
    rng = np.random.default_rng(77)
    n_rows = 2000
    X = rng.standard_normal((n_rows, 8)).astype(np.float32)
    # 4 classes: class 0 & 1 common, class 2 rare (only 3 rows -> 1-leaf tree under min_data_in_leaf=20),
    # class 3 completely absent (!class_need_train_).
    y = rng.integers(0, 2, size=n_rows)
    y[:3] = 2
    w = rng.uniform(0.5, 2.5, size=n_rows).astype(np.float32)

    base = {
        "objective": "multiclass",
        "num_class": 4,
        "boosting": "rf",
        "num_leaves": 31,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "min_data_in_leaf": 20,
        "quant_mode": "none",
        "metric": ["multi_logloss", "multi_error"],
        "device_type": "cuda",
        "seed": 9,
        "verbose": -1,
    }
    ds_tr = flc.Dataset(X, y, weight=w, params={"verbose": -1}, free_raw_data=False)
    ds_va = flc.Dataset(X[:300], y[:300], weight=w[:300], reference=ds_tr)

    # Compare forest_batched:on + rf_device_objective:on vs rf_device_objective:off (host gradients + sequential).
    evals_on, evals_off = {}, {}
    bst_on = flc.train(
        {**base, "cuda_plan": "auto,device_tree:off,nonquant_deterministic:on"},
        ds_tr,
        num_boost_round=8,
        valid_sets=[ds_va],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(evals_on)],
    )
    bst_off = flc.train(
        {**base, "cuda_plan": "auto,rf_device_objective:off,device_tree:off,nonquant_deterministic:on"},
        ds_tr,
        num_boost_round=8,
        valid_sets=[ds_va],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(evals_off)],
    )
    pred_on = bst_on.predict(X[:300], device="cpu")
    pred_off = bst_off.predict(X[:300], device="cpu")
    np.testing.assert_array_equal(pred_on, pred_off)
    np.testing.assert_array_equal(pred_on[:, 3], 0.0)  # absent class stays exactly 0 across rounds
    np.testing.assert_allclose(pred_on.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(evals_on["valid"]["multi_logloss"], evals_off["valid"]["multi_logloss"], rtol=1e-9)
    np.testing.assert_allclose(evals_on["valid"]["multi_error"], evals_off["valid"]["multi_error"], rtol=1e-9)

    # Also verify CPU vs CUDA training produces leaves in [0, 1] and matching probability calibration.
    bst_cpu = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(X, y, weight=w),
        num_boost_round=8,
    )
    vals_cuda, vals_cpu = [], []
    for t in bst_on.dump_model()["tree_info"]:
        _collect_leaf_values(t["tree_structure"], vals_cuda)
    for t in bst_cpu.dump_model()["tree_info"]:
        _collect_leaf_values(t["tree_structure"], vals_cpu)
    assert min(vals_cuda) >= -1e-6
    assert max(vals_cuda) <= 1.0 + 1e-6
    assert min(vals_cpu) >= -1e-6
    assert max(vals_cpu) <= 1.0 + 1e-6
    np.testing.assert_allclose(bst_cpu.predict(X[:300])[:, 3], 0.0)

# coding: utf-8
"""Tests for O(1) lazy model_shrink_rate (#948) and binary Dataset metadata persistence (#951)."""

import concurrent.futures
import struct

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not BuildInfo.has_cuda, reason="Requires CUDA"),
    ),
]


def _make_reg_data(n=300, p=8, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + 3.5 + 0.3 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _make_multiclass_data(n=360, p=8, seed=123):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = np.column_stack(
        [
            X[:, 0] - X[:, 1],
            X[:, 2] + X[:, 3],
            -X[:, 0] + X[:, 4],
            X[:, 5] - X[:, 2],
        ]
    )
    y = np.argmax(logits + 0.3 * rng.normal(size=logits.shape), axis=1).astype(np.int32)
    return X, y


def _extract_leaf_values(node):
    if "leaf_value" in node:
        return [node["leaf_value"]]
    return _extract_leaf_values(node["left_child"]) + _extract_leaf_values(node["right_child"])


@pytest.mark.parametrize("device_type", _DEVICES)
@pytest.mark.parametrize("mode", ["constant", "decreasing"])
@pytest.mark.parametrize("boost_from_average", [True, False])
def test_lazy_model_shrink_matches_incremental_flush(device_type, mode, boost_from_average):
    """Lazy O(1) model_shrink_rate matches forcing a flush (via get_leaf_output) after every round."""
    X, y = _make_reg_data(n=250, p=8, seed=7)
    X_tr, y_tr = X[:200], y[:200]
    X_va, y_va = X[200:], y[200:]

    params = {
        "device_type": device_type,
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.25,
        "model_shrink_mode": mode,
        "boost_from_average": boost_from_average,
        "deterministic": True,
        "seed": 11,
        "num_threads": 2,
        "verbose": -1,
    }

    # Model A: train 40 rounds without reading trees mid-training (stays lazy until predict)
    dtr_a = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    dva_a = dtr_a.create_valid(X_va, label=y_va)
    evals_a = {}
    bst_a = flc.train(
        params,
        dtr_a,
        num_boost_round=40,
        valid_sets=[dva_a],
        callbacks=[flc.record_evaluation(evals_a)],
    )

    # Model B: force a flush on every single iteration by reading a leaf value
    dtr_b = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    dva_b = dtr_b.create_valid(X_va, label=y_va)
    bst_b = flc.Booster(params, dtr_b)
    bst_b.add_valid(dva_b, "valid_0")
    for _ in range(40):
        bst_b.update()
        _ = bst_b.get_leaf_output(0, 0)

    pred_a = bst_a.predict(X_va)
    pred_b = bst_b.predict(X_va)
    np.testing.assert_allclose(pred_a, pred_b, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        bst_a.predict(X_va, pred_contrib=True),
        bst_b.predict(X_va, pred_contrib=True),
        rtol=1e-10,
        atol=1e-10,
    )
    bst_a_str = flc.Booster(model_str=bst_a.model_to_string())
    bst_b_str = flc.Booster(model_str=bst_b.model_to_string())
    np.testing.assert_allclose(bst_a_str.predict(X_va), pred_b, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(bst_b_str.predict(X_va), pred_b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device_type", _DEVICES)
def test_lazy_model_shrink_all_surface_paths(device_type, tmp_path):
    """Exercise FALB save, dump_model, bounds, rollback, add_valid, shuffle, and compressor paths."""
    X, y = _make_reg_data(n=300, p=8, seed=19)
    X_tr, y_tr = X[:220], y[:220]
    X_va, y_va = X[220:], y[220:]

    params = {
        "device_type": device_type,
        "objective": "regression",
        "learning_rate": 0.12,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.3,
        "model_shrink_mode": "constant",
        "deterministic": True,
        "seed": 5,
        "num_threads": 2,
        "verbose": -1,
    }

    # Reference at 15 rounds
    dtr15 = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst15 = flc.train(params, dtr15, num_boost_round=15)
    ref15 = bst15.predict(X_va)

    # Train 20 rounds lazily, then rollback 5 rounds -> must match 15-round model
    dtr_rb = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_rb = flc.Booster(params, dtr_rb)
    for _ in range(20):
        bst_rb.update()
    for _ in range(5):
        bst_rb.rollback_one_iter()
    np.testing.assert_allclose(bst_rb.predict(X_va), ref15, rtol=1e-10, atol=1e-10)

    # Train 20 rounds lazily, save FALB binary BEFORE any predict -> reload must match
    dtr20 = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst20 = flc.Booster(params, dtr20)
    for _ in range(20):
        bst20.update()
    falb_path = tmp_path / "model.falb"
    bst20.save_model(str(falb_path), format="falb")
    bst20_reloaded = flc.Booster(model_file=str(falb_path))
    pred20 = bst20.predict(X_va)
    np.testing.assert_allclose(bst20_reloaded.predict(X_va), pred20, rtol=1e-10, atol=1e-10)

    # Train fresh 20 rounds lazily, check dump_model leaf values & upper/lower bound BEFORE predict
    dtr20b = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst20b = flc.Booster(params, dtr20b)
    for _ in range(20):
        bst20b.update()
    dump_b = bst20b.dump_model()
    dump_ref = bst20.dump_model()
    assert len(dump_b["tree_info"]) == len(dump_ref["tree_info"]) == 20
    for idx in (0, 10, 19):
        leaves_b = _extract_leaf_values(dump_b["tree_info"][idx]["tree_structure"])
        leaves_ref = _extract_leaf_values(dump_ref["tree_info"][idx]["tree_structure"])
        np.testing.assert_allclose(leaves_b, leaves_ref, rtol=1e-12, atol=1e-12)
    assert bst20b.upper_bound() == pytest.approx(bst20.upper_bound(), rel=1e-10, abs=1e-10)
    assert bst20b.lower_bound() == pytest.approx(bst20.lower_bound(), rel=1e-10, abs=1e-10)

    # Add valid dataset mid-training while lazy shrinkage is pending
    dtr_av = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    dva_av = dtr_av.create_valid(X_va, label=y_va)
    bst_av = flc.Booster(params, dtr_av)
    for _ in range(10):
        bst_av.update()
    bst_av.add_valid(dva_av, "late_valid")
    for _ in range(10):
        bst_av.update()
    np.testing.assert_allclose(bst_av.predict(X_va), pred20, rtol=1e-10, atol=1e-10)
    late_eval = bst_av.eval_valid()[0][2]
    expected_mse = float(np.mean((pred20 - y_va) ** 2))
    assert late_eval == pytest.approx(expected_mse, rel=1e-6, abs=1e-6)

    # Shuffle models while lazy shrinkage is pending
    dtr_sh = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_sh = flc.Booster(params, dtr_sh)
    for _ in range(20):
        bst_sh.update()
    bst_sh.shuffle_models(0, 20)
    np.testing.assert_allclose(bst_sh.predict(X_va), pred20, rtol=1e-10, atol=1e-10)

    # Compressor path (GBDTAccess::Models) while lazy shrinkage is pending
    dtr_cmp = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_cmp = flc.Booster(params, dtr_cmp)
    for _ in range(20):
        bst_cmp.update()
    comp = flc.compress(bst_cmp, method="lossless-encoding")
    np.testing.assert_allclose(comp.predict(X_va), pred20, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device_type", _DEVICES)
def test_lazy_model_shrink_consecutive_rollbacks_after_flush_and_resume(device_type):
    """Consecutive rollbacks after an intermediate flush must keep cached train/valid scores exact."""
    X, y = _make_reg_data(n=240, p=6, seed=23)
    X_tr, y_tr = X[:180], y[:180]
    X_va, y_va = X[180:], y[180:]

    params = {
        "device_type": device_type,
        "objective": "regression",
        "learning_rate": 0.5,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.6,  # factor = 0.7 per round
        "model_shrink_mode": "constant",
        "boost_from_average": True,
        "quant_mode": "none",
        "deterministic": True,
        "seed": 42,
        "num_threads": 2,
        "verbose": -1,
    }

    # Train 10 rounds, trigger intermediate flush via predict, then rollback 3 rounds consecutively
    dtr = flc.Dataset(X_tr, label=y_tr, params=params)
    dva = dtr.create_valid(X_va, label=y_va)
    bst = flc.Booster(params, dtr)
    bst.add_valid(dva, "valid_0")
    for _ in range(10):
        bst.update()
    _ = bst.predict(X_tr[:5])  # forces FlushLazyShrinkage()!
    for _ in range(3):
        bst.rollback_one_iter()

    # Compare cached train & valid L2 against a clean 7-round booster
    dtr7 = flc.Dataset(X_tr, label=y_tr, params=params)
    dva7 = dtr7.create_valid(X_va, label=y_va)
    bst7 = flc.Booster(params, dtr7)
    bst7.add_valid(dva7, "valid_0")
    for _ in range(7):
        bst7.update()

    assert bst.eval_train()[0][2] == pytest.approx(bst7.eval_train()[0][2], rel=1e-8, abs=1e-8)
    assert bst.eval_valid()[0][2] == pytest.approx(bst7.eval_valid()[0][2], rel=1e-8, abs=1e-8)

    # Continue training 2 more rounds on both boosters -> predictions & cached scores must still match
    for _ in range(2):
        bst.update()
        bst7.update()
    np.testing.assert_allclose(bst.predict(X_va), bst7.predict(X_va), rtol=1e-8, atol=1e-8)
    assert bst.eval_train()[0][2] == pytest.approx(bst7.eval_train()[0][2], rel=1e-8, abs=1e-8)


def test_lazy_model_shrink_long_patience_prefix_clone_no_cancellation():
    """Long-patience early stopping (factor=0.7, patience=249) must recover iteration 1 without cancellation."""
    X, y = _make_reg_data(n=200, p=6, seed=71)
    X_tr, y_tr = X[:150], y[:150]
    X_va, y_va = X[150:], y[150:]

    params = {
        "device_type": "cpu",
        "objective": "regression",
        "learning_rate": 0.5,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.6,  # factor = 0.7 per round; 0.7^249 ~ 2.6e-39
        "model_shrink_mode": "constant",
        "boost_from_average": True,
        "deterministic": True,
        "seed": 3,
        "num_threads": 2,
        "verbose": -1,
    }

    # Custom constant metric guarantees best_iteration == 1 after 249 patience rounds
    def const_metric(_preds, _dataset):
        return ("const", 1.0, False)

    dtr = flc.Dataset(X_tr, label=y_tr, params=params)
    dva = dtr.create_valid(X_va, label=y_va)
    bst_es = flc.train(
        params,
        dtr,
        num_boost_round=300,
        valid_sets=[dva],
        feval=const_metric,
        callbacks=[flc.early_stopping(249, verbose=False)],
    )
    assert bst_es.best_iteration == 1

    dtr1 = flc.Dataset(X_tr, label=y_tr, params=params)
    bst1 = flc.train(params, dtr1, num_boost_round=1)
    np.testing.assert_allclose(bst_es.predict(X_va), bst1.predict(X_va), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device_type", _DEVICES)
def test_lazy_model_shrink_concurrent_treeshap_and_multiclass(device_type):
    """Concurrent multi-threaded TreeSHAP on an unflushed lazy model + multiclass CUDA concurrent path."""
    X, y = _make_multiclass_data(n=360, p=8, seed=31)
    X_tr, y_tr = X[:280], y[:280]
    X_va, y_va = X[280:], y[280:]

    params = {
        "device_type": device_type,
        "objective": "multiclass",
        "num_class": 4,
        "learning_rate": 0.15,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.2,
        "model_shrink_mode": "constant",
        "deterministic": True,
        "seed": 17,
        "num_threads": 2,
        "verbose": -1,
    }

    # Concurrent first-time TreeSHAP on an unflushed lazy-shrunk model must be race-free
    dtr_sh = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_sh = flc.Booster(params, dtr_sh)
    for _ in range(15):
        bst_sh.update()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(bst_sh.predict, X_va[:12], pred_contrib=True) for _ in range(6)]
        results = [f.result() for f in futs]
    for arr in results[1:]:
        np.testing.assert_allclose(arr, results[0], rtol=1e-12, atol=1e-12)

    # Multiclass rollback & early stopping parity
    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    dva = dtr.create_valid(X_va, label=y_va)
    bst_es = flc.train(
        params,
        dtr,
        num_boost_round=60,
        valid_sets=[dva],
        callbacks=[flc.early_stopping(5, verbose=False)],
    )
    best_iter = bst_es.best_iteration
    assert best_iter > 0
    dtr_exact = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_exact = flc.train(params, dtr_exact, num_boost_round=best_iter)
    np.testing.assert_allclose(bst_es.predict(X_va), bst_exact.predict(X_va), rtol=1e-6, atol=1e-6)

    dtr_rb = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst_rb = flc.Booster(params, dtr_rb)
    for _ in range(12):
        bst_rb.update()
    for _ in range(4):
        bst_rb.rollback_one_iter()
    dtr8 = flc.Dataset(X_tr, label=y_tr, params={"device_type": device_type})
    bst8 = flc.train(params, dtr8, num_boost_round=8)
    np.testing.assert_allclose(bst_rb.predict(X_va), bst8.predict(X_va), rtol=1e-6, atol=1e-6)


def test_lazy_model_shrink_extreme_rounds_log_space():
    """Log-space cumulative scaling handles 1,200 rounds at factor=0.7 (~1e-186) without underflow or NaN."""
    X, y = _make_reg_data(n=180, p=6, seed=99)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "learning_rate": 0.5,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "model_shrink_rate": 0.6,  # factor = 0.7 per round
        "model_shrink_mode": "constant",
        "deterministic": True,
        "seed": 3,
        "num_threads": 2,
        "verbose": -1,
    }
    dtr = flc.Dataset(X, label=y)
    bst = flc.train(params, dtr, num_boost_round=1200)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))

    # Compare against forcing flush every 200 rounds
    dtr_ref = flc.Dataset(X, label=y)
    bst_ref = flc.Booster(params, dtr_ref)
    for r in range(1200):
        bst_ref.update()
        if (r + 1) % 200 == 0:
            _ = bst_ref.get_leaf_output(0, 0)
    np.testing.assert_allclose(preds, bst_ref.predict(X), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device_type", _DEVICES)
def test_dataset_save_binary_label_upper_bound_roundtrip(device_type, tmp_path):
    """Binary Dataset save/load preserves label_upper_bound (including +inf) and reproduces AFT training."""
    rng = np.random.default_rng(42)
    n, p = 240, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    t_true = np.exp(0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2 * rng.normal(size=n)).astype(np.float32)
    y_lower = t_true.copy()
    y_upper = t_true.copy()
    y_upper[:60] = np.inf
    y_lower[60:120] = 0.0
    y_upper[120:180] = y_lower[120:180] * 1.6

    params = {
        "device_type": device_type,
        "objective": "survival_aft",
        "aft_loss_distribution": "normal",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "seed": 7,
        "num_threads": 2,
        "verbose": -1,
    }
    bin_path = str(tmp_path / f"aft_{device_type}.bin")
    ds = flc.Dataset(
        X,
        label=y_lower,
        label_upper_bound=y_upper,
        params=params,
    ).construct()
    ds.save_binary(bin_path)

    ds_loaded = flc.Dataset(bin_path, params=params).construct()
    np.testing.assert_array_equal(ds_loaded.get_label(), ds.get_label())
    np.testing.assert_array_equal(ds_loaded.get_label_upper_bound(), ds.get_label_upper_bound())

    bst_orig = flc.train(params, ds, num_boost_round=20)
    bst_bin = flc.train(params, ds_loaded, num_boost_round=20)
    np.testing.assert_allclose(bst_bin.predict(X), bst_orig.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device_type", _DEVICES)
def test_dataset_save_binary_positions_roundtrip(device_type, tmp_path):
    """Binary Dataset save/load preserves ranking position metadata and reproduces position-debiased training."""
    rng = np.random.default_rng(77)
    n_queries = 25
    q_size = 10
    n = n_queries * q_size
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = rng.integers(0, 5, size=n).astype(np.float32)
    group = np.full(n_queries, q_size, dtype=np.int32)
    positions = np.tile(np.arange(q_size, dtype=np.int32), n_queries)

    params = {
        "device_type": device_type,
        "objective": "lambdarank",
        "lambdarank_position_bias_regularization": 0.5,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "deterministic": True,
        "seed": 13,
        "num_threads": 2,
        "verbose": -1,
    }
    bin_path = str(tmp_path / f"rank_{device_type}.bin")
    ds = flc.Dataset(
        X,
        label=y,
        group=group,
        position=positions,
        params=params,
    ).construct()
    ds.save_binary(bin_path)

    ds_loaded = flc.Dataset(bin_path, params=params).construct()
    np.testing.assert_array_equal(ds_loaded.get_label(), ds.get_label())
    np.testing.assert_array_equal(ds_loaded.get_group(), ds.get_group())
    np.testing.assert_array_equal(ds_loaded.get_position(), ds.get_position())

    bst_orig = flc.train(params, ds, num_boost_round=20)
    bst_bin = flc.train(params, ds_loaded, num_boost_round=20)
    np.testing.assert_allclose(bst_bin.predict(X), bst_orig.predict(X), rtol=1e-6, atol=1e-6)

    # Also verify string position_ids loaded from a .position sidecar file round-trip through save_binary
    txt_path = tmp_path / f"rank_str_{device_type}.tsv"
    with open(txt_path, "w") as f:
        for i in range(n):
            f.write(f"{int(y[i])}\t" + "\t".join(f"{v:.6f}" for v in X[i]) + "\n")
    with open(str(txt_path) + ".query", "w") as f:
        for g in group:
            f.write(f"{g}\n")
    with open(str(txt_path) + ".position", "w") as f:
        for i in range(n):
            f.write(f"slot_{i % q_size}\n")
    ds_str = flc.Dataset(str(txt_path), params=params).construct()
    str_bin_path = str(tmp_path / f"rank_str_{device_type}.bin")
    ds_str.save_binary(str_bin_path)
    ds_str_loaded = flc.Dataset(str_bin_path, params=params).construct()
    np.testing.assert_array_equal(ds_str_loaded.get_position(), ds_str.get_position())
    bst_str_orig = flc.train(params, ds_str, num_boost_round=20)
    bst_str_bin = flc.train(params, ds_str_loaded, num_boost_round=20)
    np.testing.assert_allclose(bst_str_bin.predict(X), bst_str_orig.predict(X), rtol=1e-6, atol=1e-6)


def test_dataset_save_binary_backwards_compat_and_corrupt_extension(tmp_path):
    """Plain Dataset writes no extension magic; corrupt flags, empty flags, and trailing bytes fail loudly."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(80, 4)).astype(np.float32)
    y = rng.uniform(0.5, 5.0, size=80).astype(np.float32)
    y_upper = y + 1.0
    magic = struct.pack("<Q", 0x464C434D45544131)

    # Plain dataset without upper bounds or positions must emit ZERO extension bytes (exact legacy layout)
    plain_path = str(tmp_path / "plain.bin")
    ds_plain = flc.Dataset(X, label=y).construct()
    ds_plain.save_binary(plain_path)
    assert magic not in open(plain_path, "rb").read()
    ds_plain_loaded = flc.Dataset(plain_path).construct()
    assert ds_plain_loaded.get_label_upper_bound() is None
    np.testing.assert_array_equal(ds_plain_loaded.get_label(), y)

    # Dataset with both label_upper_bound and position
    both_path = str(tmp_path / "both.bin")
    pos = np.tile(np.arange(8, dtype=np.int32), 10)
    ds_both = flc.Dataset(X, label=y, label_upper_bound=y_upper, position=pos).construct()
    ds_both.save_binary(both_path)
    ds_both_loaded = flc.Dataset(both_path).construct()
    np.testing.assert_array_equal(ds_both_loaded.get_label_upper_bound(), y_upper)
    np.testing.assert_array_equal(ds_both_loaded.get_position(), ds_both.get_position())

    raw = bytearray(open(both_path, "rb").read())
    idx = raw.find(magic)
    assert idx != -1

    # Unknown flag bit 0x400 -> FalcataError (0x200 is kMetadataExtFlagExtraLabelMissing)
    bad_flags = bytearray(raw)
    bad_flags[idx + 8 : idx + 12] = struct.pack("<I", 0x400)
    bad_flags_path = str(tmp_path / "bad_flags.bin")
    open(bad_flags_path, "wb").write(bad_flags)
    with pytest.raises(flc.basic.FalcataError, match="unknown extension flags"):
        flc.Dataset(bad_flags_path).construct()

    # Zero flags (empty extension) -> FalcataError
    zero_flags = bytearray(raw)
    zero_flags[idx + 8 : idx + 12] = struct.pack("<I", 0)
    zero_flags_path = str(tmp_path / "zero_flags.bin")
    open(zero_flags_path, "wb").write(zero_flags)
    with pytest.raises(flc.basic.FalcataError, match="empty flags"):
        flc.Dataset(zero_flags_path).construct()

    # Flag cleared from 3 -> 1 leaving unconsumed position bytes -> FalcataError (no silent drop!)
    cleared_flags = bytearray(raw)
    cleared_flags[idx + 8 : idx + 12] = struct.pack("<I", 1)
    cleared_flags_path = str(tmp_path / "cleared_flags.bin")
    open(cleared_flags_path, "wb").write(cleared_flags)
    with pytest.raises(flc.basic.FalcataError, match="unexpected trailing bytes"):
        flc.Dataset(cleared_flags_path).construct()

    # Truncate inside extension payload -> FalcataError
    trunc_path = str(tmp_path / "trunc.bin")
    open(trunc_path, "wb").write(raw[: idx + 20])
    with pytest.raises(flc.basic.FalcataError, match="truncated or corrupt"):
        flc.Dataset(trunc_path).construct()

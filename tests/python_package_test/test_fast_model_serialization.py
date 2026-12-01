"""Tests for fast text (Tree::ToString / SaveModelToString) and FALB binary model serialization.

Verifies determinism (including num_threads=1 vs multi-threaded byte-for-byte identity),
edge floating-point values (-0.0, +0.0, subnormals, 1e-300, 1e300, +/-inf, nan), and exact
bit-for-bit prediction round-trips across numerical, categorical, multiclass, vector-leaf,
and linear-tree models.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc


def _serialize_hashes_in_subprocess(
    model_path: str, num_threads: int, supports_falb: bool
) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS=str(num_threads))
    code = (
        "import hashlib, json, sys, falcata as flc\n"
        "p, fb = sys.argv[1], sys.argv[2] == '1'\n"
        "b = flc.Booster(model_file=p)\n"
        "out = {'txt': hashlib.sha256(b.model_to_string().encode('utf-8')).hexdigest()}\n"
        "if fb:\n"
        "    for name, kw in [('def', {}), ('raw', {'compress_level': 0}), "
        "('full', {'with_stats': True, 'with_diagnostics': True})]:\n"
        "        out[name] = hashlib.sha256(b.model_to_binary(**kw)).hexdigest()\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, model_path, "1" if supports_falb else "0"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _train_regression(rng):
    x = rng.standard_normal((1000, 12)).astype(np.float32)
    y = (x[:, 0] * 2.0 - x[:, 1] ** 2 + rng.normal(0, 0.2, size=len(x))).astype(
        np.float32
    )
    booster = flc.train(
        {
            "objective": "regression",
            "num_leaves": 31,
            "learning_rate": 0.07,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 7,
        },
        flc.Dataset(x, label=y),
        num_boost_round=40,
    )
    return booster, x


def _train_categorical_binary(rng):
    x = rng.standard_normal((800, 6))
    x[:, 0] = rng.integers(0, 45, size=800)
    x[:, 1] = rng.integers(0, 20, size=800)
    y = ((x[:, 0] % 4 == 0) ^ (x[:, 2] > 0)).astype(np.float32)
    booster = flc.train(
        {
            "objective": "binary",
            "num_leaves": 31,
            "max_cat_to_onehot": 4,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 11,
        },
        flc.Dataset(x, label=y, categorical_feature=[0, 1]),
        num_boost_round=25,
    )
    return booster, x


def _train_multiclass(rng):
    x = rng.standard_normal((900, 10)).astype(np.float32)
    y = rng.integers(0, 6, size=len(x))
    booster = flc.train(
        {
            "objective": "multiclass",
            "num_class": 6,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 13,
        },
        flc.Dataset(x, label=y),
        num_boost_round=20,
    )
    return booster, x


def _train_vector_leaf(rng):
    x = rng.standard_normal((800, 8)).astype(np.float32)
    y = np.column_stack([x[:, 0] + x[:, 1], -x[:, 2], x[:, 3] * 0.5]).astype(np.float32)
    booster = flc.train(
        {
            "objective": "multi_regression",
            "num_class": 3,
            "vector_leaf": True,
            "num_leaves": 15,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 17,
        },
        flc.Dataset(x, label=y),
        num_boost_round=20,
    )
    return booster, x


def _train_linear_tree(rng):
    x = rng.standard_normal((800, 6)).astype(np.float32)
    y = (3.0 * x[:, 0] - 1.5 * x[:, 1] + rng.normal(0, 0.1, size=len(x))).astype(
        np.float32
    )
    booster = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 15,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 2,
            "seed": 19,
        },
        flc.Dataset(x, label=y),
        num_boost_round=15,
    )
    return booster, x


@pytest.mark.parametrize(
    "kind,supports_falb",
    [
        ("regression", True),
        ("categorical", True),
        ("multiclass", True),
        ("vector_leaf", True),
        ("linear", False),
    ],
)
def test_serialization_roundtrip_and_thread_invariance(kind, supports_falb, tmp_path):
    rng = np.random.default_rng(123)
    builders = {
        "regression": _train_regression,
        "categorical": _train_categorical_binary,
        "multiclass": _train_multiclass,
        "vector_leaf": _train_vector_leaf,
        "linear": _train_linear_tree,
    }
    booster, x = builders[kind](rng)
    ref_pred = booster.predict(x)
    ref_raw = booster.predict(x, raw_score=True)

    txt = booster.model_to_string()
    assert booster.model_to_string() == txt

    txt_path = os.fspath(tmp_path / f"{kind}.txt")
    booster.save_model(txt_path)
    with open(txt_path, "rb") as f:
        assert f.read() == txt.encode("utf-8")

    # Save with OMP_NUM_THREADS=1 vs 4 on the loaded booster -> must be 100% byte-identical
    h1 = _serialize_hashes_in_subprocess(txt_path, 1, supports_falb)
    h4 = _serialize_hashes_in_subprocess(txt_path, 4, supports_falb)
    assert h1 == h4

    restored_txt = flc.Booster(model_str=txt)
    np.testing.assert_array_equal(restored_txt.predict(x), ref_pred)
    np.testing.assert_array_equal(restored_txt.predict(x, raw_score=True), ref_raw)
    assert restored_txt.model_to_string() == txt

    if supports_falb:
        for kw in [
            {},
            {"compress_level": 0},
            {"with_stats": True, "with_diagnostics": True},
        ]:
            blob = booster.model_to_binary(**kw)
            assert blob == booster.model_to_binary(**kw)

            restored_bin = flc.Booster(model_bin=blob)
            np.testing.assert_array_equal(restored_bin.predict(x), ref_pred)
            np.testing.assert_array_equal(
                restored_bin.predict(x, raw_score=True), ref_raw
            )


def test_parallel_falb_thresholds_and_packing_thread_invariance(tmp_path):
    """Exercise parallel ThresholdDictionary::Build and tree packing (>= 16384 nodes)."""
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((2500, 16)).astype(np.float32)
    y = (x[:, 0] * 1.3 - x[:, 1] ** 2 + x[:, 2] * x[:, 3]).astype(np.float32)
    # 300 trees x 63 leaves -> ~18,600 internal nodes (> 16384 threshold)
    booster = flc.train(
        {
            "objective": "regression",
            "num_leaves": 63,
            "min_data_in_leaf": 5,
            "learning_rate": 0.05,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 4,
            "seed": 2026,
        },
        flc.Dataset(x, label=y),
        num_boost_round=300,
    )
    ref_raw = booster.predict(x, raw_score=True)
    model_path = os.fspath(tmp_path / "large_parallel.txt")
    booster.save_model(model_path)

    h1 = _serialize_hashes_in_subprocess(model_path, 1, True)
    h4 = _serialize_hashes_in_subprocess(model_path, 4, True)
    assert h1 == h4

    restored = flc.Booster(
        model_bin=booster.model_to_binary(with_stats=True, with_diagnostics=True)
    )
    np.testing.assert_array_equal(restored.predict(x, raw_score=True), ref_raw)


def test_edge_floats_text_and_falb_roundtrip(tmp_path):
    rng = np.random.default_rng(99)
    x = rng.standard_normal((500, 4))
    y = x[:, 0] + x[:, 1]
    booster = flc.train(
        {
            "objective": "regression",
            "num_leaves": 16,
            "learning_rate": 0.1,
            "verbose": -1,
            "device_type": "cpu",
            "num_threads": 1,
            "seed": 99,
        },
        flc.Dataset(x, label=y),
        num_boost_round=5,
    )
    txt = booster.model_to_string()
    t0 = txt.index("Tree=0\n")

    # Force first 8 splits onto feature 0 with -0.0 followed by +0.0 plus extreme values
    sf_i = txt.index("\nsplit_feature=", t0) + 1
    sf_j = txt.index("\n", sf_i)
    sf_vals = txt[sf_i:sf_j].split("=", 1)[1].split(" ")
    for k in range(min(8, len(sf_vals))):
        sf_vals[k] = "0"
    txt = txt[:sf_i] + "split_feature=" + " ".join(sf_vals) + txt[sf_j:]

    th_i = txt.index("\nthreshold=", t0) + 1
    th_j = txt.index("\n", th_i)
    th_vals = txt[th_i:th_j].split("=", 1)[1].split(" ")
    edge_vals = ["-0.0", "0.0", "1e-300", "1e300", "5e-324", "inf", "-inf", "nan"]
    for k, ev in enumerate(edge_vals):
        th_vals[k] = ev
    txt = txt[:th_i] + "threshold=" + " ".join(th_vals) + txt[th_j:]

    ts = txt.index("tree_sizes=")
    txt = txt[:ts] + txt[txt.index("\n", ts) + 1 :]

    edited = flc.Booster(model_str=txt)
    ref_raw = edited.predict(x, raw_score=True)
    ref_leaf = edited.predict(x, pred_leaf=True)

    # Text round-trip
    resaved_txt = edited.model_to_string()
    from_txt = flc.Booster(model_str=resaved_txt)
    np.testing.assert_array_equal(from_txt.predict(x, raw_score=True), ref_raw)
    np.testing.assert_array_equal(from_txt.predict(x, pred_leaf=True), ref_leaf)
    assert from_txt.model_to_string() == resaved_txt

    # FALB round-trip (compressed, raw, and with stats+diagnostics) + thread-invariance
    edge_path = os.fspath(tmp_path / "edge.txt")
    edited.save_model(edge_path)
    assert _serialize_hashes_in_subprocess(
        edge_path, 1, True
    ) == _serialize_hashes_in_subprocess(edge_path, 4, True)
    for kw in [
        {},
        {"compress_level": 0},
        {"with_stats": True, "with_diagnostics": True},
    ]:
        blob = edited.model_to_binary(**kw)
        assert blob == edited.model_to_binary(**kw)
        from_bin = flc.Booster(model_bin=blob)
        np.testing.assert_array_equal(from_bin.predict(x, raw_score=True), ref_raw)
        np.testing.assert_array_equal(from_bin.predict(x, pred_leaf=True), ref_leaf)

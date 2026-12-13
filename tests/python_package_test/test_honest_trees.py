# coding: utf-8
"""Tests for Honest Trees (honest=True) on CPU, CUDA, RF, post-pruning, and Batched Ensembles."""

import multiprocessing as mp
import os
import socket

import numpy as np
import pytest

import falcata as flc

_CUDA_AVAILABLE = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA-only test")


def _make_noisy_binary(n=3000, p=16, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = (
        1.1 * X[:, 0]
        - 0.9 * X[:, 1]
        + 0.7 * X[:, 2] * X[:, 3]
        + 0.6 * np.sin(X[:, 4])
        - 0.5 * (X[:, 5] > 0.3).astype(np.float32)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


def _make_regression(n=2500, p=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + rng.normal(scale=0.6, size=n)).astype(np.float32)
    return X, y


@_skip_if_no_cuda
@pytest.mark.parametrize("fixed_sep", [False, True])
@pytest.mark.parametrize("bagging_fraction", [1.0, 0.8])
def test_honest_cpu_cuda_parity_binary_and_regression(fixed_sep, bagging_fraction):
    X, y = _make_noisy_binary(n=2400, p=12, seed=11)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te = X[1800:]

    base = {
        "objective": "binary",
        "honest": True,
        "honest_ratio_leaf_examples": 0.45,
        "honest_fixed_separation": fixed_sep,
        "honest_seed": 23,
        "num_leaves": 31,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "none",
        "verbose": -1,
        "seed": 42,
    }
    if bagging_fraction < 1.0:
        base["bagging_fraction"] = bagging_fraction
        base["bagging_freq"] = 1

    m_cpu = flc.train(
        {**base, "device_type": "cpu"},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=25,
    )
    m_gpu = flc.train(
        {**base, "device_type": "cuda"},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=25,
    )

    p_cpu = m_cpu.predict(X_te)
    p_gpu = m_gpu.predict(X_te)
    assert np.all(np.isfinite(p_cpu))
    assert np.all(np.isfinite(p_gpu))
    corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
    thresh = 0.99 if bagging_fraction == 1.0 else 0.96
    assert corr > thresh, f"fixed={fixed_sep} bag={bagging_fraction}: CPU/CUDA corr={corr:.5f}"

    if bagging_fraction == 1.0:
        exact_base = {**base, "num_leaves": 8, "cuda_precision": "fp64"}
        e_cpu = flc.train(
            {**exact_base, "device_type": "cpu"},
            flc.Dataset(X_tr, label=y_tr),
            num_boost_round=5,
        )
        e_gpu = flc.train(
            {**exact_base, "device_type": "cuda"},
            flc.Dataset(X_tr, label=y_tr),
            num_boost_round=5,
        )
        np.testing.assert_allclose(e_cpu.predict(X_te), e_gpu.predict(X_te), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_honest_differs_from_greedy_and_reduces_leaf_overfitting(device):
    X, y = _make_noisy_binary(n=3200, p=16, seed=99)
    X_tr, y_tr = X[:1600], y[:1600]
    X_te, y_te = X[1600:], y[1600:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"device_type": device, "min_data_in_leaf": 10}).construct()

    common = {
        "objective": "binary",
        "device_type": device,
        "num_leaves": 63,
        "learning_rate": 0.08,
        "min_data_in_leaf": 10,
        "lambda_l2": 0.1,
        "verbose": -1,
        "seed": 42,
    }
    m_greedy = flc.train({**common, "honest": False}, dtrain, num_boost_round=60)
    m_honest = flc.train(
        {
            **common,
            "honest": True,
            "honest_ratio_leaf_examples": 0.5,
            "honest_seed": 23,
        },
        dtrain,
        num_boost_round=60,
    )

    p_g = np.clip(m_greedy.predict(X_te), 1e-7, 1.0 - 1e-7)
    p_h = np.clip(m_honest.predict(X_te), 1e-7, 1.0 - 1e-7)
    ll_g = float(-np.mean(y_te * np.log(p_g) + (1.0 - y_te) * np.log(1.0 - p_g)))
    ll_h = float(-np.mean(y_te * np.log(p_h) + (1.0 - y_te) * np.log(1.0 - p_h)))
    brier_g = float(np.mean((p_g - y_te) ** 2))
    brier_h = float(np.mean((p_h - y_te) ** 2))

    # Honest trees prevent overconfident leaf probabilities on noisy deep trees.
    assert ll_h < ll_g, f"{device}: honest logloss {ll_h:.4f} did not beat greedy {ll_g:.4f}"
    assert brier_h < brier_g, f"{device}: honest Brier {brier_h:.4f} did not beat greedy {brier_g:.4f}"
    assert float(np.corrcoef(p_g, p_h)[0, 1]) < 0.98


def test_honest_with_categorical_post_prune_and_rf():
    rng = np.random.default_rng(123)
    n = 2000
    X = rng.normal(size=(n, 6)).astype(np.float32)
    cat = rng.integers(0, 8, size=n).astype(np.float32)
    X[:, 0] = cat
    y = (0.7 * (cat >= 4) + 0.9 * X[:, 1] - 0.6 * X[:, 2] + rng.normal(scale=0.5, size=n) > 0.3).astype(np.float32)

    for dev in ["cpu", "cuda"] if _CUDA_AVAILABLE else ["cpu"]:
        dtrain = flc.Dataset(
            X,
            label=y,
            categorical_feature=[0],
            params={"device_type": dev, "min_data_in_leaf": 10},
        ).construct()
        m_gbdt = flc.train(
            {
                "objective": "binary",
                "device_type": dev,
                "honest": True,
                "honest_ratio_leaf_examples": 0.4,
                "post_prune_gamma": 0.5,
                "path_smooth": 5.0,
                "num_leaves": 31,
                "learning_rate": 0.1,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=15,
        )
        p = m_gbdt.predict(X)
        assert np.all(np.isfinite(p))
        assert float(np.mean((p >= 0.5) == y)) > 0.72

        m_rf = flc.train(
            {
                "objective": "binary",
                "boosting_type": "rf",
                "device_type": dev,
                "honest": True,
                "honest_ratio_leaf_examples": 0.5,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "num_leaves": 31,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=15,
        )
        p_rf = m_rf.predict(X)
        assert np.all(np.isfinite(p_rf))
        assert float(np.mean((p_rf >= 0.5) == y)) > 0.70


@_skip_if_no_cuda
def test_honest_in_heterogeneous_batched_ensemble_and_standalone_parity():
    X, y = _make_regression(n=2400, p=10, seed=55)
    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]
    dtrain = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "min_data_in_leaf": 15}).construct()

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.08,
        "min_data_in_leaf": 15,
        "lambda_l2": 1.0,
        "quant_mode": "fixedpoint",
        "verbose": -1,
    }
    ens = flc.Ensemble(
        params=base,
        members=flc.Bags(k=4, rows=flc.Subsample(0.85), base_seed=31),
        overrides={
            "honest": [False, True, False, True],
            "honest_seed": [23, 23, 29, 29],
        },
    )
    ens.fit(dtrain, num_boost_round=35)
    assert len(ens.boosters_) == 4

    p0 = ens.boosters_[0].predict(X_te)
    p1 = ens.boosters_[1].predict(X_te)
    p_ens = ens.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    assert float(np.corrcoef(p0, p1)[0, 1]) < 0.99
    rmse_ens = float(np.sqrt(np.mean((p_ens - y_te) ** 2)))
    rmse_0 = float(np.sqrt(np.mean((p0 - y_te) ** 2)))
    assert rmse_ens <= rmse_0 + 0.05


def test_honest_validation_errors():
    X, y = _make_regression(n=200, p=6, seed=1)
    with pytest.raises(flc.basic.FalcataError, match="honest_ratio_leaf_examples"):
        flc.train(
            {"honest": True, "honest_ratio_leaf_examples": 0.0, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="honest_ratio_leaf_examples"):
        flc.train(
            {"honest": True, "honest_ratio_leaf_examples": 1.0, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="linear_tree"):
        flc.train(
            {"honest": True, "linear_tree": True, "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )
    with pytest.raises(flc.basic.FalcataError, match="monotone_constraints"):
        flc.train(
            {"honest": True, "monotone_constraints": [1, 0, 0, 0, 0, 0], "verbose": -1},
            flc.Dataset(X, label=y),
            num_boost_round=1,
        )


@_skip_if_no_cuda
def test_honest_path_smooth_cpu_cuda_parity_and_count_formula():
    rng = np.random.default_rng(77)
    n = 1200
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.float32)

    common = {
        "objective": "binary",
        "honest": True,
        "honest_ratio_leaf_examples": 0.4,
        "honest_seed": 19,
        "num_leaves": 4,
        "min_data_in_leaf": 15,
        "lambda_l2": 2.0,
        "max_delta_step": 0.7,
        "path_smooth": 15.0,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_gpu = flc.train(
        {**common, "device_type": "cuda"},
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), rtol=1e-6, atol=1e-6)
    # Also verify path_smooth meaningfully blends toward parent output (differs from path_smooth=0).
    b_unsmoothed = flc.train(
        {**common, "device_type": "cpu", "path_smooth": 0.0}, flc.Dataset(X, label=y), num_boost_round=6
    )
    assert not np.allclose(b_cpu.predict(X), b_unsmoothed.predict(X))


@_skip_if_no_cuda
def test_honest_cuda_regression_l1_renews_from_estimation_partition():
    rng = np.random.default_rng(202)
    n = 1500
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.5, size=n)).astype(np.float32)

    common = {
        "objective": "regression_l1",
        "honest": True,
        "honest_ratio_leaf_examples": 0.5,
        "honest_seed": 31,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.15,
        "quant_mode": "none",
        "verbose": -1,
    }
    b_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=6)
    b_gpu = flc.train(
        {**common, "device_type": "cuda", "gpu_use_dp": True},
        flc.Dataset(X, label=y),
        num_boost_round=6,
    )
    # Exact parity proves CUDA RenewTreeOutput uses the estimation partition (matching CPU)
    # rather than overwriting honest leaves with structure-partition medians.
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), rtol=1e-5, atol=1e-5)


def _free_ports(n):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _honest_parallel_worker(rank, ports, tree_learner, X_local, y_local, X_eval, base_params, queue):
    try:
        params = {
            **base_params,
            "tree_learner": tree_learner,
            "num_machines": 2,
            "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
            "local_listen_port": ports[rank],
            "pre_partition": True,
        }
        booster = flc.train(params, flc.Dataset(X_local, label=y_local, params=params), num_boost_round=6)
        queue.put((rank, None, booster.predict(X_eval)))
    except Exception as exc:  # pragma: no cover - surfaced in parent
        queue.put((rank, repr(exc), None))


@pytest.mark.parametrize("tree_learner", ["data", "voting"])
def test_honest_data_and_voting_parallel_agreement_and_coordinated_fallback(tree_learner):
    """Data/voting parallel workers must agree on honest estimation sums and fall back collectively."""
    rng = np.random.default_rng(702)
    X = rng.integers(0, 8, size=(400, 6)).astype(np.float32)
    y = (1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.2, size=400)).astype(np.float32)

    # Case 1: Balanced split where both workers have non-empty structure & estimation partitions.
    base_balanced = {
        "device_type": "cpu",
        "objective": "regression",
        "honest": True,
        "honest_ratio_leaf_examples": 0.45,
        "honest_seed": 23,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "lambda_l1": 0.5,
        "lambda_l2": 5.0,
        "path_smooth": 10.0,
        "learning_rate": 0.1,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }
    # Case 2: Rank 0 has only 3 rows with honest_ratio_leaf_examples=0.05 (empty est partition)
    # while rank 1 has 397 rows (both partitions non-empty) -> collective fallback must not hang.
    base_fallback = {
        **base_balanced,
        "honest_ratio_leaf_examples": 0.05,
        "honest_seed": 7,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
    }
    for splits, base in [
        ([(X[::2], y[::2]), (X[1::2], y[1::2])], base_balanced),
        ([(X[:3], y[:3]), (X[3:], y[3:])], base_fallback),
    ]:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        ports = _free_ports(2)
        procs = [
            ctx.Process(
                target=_honest_parallel_worker,
                args=(r, ports, tree_learner, splits[r][0], splits[r][1], X, base, queue),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        try:
            raw = [queue.get(timeout=30) for _ in procs]
        finally:
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
        for p in procs:
            assert p.exitcode == 0
        results = {}
        for rank, err, pred in raw:
            assert err is None, f"rank {rank} failed: {err}"
            results[rank] = pred
        assert np.all(np.isfinite(results[0]))
        np.testing.assert_allclose(results[0], results[1], rtol=1e-12, atol=1e-12)


@_skip_if_no_cuda
def test_honest_concurrent_rf_multiclass_and_ensemble_advance_counter():
    """Batched RF, concurrent multiclass, and batched Ensemble must advance TreeCounters::honest per tree."""
    rng = np.random.default_rng(818)
    n = 1200
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y_reg = (1.5 * X[:, 0] - 1.0 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(scale=0.4, size=n)).astype(np.float32)
    y_bin = (y_reg > 0.0).astype(np.float32)
    y_mc = np.digitize(y_reg, [-0.5, 0.5]).astype(np.float32)

    # 1. Batched RF vs sequential (forest_batched:off) with honest_fixed_separation=False.
    base_rf = {
        "device_type": "cuda",
        "boosting_type": "rf",
        "objective": "binary",
        "honest": True,
        "honest_fixed_separation": False,
        "honest_ratio_leaf_examples": 0.45,
        "honest_seed": 17,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "quant_mode": "none",
        "deterministic": True,
        "verbose": -1,
    }
    p_rf_batched = flc.train(base_rf, flc.Dataset(X, label=y_bin), num_boost_round=8).predict(X)
    p_rf_seq = flc.train(
        {**base_rf, "cuda_plan": "auto,forest_batched:off"}, flc.Dataset(X, label=y_bin), num_boost_round=8
    ).predict(X)
    p_rf_fixed = flc.train(
        {**base_rf, "honest_fixed_separation": True}, flc.Dataset(X, label=y_bin), num_boost_round=8
    ).predict(X)
    np.testing.assert_allclose(p_rf_batched, p_rf_seq, rtol=1e-6, atol=1e-6)
    assert not np.allclose(p_rf_batched, p_rf_fixed, atol=1e-4)

    # 2. Concurrent multiclass vs sequential (multiclass_concurrent:off) with honest_fixed_separation=False.
    base_mc = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 3,
        "honest": True,
        "honest_fixed_separation": False,
        "honest_ratio_leaf_examples": 0.45,
        "honest_seed": 29,
        "num_leaves": 8,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "verbose": -1,
    }
    p_mc_conc = flc.train(base_mc, flc.Dataset(X, label=y_mc), num_boost_round=5).predict(X)
    p_mc_seq = flc.train(
        {**base_mc, "cuda_plan": "auto,multiclass_concurrent:off"}, flc.Dataset(X, label=y_mc), num_boost_round=5
    ).predict(X)
    p_mc_fixed = flc.train(
        {**base_mc, "honest_fixed_separation": True}, flc.Dataset(X, label=y_mc), num_boost_round=5
    ).predict(X)
    np.testing.assert_allclose(p_mc_conc, p_mc_seq, rtol=1e-6, atol=1e-6)
    assert not np.allclose(p_mc_conc, p_mc_fixed, atol=1e-4)

    # 3. Batched Ensemble member vs standalone booster with honest_fixed_separation=False.
    base_ens = {
        "device_type": "cuda",
        "objective": "regression",
        "honest": True,
        "honest_fixed_separation": False,
        "honest_ratio_leaf_examples": 0.45,
        "honest_seed": 41,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "verbose": -1,
    }
    dtrain = flc.Dataset(X, label=y_reg, params={"device_type": "cuda", "min_data_in_leaf": 10}).construct()
    ens = flc.Ensemble(params=base_ens, members=flc.Bags(k=2))
    ens.fit(dtrain, num_boost_round=6)
    p_standalone = flc.train(base_ens, dtrain, num_boost_round=6).predict(X)
    p_fixed = flc.train({**base_ens, "honest_fixed_separation": True}, dtrain, num_boost_round=6).predict(X)
    np.testing.assert_allclose(ens.boosters_[0].predict(X), p_standalone, rtol=1e-6, atol=1e-6)
    assert not np.allclose(ens.boosters_[0].predict(X), p_fixed, atol=1e-4)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_honest_l1_empty_estimation_leaf_renews_from_ancestor(device):
    # Regression test for PR #846 review: with honest=true + regression_l1, any leaf receiving
    # zero estimation rows must renew its output from the nearest ancestor with estimation rows
    # (on the ~1000 residual scale), rather than retaining the Newton fallback (~1.0).
    rng = np.random.default_rng(77)
    n = 400
    X = rng.uniform(0.0, 1.0, size=(n, 4)).astype(np.float32)
    # Residuals are strictly +1000 (where mask is True) or -3000 (where mask is False),
    # so EVERY possible median of any nonempty subset of estimation rows has |median| >= 1000
    # (+1000, -3000, or their exact midpoint -1000), whereas a Newton fallback has |v| <= 1.0.
    # With >= 30 leaves and ~20 estimation rows (pigeonhole guarantees >= 10 empty estimation leaves),
    # every leaf output must satisfy |leaf_value| >= 500.0.
    mask = (X[:, 0] > 0.5) ^ (X[:, 1] > 0.5) ^ (X[:, 2] > 0.5) ^ (X[:, 3] > 0.5)
    y = np.where(mask, 3000.0, -1000.0).astype(np.float32)
    init_score = np.full(n, 2000.0, dtype=np.float64)
    bst = flc.train(
        {
            "device_type": device,
            "objective": "regression_l1",
            "boost_from_average": False,
            "honest": True,
            "honest_ratio_leaf_examples": 0.05,
            "honest_fixed_separation": True,
            "honest_seed": 7,
            "num_leaves": 48,
            "min_data_in_leaf": 2,
            "learning_rate": 1.0,
            "verbose": -1,
        },
        flc.Dataset(X, label=y, init_score=init_score),
        num_boost_round=1,
    )
    dump = bst.dump_model()
    leaves = []

    def _collect(node):
        if "leaf_value" in node:
            leaves.append(float(node["leaf_value"]))
        else:
            _collect(node["left_child"])
            _collect(node["right_child"])

    _collect(dump["tree_info"][0]["tree_structure"])
    assert len(leaves) >= 30, f"Expected >= 30 leaves to guarantee empty estimation leaves, got {len(leaves)}"
    min_abs_leaf = min(abs(v) for v in leaves)
    assert min_abs_leaf > 500.0, f"Empty estimation leaf kept Newton fallback scale: min|leaf|={min_abs_leaf}"
    preds = bst.predict(X)
    assert np.all(np.abs(preds) > 500.0)


@pytest.mark.parametrize("objective", ["regression_l1", "quantile"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)],
)
def test_honest_high_est_ratio_ancestor_renewal_no_oob(objective, device):
    # Regression test for PR #846 review: with honest_ratio_leaf_examples=0.8 and deep leaves,
    # DFS-ordered contiguous subtree ranges allow RenewTreeOutputCUDA to renew empty leaves
    # from ancestors without exceeding num_data_ scratch buffers.
    rng = np.random.default_rng(313)
    n = 300
    X = rng.uniform(0.0, 1.0, size=(n, 5)).astype(np.float32)
    mask = (X[:, 0] > 0.5) ^ (X[:, 1] > 0.5) ^ (X[:, 2] > 0.5)
    y = np.where(mask, 3000.0, -1000.0).astype(np.float32)
    init_score = np.full(n, 2000.0, dtype=np.float64)
    params = {
        "device_type": device,
        "objective": objective,
        "boost_from_average": False,
        "honest": True,
        "honest_ratio_leaf_examples": 0.8,
        "honest_fixed_separation": True,
        "honest_seed": 19,
        "num_leaves": 48,
        "min_data_in_leaf": 1,
        "learning_rate": 1.0,
        "verbose": -1,
    }
    if objective == "quantile":
        params["alpha"] = 0.5
    bst = flc.train(params, flc.Dataset(X, label=y, init_score=init_score), num_boost_round=2)
    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))
    assert np.all(np.abs(preds) > 500.0)


def test_honest_cpu_subset_bagging_fixed_separation():
    # Exercises SerialTreeLearner's subset-bagging path (bagging_fraction <= 0.5, bagging_freq >= 1)
    # where train_data_ != full_train_data_ and global row IDs come from share_state_->bagging_use_indices.
    rng = np.random.default_rng(109)
    n = 600
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.3, size=n)).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": "regression",
        "honest": True,
        "honest_fixed_separation": True,
        "honest_ratio_leaf_examples": 0.4,
        "honest_seed": 17,
        "bagging_fraction": 0.4,
        "bagging_freq": 1,
        "bagging_seed": 31,
        "num_leaves": 12,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    p1 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=10).predict(X)
    p2 = flc.train(params, flc.Dataset(X, label=y), num_boost_round=10).predict(X)
    assert np.all(np.isfinite(p1))
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)
    rmse = float(np.sqrt(np.mean((p1 - y) ** 2)))
    assert rmse < float(np.std(y)) * 0.85


@_skip_if_no_cuda
def test_honest_cuda_dart_parity_with_cpu():
    # CUDA DART caches per-tree training leaf IDs; with honest=True, estimation rows are not in
    # cuda_data_partition_'s structure-only leaf map so CUDATrainingLeafMap() must return nullptr
    # and route all rows through the tree instead of corrupting estimation-row DART scores.
    rng = np.random.default_rng(4242)
    n = 800
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] + rng.normal(scale=0.3, size=n)).astype(np.float32)
    common = {
        "boosting_type": "dart",
        "objective": "regression",
        "honest": True,
        "honest_fixed_separation": True,
        "honest_ratio_leaf_examples": 0.5,
        "honest_seed": 23,
        "drop_rate": 0.5,
        "drop_seed": 17,
        "num_leaves": 12,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": "none",
        "deterministic": True,
        "verbose": -1,
    }
    p_cpu = flc.train({**common, "device_type": "cpu"}, flc.Dataset(X, label=y), num_boost_round=10).predict(X)
    p_gpu = flc.train(
        {**common, "device_type": "cuda", "gpu_use_dp": True}, flc.Dataset(X, label=y), num_boost_round=10
    ).predict(X)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-6, atol=1e-6)

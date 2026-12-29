# coding: utf-8
"""Tests for automatic rare-class binary fixedpoint defaults (CPU and CUDA)."""

import multiprocessing as mp
import os
import socket

import numpy as np
import pytest

import falcata as flc

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")


def _logloss(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(pred, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))


def _model_trees(booster: flc.Booster) -> str:
    return booster.model_to_string().split("parameters:")[0]


def _make_rare_binary(seed: int, pos_fraction: float, n_train: int = 9600, n_test: int = 20000):
    rng = np.random.default_rng(seed)
    m = 10
    X_tr = rng.standard_normal((n_train, m)).astype(np.float32)
    X_te = rng.standard_normal((n_test, m)).astype(np.float32)
    w = rng.standard_normal(m)
    s_tr = X_tr.astype(np.float64) @ w
    s_te = X_te.astype(np.float64) @ w
    thr = float(np.quantile(s_tr, 1.0 - pos_fraction))
    y_tr = (s_tr > thr).astype(np.float32)
    y_te = (s_te > thr).astype(np.float32)
    return X_tr, y_tr, X_te, y_te


def _train_model(X, y, params, rounds=25, weight=None):
    ds = flc.Dataset(X, label=y, weight=weight, params=params).construct()
    return flc.train(params, ds, num_boost_round=rounds)


def _base_params(device: str):
    return {
        "device_type": device,
        "objective": "binary",
        "num_leaves": 127,
        "max_depth": 8,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "num_threads": 2,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
        "cuda_plan": "auto",
    }


def _max_abs_tree_leaf(booster: flc.Booster, skip_tree0: bool = True, start_tree: int | None = None) -> float:
    trees = booster.dump_model()["tree_info"]
    if start_tree is not None:
        trees = trees[start_tree:]
    elif skip_tree0:
        trees = trees[1:]
    worst = 0.0
    for tree in trees:
        stack = [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_value" in node:
                val = abs(float(node["leaf_value"]))
                if not np.isfinite(val):
                    return float("inf")
                worst = max(worst, val)
            else:
                stack.append(node["left_child"])
                stack.append(node["right_child"])
    return worst


def _check_rare_1in100_quality(device: str):
    X_tr, y_tr, X_te, y_te = _make_rare_binary(seed=240, pos_fraction=0.01)
    # Use shipped defaults without passing max_delta_step by hand.
    base = _base_params(device)

    m_full = _train_model(X_tr, y_tr, {**base, "quant_mode": "none"})
    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"})
    m_arm6 = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
    )
    m_old = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:on",
        },
    )

    # Auto default must be bit-identical to explicit arm 6 + auto step cap on 1-in-100 binary data.
    assert _model_trees(m_auto) == _model_trees(m_arm6)
    assert _max_abs_tree_leaf(m_auto) <= 1.0 + 1e-9

    ll_full = _logloss(m_full.predict(X_te), y_te)
    ll_auto = _logloss(m_auto.predict(X_te), y_te)
    ll_old = _logloss(m_old.predict(X_te), y_te)

    assert ll_auto <= ll_full * 1.05, f"{device}: ll_auto={ll_auto:.5f} vs ll_full={ll_full:.5f}"
    # Sanity check that the fixture actually reproduces the old failure mode.
    assert ll_old > ll_full * 1.20, f"{device}: ll_old={ll_old:.5f} did not degrade vs ll_full={ll_full:.5f}"


def test_rare_binary_1in100_fixedpoint_cpu():
    _check_rare_1in100_quality("cpu")


@_REQUIRES_CUDA
def test_rare_binary_1in100_fixedpoint_cuda():
    _check_rare_1in100_quality("cuda")


def _check_threshold_and_weights(device: str):
    rng = np.random.default_rng(123)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0])
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4}

    def _run(y, weight=None):
        m_auto = _train_model(X, y, {**base, "quant_mode": "fixedpoint"}, rounds=10, weight=weight)
        m_arm6 = _train_model(
            X,
            y,
            {
                **base,
                "quant_mode": "fixedpoint",
                "quant_bins": 256,
                "quant_train_renew_leaf": True,
                "cuda_plan": "auto,robust_scale:off",
                "max_delta_step": 10.0,
            },
            rounds=10,
            weight=weight,
        )
        m_old = _train_model(
            X,
            y,
            {
                **base,
                "quant_mode": "fixedpoint",
                "quant_bins": 64,
                "quant_train_renew_leaf": False,
                "cuda_plan": "auto,robust_scale:on",
            },
            rounds=10,
            weight=weight,
        )
        return _model_trees(m_auto), _model_trees(m_arm6), _model_trees(m_old)

    # Exact 10% positive (100 / 1000) -> triggers rare-class policy.
    y_10 = np.zeros(n, dtype=np.float32)
    y_10[order[-100:]] = 1.0
    t_auto, t_arm6, t_old = _run(y_10)
    assert t_auto == t_arm6
    assert t_auto != t_old

    # Just above 10% positive (101 / 1000) -> keeps previous default.
    y_101 = np.zeros(n, dtype=np.float32)
    y_101[order[-101:]] = 1.0
    t_auto, t_arm6, t_old = _run(y_101)
    assert t_auto == t_old
    assert t_auto != t_arm6

    # Balanced overall (500 / 1000 positive), but zero-weight rows leave 50 / 550 (<10%)
    # positive among rows with weight > 0 -> triggers rare-class policy.
    y_bal = np.zeros(n, dtype=np.float32)
    y_bal[order[-500:]] = 1.0
    w_zero = np.ones(n, dtype=np.float32)
    w_zero[order[-500:-50]] = 0.0
    t_auto, t_arm6, t_old = _run(y_bal, weight=w_zero)
    assert t_auto == t_arm6
    assert t_auto != t_old


def test_rare_binary_threshold_and_zero_weight_rows_cpu():
    _check_threshold_and_weights("cpu")


@_REQUIRES_CUDA
def test_rare_binary_threshold_and_zero_weight_rows_cuda():
    _check_threshold_and_weights("cuda")


def _check_explicit_overrides(device: str):
    X_tr, y_tr, _, _ = _make_rare_binary(seed=241, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params(device), "num_leaves": 31, "max_depth": 5}

    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"}, rounds=10)
    t_auto = _model_trees(m_auto)

    # Explicit quant_bins=64 must win (robust_scale stays auto-off, renew_leaf stays auto-on).
    m_ov_bins = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "quant_bins": 64}, rounds=10)
    m_ex_bins = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        rounds=10,
    )
    assert _model_trees(m_ov_bins) == _model_trees(m_ex_bins)
    assert _model_trees(m_ov_bins) != t_auto

    # Explicit robust_scale:on must win (quant_bins stays auto-256, renew_leaf stays auto-on).
    m_ov_rs = _train_model(
        X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "cuda_plan": "auto,robust_scale:on"}, rounds=10
    )
    m_ex_rs = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:on",
            "max_delta_step": 10.0,
        },
        rounds=10,
    )
    assert _model_trees(m_ov_rs) == _model_trees(m_ex_rs)

    # Explicit quant_train_renew_leaf=False must win (quant_bins stays auto-256, robust_scale stays auto-off).
    m_ov_rl = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint", "quant_train_renew_leaf": False}, rounds=10)
    m_ex_rl = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        rounds=10,
    )
    assert _model_trees(m_ov_rl) == _model_trees(m_ex_rl)
    assert _model_trees(m_ov_rl) != t_auto


def test_rare_binary_explicit_overrides_cpu():
    _check_explicit_overrides("cpu")


@_REQUIRES_CUDA
def test_rare_binary_explicit_overrides_cuda():
    _check_explicit_overrides("cuda")


def test_rare_binary_stochastic_and_balanced_unchanged_cpu():
    X_tr, y_tr, _, _ = _make_rare_binary(seed=242, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params("cpu"), "num_leaves": 31, "max_depth": 5}
    m_stoch_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "stochastic"}, rounds=10)
    m_stoch_exp = _train_model(
        X_tr,
        y_tr,
        {**base, "quant_mode": "stochastic", "quant_bins": 4, "quant_train_renew_leaf": False},
        rounds=10,
    )
    assert _model_trees(m_stoch_auto) == _model_trees(m_stoch_exp)


@_REQUIRES_CUDA
def test_rare_binary_deterministic_cuda_matches_arm6():
    X_tr, y_tr, _, _ = _make_rare_binary(seed=243, pos_fraction=0.01, n_train=4000, n_test=100)
    base = {**_base_params("cuda"), "num_leaves": 63, "max_depth": 6, "deterministic": True}
    m_auto = _train_model(X_tr, y_tr, base, rounds=15)
    m_arm6 = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        rounds=15,
    )
    assert _model_trees(m_auto) == _model_trees(m_arm6)


def _free_ports(n: int):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _dp_split_worker(rank: int, ports, X_all, y_all, extra_params, queue):
    n_half = len(y_all) // 2
    sl = slice(0, n_half) if rank == 0 else slice(n_half, len(y_all))
    params = {
        "device_type": "cpu",
        "objective": "binary",
        "tree_learner": "data",
        "num_machines": 2,
        "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
        "local_listen_port": ports[rank],
        "pre_partition": True,
        "quant_mode": "fixedpoint",
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "num_threads": 1,
        "force_row_wise": True,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
        **extra_params,
    }
    ds = flc.Dataset(X_all[sl], label=y_all[sl], params=params).construct()
    booster = flc.train(params, ds, num_boost_round=8)
    queue.put((rank, _model_trees(booster)))


def test_rare_binary_data_parallel_two_workers_disabled():
    """Distributed CPU workers with asymmetric local shards (5% vs 20%) must not hang or disagree."""
    rng = np.random.default_rng(77)
    n_half = 1000
    m = 6
    X = rng.integers(0, 8, size=(2 * n_half, m)).astype(np.float32)
    y = np.zeros(2 * n_half, dtype=np.float32)
    # Worker 0: 50 / 1000 positives (5%, locally rare).
    o0 = np.argsort(X[:n_half, 0] + 0.5 * X[:n_half, 1])
    y[o0[-50:]] = 1.0
    # Worker 1: 200 / 1000 positives (20%, locally balanced).
    o1 = np.argsort(X[n_half:, 0] + 0.5 * X[n_half:, 1])
    y[n_half + o1[-200:]] = 1.0

    def _run_pair(extra):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        ports = _free_ports(2)
        procs = [ctx.Process(target=_dp_split_worker, args=(r, ports, X, y, extra, queue)) for r in (0, 1)]
        for p in procs:
            p.start()
        results = {}
        for _ in procs:
            rank, trees = queue.get(timeout=30)
            results[rank] = trees
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0
        assert results[0] == results[1]
        return results[0]

    auto_trees = _run_pair({})
    old_trees = _run_pair(
        {
            "quant_bins": 64,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:on",
        }
    )
    assert auto_trees == old_trees


def _check_partial_reset_preserves_auto(device: str):
    """Changing only learning_rate via reset_parameter must keep auto quant_bins=256 and renew_leaf=True."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=244, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params(device), "num_leaves": 31, "max_depth": 5}

    def _train_with_lr_schedule(extra_params, reset_params):
        p = {**base, **extra_params}
        ds = flc.Dataset(X_tr, label=y_tr, params=p).construct()
        b = flc.Booster(p, ds)
        b.update()
        b.reset_parameter(reset_params)
        for _ in range(9):
            b.update()
        return _model_trees(b)

    t_auto = _train_with_lr_schedule({"quant_mode": "fixedpoint"}, {"learning_rate": 0.05})
    t_arm6 = _train_with_lr_schedule(
        {
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        {"learning_rate": 0.05, "max_delta_step": 20.0},
    )
    t_b64 = _train_with_lr_schedule(
        {
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        {"learning_rate": 0.05, "max_delta_step": 20.0},
    )
    assert t_auto == t_arm6
    assert t_auto != t_b64


def test_rare_binary_partial_reset_preserves_auto_cpu():
    _check_partial_reset_preserves_auto("cpu")


@_REQUIRES_CUDA
def test_rare_binary_partial_reset_preserves_auto_cuda():
    _check_partial_reset_preserves_auto("cuda")


def _check_reset_explicit_renew_leaf_false(device: str):
    """Explicitly passing quant_train_renew_leaf=False during training must turn off auto renewal."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=245, pos_fraction=0.02, n_train=2000, n_test=100)
    base = {**_base_params(device), "num_leaves": 31, "max_depth": 5}

    def _train_step(extra_params, reset_params):
        p = {**base, **extra_params}
        ds = flc.Dataset(X_tr, label=y_tr, params=p).construct()
        b = flc.Booster(p, ds)
        b.update()
        b.reset_parameter(reset_params)
        for _ in range(9):
            b.update()
        return _model_trees(b)

    t_auto_to_off = _train_step({"quant_mode": "fixedpoint"}, {"quant_train_renew_leaf": False})
    t_exp_to_off = _train_step(
        {
            "quant_mode": "fixedpoint",
            "quant_bins": 256,
            "quant_train_renew_leaf": True,
            "cuda_plan": "auto,robust_scale:off",
            "max_delta_step": 10.0,
        },
        {"quant_train_renew_leaf": False},
    )
    t_auto_stay_on = _train_step({"quant_mode": "fixedpoint"}, {"learning_rate": 0.1})
    assert t_auto_to_off == t_exp_to_off
    assert t_auto_to_off != t_auto_stay_on


def test_rare_binary_reset_explicit_renew_leaf_false_cpu():
    _check_reset_explicit_renew_leaf_false("cpu")


@_REQUIRES_CUDA
def test_rare_binary_reset_explicit_renew_leaf_false_cuda():
    _check_reset_explicit_renew_leaf_false("cuda")


def _check_set_label_transitions(device: str):
    """Replacing labels on the same Dataset (200 -> 50 -> 200 positives) must refresh the policy."""
    rng = np.random.default_rng(310)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0] + 0.3 * X[:, 1])
    y200 = np.zeros(n, dtype=np.float32)
    y200[order[-200:]] = 1.0
    y50 = np.zeros(n, dtype=np.float32)
    y50[order[-50:]] = 1.0
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4}
    arm6 = {
        "quant_mode": "fixedpoint",
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "max_delta_step": 10.0,
    }
    old = {
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "quant_train_renew_leaf": False,
        "max_delta_step": 0.0,
    }

    def _run_sequence(step_params, init_plan="auto"):
        p0 = {**base, "cuda_plan": init_plan, **step_params[0]}
        ds = flc.Dataset(X, label=y200, params=p0).construct()
        b = flc.Booster(p0, ds)
        b.update()
        ds.set_label(y50)
        if step_params[1] is not None:
            b.reset_parameter(step_params[1])
        b.update()
        b.update()
        ds.set_label(y200)
        if step_params[2] is not None:
            b.reset_parameter(step_params[2])
        b.update()
        b.update()
        return _model_trees(b)

    t_auto = _run_sequence(({"quant_mode": "fixedpoint"}, None, None), init_plan="auto")
    # Pass robust_scale:off at init for the explicit reference (cuda_plan is resolved at Init, not ResetConfig);
    # on the 20% balanced rounds robust_scale does not fire.
    t_expected = _run_sequence((old, arm6, old), init_plan="auto,robust_scale:off")
    t_stuck_old = _run_sequence((old, old, old), init_plan="auto,robust_scale:on")
    t_stuck_arm6_at_end = _run_sequence((old, arm6, arm6), init_plan="auto,robust_scale:off")
    assert t_auto == t_expected
    assert t_auto != t_stuck_old
    assert t_auto != t_stuck_arm6_at_end


def test_rare_binary_set_label_transitions_cpu():
    _check_set_label_transitions("cpu")


@_REQUIRES_CUDA
def test_rare_binary_set_label_transitions_cuda():
    _check_set_label_transitions("cuda")


def _check_set_weight_zero_transitions(device: str):
    """Zeroing weights on the same Dataset so minority drops to <=10% must refresh the policy."""
    rng = np.random.default_rng(311)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0] + 0.3 * X[:, 1])
    y = np.zeros(n, dtype=np.float32)
    y[order[-200:]] = 1.0
    w_zero = np.ones(n, dtype=np.float32)
    w_zero[order[-200:-50]] = 0.0  # leaves 50 / 850 (5.9%) positive among positive-weight rows
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4}
    arm6 = {
        "quant_mode": "fixedpoint",
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "max_delta_step": 10.0,
    }
    old = {
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "quant_train_renew_leaf": False,
        "max_delta_step": 0.0,
    }

    def _run(p_start, p_after, init_plan="auto"):
        p0 = {**base, "cuda_plan": init_plan, **p_start}
        ds = flc.Dataset(X, label=y, params=p0).construct()
        b = flc.Booster(p0, ds)
        b.update()
        ds.set_weight(w_zero)
        if p_after is not None:
            b.reset_parameter(p_after)
        for _ in range(4):
            b.update()
        return _model_trees(b)

    t_auto = _run({"quant_mode": "fixedpoint"}, None, init_plan="auto")
    t_expected = _run(old, arm6, init_plan="auto,robust_scale:off")
    t_stuck_old = _run(old, old, init_plan="auto,robust_scale:on")
    assert t_auto == t_expected
    assert t_auto != t_stuck_old


def test_rare_binary_set_weight_zero_transitions_cpu():
    _check_set_weight_zero_transitions("cpu")


@_REQUIRES_CUDA
def test_rare_binary_set_weight_zero_transitions_cuda():
    _check_set_weight_zero_transitions("cuda")


def _check_objective_change_regression_to_binary(device: str):
    """Switching objective from regression to binary on rare 0/1 labels must activate rare-class policy."""
    rng = np.random.default_rng(312)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0] + 0.3 * X[:, 1])
    y = np.zeros(n, dtype=np.float32)
    # 10% ones: above robust_scale's 5% outlier cap during regression round 1,
    # and inclusive of the 10% rare-class binary trigger after switching to binary.
    y[order[-100:]] = 1.0
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4}

    def _run(p_after, init_plan="auto"):
        p0 = {**base, "objective": "regression", "quant_mode": "fixedpoint", "cuda_plan": init_plan}
        ds = flc.Dataset(X, label=y, params=p0).construct()
        b = flc.Booster(p0, ds)
        b.update()
        b.reset_parameter({"objective": "binary", **p_after})
        for _ in range(4):
            b.update()
        return _model_trees(b)

    t_auto = _run({}, init_plan="auto")
    t_arm6 = _run(
        {"quant_bins": 256, "quant_train_renew_leaf": True, "max_delta_step": 10.0},
        init_plan="auto,robust_scale:off",
    )
    t_old = _run(
        {"quant_bins": 64, "quant_train_renew_leaf": False, "max_delta_step": 0.0},
        init_plan="auto,robust_scale:on",
    )
    assert t_auto == t_arm6
    assert t_auto != t_old


def test_rare_binary_objective_change_regression_to_binary_cpu():
    _check_objective_change_regression_to_binary("cpu")


@_REQUIRES_CUDA
def test_rare_binary_objective_change_regression_to_binary_cuda():
    _check_objective_change_regression_to_binary("cuda")


def _check_set_label_transitions_with_sampling(
    device: str, sampling_params: dict, seed: int, warmup_rounds: int = 1, learning_rate: float = 0.1
):
    """200 -> 50 -> 200 positives on the same Dataset under bagging/GOSS must count full_train_data_."""
    rng = np.random.default_rng(seed)
    n, m = 1000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    order = np.argsort(X[:, 0] + 0.3 * X[:, 1])
    y200 = np.zeros(n, dtype=np.float32)
    y200[order[-200:]] = 1.0
    y50 = np.zeros(n, dtype=np.float32)
    y50[order[-50:]] = 1.0
    base = {**_base_params(device), "num_leaves": 15, "max_depth": 4, "learning_rate": learning_rate, **sampling_params}
    auto_cap = 1.0 / learning_rate
    arm6 = {
        "quant_mode": "fixedpoint",
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "max_delta_step": auto_cap,
    }
    old = {
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "quant_train_renew_leaf": False,
        "max_delta_step": 0.0,
    }

    def _run_sequence(step_params, init_plan="auto"):
        p0 = {**base, "cuda_plan": init_plan, **step_params[0]}
        ds = flc.Dataset(X, label=y200, params=p0).construct()
        b = flc.Booster(p0, ds)
        for _ in range(warmup_rounds):
            b.update()
        ds.set_label(y50)
        if step_params[1] is not None:
            b.reset_parameter(step_params[1])
        b.update()
        b.update()
        ds.set_label(y200)
        if step_params[2] is not None:
            b.reset_parameter(step_params[2])
        b.update()
        b.update()
        return _model_trees(b)

    t_auto = _run_sequence(({"quant_mode": "fixedpoint"}, None, None), init_plan="auto")
    if device == "cpu":
        t_expected = _run_sequence(
            (
                {**old, "cuda_plan": "auto,robust_scale:on"},
                {**arm6, "cuda_plan": "auto,robust_scale:off"},
                {**old, "cuda_plan": "auto,robust_scale:on"},
            ),
            init_plan="auto",
        )
    else:
        t_expected = _run_sequence((old, arm6, old), init_plan="auto,robust_scale:off")
    t_stuck_old = _run_sequence((old, old, old), init_plan="auto,robust_scale:on")
    assert t_auto == t_expected
    assert t_auto != t_stuck_old


def test_rare_binary_set_label_transitions_bagging_cpu():
    _check_set_label_transitions_with_sampling("cpu", {"bagging_fraction": 0.4, "bagging_freq": 1}, seed=320)


@_REQUIRES_CUDA
def test_rare_binary_set_label_transitions_bagging_cuda():
    _check_set_label_transitions_with_sampling("cuda", {"bagging_fraction": 0.4, "bagging_freq": 1}, seed=320)


def test_rare_binary_set_label_transitions_goss_cpu():
    # With learning_rate=0.5, GOSS skips bagging only for the first 1/0.5 = 2 rounds, so by round 4
    # train_data_ is the materialized subset (need_meta_data=false, all-zero labels).
    _check_set_label_transitions_with_sampling(
        "cpu",
        {"data_sample_strategy": "goss", "top_rate": 0.2, "other_rate": 0.1},
        seed=321,
        warmup_rounds=4,
        learning_rate=0.5,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_row_mult_excludes_masked_rows(device: str):
    """Rows masked out by row_mult=0 must not affect rare-class detection."""
    X_tr, y_tr, X_te, _ = _make_rare_binary(seed=330, pos_fraction=0.02, n_train=2000, n_test=200)
    mask = np.ones(len(y_tr), dtype=np.uint8)
    mask[:500] = 0
    y_alt = y_tr.copy()
    # Flip masked-out rows to positive so overall rate exceeds 25%, while active rate stays ~2%.
    y_alt[:500] = 1.0

    base = {**_base_params(device), "quant_mode": "fixedpoint", "deterministic": True}
    ds1 = flc.Dataset(X_tr, label=y_tr, params=base).construct()
    b1 = flc.Booster(base, ds1)
    b1.set_row_mult(mask)
    for _ in range(5):
        b1.update()

    ds2 = flc.Dataset(X_tr, label=y_alt, params=base).construct()
    b2 = flc.Booster(base, ds2)
    b2.set_row_mult(mask)
    for _ in range(5):
        b2.update()

    np.testing.assert_array_equal(b1.predict(X_te), b2.predict(X_te))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_unrelated_dataset_plan_does_not_leak(device: str):
    """Constructing another Dataset with robust_scale:on must not suppress a default booster's rare override."""
    X_tr, y_tr, X_te, _ = _make_rare_binary(seed=331, pos_fraction=0.01, n_train=2000, n_test=200)
    base = {**_base_params(device), "quant_mode": "fixedpoint", "deterministic": True}
    arm6 = {
        **base,
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "cuda_plan": "auto,robust_scale:off",
        "max_delta_step": 10.0,
    }

    # Construct an unrelated Dataset with explicit robust_scale:on before fitting default auto booster.
    _ = flc.Dataset(X_tr[:100], label=y_tr[:100], params={**base, "cuda_plan": "auto,robust_scale:on"}).construct()
    m_auto = _train_model(X_tr, y_tr, base, rounds=6)
    m_arm6 = _train_model(X_tr, y_tr, arm6, rounds=6)
    assert _model_trees(m_auto) == _model_trees(m_arm6)
    np.testing.assert_array_equal(m_auto.predict(X_te), m_arm6.predict(X_te))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_empty_reset_preserves_auto_provenance(device: str):
    """Empty string values in reset_parameter must not turn auto bins or auto renewal into explicit overrides."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=332, pos_fraction=0.01, n_train=2000, n_test=100)
    base = {**_base_params(device), "quant_mode": "fixedpoint", "deterministic": True}
    ds = flc.Dataset(X_tr, label=y_tr, params=base).construct()
    b_empty = flc.Booster(base, ds)
    b_ref = flc.Booster(base, ds)
    b_empty.update()
    b_ref.update()
    b_empty.reset_parameter({"num_grad_quant_bins": "", "quant_train_renew_leaf": "", "learning_rate": 0.05})
    b_ref.reset_parameter({"learning_rate": 0.05})
    for _ in range(4):
        b_empty.update()
        b_ref.update()
    assert _model_trees(b_empty) == _model_trees(b_ref)


@_REQUIRES_CUDA
def test_rare_binary_cuda_deterministic_and_ensemble_cv_fold_rarity():
    """CUDA deterministic renewal is bit-identical across runs, and batched CUDA CV resolves rarity per fold."""
    X_tr, y_tr, X_te, _ = _make_rare_binary(seed=333, pos_fraction=0.02, n_train=2000, n_test=200)
    base = {**_base_params("cuda"), "quant_mode": "fixedpoint", "deterministic": True}
    m1 = _train_model(X_tr, y_tr, base, rounds=8)
    m2 = _train_model(X_tr, y_tr, base, rounds=8)
    assert _model_trees(m1) == _model_trees(m2)

    # Construct 2 folds: fold 0 train rows (fold_ids != 0) have ~2% positives (rare),
    # while fold 1 train rows (fold_ids != 1) have ~30% positives (balanced).
    n = 1000
    rng = np.random.default_rng(334)
    X_cv = rng.standard_normal((n, 8)).astype(np.float32)
    y_cv = np.zeros(n, dtype=np.float32)
    fold_ids = np.zeros(n, dtype=np.uint8)
    fold_ids[n // 2 :] = 1
    # Fold 0 held-out (rows 0..499): 150 positives (30%) -> so fold 1's train rows have 30% pos (balanced)
    # Fold 1 held-out (rows 500..999): 10 positives (2%) -> so fold 0's train rows have 2% pos (rare)
    y_cv[:150] = 1.0
    y_cv[n // 2 : n // 2 + 10] = 1.0

    ens_params = {
        "device_type": "cuda",
        "objective": "binary",
        "quant_mode": "fixedpoint",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "num_threads": 2,
        "verbosity": -1,
        "seed": 7,
    }
    ds_cv = flc.Dataset(X_cv, label=y_cv, params=ens_params).construct()
    ens = flc.Ensemble(
        params=ens_params,
        members=2,
        num_boost_round=6,
    ).fit(ds_cv, fold_ids=fold_ids, member_fold_ids=[0, 1])

    # Fold 0 trained on rows [500..999] (2% rare) must match explicit arm6 on the same
    # Dataset/fold split bit-for-bit, while Fold 1 trained on rows [0..499] (30% balanced)
    # must keep quant_train_renew_leaf=False (deterministic=True still auto-raises quant_bins=256).
    p_arm6 = {
        **ens_params,
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "max_delta_step": 10.0,
    }
    p_normal = {
        **ens_params,
        "quant_bins": 256,
        "quant_train_renew_leaf": False,
        "max_delta_step": 0.0,
    }
    ens_arm6 = flc.Ensemble(
        params=p_arm6,
        members=2,
        num_boost_round=6,
    ).fit(ds_cv, fold_ids=fold_ids, member_fold_ids=[0, 1])
    ens_normal = flc.Ensemble(
        params=p_normal,
        members=2,
        num_boost_round=6,
    ).fit(ds_cv, fold_ids=fold_ids, member_fold_ids=[0, 1])

    assert _model_trees(ens.boosters_[0]) == _model_trees(ens_arm6.boosters_[0])
    assert _model_trees(ens.boosters_[1]) == _model_trees(ens_normal.boosters_[1])
    assert _model_trees(ens.boosters_[0]) != _model_trees(ens_normal.boosters_[0])
    assert _model_trees(ens.boosters_[1]) != _model_trees(ens_arm6.boosters_[1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize(
    ("pos_fraction", "use_spw"),
    [
        (0.01, False),
        (0.01, True),
        (0.001, False),
    ],
)
def test_rare_binary_shipped_defaults_bounded(device: str, pos_fraction: float, use_spw: bool):
    """Shipped fixedpoint defaults (no manual max_delta_step) must bound leaves and track full precision."""
    X_tr, y_tr, X_te, y_te = _make_rare_binary(seed=240, pos_fraction=pos_fraction, n_train=9600, n_test=20000)
    base = {
        **_base_params(device),
        "num_leaves": 1023,
        "max_depth": 10,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
    }
    if use_spw:
        base["scale_pos_weight"] = float((y_tr == 0).sum() / (y_tr == 1).sum())

    m_full = _train_model(X_tr, y_tr, {**base, "quant_mode": "none"}, rounds=25)
    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"}, rounds=25)
    ll_full = _logloss(m_full.predict(X_te), y_te)
    ll_auto = _logloss(m_auto.predict(X_te), y_te)
    ll_base = _logloss(np.full(len(y_te), float(y_tr.mean())), y_te)
    max_leaf = _max_abs_tree_leaf(m_auto)

    # learning_rate=0.1 and AutoStepLimit()=10.0 => applied split-tree leaves bounded by 1.0,
    # and tree 0 (which includes the log-odds init score) bounded by |init_score| + 1.0.
    pbar = float(np.clip(y_tr.mean(), 1e-12, 1.0 - 1e-12))
    init_abs = abs(float(np.log(pbar / (1.0 - pbar))))
    assert _max_abs_tree_leaf(m_auto, skip_tree0=False) <= init_abs + 1.0 + 1e-6
    assert max_leaf <= 1.0 + 1e-9, f"{device} ({pos_fraction}, spw={use_spw}): max_leaf={max_leaf}"
    assert ll_auto < ll_base, f"{device} ({pos_fraction}, spw={use_spw}): ll_auto={ll_auto:.5f} >= base={ll_base:.5f}"
    assert ll_auto <= ll_full * 1.15, (
        f"{device} ({pos_fraction}, spw={use_spw}): ll_auto={ll_auto:.5f} vs ll_full={ll_full:.5f}"
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_explicit_max_delta_step_wins(device: str):
    """Explicit max_delta_step=0.0 (uncapped) and positive values must override the rare-class auto cap."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=240, pos_fraction=0.001, n_train=9600, n_test=200)
    base = {
        **_base_params(device),
        "num_leaves": 1023,
        "max_depth": 10,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
    }

    m_auto = _train_model(X_tr, y_tr, base, rounds=25)
    m_zero = _train_model(X_tr, y_tr, {**base, "max_delta_step": 0.0}, rounds=25)
    m_pos = _train_model(X_tr, y_tr, {**base, "max_delta_step": 0.5}, rounds=25)

    assert _max_abs_tree_leaf(m_auto) <= 1.0 + 1e-9
    # Explicit 0.0 removes the cap and reproduces the runaway leaf blow-up on 1-in-1000 data (even in tree 0).
    assert _max_abs_tree_leaf(m_zero, skip_tree0=False) > 10.0
    assert _model_trees(m_zero) != _model_trees(m_auto)
    # Explicit positive limit 0.5 at lr=0.1 caps leaves at 0.05.
    assert _max_abs_tree_leaf(m_pos) <= 0.05 + 1e-9
    assert _model_trees(m_pos) != _model_trees(m_auto)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_non_rare_keeps_previous_model(device: str):
    """Binary data above the 10% threshold must match pre-#1245 fixedpoint settings bit-for-bit."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=340, pos_fraction=0.25, n_train=2000, n_test=200)
    base = {**_base_params(device), "num_leaves": 31, "max_depth": 5}
    m_auto = _train_model(X_tr, y_tr, {**base, "quant_mode": "fixedpoint"}, rounds=10)
    m_prev = _train_model(
        X_tr,
        y_tr,
        {
            **base,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
            "quant_train_renew_leaf": False,
            "cuda_plan": "auto,robust_scale:on",
            "max_delta_step": 0.0,
        },
        rounds=10,
    )
    assert _model_trees(m_auto) == _model_trees(m_prev)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_reset_max_delta_step_transitions(device: str):
    """reset_parameter toggling max_delta_step between auto (-1), explicit 0, and auto must follow state."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=240, pos_fraction=0.001, n_train=9600, n_test=200)
    base = {
        **_base_params(device),
        "num_leaves": 1023,
        "max_depth": 10,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
    }

    def _run(init_cap, reset_cap, restore_cap):
        p = {**base} if init_cap is None else {**base, "max_delta_step": init_cap}
        ds = flc.Dataset(X_tr, label=y_tr, params=p).construct()
        b = flc.Booster(p, ds)
        b.update()
        if reset_cap is not None:
            b.reset_parameter({"max_delta_step": reset_cap})
        for _ in range(2):
            b.update()
        if restore_cap is not None:
            b.reset_parameter({"max_delta_step": restore_cap})
        for _ in range(20):
            b.update()
        return b

    b_auto = _run(None, 0.0, -1.0)
    b_exp = _run(10.0, 0.0, 10.0)
    b_stay_zero = _run(None, 0.0, None)
    b_exp_stay_zero = _run(10.0, 0.0, None)
    assert _model_trees(b_auto) == _model_trees(b_exp)
    assert _model_trees(b_stay_zero) == _model_trees(b_exp_stay_zero)
    assert _model_trees(b_auto) != _model_trees(b_stay_zero)
    assert _max_abs_tree_leaf(b_auto, start_tree=3) <= 1.0 + 1e-9
    assert _max_abs_tree_leaf(b_stay_zero, start_tree=3) > 10.0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_row_mult_switches_auto_step_limit(device: str):
    """Masking rows with row_mult so active positives drop to <=10% must enable the auto step cap."""
    X_r, y_r, _, _ = _make_rare_binary(seed=241, pos_fraction=0.001, n_train=9600, n_test=100)
    n_extra = 1200
    rng = np.random.default_rng(341)
    X_extra = rng.standard_normal((n_extra, X_r.shape[1])).astype(np.float32)
    y_extra = np.ones(n_extra, dtype=np.float32)
    X = np.concatenate([X_r, X_extra], axis=0)
    y = np.concatenate([y_r, y_extra], axis=0)
    mask = np.ones(len(y), dtype=np.uint8)
    mask[len(y_r) :] = 0  # flips active positive rate from ~11.2% (balanced) to ~0.1% (rare)
    base = {
        **_base_params(device),
        "num_leaves": 1023,
        "max_depth": 10,
        "min_data_in_leaf": 1,
        "learning_rate": 0.5,
        "quant_mode": "fixedpoint",
    }

    ds_auto = flc.Dataset(X, label=y, params=base).construct()
    b_auto = flc.Booster(base, ds_auto)
    b_auto.update()
    b_auto.set_row_mult(mask)
    for _ in range(25):
        b_auto.update()

    p_exp = {**base, "quant_bins": 64, "quant_train_renew_leaf": False, "cuda_plan": "auto,robust_scale:off"}
    ds_exp = flc.Dataset(X, label=y, params=p_exp).construct()
    b_exp = flc.Booster(p_exp, ds_exp)
    b_exp.update()
    b_exp.set_row_mult(mask)
    b_exp.reset_parameter({"quant_bins": 256, "quant_train_renew_leaf": True, "max_delta_step": 2.0})
    for _ in range(25):
        b_exp.update()

    ds_nocap = flc.Dataset(X, label=y, params=p_exp).construct()
    b_nocap = flc.Booster(p_exp, ds_nocap)
    b_nocap.update()
    b_nocap.set_row_mult(mask)
    b_nocap.reset_parameter({"quant_bins": 256, "quant_train_renew_leaf": True, "max_delta_step": 0.0})
    for _ in range(25):
        b_nocap.update()

    assert _model_trees(b_auto) == _model_trees(b_exp)
    assert _model_trees(b_auto) != _model_trees(b_nocap)
    assert _max_abs_tree_leaf(b_auto) <= 1.0 + 1e-9
    assert _max_abs_tree_leaf(b_nocap) > 2.0


@_REQUIRES_CUDA
def test_rare_binary_cuda_ensemble_auto_step_limit():
    """Batched CUDA ensemble members with 1-in-1000 rare vs balanced labels must get per-member step caps."""
    X_r, y_r, _, _ = _make_rare_binary(seed=240, pos_fraction=0.001, n_train=4000, n_test=100)
    X_b, y_b, _, _ = _make_rare_binary(seed=241, pos_fraction=0.30, n_train=4000, n_test=100)
    # Fold 0 held-out is balanced (so fold 0 trains on rare X_r, y_r);
    # Fold 1 held-out is rare (so fold 1 trains on balanced X_b, y_b).
    X = np.concatenate([X_b, X_r], axis=0)
    y = np.concatenate([y_b, y_r], axis=0)
    fold_ids = np.zeros(len(y), dtype=np.uint8)
    fold_ids[len(y_b) :] = 1

    ens_params = {
        "device_type": "cuda",
        "objective": "binary",
        "quant_mode": "fixedpoint",
        "num_leaves": 127,
        "max_depth": 8,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "deterministic": True,
        "num_threads": 2,
        "verbosity": -1,
        "seed": 11,
    }
    ds = flc.Dataset(X, label=y, params=ens_params).construct()
    ens = flc.Ensemble(params=ens_params, members=2, num_boost_round=25).fit(
        ds, fold_ids=fold_ids, member_fold_ids=[0, 1]
    )
    # Rare member (index 0) must stay bounded by lr * (1/lr) = 1.0; balanced member (index 1) stays uncapped.
    assert _max_abs_tree_leaf(ens.boosters_[0]) <= 1.0 + 1e-9
    ens_bal_exp = flc.Ensemble(
        params={**ens_params, "quant_bins": 256, "quant_train_renew_leaf": False, "max_delta_step": 0.0},
        members=2,
        num_boost_round=25,
    ).fit(ds, fold_ids=fold_ids, member_fold_ids=[0, 1])
    assert _model_trees(ens.boosters_[1]) == _model_trees(ens_bal_exp.boosters_[1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_reset_training_data_monotone_transition(device: str):
    """Replacing rare binary data with aligned balanced data under intermediate monotone constraints must be safe."""
    X_r, y_r, _, _ = _make_rare_binary(seed=350, pos_fraction=0.02, n_train=2000, n_test=100)
    y_b = np.zeros(len(y_r), dtype=np.float32)
    y_b[np.argsort(X_r[:, 0] + 0.2 * X_r[:, 1])[-600:]] = 1.0  # 30% balanced
    base = {
        **_base_params(device),
        "num_leaves": 31,
        "max_depth": 5,
        "quant_mode": "fixedpoint",
        "monotone_constraints": [1] + [0] * (X_r.shape[1] - 1),
        "monotone_constraints_method": "intermediate",
    }

    ds_r = flc.Dataset(X_r, label=y_r, params=base).construct()
    ds_b = flc.Dataset(X_r, label=y_b, params=base, reference=ds_r).construct()
    b_auto = flc.Booster(base, ds_r)
    for _ in range(3):
        b_auto.update()
    b_auto.update(train_set=ds_b)
    for _ in range(5):
        b_auto.update()

    # Reference switches explicitly from rare arm6+cap to balanced pre-#1245 settings.
    p_rare = {
        **base,
        "quant_bins": 256,
        "quant_train_renew_leaf": True,
        "cuda_plan": "auto,robust_scale:off",
        "max_delta_step": 10.0,
    }
    ds_rr = flc.Dataset(X_r, label=y_r, params=p_rare).construct()
    ds_br = flc.Dataset(X_r, label=y_b, params=p_rare, reference=ds_rr).construct()
    b_ref = flc.Booster(p_rare, ds_rr)
    for _ in range(3):
        b_ref.update()
    b_ref.reset_parameter({"quant_bins": 64, "quant_train_renew_leaf": False, "max_delta_step": 0.0})
    b_ref.update(train_set=ds_br)
    for _ in range(5):
        b_ref.update()

    assert _model_trees(b_auto) == _model_trees(b_ref)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rare_binary_deterministic_all_explicit_except_bins_stays_uncapped(device: str):
    """When deterministic=true already raises auto quant_bins to 256 and robust_scale/renew_leaf are explicit,
    no rare-class override fires, so CPU and CUDA must both keep automatic max_delta_step uncapped (0.0)."""
    X_tr, y_tr, _, _ = _make_rare_binary(seed=240, pos_fraction=0.001, n_train=9600, n_test=100)
    base = {
        **_base_params(device),
        "num_leaves": 1023,
        "max_depth": 10,
        "min_data_in_leaf": 1,
        "learning_rate": 0.1,
        "deterministic": True,
        "quant_mode": "fixedpoint",
        "cuda_plan": "auto,robust_scale:off",
        "quant_train_renew_leaf": True,
    }
    b_auto = _train_model(X_tr, y_tr, base, rounds=25)
    b_zero = _train_model(X_tr, y_tr, {**base, "max_delta_step": 0.0}, rounds=25)
    b_cap = _train_model(X_tr, y_tr, {**base, "max_delta_step": 10.0}, rounds=25)

    assert _model_trees(b_auto) == _model_trees(b_zero)
    assert _model_trees(b_auto) != _model_trees(b_cap)
    assert _max_abs_tree_leaf(b_cap) <= 1.0 + 1e-9
    assert _max_abs_tree_leaf(b_auto, skip_tree0=False) > 10.0

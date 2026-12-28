# coding: utf-8
"""Regression tests for CUDA quantized split gains below categorical splits (#1367)."""

import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _collect_node_gains(model):
    """Canonical sorted list of (internal_count, split_gain) for every internal node of tree 0.

    Sorted descending by (internal_count, split_gain) so complement categorical splits that
    swap left/right children on an exact tie compare identically.
    """
    nodes = [model.dump_model()["tree_info"][0]["tree_structure"]]
    out = []
    while nodes:
        node = nodes.pop(0)
        if "split_gain" in node:
            out.append((node["internal_count"], float(node["split_gain"])))
            nodes.append(node["left_child"])
            nodes.append(node["right_child"])
    out.sort(key=lambda pair: (-pair[0], -pair[1]))
    return out


def _quantize_exact_int_targets(y_raw):
    """Scale targets to exact integers in [-127, 127] spanning both endpoints so quant_bins=254 has zero rounding error."""
    y = np.asarray(y_raw, dtype=np.float64)
    y = y - np.mean(y)
    max_abs = float(np.max(np.abs(y)))
    if max_abs > 0.0:
        y = np.round(y * (126.0 / max_abs))
    y = np.clip(y, -126.0, 126.0)
    # Anchor both endpoints so fixedpoint grad_scale == 254 / 254 == 1.0 exactly.
    y[0] = -127.0
    y[1] = 127.0
    return y


def _leaf_gain_capped(g, h, l2, max_delta_step=0.0):
    """Exact leaf gain with optional max_delta_step cap (matching SplitGainMath::LeafGain)."""
    if max_delta_step > 0.0:
        out = float(np.clip(-g / (h + l2), -max_delta_step, max_delta_step))
        return -(2.0 * g * out + (h + l2) * out * out)
    return (g * g) / (h + l2)


def _node_gain_errors(model, x, y, *, lambda_l2=0.0, cat_l2=0.0, max_cat_to_onehot=4, max_delta_step=0.0):
    """Per-node (reported - exact, exact) for all internal nodes of tree 0."""
    # For regression with boost_from_average=False, initial prediction is 0 so grad = -y, hess = 1.
    grad = -y.astype(np.float64)
    hess = np.ones(len(y), dtype=np.float64)
    # Dataset reserves bin 0 for missing/unseen, so num_bin = n_distinct + 1; one-hot iff num_bin <= max_cat_to_onehot.
    feat_is_onehot = [int(np.unique(x[:, j]).size) + 1 <= max_cat_to_onehot for j in range(x.shape[1])]
    root = model.dump_model()["tree_info"][0]["tree_structure"]
    stack = [(root, np.arange(len(y)))]
    diffs = []
    while stack:
        node, idx = stack.pop()
        if "split_gain" not in node:
            continue
        feat = int(node["split_feature"])
        if node["decision_type"] == "==":
            cats = {int(c) for c in str(node["threshold"]).split("||")}
            left_mask = np.isin(x[idx, feat].astype(int), list(cats))
            split_l2 = lambda_l2 if feat_is_onehot[feat] else (lambda_l2 + cat_l2)
        else:
            thr = float(node["threshold"])
            left_mask = x[idx, feat] <= thr
            split_l2 = lambda_l2
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        g_p, h_p = grad[idx].sum(), hess[idx].sum()
        g_l, h_l = grad[left_idx].sum(), hess[left_idx].sum()
        g_r, h_r = grad[right_idx].sum(), hess[right_idx].sum()
        exact_gain = (
            _leaf_gain_capped(g_l, h_l, split_l2, max_delta_step)
            + _leaf_gain_capped(g_r, h_r, split_l2, max_delta_step)
            - _leaf_gain_capped(g_p, h_p, lambda_l2, max_delta_step)
        )
        diffs.append((float(node["split_gain"]) - exact_gain, exact_gain))
        stack.append((node["left_child"], left_idx))
        stack.append((node["right_child"], right_idx))
    return diffs


def _assert_node_gains_exact(errs, label=""):
    """Check every node's reported float32 split_gain matches the exact recomputed gain within float32 rounding."""
    assert len(errs) >= 5, f"{label}: too few splits ({len(errs)})"
    for diff, exact in errs:
        # Tree split_gain is stored in float32 (~1e-7 relative precision).
        tol = 1e-2 + 1e-5 * abs(exact)
        assert abs(diff) <= tol, f"{label}: node gain error {diff:+.6f} exceeds tol {tol:.6f} (exact={exact:.2f})"


@pytest.mark.parametrize("cuda_plan", ["auto", "auto,hybrid:off"])
def test_quantized_cat_parent_gain_matches_cpu(cuda_plan):
    """Issue #1367: child splits below many-vs-many categorical splits must not keep cat_l2 in parent_gain."""
    all_errors = []
    max_pred_diffs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, 12, size=(3000, 2)).astype(float)
        y = _quantize_exact_int_targets(
            rng.normal(size=12)[x[:, 0].astype(int)]
            + rng.normal(size=12)[x[:, 1].astype(int)] * 0.5
            + rng.normal(size=3000)
        )
        models = {}
        for device in ("cpu", "cuda"):
            params = {
                "objective": "regression",
                "device_type": device,
                "quant_mode": "fixedpoint",
                "quant_bins": 254,
                "boost_from_average": False,
                "num_leaves": 15,
                "min_data_per_group": 10,
                "cat_l2": 3.0,
                "cat_smooth": 5.0,
                "verbosity": -1,
            }
            if device == "cuda":
                params["cuda_plan"] = cuda_plan
            models[device] = flc.train(params, flc.Dataset(x, y, categorical_feature=[0, 1]), 1)

        cpu_gains = _collect_node_gains(models["cpu"])
        cuda_gains = _collect_node_gains(models["cuda"])
        assert len(cpu_gains) == len(cuda_gains)
        for (c_cnt, c_g), (g_cnt, g_g) in zip(cpu_gains, cuda_gains, strict=True):
            assert c_cnt == g_cnt, f"seed={seed} count mismatch: cpu={c_cnt} cuda={g_cnt}"
            assert abs(c_g - g_g) <= 1e-3 + 1e-5 * abs(c_g), f"seed={seed} gain mismatch: cpu={c_g} cuda={g_g}"

        max_pred_diffs.append(float(np.abs(models["cpu"].predict(x) - models["cuda"].predict(x)).max()))
        all_errors.extend(_node_gain_errors(models["cuda"], x, y, cat_l2=3.0))

    assert max(max_pred_diffs) < 1e-6, f"unexpected CPU/CUDA prediction divergence: {max_pred_diffs}"
    _assert_node_gains_exact(all_errors, label=f"cuda_plan={cuda_plan}")


@pytest.mark.parametrize("cuda_plan", ["auto", "auto,hybrid:off"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_quantized_mixed_cat_and_num_below_cat_split(cuda_plan, quant_mode):
    """Numerical children (warp/block finders) below a many-vs-many categorical split must also be unbiased."""
    rng = np.random.default_rng(42)
    n = 4000
    x_cat = rng.integers(0, 16, size=(n, 1)).astype(float)
    x_num = rng.standard_normal((n, 3))
    x = np.hstack([x_cat, x_num])
    y = _quantize_exact_int_targets(
        rng.normal(scale=2.5, size=16)[x_cat[:, 0].astype(int)]
        + 0.8 * x_num[:, 0]
        - 0.5 * x_num[:, 1]
        + rng.standard_normal(n)
    )

    models = {}
    for device in ("cpu", "cuda"):
        params = {
            "objective": "regression",
            "device_type": device,
            "quant_mode": quant_mode,
            "quant_bins": 254,
            "boost_from_average": False,
            "num_leaves": 15,
            "min_data_per_group": 10,
            "cat_l2": 8.0,
            "cat_smooth": 5.0,
            "seed": 7,
            "verbosity": -1,
        }
        if device == "cuda":
            params["cuda_plan"] = cuda_plan
        models[device] = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), 1)

    errs = _node_gain_errors(models["cuda"], x, y, cat_l2=8.0)
    _assert_node_gains_exact(errs, label=f"mixed {quant_mode} {cuda_plan}")
    if quant_mode == "fixedpoint":
        assert np.allclose(models["cpu"].predict(x), models["cuda"].predict(x), atol=1e-6)


@pytest.mark.parametrize(
    "extra_params",
    [
        {"lambda_l1": 2.0, "lambda_l2": 1.5, "cat_l2": 6.0},
        {"max_delta_step": 10.0, "cat_l2": 6.0},
        {"monotone_constraints": [0, 1], "cat_l2": 6.0},
        {"monotone_constraints": [0, 1], "cat_l2": 0.0, "max_cat_to_onehot": 20},
    ],
)
def test_quantized_cat_parent_gain_regularization_and_monotone(extra_params):
    """Cover L1/L2, max_delta_step, and monotone constraints (both many-vs-many and one-vs-rest)."""
    rng = np.random.default_rng(1367)
    n = 3000
    x_cat = rng.integers(0, 16, size=(n, 1)).astype(float)
    x_num = rng.standard_normal((n, 1))
    x = np.hstack([x_cat, x_num])
    y = _quantize_exact_int_targets(
        rng.normal(scale=2.0, size=16)[x_cat[:, 0].astype(int)] + 0.7 * x_num[:, 0] + rng.standard_normal(n)
    )

    models = {}
    for device in ("cpu", "cuda"):
        params = {
            "objective": "regression",
            "device_type": device,
            "quant_mode": "fixedpoint",
            "quant_bins": 254,
            "boost_from_average": False,
            "num_leaves": 15,
            "min_data_per_group": 10,
            "cat_smooth": 5.0,
            "seed": 11,
            "verbosity": -1,
            **extra_params,
        }
        models[device] = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), 1)

    if "max_delta_step" in extra_params:
        # Verify every CUDA node's reported split_gain matches the exact max_delta_step-capped formula
        # (CPU propagates is_splittable=false across fully-capped parents, while CUDA evaluates all features).
        errs = _node_gain_errors(
            models["cuda"],
            x,
            y,
            cat_l2=extra_params["cat_l2"],
            max_delta_step=extra_params["max_delta_step"],
        )
        _assert_node_gains_exact(errs, label=f"extra={extra_params}")
    else:
        cpu_gains = _collect_node_gains(models["cpu"])
        cuda_gains = _collect_node_gains(models["cuda"])
        assert len(cpu_gains) == len(cuda_gains)
        for (c_cnt, c_g), (g_cnt, g_g) in zip(cpu_gains, cuda_gains, strict=True):
            assert c_cnt == g_cnt, f"extra={extra_params} cpu_cnt={c_cnt} cuda_cnt={g_cnt}"
            assert abs(c_g - g_g) <= 1e-2 + 1e-4 * abs(c_g), f"extra={extra_params} cpu={c_g} cuda={g_g}"
        assert np.allclose(models["cpu"].predict(x), models["cuda"].predict(x), atol=1e-5)


@pytest.mark.parametrize("monotone", [None, [0, 1]])
def test_quantized_cat_parent_gain_path_smooth_matches_cpu(monotone):
    """With path_smooth > 0, both categorical and numerical children (including clamped MC) match CPU."""
    for seed in range(5):
        rng = np.random.default_rng(2000 + seed)
        n = 3000
        x_cat = rng.integers(0, 14, size=(n, 1)).astype(float)
        x_num = rng.standard_normal((n, 1))
        x = np.hstack([x_cat, x_num])
        y = _quantize_exact_int_targets(
            rng.normal(scale=2.0, size=14)[x_cat[:, 0].astype(int)] + 0.9 * x_num[:, 0] + rng.standard_normal(n)
        )
        models = {}
        for device in ("cpu", "cuda"):
            params = {
                "objective": "regression",
                "device_type": device,
                "quant_mode": "fixedpoint",
                "quant_bins": 254,
                "boost_from_average": False,
                "num_leaves": 15,
                "min_data_per_group": 10,
                "cat_l2": 8.0,
                "cat_smooth": 5.0,
                "path_smooth": 20.0,
                "verbosity": -1,
            }
            if monotone is not None:
                params["monotone_constraints"] = monotone
            models[device] = flc.train(params, flc.Dataset(x, y, categorical_feature=[0]), 1)

        cpu_gains = _collect_node_gains(models["cpu"])
        cuda_gains = _collect_node_gains(models["cuda"])
        assert len(cpu_gains) == len(cuda_gains)
        for (c_cnt, c_g), (g_cnt, g_g) in zip(cpu_gains, cuda_gains, strict=True):
            assert c_cnt == g_cnt, f"seed={seed} monotone={monotone} cnt mismatch: {c_cnt} vs {g_cnt}"
            assert abs(c_g - g_g) <= 1e-2 + 1e-4 * abs(c_g), f"seed={seed} monotone={monotone} gain: {c_g} vs {g_g}"
        assert np.allclose(models["cpu"].predict(x), models["cuda"].predict(x), atol=1e-5)


@pytest.mark.parametrize("cat_random_search", [0, 16])
@pytest.mark.parametrize("high_card", [False, True])
def test_quantized_cat_parent_gain_global_mem_and_random_search(cat_random_search, high_card):
    """Cover shared-mem and global-mem (>256 bins) kernels with exact and random categorical search."""
    rng = np.random.default_rng(99 + cat_random_search + int(high_card))
    n = 6000 if high_card else 3000
    ncat0 = 300 if high_card else 16
    x = np.column_stack([rng.integers(0, ncat0, size=n), rng.integers(0, 14, size=n)]).astype(float)
    y = _quantize_exact_int_targets(
        rng.normal(scale=2.0, size=ncat0)[x[:, 0].astype(int)]
        + rng.normal(scale=1.0, size=14)[x[:, 1].astype(int)]
        + rng.standard_normal(n)
    )
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "fixedpoint",
        "quant_bins": 254,
        "boost_from_average": False,
        "num_leaves": 15,
        "max_bin": 512 if high_card else 255,
        "min_data_per_group": 10,
        "cat_l2": 8.0,
        "cat_smooth": 5.0,
        "cat_random_search": cat_random_search,
        "seed": 11,
        "verbosity": -1,
    }
    bst_cuda = flc.train(params, flc.Dataset(x, y, categorical_feature=[0, 1]), 1)
    errs = _node_gain_errors(bst_cuda, x, y, cat_l2=8.0)
    _assert_node_gains_exact(errs, label=f"crs={cat_random_search} high_card={high_card}")
    if cat_random_search == 0:
        bst_cpu = flc.train({**params, "device_type": "cpu"}, flc.Dataset(x, y, categorical_feature=[0, 1]), 1)
        assert np.allclose(bst_cpu.predict(x), bst_cuda.predict(x), atol=1e-5)

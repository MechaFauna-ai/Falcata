# coding: utf-8
"""Regression tests for #1548: round-once split count estimation and linear leaf min_data_in_leaf floor."""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

DEVICES = ["cpu", "cuda"] if BuildInfo.has_cuda else ["cpu"]


def _collect_leaves(node: dict, out: list[dict]) -> None:
    if "leaf_index" in node:
        out.append(node)
        return
    _collect_leaves(node["left_child"], out)
    _collect_leaves(node["right_child"], out)


def _all_leaves(bst: flc.Booster) -> list[dict]:
    leaves: list[dict] = []
    for tree in bst.dump_model()["tree_info"]:
        _collect_leaves(tree["tree_structure"], leaves)
    return leaves


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_quantized_grad", [True, False])
@pytest.mark.parametrize("seed", [10, 14, 21])
def test_issue_1548_linear_tree_quantized_weights_no_divergence(device: str, use_quantized_grad: bool, seed: int):
    """Exact #1548 scenario: Poisson(1) weights + linear_tree + quantized gradients must not produce tiny leaves or diverge."""
    rng = np.random.default_rng(seed)
    n, p = 4000, 10
    X = rng.normal(size=(n, p))
    y = np.sin(X[:, 0] * 1.5) + 0.5 * X[:, 1] ** 2 - 0.7 * X[:, 2] * X[:, 3] + 0.5 * rng.normal(size=n)
    w = rng.poisson(1.0, size=n).astype(np.float64)

    X_te = rng.normal(size=(2000, p))
    y_te = np.sin(X_te[:, 0] * 1.5) + 0.5 * X_te[:, 1] ** 2 - 0.7 * X_te[:, 2] * X_te[:, 3]

    ds = flc.Dataset(
        X,
        label=y,
        weight=w,
        params={"linear_tree": True, "device_type": device, "verbosity": -1},
    )
    params = {
        "objective": "regression",
        "linear_tree": True,
        "use_quantized_grad": use_quantized_grad,
        "device_type": device,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "seed": seed,
        "num_threads": 2,
        "verbosity": -1,
    }
    if not use_quantized_grad:
        params["quant_mode"] = "none"

    bst = flc.train(params, ds, num_boost_round=80)
    pred = bst.predict(X_te)
    assert np.all(np.isfinite(pred))
    mse = float(np.mean((pred - y_te) ** 2))
    # Mean-only baseline has MSE ~1.48; a healthy linear-tree model achieves ~0.10-0.20.
    assert mse < 0.35, f"device={device} quant={use_quantized_grad} seed={seed} mse={mse}"

    leaves = _all_leaves(bst)
    # With Poisson(1) weights (37% zeros, tail up to ~6), a leaf with ~7-9 high-weight rows can
    # legitimately carry weight >= 20, so Part B must keep any leaf with < min_data_in_leaf rows
    # constant rather than fitting unstable linear slopes.
    for leaf in leaves:
        if leaf["leaf_count"] < 20:
            assert leaf.get("leaf_coeff", []) == [], (
                f"device={device} quant={use_quantized_grad} seed={seed} "
                f"leaf_count={leaf['leaf_count']} unexpectedly fitted linear coeffs"
            )
    min_leaf_count = min(leaf["leaf_count"] for leaf in leaves)
    assert min_leaf_count >= 5, (
        f"device={device} quant={use_quantized_grad} seed={seed} min_leaf_count={min_leaf_count}"
    )


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="CUDA parity test requires CUDA build")
def test_weighted_split_count_round_once_cpu_cuda_parity():
    """Weighted non-quantized regression with 255 bins should match closely between CPU and CUDA with no tiny leaves."""
    rng = np.random.default_rng(1548)
    n, p = 2000, 6
    X = rng.normal(size=(n, p))
    y = 1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + 0.3 * rng.normal(size=n)
    w = rng.poisson(1.0, size=n).astype(np.float64)

    common = {
        "objective": "regression",
        "quant_mode": "none",
        "deterministic": True,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "num_threads": 2,
        "verbosity": -1,
    }
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        flc.Dataset(X, label=y, weight=w, params={"device_type": "cpu", "verbosity": -1}),
        num_boost_round=25,
    )
    bst_cuda = flc.train(
        {**common, "device_type": "cuda", "cuda_plan": "auto,nonquant_deterministic:on"},
        flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "verbosity": -1}),
        num_boost_round=25,
    )
    for name, bst in (("cpu", bst_cpu), ("cuda", bst_cuda)):
        min_cnt = min(leaf["leaf_count"] for leaf in _all_leaves(bst))
        assert min_cnt >= 10, f"{name} produced tiny leaf with {min_cnt} rows"
    np.testing.assert_allclose(bst_cuda.predict(X), bst_cpu.predict(X), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_leaf_falls_back_to_constant_below_min_data_in_leaf(device: str):
    """Heavy-tailed weights can legitimately put < min_data_in_leaf rows in a leaf; linear fitting must fall back to constant."""
    rng = np.random.default_rng(42)
    n_small = 5
    n_large = 200
    n = n_small + n_large

    # 5 heavy-weighted rows on x0 < -5 and 200 unit-weighted rows on x0 > 5.
    X = np.empty((n, 2), dtype=np.float64)
    X[:n_small, 0] = np.linspace(-10.0, -6.0, n_small)
    X[:n_small, 1] = rng.normal(size=n_small)
    X[n_small:, 0] = np.linspace(5.0, 15.0, n_large)
    X[n_small:, 1] = rng.normal(size=n_large)

    y = np.empty(n, dtype=np.float64)
    # Large mean shift between the 5 heavy rows (~-100) and 200 light rows (~+100) forces the single
    # root split to isolate the 5 rows, while the non-zero slope inside them would produce linear
    # coefficients if linear fitting did not fall back to constant below min_data_in_leaf.
    y[:n_small] = -100.0 + 2.0 * X[:n_small, 0]
    y[n_small:] = 100.0 + 2.0 * X[n_small:, 0] - 1.0 * X[n_small:, 1]

    w = np.ones(n, dtype=np.float64)
    w[:n_small] = 100.0  # Weight share 500/700 * 205 ~= 146 >> min_data_in_leaf=20.

    ds = flc.Dataset(
        X,
        label=y,
        weight=w,
        params={"linear_tree": True, "min_data_in_bin": 1, "device_type": device, "verbosity": -1},
    )
    bst = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "quant_mode": "none",
            "device_type": device,
            "num_leaves": 2,
            "min_data_in_leaf": 20,
            "min_data_in_bin": 1,
            "learning_rate": 0.5,
            "boost_from_average": False,
            "num_threads": 1,
            "verbosity": -1,
        },
        ds,
        # Tree 0 skips linear fitting (is_first_tree=True); tree 1 fits linear leaves on the residuals.
        num_boost_round=2,
    )

    tree1_leaves: list[dict] = []
    _collect_leaves(bst.dump_model()["tree_info"][1]["tree_structure"], tree1_leaves)
    assert len(tree1_leaves) == 2
    small_leaves = [leaf for leaf in tree1_leaves if leaf["leaf_count"] == n_small]
    large_leaves = [leaf for leaf in tree1_leaves if leaf["leaf_count"] == n_large]
    assert len(small_leaves) == 1
    assert len(large_leaves) == 1

    # The 5-row leaf (< min_data_in_leaf=20) must fall back to a constant leaf (no linear slopes),
    # while the 200-row leaf fits linear coefficients normally.
    assert small_leaves[0].get("leaf_coeff", []) == []
    assert len(large_leaves[0].get("leaf_coeff", [])) > 0

    preds = bst.predict(X)
    assert np.all(np.isfinite(preds))
    # Constant leaf predicts the same value for all 5 rows in the small leaf across both trees.
    np.testing.assert_allclose(preds[:n_small], preds[0], rtol=1e-12, atol=1e-12)

    # Refit on a batch where the large leaf receives only 10 rows (< min_data_in_leaf=20, >= num_feat + 1)
    # while total rows stay large enough for Dataset construction without pre-filtering feature 0:
    # refit must still fit linear coefficients rather than applying the non-refit min_data_in_leaf floor.
    X_refit = np.vstack([np.repeat(X[:n_small], 10, axis=0), X[n_small : n_small + 10]])
    y_refit = np.concatenate([np.repeat(y[:n_small], 10), 100.0 + 5.0 * X[n_small : n_small + 10, 0]])
    refit_bst = bst.refit(X_refit, y_refit, decay_rate=0.0)
    assert np.all(np.isfinite(refit_bst.predict(X_refit)))
    refit_tree1_leaves: list[dict] = []
    _collect_leaves(refit_bst.dump_model()["tree_info"][1]["tree_structure"], refit_tree1_leaves)
    large_idx = large_leaves[0]["leaf_index"]
    refit_large = [leaf for leaf in refit_tree1_leaves if leaf["leaf_index"] == large_idx]
    assert len(refit_large) == 1
    assert len(refit_large[0].get("leaf_coeff", [])) > 0
    assert not np.allclose(refit_large[0]["leaf_coeff"], large_leaves[0]["leaf_coeff"])


@pytest.mark.parametrize("device", DEVICES)
def test_half_row_unseeded_hessian_scale_invariance(device: str):
    """Unseeded raw Hessian accumulation avoids kEpsilon absorption at powers of 2 (e.g. 16 + 1e-15 - 1e-15)."""
    # 10 rows: 7 zeros, 3 ones; total weight = 64, right bin weight = 16 -> 16 * 10 / 64 = 2.5 -> rounds to 3.
    X = np.array([[0.0]] * 7 + [[1.0]] * 3, dtype=np.float64)
    y = np.array([0.0] * 7 + [10.0] * 3, dtype=np.float64)
    w = np.array([8, 8, 8, 6, 6, 6, 6, 2, 2, 12], dtype=np.float64)
    preds = []
    for scale in (1.0, 2.0):
        ds = flc.Dataset(
            X, label=y, weight=w * scale, params={"min_data_in_bin": 1, "device_type": device, "verbosity": -1}
        )
        bst = flc.train(
            {
                "objective": "regression",
                "quant_mode": "none",
                "device_type": device,
                "num_leaves": 2,
                "min_data_in_leaf": 3,
                "min_data_in_bin": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "lambda_l2": 0.0,
                "learning_rate": 1.0,
                "boost_from_average": False,
                "verbosity": -1,
            },
            ds,
            num_boost_round=1,
        )
        assert bst.dump_model()["tree_info"][0]["num_leaves"] == 2
        preds.append(bst.predict(X))
    np.testing.assert_allclose(preds[0], preds[1], rtol=1e-6, atol=1e-6)


def test_uniform_weights_parent_pruning_consistency():
    """Equivalent uniform weights (none, set_weight(ones), set_field('weight', ones)) must prune identically."""
    base_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    base_y = np.array([-2.0, 0.0, 2.0, 0.0], dtype=np.float64)
    X = np.tile(base_X, (100, 1))
    y = np.tile(base_y, 100)
    ones = np.ones(len(y), dtype=np.float64)

    params = {
        "objective": "regression",
        "quant_mode": "none",
        "device_type": "cpu",
        "num_leaves": 4,
        "min_data_in_leaf": 20,
        "learning_rate": 1.0,
        "verbosity": -1,
    }
    ds_none = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbosity": -1})
    ds_sw = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbosity": -1}).set_weight(ones)
    ds_sf = (
        flc.Dataset(X, label=y, params={"device_type": "cpu", "verbosity": -1}).construct().set_field("weight", ones)
    )

    m_none = flc.train(params, ds_none, num_boost_round=1)
    m_sw = flc.train(params, ds_sw, num_boost_round=1)
    m_sf = flc.train(params, ds_sf, num_boost_round=1)

    n_none = m_none.dump_model()["tree_info"][0]["num_leaves"]
    assert m_sw.dump_model()["tree_info"][0]["num_leaves"] == n_none
    assert m_sf.dump_model()["tree_info"][0]["num_leaves"] == n_none
    np.testing.assert_allclose(m_sw.predict(X), m_none.predict(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_sf.predict(X), m_none.predict(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_forced_split_tiny_weights_path_smooth_counts(device: str, tmp_path):
    """Forced splits receive raw parent Hessians and must not subtract 2*kEpsilon for tiny weights."""
    X = np.array([[0.0]] * 5 + [[1.0]] * 5, dtype=np.float64)
    y = np.array([0.0] * 5 + [10.0] * 5, dtype=np.float64)
    w = np.full(10, 5e-16, dtype=np.float64)
    forced_path = tmp_path / "forced.json"
    forced_path.write_text('{"feature": 0, "threshold": 0.5}\n', encoding="utf-8")

    ds = flc.Dataset(X, label=y, weight=w, params={"min_data_in_bin": 1, "device_type": device, "verbosity": -1})
    bst = flc.train(
        {
            "objective": "regression",
            "quant_mode": "none",
            "device_type": device,
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "min_sum_hessian_in_leaf": 0.0,
            "path_smooth": 5.0,
            "lambda_l2": 0.0,
            "learning_rate": 1.0,
            "boost_from_average": False,
            "forcedsplits_filename": str(forced_path),
            "verbosity": -1,
        },
        ds,
        num_boost_round=1,
    )
    leaves = _all_leaves(bst)
    assert len(leaves) == 2
    assert sorted(leaf["leaf_count"] for leaf in leaves) == [5, 5]
    # Exact 5/5 split counts with path_smooth=5, parent_output=5.0, and right hessian 2.5e-15 + 1e-15 = 3.5e-15
    # give smoothed leaves 2.5 and (5*(25/3.5) + 5*5)/10 = 6.07142857 (biased 2/8 counts give ~3.57 and ~6.32).
    expected_right = (5.0 * (25.0 / 3.5) + 5.0 * 5.0) / 10.0
    np.testing.assert_allclose(bst.predict(X), [2.5] * 5 + [expected_right] * 5, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="CUDA parity test requires CUDA build")
def test_empty_nan_bin_half_row_tie_cpu_cuda_parity():
    """A NaN-enabled feature whose child has no NaNs must evaluate both scan directions at half-row ties."""
    # Root splits on f0 <= 0 into 20 NaN-containing rows (left) and 10 finite rows (right).
    # On the right child, f1 has ascending bin Hessians [32, 92, 4] (total 128, 10 rows):
    # reverse scan estimates 96*10/128 = 7.5 -> 8 right / 2 left (< 3), while forward scan
    # estimates 32*10/128 = 2.5 -> 3 left / 7 right (>= 3). Both CPU and CUDA must find the split.
    X = np.array(
        [[0.0, np.nan]] * 20 + [[1.0, 0.0]] * 2 + [[1.0, 1.0]] * 6 + [[1.0, 2.0]] * 2,
        dtype=np.float64,
    )
    y = np.array([-50.0] * 20 + [10.0] * 2 + [30.0] * 6 + [30.0] * 2, dtype=np.float64)
    w = np.array([1.0] * 20 + [16.0, 16.0] + [92.0 / 6.0] * 6 + [2.0, 2.0], dtype=np.float64)

    common = {
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 3,
        "min_data_in_leaf": 3,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "lambda_l2": 0.0,
        "learning_rate": 1.0,
        "boost_from_average": False,
        "verbosity": -1,
    }
    preds = {}
    for dev in ("cpu", "cuda"):
        ds = flc.Dataset(X, label=y, weight=w, params={"min_data_in_bin": 1, "device_type": dev, "verbosity": -1})
        bst = flc.train({**common, "device_type": dev}, ds, num_boost_round=1)
        assert bst.dump_model()["tree_info"][0]["num_leaves"] == 3, f"{dev} missed forward half-row tie split"
        preds[dev] = bst.predict(X)
    np.testing.assert_allclose(preds["cuda"], preds["cpu"], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="CUDA parity test requires CUDA build")
def test_quantized_path_smooth_weighted_cpu_cuda_parity():
    """Quantized weighted regression with path_smooth > 0 keeps consistent integer-unit rounding across CPU and CUDA."""
    rng = np.random.default_rng(15482)
    n, p = 2000, 6
    X = rng.normal(size=(n, p))
    y = 1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + 0.3 * rng.normal(size=n)
    w = rng.poisson(1.0, size=n).astype(np.float64) + 1.0

    common = {
        "objective": "regression",
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "path_smooth": 5.0,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "seed": 7,
        "num_threads": 2,
        "verbosity": -1,
    }
    preds = {}
    for dev in ("cpu", "cuda"):
        ds = flc.Dataset(X, label=y, weight=w, params={"device_type": dev, "verbosity": -1})
        bst = flc.train({**common, "device_type": dev}, ds, num_boost_round=20)
        preds[dev] = bst.predict(X)
        assert np.all(np.isfinite(preds[dev]))
    # CPU and CUDA quantizers use slightly different bin scales, so verify close quality and parity.
    assert float(np.sqrt(np.mean((preds["cuda"] - preds["cpu"]) ** 2))) < 0.15

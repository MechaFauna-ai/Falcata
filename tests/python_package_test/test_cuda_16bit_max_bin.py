# coding: utf-8
"""Tests for PR 22 (#929): 16-bit (>256-bin) multi-chunk CUDA split finders and CUDA auto_max_bin."""

import os

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK", "") == "cuda"
pytestmark = pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA build (TASK=cuda)")


def _make_dataset(X, y, max_bin, zero_as_missing=False, cat_cols=None):
    params = {"max_bin": max_bin, "verbose": -1}
    if zero_as_missing:
        params["zero_as_missing"] = True
    kwargs = {"categorical_feature": cat_cols} if cat_cols is not None else {}
    return flc.Dataset(X, label=y, params=params, **kwargs)


@pytest.mark.parametrize("max_bin", [511, 1023])
@pytest.mark.parametrize("shape", ["gaussian", "missing_mfb0", "zero_as_missing", "l1_smooth", "mixed_cat"])
def test_cuda_16bit_nonquant_exact_cpu_parity(max_bin, shape):
    rng = np.random.default_rng(101 + max_bin)
    n = 3000
    extra = {}
    zero_as_missing = False
    cat_cols = None
    if shape == "gaussian":
        X = rng.standard_normal((n, 14)).astype(np.float32)
        y = (np.sin(X[:, 0] * 2.0) + 0.5 * X[:, 1] ** 2 - X[:, 2] + 0.2 * rng.standard_normal(n)).astype(np.float32)
    elif shape == "missing_mfb0":
        X = rng.random((n, 14)).astype(np.float32)
        y = ((X[:, 0] - 0.5) * 3.0 + (X[:, 1] - 0.5) ** 2 + 0.2 * rng.standard_normal(n)).astype(np.float32)
        X[rng.random(X.shape) < 0.2] = np.nan
    elif shape == "zero_as_missing":
        X = rng.standard_normal((n, 12)).astype(np.float32)
        X[rng.random(X.shape) < 0.35] = 0.0
        y = (X[:, 0] * 1.5 - X[:, 1] + 0.2 * rng.standard_normal(n)).astype(np.float32)
        zero_as_missing = True
    elif shape == "l1_smooth":
        X = rng.standard_normal((n, 12)).astype(np.float32)
        y = (X[:, 0] - 0.7 * X[:, 1] + 0.3 * X[:, 2] ** 2 + 0.2 * rng.standard_normal(n)).astype(np.float32)
        extra = {"lambda_l1": 1.0, "lambda_l2": 2.0, "path_smooth": 5.0}
    else:
        X = np.column_stack([rng.standard_normal((n, 10)), rng.integers(0, 40, size=(n, 2))]).astype(np.float32)
        y = (X[:, 0] + (X[:, 10] % 5) * 0.4 + 0.2 * rng.standard_normal(n)).astype(np.float32)
        cat_cols = [10, 11]

    base = {
        "objective": "regression",
        "num_leaves": 31,
        "learning_rate": 0.1,
        "min_data_in_leaf": 20,
        "max_bin": max_bin,
        "deterministic": True,
        "seed": 7,
        "num_threads": 4,
        "verbose": -1,
        "quant_mode": "none",
        "use_quantized_grad": False,
        **extra,
    }
    pred_cpu = flc.train(
        dict(base, device_type="cpu"),
        _make_dataset(X, y, max_bin, zero_as_missing, cat_cols),
        num_boost_round=12,
    ).predict(X)
    pred_blk = flc.train(
        dict(
            base,
            device_type="cuda",
            cuda_plan="auto,nonquant_deterministic:on,find_nonquant_thread:off,device_tree:off",
        ),
        _make_dataset(X, y, max_bin, zero_as_missing, cat_cols),
        num_boost_round=12,
    ).predict(X)
    pred_dev = flc.train(
        dict(
            base,
            device_type="cuda",
            cuda_plan="auto,nonquant_deterministic:on,device_tree:on",
        ),
        _make_dataset(X, y, max_bin, zero_as_missing, cat_cols),
        num_boost_round=12,
    ).predict(X)
    # Default non-deterministic CUDA nonquant path (float-atomic / fp32 hist where eligible)
    pred_def = flc.train(
        dict(base, device_type="cuda", deterministic=False),
        _make_dataset(X, y, max_bin, zero_as_missing, cat_cols),
        num_boost_round=12,
    ).predict(X)

    np.testing.assert_array_equal(pred_blk, pred_dev)
    np.testing.assert_allclose(pred_blk, pred_cpu, rtol=1e-12, atol=1e-12)
    rmse_cpu = float(np.sqrt(np.mean((y - pred_cpu) ** 2)))
    rmse_def = float(np.sqrt(np.mean((y - pred_def) ** 2)))
    assert abs(rmse_def - rmse_cpu) < 0.02


@pytest.mark.parametrize("max_bin", [511, 1023])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_cuda_16bit_quantized_modes_and_objectives(max_bin, quant_mode):
    rng = np.random.default_rng(202 + max_bin)
    n = 4000
    X = rng.random((n, 10)).astype(np.float32)
    signal = (X[:, 0] - 0.5) * 3.0 + (X[:, 1] - 0.5) ** 2 - 1.5 * X[:, 2]
    X[rng.random(X.shape) < 0.15] = np.nan

    for obj, y_t, extra in [
        ("regression", (signal + 0.2 * rng.standard_normal(n)).astype(np.float32), {}),
        ("binary", (signal > np.median(signal)).astype(np.float32), {}),
        (
            "multiclass",
            np.digitize(signal, np.quantile(signal, [0.33, 0.67])).astype(np.float32),
            {"num_class": 3},
        ),
    ]:
        base = {
            "objective": obj,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "max_bin": max_bin,
            "device_type": "cuda",
            "quant_mode": quant_mode,
            "use_quantized_grad": True,
            "seed": 11,
            "verbose": -1,
            **extra,
        }
        bst = flc.train(base, _make_dataset(X, y_t, max_bin), num_boost_round=15)
        pred = bst.predict(X)
        assert np.all(np.isfinite(pred))
        if obj == "regression":
            rmse_q = float(np.sqrt(np.mean((y_t - pred) ** 2)))
            assert rmse_q < float(np.std(y_t)) * 0.75
        elif obj == "binary":
            assert float(np.mean((pred > 0.5) == (y_t > 0.5))) > 0.80
        else:
            assert float(np.mean(np.argmax(pred, axis=1) == y_t.astype(int))) > 0.75


@pytest.mark.parametrize("num_grad_quant_bins", [4, 64])
@pytest.mark.parametrize("cut_pos", [255, 256, 511, 512])
def test_cuda_16bit_quantized_chunk_boundary_exact_threshold(num_grad_quant_bins, cut_pos):
    """Exact threshold recovery right across 255/256 and 511/512 chunk boundaries in both 16-bit & 32-bit quant hist."""
    n_bins = 600
    # 4 rows per unique value -> 2400 rows; num_grad_quant_bins=4 -> 16-bit hist (9600 < 32767),
    # num_grad_quant_bins=64 -> 32-bit hist (153600 > 32767).
    x = np.repeat(np.arange(n_bins, dtype=np.float32), 4).reshape(-1, 1)
    y = np.where(x[:, 0] > float(cut_pos), 2.0, -2.0).astype(np.float32)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_bin": 1023,
        "num_leaves": 2,
        "learning_rate": 1.0,
        "min_data_in_leaf": 10,
        "quant_mode": "fixedpoint",
        "use_quantized_grad": True,
        "num_grad_quant_bins": num_grad_quant_bins,
        "deterministic": True,
        "verbose": -1,
    }
    bst = flc.train(params, _make_dataset(x, y, 1023), num_boost_round=1)
    df = bst.trees_to_dataframe()
    split_row = df.dropna(subset=["split_feature"]).iloc[0]
    thr = float(split_row["threshold"])
    assert abs(thr - (cut_pos + 0.5)) < 1.0, f"Expected split near {cut_pos + 0.5}, got {thr}"
    pred = bst.predict(x)
    assert float(np.sqrt(np.mean((y - pred) ** 2))) < 0.05


def test_cuda_16bit_special_modes_and_refusals():
    rng = np.random.default_rng(303)
    n = 2500
    X = rng.random((n, 10)).astype(np.float32)
    y = ((X[:, 0] - 0.5) * 2.5 - X[:, 1] + 0.2 * rng.standard_normal(n)).astype(np.float32)
    X[rng.random(X.shape) < 0.15] = np.nan
    y_std = float(np.std(y))

    for extra in [
        {"tree_growth": "oblivious", "max_depth": 6},
        {"extra_trees": True},
        {"missing_value_policy": "local_imputation"},
        {"monotone_constraints": [1, -1] + [0] * 8},
        {"cuda_precision": "fp32", "quant_mode": "none", "use_quantized_grad": False},
        {"lambda_l1": 0.5, "path_smooth": 4.0, "max_delta_step": 1.0},
    ]:
        params = {
            "objective": "regression",
            "device_type": "cuda",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "max_bin": 1023,
            "quant_mode": "fixedpoint",
            "use_quantized_grad": True,
            "seed": 5,
            "verbose": -1,
            **extra,
        }
        bst = flc.train(params, _make_dataset(X, y, 1023), num_boost_round=15)
        pred = bst.predict(X)
        assert np.all(np.isfinite(pred))
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        assert rmse < y_std * 0.75, f"Special mode {extra} failed to learn: rmse={rmse} vs std={y_std}"

    # High-cardinality categorical (> 256 stored bins) still cleanly refuses quantized training on CUDA,
    # while succeeding in non-quantized global-memory mode even alongside max_bin=511 numericals.
    X_hc = np.column_stack([rng.standard_normal((n, 6)), rng.integers(0, 320, size=(n, 1))]).astype(np.float32)
    with pytest.raises(flc.basic.FalcataError, match="categorical feature has more than 256"):
        flc.train(
            {
                "objective": "regression",
                "device_type": "cuda",
                "max_bin": 511,
                "quant_mode": "fixedpoint",
                "use_quantized_grad": True,
                "verbose": -1,
            },
            _make_dataset(X_hc, y, 511, cat_cols=[6]),
            num_boost_round=5,
        )
    bst_hc = flc.train(
        {
            "objective": "regression",
            "device_type": "cuda",
            "max_bin": 511,
            "quant_mode": "none",
            "use_quantized_grad": False,
            "verbose": -1,
        },
        _make_dataset(X_hc, y, 511, cat_cols=[6]),
        num_boost_round=5,
    )
    assert np.all(np.isfinite(bst_hc.predict(X_hc)))

    # vector_leaf multi-target refuses >256 stored numerical bins cleanly.
    y_mr = rng.standard_normal((n, 3)).astype(np.float32)
    with pytest.raises(flc.basic.FalcataError, match="256 histogram bins"):
        flc.train(
            {
                "objective": "multi_regression",
                "num_class": 3,
                "tree_mode": "vector_leaf",
                "device_type": "cuda",
                "max_bin": 511,
                "quant_mode": "none",
                "use_quantized_grad": False,
                "verbose": -1,
            },
            flc.Dataset(X, label=y_mr, params={"max_bin": 511, "verbose": -1}),
            num_boost_round=3,
        )


def test_diverse_ensemble_cuda_auto_max_bin_end_to_end():
    rng = np.random.default_rng(404)
    n = 1500
    X = rng.standard_normal((n, 8)).astype(np.float32)
    y = (np.sin(X[:, 0] * 2.0) + 0.5 * X[:, 1] ** 2 + 0.2 * rng.standard_normal(n)).astype(np.float32)
    ens = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=10,
        include_oblique=False,
        include_linear_trees=False,
        device_type="cuda",
        auto_max_bin=True,
        seed=42,
    ).fit(X, y)
    assert ens.auto_max_bin_ == 1023
    bst = ens.to_booster()
    np.testing.assert_allclose(ens.predict(X[:50]), bst.predict(X[:50]), rtol=1e-5, atol=1e-5)

    # Un-capped >255-category column (skewed so max_bin=255 stays <= 255 bins while max_bin=1023
    # would retain >256 bins) with cat_ctr=False + deterministic=True must keep auto_max_bin_=255
    # on CUDA so quantized/deterministic training never fails due to categorical retention widening.
    pd = pytest.importorskip("pandas")
    # 5 major categories (4220 rows) + 260 tail categories x 3 rows (780 rows) = 5000 rows:
    # top 250 categories already cover 99.1% of rows, so max_bin=255 stops at 255 bins (<=256),
    # while max_bin=1023 would retain all 266 bins (>256) and fail quantized/deterministic mode.
    cat_col = np.concatenate(
        [np.repeat(np.arange(5, dtype=np.int32), 844), np.repeat(np.arange(5, 265, dtype=np.int32), 3)]
    )
    n_hc = len(cat_col)
    num_block = rng.standard_normal((n_hc, 5)).astype(np.float32)
    X_hc = pd.DataFrame({f"f{i}": num_block[:, i] for i in range(5)})
    X_hc["cat_hc"] = pd.Categorical([f"c_{c}" for c in cat_col])
    y_hc = (num_block[:, 0] + (cat_col % 5) * 0.3 + 0.2 * rng.standard_normal(n_hc)).astype(np.float32)
    ens_hc = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=20,
        early_stopping_rounds=10,
        cat_ctr=False,
        include_oblique=False,
        include_linear_trees=False,
        device_type="cuda",
        auto_max_bin=True,
        base_params={"deterministic": True},
        seed=42,
    ).fit(X_hc, y_hc)
    assert ens_hc.auto_max_bin_ == 255
    assert np.all(np.isfinite(ens_hc.predict(X_hc.iloc[:50])))

# coding: utf-8
"""The warp-per-task quantized level finder must pick exactly the splits of the block kernel.

cuda_plan key warp_find switches the quantized per-level split finder between one warp per (task, leaf) and one
256-thread block per (task, leaf). Both scan the same integer histograms with the same fp64 gain math, so the
trained model must be byte-identical whichever runs. The sweep covers what the warp kernel branches on: 16- and
32-bit leaf histograms, forward and reverse scans, NaN handling, a stored or unstored most-frequent bin (with NaN
handling, the forward scan then rebuilds bin 0 from the leaf total), unused features, the bagging ridge,
max_delta_step-capped gains (including out-of-range fallback) and min-gain cutoffs, objectives with
non-constant hessians (imbalanced binary, multiclass), and both tiers of the warp kernel (tasks of at most 8 scan
positions as 4-lane groups, wider ones a warp each, and a dataset mixing both in one launch), their boundary widths
(8/9, 64/65 and 128/129 positions) and a mixed dataset's trees that draw only narrow tasks. Every cuda_plan key of
the warp kernel, flipped off, must train the default's model too. Only the deterministic (quantized) modes are
compared.
"""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)

BASE = {
    "objective": "regression",
    "device_type": "cuda",
    "num_leaves": 63,
    "max_depth": 8,
    "min_data_in_leaf": 20,
    "learning_rate": 0.1,
    "verbosity": -1,
    "seed": 5,
}


def _data(kind, rows, seed, objective="regression"):
    rng = np.random.default_rng(seed)
    if kind == "dense":  # float features, up to 255 bins
        X = rng.standard_normal((rows, 30)).astype(np.float32)
    elif kind == "fewbin":  # 5 values, zero most frequent: its bin is not stored (mfb_offset 1)
        X = rng.integers(0, 5, size=(rows, 40)).astype(np.float32)
        X[rng.random(X.shape) < 0.04] = 0.0  # zero 23%, others 19%: under the 25% sparse-rows threshold
    elif kind == "nan":  # NaN in half the columns: forward and reverse scans with NaN handling
        X = rng.standard_normal((rows, 30)).astype(np.float32)
        X[:, :15][rng.random((rows, 15)) < 0.2] = np.nan
    elif kind == "nan-mfb0":  # fewbin with NaN in half the columns: NaN handling AND an unstored bin 0 (mfb_offset 1)
        X = rng.integers(0, 5, size=(rows, 40)).astype(np.float32)
        X[rng.random(X.shape) < 0.04] = 0.0
        X[:, :20][rng.random((rows, 20)) < 0.2] = np.nan
    elif kind == "mixed":  # both tiers in one launch: 2- and 5-value columns, 12-, 40- and 100-value ones, floats
        X = np.column_stack(
            [rng.integers(0, k, size=(rows, n)) for k, n in ((2, 6), (5, 6), (12, 4), (40, 2), (100, 2))]
            + [rng.standard_normal((rows, 6))]
        ).astype(np.float32)
        X[:, 16:][rng.random((rows, X.shape[1] - 16)) < 0.1] = np.nan
    elif kind == "boundwidth":  # the tier boundaries: k values as 0..k-1, 1..k and 1..k with NaN, for k = 8, 9,
        # 64, 65, 128, 129 (8-11, 64-67, 128-131 bins: tasks of 8 and 9, 64 and 65, 128 and 129 scan positions), then
        # two floats
        cols = []
        for k in (8, 9, 64, 65, 128, 129):
            nan_col = rng.integers(1, k + 1, size=rows).astype(np.float32)
            nan_col[rng.random(rows) < 0.15] = np.nan
            cols += [rng.integers(0, k, size=rows), rng.integers(1, k + 1, size=rows), nan_col]
        X = np.column_stack(cols + [rng.standard_normal((rows, 2))]).astype(np.float32)
    elif kind == "narrowplus":  # 57 columns of 2, 4 or 6 values (1..v, dense rows) and one of 33 values: sampled at
        # feature_fraction 0.2, most trees draw only narrow tasks of this mixed dataset (the launch without wide units
        # over the narrow-first order list), some the 33-value one too
        X = np.column_stack(
            [rng.integers(1, k + 1, size=(rows, 19)) for k in (2, 4, 6)] + [rng.integers(1, 34, size=(rows, 1))]
        ).astype(np.float32)
    else:
        raise ValueError(kind)
    w = rng.standard_normal(min(8, X.shape[1]))
    y = np.nan_to_num(X[:, : len(w)]) @ w + rng.standard_normal(rows)
    if objective == "binary":  # about 5% positives
        y = (y > np.quantile(y, 0.95)).astype(np.float32)
    elif objective == "multiclass":
        y = np.digitize(y, np.quantile(y, [0.5, 0.85])).astype(np.float32)
    return X, y.astype(np.float32)


def _train(kind, rows, params, seed=0, rounds=12, X=None, y=None):
    if X is None:
        X, y = _data(kind, rows, seed, params.get("objective", "regression"))
    p = {**BASE, **params}
    model = flc.train(p, flc.Dataset(X, label=y, params=p), num_boost_round=rounds).model_to_string()
    # the parameter dump records the plan string itself
    return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.M)


CONFIGS = [
    pytest.param({}, id="plain"),
    pytest.param({"bagging_fraction": 0.7, "bagging_freq": 1}, id="bagging-ridge"),
    pytest.param({"max_delta_step": 0.5}, id="max-delta-step"),
    pytest.param({"lambda_l2": 2.0, "min_gain_to_split": 0.05}, id="l2-min-gain"),
    pytest.param({"feature_fraction": 0.5}, id="feature-sampling"),
    pytest.param({"min_data_in_leaf": 2000}, id="large-min-data"),
]


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize("kind", ["dense", "fewbin", "nan", "nan-mfb0", "mixed", "boundwidth"])
@pytest.mark.parametrize("config", CONFIGS)
def test_warp_find_is_bit_identical_cuda(kind, config, quant):
    params = {"quant_mode": quant, **config}
    rows = 60_001
    warp = _train(kind, rows, {**params, "cuda_plan": "auto"})
    block = _train(kind, rows, {**params, "cuda_plan": "auto,warp_find:off"})
    assert warp == block


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize("kind", ["dense", "fewbin", "nan", "nan-mfb0"])
@pytest.mark.parametrize(
    "objective",
    [
        pytest.param({"objective": "binary"}, id="binary-imbalanced"),
        pytest.param({"objective": "multiclass", "num_class": 3}, id="multiclass"),
    ],
)
def test_warp_find_is_bit_identical_with_non_constant_hessians_cuda(kind, objective, quant):
    """Regression has a constant hessian; these exercise the pruning bound and count gates on varying ones."""
    params = {"quant_mode": quant, **objective}
    rows = 60_001
    warp = _train(kind, rows, {**params, "cuda_plan": "auto"}, rounds=8)
    block = _train(kind, rows, {**params, "cuda_plan": "auto,warp_find:off"}, rounds=8)
    assert warp == block


WARP_FIND_KEYS = [
    "warp_find_mid_ppl",
    "find_prune_fp32",
    "find_prune_sure",
    "find_select_int",
    "find_compact_survivors",
]


@_REQUIRES_CUDA
@pytest.mark.parametrize("kind", ["dense", "nan", "mixed", "boundwidth"])
@pytest.mark.parametrize(
    "plan",
    [pytest.param(f"{key}:off", id=key) for key in WARP_FIND_KEYS]
    + [pytest.param(",".join(f"{key}:off" for key in WARP_FIND_KEYS), id="all-off")],
)
def test_warp_find_keys_are_bit_identical_cuda(kind, plan):
    """Each cuda_plan key of the warp kernel's wide tier, and all of them, off: the default's model."""
    params = {"quant_mode": "stochastic", "objective": "binary"}
    rows = 60_001
    default = _train(kind, rows, {**params, "cuda_plan": "auto"}, rounds=8)
    flipped = _train(kind, rows, {**params, "cuda_plan": f"auto,{plan}"}, rounds=8)
    assert default == flipped


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant", ["stochastic", "fixedpoint"])
def test_warp_find_narrow_only_trees_are_bit_identical_cuda(quant):
    """A mixed dataset's trees that draw only narrow tasks take the launch without wide units over the order list."""
    params = {"quant_mode": quant, "feature_fraction": 0.2}
    warp = _train("narrowplus", 60_001, {**params, "cuda_plan": "auto"}, rounds=16)
    block = _train("narrowplus", 60_001, {**params, "cuda_plan": "auto,warp_find:off"}, rounds=16)
    assert warp == block


@_REQUIRES_CUDA
def test_warp_find_is_bit_identical_with_32bit_leaf_histograms_cuda():
    """Large leaves use 32-bit histogram bins (int64 packing); a few large leaves keep them in play."""
    params = {"quant_mode": "fixedpoint", "num_leaves": 15, "max_depth": 4}
    warp = _train("dense", 1_200_000, {**params, "cuda_plan": "auto"}, rounds=6)
    block = _train("dense", 1_200_000, {**params, "cuda_plan": "auto,warp_find:off"}, rounds=6)
    assert warp == block


_PROBE = """
import sys
sys.path.insert(0, {here!r})
import numpy as np
from test_warp_find import _data, _train
X, y = _data({kind!r}, 20_000, 0, {params!r}.get("objective", "regression"))
params = {{"quant_mode": "stochastic", "verbosity": 1, **{params!r}}}
if {categorical!r}:
    X = np.column_stack([X, np.random.default_rng(1).integers(0, 6, size=len(y))]).astype(np.float32)
    params["categorical_feature"] = [X.shape[1] - 1]
_train(None, 0, params, X=X, y=y, rounds={rounds!r})
"""


def _finder_kernels(kind, categorical, params, rounds=2):
    code = _PROBE.format(
        here=os.path.dirname(os.path.abspath(__file__)),
        kind=kind,
        categorical=categorical,
        params=params,
        rounds=rounds,
    )
    env = {**os.environ, "FALCATA_DEBUG": "diag"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    found = re.findall(r"split finder: (\S+) kernel for this tree's quantized levels(.*)", out)
    return [f"{kernel}{tier}" for kernel, tier in found]


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    ("kind", "categorical", "params", "kernel"),
    [
        pytest.param("dense", False, {}, "warp (tier: wide)", id="dense"),
        pytest.param("fewbin", False, {}, "warp (tier: few-position)", id="fewbin"),
        pytest.param("nan", False, {}, "warp (tier: wide)", id="nan"),
        # every other task of this dataset is eligible too, so one unsupported scan would turn the whole run "block"
        pytest.param("nan-mfb0", False, {}, "warp (tier: few-position)", id="nan-mfb0"),
        pytest.param("mixed", False, {}, "warp (tier: few-position + wide)", id="mixed"),
        pytest.param("mixed", False, {"feature_fraction": 0.5}, "warp (tier: few-position + wide)", id="mixed-sampled"),
        pytest.param("boundwidth", False, {}, "warp (tier: few-position + wide)", id="boundwidth"),
        pytest.param("dense", False, {"objective": "binary"}, "warp (tier: wide)", id="binary"),
        pytest.param("dense", False, {"objective": "multiclass", "num_class": 3}, "warp (tier: wide)", id="multiclass"),
        pytest.param("dense", False, {"cuda_plan": "auto,warp_find:off"}, "block", id="warp_find-off"),
        pytest.param("dense", False, {"cuda_precision": "fp32"}, "warp (tier: wide)", id="fp32-gain"),
        pytest.param(
            "dense",
            False,
            {"cuda_precision": "fp32", "cuda_plan": "auto,warp_find_fp32:off"},
            "block",
            id="fp32-gain-warp-off",
        ),
        pytest.param("dense", True, {}, "warp+block (tier: wide)", id="categorical"),
        pytest.param("dense", True, {"cuda_plan": "auto,warp_find_mixed_cat:off"}, "block", id="categorical-mixed-off"),
    ],
)
def test_datasets_reach_the_intended_finder_cuda(kind, categorical, params, kernel):
    """The bit-identity sweep only means something if its launches take the kernel they are meant to exercise."""
    kernels = _finder_kernels(kind, categorical, params)
    assert kernels, "no split-finder launch was logged"
    assert all(k == kernel for k in kernels), kernels


@_REQUIRES_CUDA
@pytest.mark.parametrize("max_delta_step", [0.01, 0.5, 1e-13])
@pytest.mark.parametrize("kind", ["dense", "nan"])
def test_warp_find_max_delta_step_pruning_bit_identical_cuda(kind, max_delta_step):
    """Tight caps, moderate caps, and out-of-range fallback match both block and find_prune_fp32:off."""
    params = {"quant_mode": "stochastic", "objective": "binary", "max_delta_step": max_delta_step}
    rows = 60_001
    default = _train(kind, rows, {**params, "cuda_plan": "auto"}, rounds=8)
    no_prune = _train(kind, rows, {**params, "cuda_plan": "auto,find_prune_fp32:off"}, rounds=8)
    block = _train(kind, rows, {**params, "cuda_plan": "auto,warp_find:off"}, rounds=8)
    assert default == no_prune == block


@_REQUIRES_CUDA
def test_narrow_only_trees_take_the_narrow_launch_cuda():
    """narrowplus at feature_fraction 0.2: both launches of the mixed dataset occur, the narrow-only one included."""
    kernels = _finder_kernels("narrowplus", False, {"feature_fraction": 0.2}, rounds=16)
    assert set(kernels) == {"warp (tier: few-position)", "warp (tier: few-position + wide)"}, kernels


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_warp_find_coalesced_many_survivors_bit_identical_cuda(quant_mode):
    """Many near-tied wide candidates force total_blk > 32 (>128 across 4 warps) and match block bit-for-bit."""
    rng = np.random.default_rng(123)
    n_rows = 4096
    n_cols = 8
    # 200 distinct uniform values per feature -> wide tier (G=32, PPL=8); near-constant target causes
    # almost every threshold to tie within kRel = 1e-5, driving total_blk well past 32 (and past 128).
    x = np.column_stack([np.tile(np.arange(200, dtype=np.float32), n_rows // 200 + 1)[:n_rows] for _ in range(n_cols)])
    for c in range(n_cols):
        rng.shuffle(x[:, c])
    y = np.full(n_rows, 0.5, dtype=np.float32)
    y[:64] = 0.5 + 1e-4
    y[64:128] = 0.5 - 1e-4

    def _run(plan: str) -> str:
        dtrain = flc.Dataset(x, label=y, params={"max_bin": 255, "device_type": "cuda"}).construct()
        params = {
            "device_type": "cuda",
            "objective": "regression",
            "quant_mode": quant_mode,
            "num_leaves": 31,
            "max_depth": 6,
            "min_data_in_leaf": 20,
            "learning_rate": 0.1,
            "seed": 7,
            "verbose": -1,
            "cuda_plan": plan,
        }
        model = flc.train(params, dtrain, num_boost_round=6).model_to_string()
        return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.M)

    coalesced = _run("auto,find_split_small:off")
    no_prune = _run("auto,find_split_small:off,find_prune_fp32:off")
    block = _run("auto,warp_find:off")
    assert coalesced == no_prune == block


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_warp_find_zero_gradient_side_bit_identical_cuda(quant_mode):
    """Wide features with exact zero-gradient prefix/suffix sides exercise the g==0 shortcut bit-identically."""
    n_rows = 4096
    n_cols = 8
    bins = np.repeat(np.arange(128, dtype=np.float32), n_rows // 128)
    x = np.column_stack([bins for _ in range(n_cols)])
    # Lower 64 bins have exact +1 / -1 balanced residuals (sum g == 0.0 on every prefix in the lower half);
    # upper 64 bins carry a clear signal so valid splits exist and zero-gradient bins are pruned/evaluated.
    y = np.zeros(n_rows, dtype=np.float32)
    half = n_rows // 2
    y[:half:2] = 1.0
    y[1:half:2] = -1.0
    y[half:] = np.where(bins[half:] >= 96, 2.0, -0.5)

    def _run(plan: str) -> str:
        dtrain = flc.Dataset(x, label=y, params={"max_bin": 255, "device_type": "cuda"}).construct()
        params = {
            "device_type": "cuda",
            "objective": "regression",
            "quant_mode": quant_mode,
            "num_leaves": 31,
            "max_depth": 6,
            "min_data_in_leaf": 20,
            "learning_rate": 0.1,
            "seed": 11,
            "verbose": -1,
            "cuda_plan": plan,
        }
        model = flc.train(params, dtrain, num_boost_round=6).model_to_string()
        return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.M)

    coalesced = _run("auto,find_split_small:off")
    no_prune = _run("auto,find_split_small:off,find_prune_fp32:off")
    block = _run("auto,warp_find:off")
    assert coalesced == no_prune == block

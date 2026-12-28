"""The Python side of the native CUDA predictor: device and input routing, input conversion, predict_many.

What the engine computes (every model kind, layout and kernel shape against the CPU predictor, TreeSHAP, the default
mode's pairwise sum, the cost rule's inputs) is checked in tests/cpp_tests/test_cuda_predictor.cpp.
``_pairwise_reference`` builds the default mode's sum from the CPU predictor's per-iteration scores; comparisons with
it, and with the CPU predictor in deterministic mode, are exact.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import falcata as lgb
from falcata import basic

# The device probe initializes CUDA, so it runs inside a test (in the child under pytest --forked), never at import:
# a pytest parent that initialized CUDA while collecting leaves every forked child unable to use the GPU.
_NO_CUDA_PREDICTOR = "the CUDA predictor needs a CUDA build and a GPU"


@pytest.fixture
def cuda_predictor():
    if not basic._cuda_predictor_usable():
        pytest.skip(_NO_CUDA_PREDICTOR)


requires_cuda = pytest.mark.usefixtures("cuda_predictor")


def test_cpu_build_refuses_cuda_device():
    """Without a usable CUDA predictor, device='cuda' is an error and device=None predicts on the CPU."""
    if basic._cuda_predictor_usable():
        pytest.skip("this build and machine can run the CUDA predictor")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    booster = lgb.train(
        {"objective": "regression", "device_type": "cpu", "verbose": -1},
        lgb.Dataset(X, X[:, 0]),
        num_boost_round=3,
    )
    booster.params["device_type"] = "cuda"
    np.testing.assert_array_equal(booster.predict(X), booster.predict(X, device="cpu"))
    with pytest.raises(lgb.basic.FalcataError, match="CUDA"):
        booster.predict(X, device="cuda")


def test_device_argument_is_checked():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    booster = lgb.train(
        {"objective": "regression", "verbose": -1, "device_type": "cpu"},
        lgb.Dataset(X, X[:, 0]),
        2,
    )
    with pytest.raises(ValueError, match="device must be"):
        booster.predict(X, device="tpu")


def test_use_fil_was_removed():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    booster = lgb.train(
        {"objective": "regression", "verbose": -1, "device_type": "cpu"},
        lgb.Dataset(X, X[:, 0]),
        2,
    )
    with pytest.raises(TypeError, match="use_fil"):
        booster.predict(X, use_fil=True)


# --------------------------------------------------------------------------- model zoo


def _features(rng, n, d, *, nan_frac=0.1, zero_frac=0.1, categorical=()):
    X = rng.normal(size=(n, d))
    X[rng.random((n, d)) < zero_frac] = 0.0
    X[rng.random((n, d)) < nan_frac] = np.nan
    for c in categorical:
        X[:, c] = rng.integers(0, 40, size=n)
        X[rng.random(n) < 0.05, c] = np.nan
        X[rng.random(n) < 0.02, c] = -3  # negative categories go right
    return X


def _base(device="cpu", **extra):
    params = {
        "verbose": -1,
        "device_type": device,
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "learning_rate": 0.3,
        "seed": 7,
        "deterministic": True,
        "num_threads": 4,
    }
    params.update(extra)
    return params


class _Zoo(dict):
    """Small models of the kinds the routing tests use, each trained when a test first asks for it."""

    def __missing__(self, name):
        rng = np.random.default_rng(20261117)
        n = 2000
        X = _features(rng, n, 12)
        y = np.nansum(X[:, :3], axis=1) + 0.1 * rng.normal(size=n)
        yb = (y > 0).astype(float)
        yk = np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75])).astype(float)
        Xc = _features(rng, n, 8, categorical=(1, 4))
        yc = np.nan_to_num(Xc[:, 1]) % 3 + np.nan_to_num(Xc[:, 0])
        params, data, label, ds_kwargs = {
            "regression": (_base(objective="regression"), X, y, {}),
            "regression_zero_missing": (
                _base(objective="regression", zero_as_missing=True),
                X,
                y,
                {},
            ),
            "binary": (_base(objective="binary"), X, yb, {}),
            "multiclass": (_base(objective="multiclass", num_class=4), X, yk, {}),
            "rf": (
                _base(
                    objective="regression",
                    boosting="rf",
                    bagging_fraction=0.5,
                    bagging_freq=1,
                ),
                X,
                y,
                {},
            ),
            "linear_tree": (
                _base(objective="regression", linear_tree=True),
                np.nan_to_num(X),
                y,
                {},
            ),
            "categorical": (
                _base(objective="regression", max_cat_to_onehot=1),
                Xc,
                yc,
                {"categorical_feature": [1, 4]},
            ),
            "deep": (
                _base(
                    objective="regression",
                    num_leaves=255,
                    min_data_in_leaf=1,
                    max_depth=-1,
                ),
                X,
                y,
                {},
            ),
            "stumps": (_base(objective="regression", num_leaves=2), X, y, {}),
        }[name]
        booster = lgb.train(params, lgb.Dataset(data, label, **ds_kwargs), num_boost_round=25)
        self[name] = (booster, data)
        return self[name]


@pytest.fixture(scope="module")
def zoo():
    if not basic._cuda_predictor_usable():
        pytest.skip(_NO_CUDA_PREDICTOR)
    return _Zoo()


def _assert_same(booster, X, **kwargs):
    """The deterministic mode equals the CPU predictor bit for bit."""
    cpu = booster.predict(X, device="cpu", **kwargs)
    gpu = booster.predict(X, device="cuda", deterministic=True, **kwargs)
    assert type(gpu) is type(cpu)
    assert gpu.shape == cpu.shape, (gpu.shape, cpu.shape)
    assert gpu.dtype == cpu.dtype, (gpu.dtype, cpu.dtype)
    np.testing.assert_array_equal(gpu, cpu)


def _pairwise_reference(booster, X, start_iteration=0, num_iteration=-1):
    """The default mode's raw scores, from the CPU predictor's score of each iteration alone (0.0 + v = v exactly).

    Each output: groups of 8 consecutive iterations of the range added in order from 0.0, then pairs of group sums
    (0, 1), (2, 3), ..., pairs of those, and so on; an odd last element is paired with 0.0, which changes nothing.
    """
    total = booster.current_iteration()
    start = min(max(start_iteration, 0), total)
    end = total if num_iteration is None or num_iteration <= 0 else min(total, start + num_iteration)
    n = X.shape[0]
    k = booster.num_model_per_iteration()
    per_iteration = [
        np.asarray(booster.predict(X, device="cpu", raw_score=True, start_iteration=it, num_iteration=1)).reshape(n, k)
        for it in range(start, end)
    ]
    sums = []
    for g in range(0, len(per_iteration), 8):
        acc = np.zeros((n, k))
        for v in per_iteration[g : g + 8]:
            acc = acc + v
        sums.append(acc)
    if not sums:
        sums = [np.zeros((n, k))]
    while len(sums) > 1:
        if len(sums) % 2:
            sums.append(np.zeros((n, k)))
        sums = [sums[i] + sums[i + 1] for i in range(0, len(sums), 2)]
    return sums[0].reshape(n) if k == 1 else sums[0]


@requires_cuda
def test_non_contiguous_and_empty_inputs(zoo):
    booster, X = zoo["multiclass"]
    reg, X_reg = zoo["regression"]
    _assert_same(reg, X_reg[:8], pred_leaf=True, num_iteration=1)
    _assert_same(reg, X_reg[:8], pred_leaf=True, start_iteration=24, num_iteration=5)
    _assert_same(reg, X_reg[:8], pred_leaf=True, start_iteration=30, num_iteration=2)
    _assert_same(booster, X[::3, :], raw_score=True)
    _assert_same(booster, X[:0], raw_score=True)
    _assert_same(booster, X[:0], pred_leaf=True)
    _assert_same(booster, X[:1])
    # other layouts and dtypes are converted here: every dtype but float64 is read as float32
    _assert_same(booster, np.asfortranarray(X[:200], dtype=np.float32), raw_score=True)
    _assert_same(
        booster,
        np.nan_to_num(X[:200], posinf=100, neginf=-100).astype(np.int16),
        raw_score=True,
    )


@requires_cuda
def test_refused_contributions_raise(zoo):
    """Linear trees and vector-leaf models raise FalcataError for pred_contrib on CUDA."""
    linear, X_lin = zoo["linear_tree"]
    with pytest.raises(lgb.basic.FalcataError, match="linear trees"):
        linear.predict(X_lin[:10], device="cuda", pred_contrib=True)
    rng = np.random.default_rng(11)
    X_vec = rng.normal(size=(120, 4))
    y_vec = np.column_stack([X_vec[:, 0], X_vec[:, 1]])
    vector = lgb.train(
        _base(objective="multi_regression", num_class=2, tree_mode="vector_leaf"),
        lgb.Dataset(X_vec, y_vec),
        num_boost_round=2,
    )
    with pytest.raises(lgb.basic.FalcataError, match="vector-leaf"):
        vector.predict(X_vec[:10], device="cuda", pred_contrib=True)


# --------------------------------------------------------------------------- device=None on host arrays


def _estimate(**overrides):
    kwargs = {
        "nrow": 100_000,
        "ncol": 50,
        "in_itemsize": 4,
        "out_bytes_per_row": 8,
        "splits_per_row": 1000.0,
        "free_device_bytes": float(16 << 30),
        "num_trees": 200,
        "packed": True,
        "loaded": True,
        "threads": 16,
    }
    kwargs.update(overrides)
    return basic._auto_cuda_estimate(**kwargs)


def test_auto_estimate_both_sides_of_the_threshold(monkeypatch):
    """More work per row tips a request to the GPU; less (or more bytes per unit of work) keeps it on the CPU."""
    # copies at PCIe speed: within one shared memory the GPU can win this shape at any depth
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "gpu_copy_bytes_per_s", 10e9)
    assert _estimate(splits_per_row=20_000.0)["device"] == "cuda"
    assert _estimate(nrow=100, splits_per_row=50.0)["device"] == "cpu"
    # find the boundary in rows x splits for one shape and check both of its sides
    lo, hi = 1.0, 1e7
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if _estimate(splits_per_row=mid)["device"] == "cuda":
            hi = mid
        else:
            lo = mid
    assert _estimate(splits_per_row=hi * 1.01)["device"] == "cuda"
    assert _estimate(splits_per_row=lo * 0.99)["device"] == "cpu"
    # the same work over wide rows: the copy outweighs it
    assert _estimate(splits_per_row=hi * 1.01, ncol=50_000, nrow=1000)["device"] == "cpu"


def test_auto_estimate_uses_the_hosts_constants():
    """A mid-size batch goes to a Tegra SoC's GPU, whose calls cost far less than the 3 ms of a discrete one."""
    family = Path("/sys/devices/soc0/family")
    tegra = family.is_file() and family.read_text().strip() == "Tegra"
    assert (basic._AUTO_CUDA_COST["gpu_call_s"] < 0.001) == tegra
    batch = {"nrow": 5000, "ncol": 30, "splits_per_row": 900.0, "threads": 14}
    assert _estimate(**batch)["device"] == ("cuda" if tegra else "cpu")


def test_auto_estimate_first_prediction_pays_the_kernel_load():
    """A request the GPU wins once its kernels are loaded can lose while they are not (the first CUDA prediction of
    a process), and packing the model counts until it is packed."""
    lo, hi = 1.0, 1e7
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if _estimate(nrow=20_000, splits_per_row=mid)["device"] == "cuda":
            hi = mid
        else:
            lo = mid
    warm = _estimate(nrow=20_000, splits_per_row=hi * 1.01)
    cold = _estimate(nrow=20_000, splits_per_row=hi * 1.01, loaded=False)
    unpacked = _estimate(nrow=20_000, splits_per_row=hi * 1.01, packed=False, num_trees=100_000)
    assert warm["device"] == "cuda"
    assert cold["device"] == "cpu"
    assert cold["cuda_s"] > warm["cuda_s"]
    assert unpacked["device"] == "cpu"
    assert unpacked["cuda_s"] > warm["cuda_s"]


def test_auto_estimate_device_memory_limits():
    """The GPU is never chosen when the call's buffers exceed the fixed cap or the share of the free memory."""
    c = basic._AUTO_CUDA_COST
    heavy = {"splits_per_row": 1e6}
    assert _estimate(**heavy)["device"] == "cuda"
    rows_over_cap = int(c["max_buffer_bytes"] // (50 * 4 + 8)) + 1
    over = _estimate(nrow=rows_over_cap, **heavy)
    assert over["device"] == "cpu"
    assert not over["fits"]
    tight = _estimate(
        free_device_bytes=float(100_000 * (50 * 4 + 8)) / c["max_free_fraction"] * 0.99,
        **heavy,
    )
    assert tight["device"] == "cpu"
    assert not tight["fits"]
    assert _estimate(free_device_bytes=-1.0, **heavy)["device"] == "cpu"


def test_auto_estimate_more_cpu_threads_favour_the_cpu():
    lo, hi = 1.0, 1e7
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if _estimate(splits_per_row=mid, threads=16)["device"] == "cuda":
            hi = mid
        else:
            lo = mid
    assert _estimate(splits_per_row=hi * 1.01, threads=16)["device"] == "cuda"
    assert _estimate(splits_per_row=hi * 1.01, threads=64)["device"] == "cpu"


def test_cpu_predict_threads(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert basic._cpu_predict_threads({"num_threads": 3}) == 3
    assert basic._cpu_predict_threads({"n_jobs": 5}) == 5
    assert basic._cpu_predict_threads({}) >= 1
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    assert basic._cpu_predict_threads({}) == 7
    assert basic._cpu_predict_threads({"num_threads": 2}) == 2


def _cost_inputs(booster, start=0, num=-1, what=3, params=""):
    values = (basic.ctypes.c_double * 3)()
    basic._safe_call(
        basic._LIB.FLC_BoosterCUDAPredictCostInputs(
            booster._handle,
            basic.ctypes.c_int(start),
            basic.ctypes.c_int(num),
            basic._c_str(params) if params else basic._EMPTY_C_STR,
            basic.ctypes.c_int(what),
            values,
        )
    )
    return list(values)


def test_auto_rule_touches_the_device_last(monkeypatch):
    """A request over the buffer cap stops at Stage 0 (no tree walk, no CUDA); one the CPU wins even against a warm
    GPU stops at Stage 1 (host splits only, no CUDA); only a request the GPU could win reaches Stage 2 (CUDA query)."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 5)).astype(np.float32)
    booster = lgb.train(_base(objective="regression"), lgb.Dataset(X, X[:, 0]), num_boost_round=4)
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "max_buffer_bytes", 1000)
    assert not booster._auto_predict_on_cuda(X, 0, -1, basic._C_API_PREDICT_NORMAL, {})
    assert not booster._last_auto_predict["fits"]
    assert booster._last_auto_predict["probe_stage"] == 0
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "max_buffer_bytes", 256 << 20)
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
    assert not booster._auto_predict_on_cuda(X, 0, -1, basic._C_API_PREDICT_NORMAL, {})
    assert booster._last_auto_predict["probe_stage"] == 1
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    on_cuda = booster._auto_predict_on_cuda(X, 0, -1, basic._C_API_PREDICT_NORMAL, {})
    usable = basic._cuda_predictor_usable()
    assert booster._last_auto_predict["probe_stage"] == (2 if usable else 1)
    assert on_cuda == usable


_CPU_ROUTED_PREDICT = r"""
import ctypes
import json
import os
import sys

import numpy as np

import falcata as lgb
from falcata import basic

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 5))
trained = lgb.train(
    {"objective": "regression", "device_type": "cpu", "verbose": -1, "num_threads": 2},
    lgb.Dataset(X, np.ascontiguousarray(X[:, 0])),
    5,
)
text = trained.model_to_string().replace("[device_type: cpu]", "[device_type: cuda]")
assert "[device_type: cuda]" in text
loaded = lgb.Booster(model_str=text)
assert loaded._trained_on_cuda()
ref = trained.predict(X, device="cpu")
ok = {}
# a small request: the CPU wins even against a warm GPU with the model packed
ok["small"] = bool(np.array_equal(loaded.predict(X), ref)) and loaded._last_auto_predict["device"] == "cpu"
ok["small_es"] = (
    bool(np.array_equal(loaded.predict(X, pred_early_stop=True), ref))
    and loaded._last_auto_predict["device"] == "cpu"
)
# over the buffer cap, with a margin that would otherwise always choose the GPU
basic._AUTO_CUDA_COST["margin"] = 0.0
basic._AUTO_CUDA_COST["max_buffer_bytes"] = 1000
ok["cap"] = bool(np.array_equal(loaded.predict(X), ref)) and not loaded._last_auto_predict["fits"]
basic._AUTO_CUDA_COST["max_buffer_bytes"] = 256 << 20
# contributions and non-numpy inputs never reach the estimate
loaded.predict(X[:20], pred_contrib=True)
loaded.predict(X[:20].tolist())
# the CPU predictor itself, explicitly and for a CPU-configured model: no GPU probe of an unset device_type
ok["cpu"] = bool(np.array_equal(loaded.predict(X, device="cpu"), ref)) and bool(np.array_equal(trained.predict(X), ref))
# a gpu_device_id on a CPU-routed request: the cost query reads it only for a request headed for the GPU
basic._AUTO_CUDA_COST["margin"] = float("inf")
ok["gpu_device_id"] = bool(np.array_equal(loaded.predict(X, gpu_device_id=0), ref))
# the C API's CPU predictor called directly, with no parameters (device_type unset) and with training parameters
out = np.empty(X.shape[0], dtype=np.float64)
out_len = ctypes.c_int64(0)
data = np.ascontiguousarray(X, dtype=np.float64)
for params in (b"", b"quant_mode=fixedpoint use_quantized_grad=true device_type=cuda"):
    basic._safe_call(
        basic._LIB.FLC_BoosterPredictForMat(
            loaded._handle,
            data.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(basic._C_API_DTYPE_FLOAT64),
            ctypes.c_int32(X.shape[0]),
            ctypes.c_int32(X.shape[1]),
            ctypes.c_int(1),
            ctypes.c_int(basic._C_API_PREDICT_NORMAL),
            ctypes.c_int(0),
            ctypes.c_int(-1),
            ctypes.c_char_p(params),
            ctypes.byref(out_len),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    ok["c_api_" + ("plain" if not params else "training_params")] = bool(np.array_equal(out, ref))
state = {"ok": ok, "probed": basic._CUDA_PREDICTOR_USABLE is not None, "libcuda": [], "nvidia_fds": []}
if sys.platform.startswith("linux"):
    with open("/proc/self/maps") as maps:
        state["libcuda"] = sorted({line.split()[-1] for line in maps if "libcuda.so" in line})
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/dev/nvidia"):
            state["nvidia_fds"].append(target)
print("PREDICT_STATE " + json.dumps(state))
"""


def test_cpu_routed_auto_predict_does_not_initialize_cuda():
    """predict(device=None) of a CUDA-configured model that ends on the CPU never initializes CUDA, and neither does
    the CPU predictor itself (device="cpu", a CPU-configured model, a gpu_device_id, the C API called directly with
    and without training parameters): a process that forks children which use the GPU must stay CUDA-free (a fresh
    interpreter; on Linux libcuda must not be mapped and no /dev/nvidia* device open)."""
    result = subprocess.run(
        [sys.executable, "-c", _CPU_ROUTED_PREDICT],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("PREDICT_STATE ")]
    assert lines, result.stdout[-4000:] + result.stderr[-4000:]
    state = json.loads(lines[-1].removeprefix("PREDICT_STATE "))
    assert state["ok"] == {
        "small": True,
        "small_es": True,
        "cap": True,
        "cpu": True,
        "gpu_device_id": True,
        "c_api_plain": True,
        "c_api_training_params": True,
    }
    assert not state["probed"], "a CPU-routed predict(device=None) probed the CUDA predictor"
    assert not state["libcuda"], f"a CPU-routed predict(device=None) loaded the CUDA driver: {state['libcuda']}"
    assert not state["nvidia_fds"], f"a CPU-routed predict(device=None) opened NVIDIA devices: {state['nvidia_fds']}"


# parameters a prediction may carry from training (the scikit-learn wrappers forward every estimator parameter):
# the CPU predictor parses them for prediction only, without the training checks that would refuse them on the CPU
_TRAINING_ONLY_PARAMS = (
    {"quant_mode": "fixedpoint"},
    {"use_quantized_grad": True},
    {"tree_mode": "vector_leaf"},
    {"device_type": "cuda"},
    {
        "quant_mode": "fixedpoint",
        "use_quantized_grad": True,
        "device_type": "cuda",
        "cuda_precision": "fp32",
    },
)


def test_sklearn_predict_forwards_training_only_params():
    """The scikit-learn wrappers pass every estimator parameter to Booster.predict: CUDA-only training parameters
    set on the estimator must not break, or change, its CPU predictions."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(500, 5))
    y = X[:, 0] - 2 * X[:, 1]
    reg = lgb.FalcataRegressor(n_estimators=6, num_leaves=7, device_type="cpu", verbose=-1).fit(X, y)
    ref = reg.booster_.predict(X, device="cpu")
    for params in _TRAINING_ONLY_PARAMS:
        reg.set_params(**params)
        np.testing.assert_array_equal(reg.predict(X), ref)
        np.testing.assert_array_equal(reg.predict(X, device="cpu"), ref)
        reg.set_params(
            device_type="cpu",
            quant_mode="auto",
            use_quantized_grad=False,
            tree_mode="scalar",
        )
    yc = (y > 0).astype(int)
    clf = lgb.FalcataClassifier(n_estimators=6, num_leaves=7, device_type="cpu", verbose=-1).fit(X, yc)
    ref = clf.predict_proba(X)
    clf.set_params(quant_mode="fixedpoint", use_quantized_grad=True, device_type="cuda")
    np.testing.assert_array_equal(clf.predict_proba(X, device="cpu"), ref)


def test_auto_rule_unreadable_device_means_cpu(monkeypatch):
    """Free memory that cannot be read (-1: an invalid gpu_device_id, a CPU build) never picks the GPU."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(600, 5)).astype(np.float32)
    booster = lgb.train(_base(objective="regression"), lgb.Dataset(X, X[:, 0]), num_boost_round=4)
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    assert not booster._auto_predict_on_cuda(X, 0, -1, basic._C_API_PREDICT_NORMAL, {"gpu_device_id": 4096})
    assert booster._last_auto_predict["free_device_bytes"] == -1.0
    assert not booster._last_auto_predict["fits"]


@requires_cuda
def test_auto_routing_follows_the_rules(zoo, monkeypatch):
    """device=None on a host array: the cost rule decides for a CUDA model; the result is the CPU predictor's bit
    for bit either way (the GPU adds in tree order unless deterministic=False is passed)."""
    booster, X = zoo["deep"]
    X = X.astype(np.float32)
    cpu = booster.predict(X, device="cpu", raw_score=True)
    booster.cuda_predict_stats = None
    booster.predict(X)  # trained with device_type=cpu: the CPU predictor, whatever the cost
    assert booster.cuda_predict_stats is None
    booster.params["device_type"] = "cuda"
    try:
        # the rule says CPU (the GPU estimate can never win against an infinite margin)
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
        booster.cuda_predict_stats = None
        np.testing.assert_array_equal(booster.predict(X, raw_score=True), cpu)
        assert booster.cuda_predict_stats is None
        assert booster._last_auto_predict["device"] == "cpu"
        # the rule says GPU
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
        np.testing.assert_array_equal(booster.predict(X, raw_score=True), cpu)
        assert booster.cuda_predict_stats is not None
        assert booster.cuda_predict_stats["model_device_bytes"] > 0
        assert booster._last_auto_predict["device"] == "cuda"
        for kwargs in ({}, {"pred_leaf": True}):
            np.testing.assert_array_equal(
                booster.predict(X[:300], **kwargs),
                booster.predict(X[:300], device="cpu", **kwargs),
            )
        # feature contributions stay on the CPU under device=None (TreeSHAP's cost and scratch are outside the rule)
        booster.cuda_predict_stats = None
        np.testing.assert_array_equal(
            booster.predict(X[:300], pred_contrib=True),
            booster.predict(X[:300], device="cpu", pred_contrib=True),
        )
        assert booster.cuda_predict_stats is None
        # deterministic=False is the fast pairwise sum, on request
        np.testing.assert_array_equal(
            booster.predict(X, raw_score=True, deterministic=False),
            _pairwise_reference(booster, X),
        )
        # buffers over the cap: the CPU, however fast the GPU would be
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "max_buffer_bytes", 1024)
        booster.cuda_predict_stats = None
        np.testing.assert_array_equal(booster.predict(X, raw_score=True), cpu)
        assert booster.cuda_predict_stats is None
        assert not booster._last_auto_predict["fits"]
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "max_buffer_bytes", 256 << 20)
        # early stopping uses the cost rule and runs on the GPU when margin allows
        booster.cuda_predict_stats = None
        np.testing.assert_array_equal(
            booster.predict(X, pred_early_stop=True),
            booster.predict(X, device="cpu", pred_early_stop=True),
        )
        assert booster.cuda_predict_stats is not None
        # other inputs (lists, 1-D, sparse) stay on the CPU predictor
        booster.cuda_predict_stats = None
        booster.predict(X[:5].tolist())
        assert booster.cuda_predict_stats is None
    finally:
        booster.params["device_type"] = "cpu"


@requires_cuda
def test_explicit_device_cuda_ignores_the_cost_rule(zoo, monkeypatch):
    """device='cuda' runs on the GPU for any size, in the default (pairwise) mode unless deterministic=True."""
    booster, X = zoo["regression"]
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "max_buffer_bytes", 0)
    for rows in (1, 7, len(X)):
        booster.cuda_predict_stats = None
        out = booster.predict(X[:rows], device="cuda", raw_score=True)
        assert booster.cuda_predict_stats is not None
        np.testing.assert_array_equal(out, _pairwise_reference(booster, X[:rows]))
        np.testing.assert_array_equal(
            booster.predict(X[:rows], device="cuda", raw_score=True, deterministic=True),
            booster.predict(X[:rows], device="cpu", raw_score=True),
        )


@requires_cuda
def test_auto_routing_of_device_arrays_ignores_the_cost_rule(zoo, monkeypatch):
    """A device array is predicted on its GPU whatever the cost rule says, in the default mode."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch without CUDA")
    booster, X = zoo["regression"]
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
    t = torch.as_tensor(X[:3].astype(np.float32), device="cuda")
    out = booster.predict(t, raw_score=True)
    assert isinstance(out, torch.Tensor)
    np.testing.assert_array_equal(out.cpu().numpy(), _pairwise_reference(booster, X[:3].astype(np.float32)))


@requires_cuda
def test_auto_routing_cost_inputs_track_packing():
    """The packed-model flag the rule reads: set by a CUDA prediction, cleared when the model changes."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4))
    booster = lgb.Booster(_base(objective="regression"), lgb.Dataset(X, X[:, 0], free_raw_data=False))
    for _ in range(3):
        booster.update()

    def packed():
        return _cost_inputs(booster)[2]

    assert packed() == 0.0
    booster.predict(X, device="cuda")
    assert packed() == 1.0
    booster.update()
    assert packed() == 0.0


@requires_cuda
def test_unreadable_device_falls_back_and_leaves_no_cuda_error(monkeypatch):
    """predict(device=None) with a gpu_device_id that does not exist predicts on the CPU; device='cuda' raises; and
    neither leaves a CUDA error behind for the next CUDA call of the process."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(800, 5)).astype(np.float32)
    y = X[:, 0] - X[:, 2]
    booster = lgb.train(_base("cuda", objective="regression"), lgb.Dataset(X, y), num_boost_round=5)
    cpu = booster.predict(X, device="cpu")
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    booster.cuda_predict_stats = None
    np.testing.assert_array_equal(booster.predict(X, gpu_device_id=4096), cpu)
    assert booster.cuda_predict_stats is None
    assert booster._last_auto_predict["free_device_bytes"] == -1.0
    with pytest.raises(lgb.basic.FalcataError, match="CUDA"):
        booster.predict(X, device="cuda", gpu_device_id=4096)
    # the process's next CUDA work is unaffected: training, and the device chosen by the rule
    again = lgb.train(_base("cuda", objective="regression"), lgb.Dataset(X, y), num_boost_round=5)
    np.testing.assert_array_equal(again.predict(X), again.predict(X, device="cpu"))
    assert again.cuda_predict_stats is not None
    np.testing.assert_array_equal(booster.predict(X, device="cuda", deterministic=True), cpu)


@requires_cuda
def test_auto_estimate_matches_the_allocation(monkeypatch):
    """The rule's buffer bytes are the CUDA predictor's (one chunk: rows and result, plus one byte each) for
    multi-target, multiclass and leaf-index requests, and its output width is the result's for contributions."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(2000, 8)).astype(np.float32)
    targets = np.stack([X[:, k % 8] + 0.1 * k for k in range(16)], axis=1)
    vector = lgb.train(
        _base(
            "cuda",
            objective="multi_regression",
            metric="multi_rmse",
            num_class=16,
            tree_mode="vector_leaf",
        ),
        lgb.Dataset(X, label=targets),
        num_boost_round=6,
    )
    yk = np.digitize(X[:, 0], [-1.0, 0.0, 1.0]).astype(float)
    multi = lgb.train(
        _base("cuda", objective="multiclass", num_class=4),
        lgb.Dataset(X, yk),
        num_boost_round=6,
    )
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    for booster, kwargs in (
        (vector, {}),
        (multi, {}),
        (multi, {"raw_score": True}),
        (multi, {"pred_leaf": True}),
    ):
        booster.cuda_predict_stats = None
        out = booster.predict(X, **kwargs)
        assert booster.cuda_predict_stats is not None
        assert booster._last_auto_predict["buffer_bytes"] + 2 == booster.cuda_predict_stats["buffer_device_bytes"]
        assert booster._last_auto_predict["buffer_bytes"] == X.nbytes + out.nbytes
    assert vector._predict_output_width(basic._C_API_PREDICT_NORMAL, 0, -1) == 16
    contrib = multi.predict(X[:50], device="cuda", pred_contrib=True)
    assert multi._predict_output_width(basic._C_API_PREDICT_CONTRIB, 0, -1) * 50 == contrib.size


@requires_cuda
def test_sklearn_cuda_quantized_model_predicts_on_both_devices(monkeypatch):
    """A CUDA-trained quantized estimator (its parameters forwarded to every predict) predicts on the CPU and, when the
    rule picks it, on the GPU, with the CPU predictor's bits either way."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(2000, 6)).astype(np.float32)
    y = X[:, 0] - X[:, 3]
    for extra in ({}, {"device_type": "cuda"}):
        reg = lgb.FalcataRegressor(n_estimators=8, quant_mode="fixedpoint", verbose=-1, **extra).fit(X, y)
        ref = reg.booster_.predict(X, device="cpu")
        np.testing.assert_array_equal(reg.predict(X, device="cpu"), ref)
        np.testing.assert_array_equal(reg.predict(X), ref)
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
        np.testing.assert_array_equal(reg.predict(X), ref)
        monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 1.3)


@requires_cuda
def test_model_changes_reach_the_device_copy():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 5))
    y = X[:, 0] - X[:, 1]
    ds = lgb.Dataset(X, y, free_raw_data=False)
    booster = lgb.Booster(_base(objective="regression"), ds)
    for _ in range(5):
        booster.update()
    _assert_same(booster, X, raw_score=True)
    booster.update()  # one more tree
    _assert_same(booster, X, raw_score=True)
    booster.set_leaf_output(0, 0, 123.25)
    _assert_same(booster, X, raw_score=True)
    booster.rollback_one_iter()
    _assert_same(booster, X, raw_score=True)
    booster.model_from_string(booster.model_to_string(num_iteration=2))
    _assert_same(booster, X, raw_score=True)


@requires_cuda
def test_device_arrays_stay_on_the_device(zoo):
    cupy = pytest.importorskip("cupy")
    for name in ("regression", "multiclass", "binary"):
        booster, X = zoo[name]
        for dtype in (np.float32, np.float64):
            host = X.astype(dtype)
            dev = cupy.asarray(host)
            for kwargs in (
                {},
                {"raw_score": True},
                {"pred_leaf": True},
                {"pred_contrib": True},
            ):
                out = booster.predict(dev, deterministic=True, **kwargs)
                assert isinstance(out, cupy.ndarray)
                np.testing.assert_array_equal(cupy.asnumpy(out), booster.predict(host, device="cpu", **kwargs))
            ref = _pairwise_reference(booster, host)
            out = booster.predict(dev, raw_score=True)
            assert isinstance(out, cupy.ndarray)
            np.testing.assert_array_equal(cupy.asnumpy(out), ref)
            # a strided view (every other row, a column slice) is read in place
            view = dev[::2, :]
            np.testing.assert_array_equal(
                cupy.asnumpy(booster.predict(view, raw_score=True, deterministic=True)),
                booster.predict(np.ascontiguousarray(host[::2, :]), device="cpu", raw_score=True),
            )
            np.testing.assert_array_equal(cupy.asnumpy(booster.predict(view, raw_score=True)), ref[::2])
            fortran = cupy.asfortranarray(dev)
            np.testing.assert_array_equal(
                cupy.asnumpy(booster.predict(fortran, raw_score=True, deterministic=True)),
                booster.predict(host, device="cpu", raw_score=True),
            )
            np.testing.assert_array_equal(cupy.asnumpy(booster.predict(fortran, raw_score=True)), ref)
        with pytest.raises(ValueError, match="device='cpu'"):
            booster.predict(cupy.asarray(X), device="cpu")


@requires_cuda
def test_torch_tensors_stay_torch(zoo):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch without CUDA")
    booster, X = zoo["multiclass"]
    t = torch.as_tensor(X.astype(np.float32), device="cuda")
    out = booster.predict(t, raw_score=True, deterministic=True)
    assert isinstance(out, torch.Tensor)
    assert out.is_cuda
    assert out.dtype == torch.float64
    np.testing.assert_array_equal(
        out.cpu().numpy(),
        booster.predict(X.astype(np.float32), device="cpu", raw_score=True),
    )
    out = booster.predict(t, raw_score=True)
    assert isinstance(out, torch.Tensor)
    np.testing.assert_array_equal(out.cpu().numpy(), _pairwise_reference(booster, X.astype(np.float32)))
    for kwargs in ({"pred_leaf": True}, {"pred_contrib": True}):
        out = booster.predict(t[:64], **kwargs)
        assert isinstance(out, torch.Tensor)
        assert out.is_cuda
        np.testing.assert_array_equal(
            out.cpu().numpy(),
            booster.predict(X[:64].astype(np.float32), device="cpu", **kwargs),
        )


@requires_cuda
def test_predict_many_equals_one_by_one(zoo):
    """A batch of jobs (several models, shared and own inputs, iteration slices, linear and categorical models that
    take other paths) gives each job exactly its own prediction, in both modes, from host and device memory."""
    names = ["regression", "multiclass", "linear_tree", "categorical"]
    boosters, inputs, starts, nums = [], [], [], []
    rng = np.random.default_rng(9)
    for name in names:
        booster, X = zoo[name]
        own = np.ascontiguousarray(X[: int(rng.integers(1, 600))], dtype=np.float32)
        for start, num in ((0, None), (3, 7), (0, 1), (2, -1)):
            boosters.append(booster)
            inputs.append(own)
            starts.append(start)
            nums.append(num)
    for raw in (True, False):
        for deterministic in (False, True):
            got = lgb.predict_many(
                boosters,
                inputs,
                starts,
                nums,
                raw_score=raw,
                deterministic=deterministic,
            )
            assert len(got) == len(boosters)
            for b, x, st, nm, g in zip(boosters, inputs, starts, nums, got, strict=True):
                one = b.predict(
                    x,
                    device="cuda",
                    start_iteration=st,
                    num_iteration=nm,
                    raw_score=raw,
                    deterministic=deterministic,
                )
                assert g.shape == one.shape
                np.testing.assert_array_equal(g, one)
                if deterministic:
                    np.testing.assert_array_equal(
                        g,
                        b.predict(
                            x,
                            device="cpu",
                            start_iteration=st,
                            num_iteration=nm,
                            raw_score=raw,
                        ),
                    )
    # one input for every job, Fortran order, float64
    booster, X = zoo["regression"]
    shared = np.asfortranarray(X[:333])
    got = lgb.predict_many(
        [booster, zoo["regression_zero_missing"][0], booster],
        shared,
        num_iteration=[5, None, -1],
        raw_score=True,
    )
    np.testing.assert_array_equal(got[0], booster.predict(shared, device="cuda", num_iteration=5, raw_score=True))
    np.testing.assert_array_equal(got[2], booster.predict(shared, device="cuda", raw_score=True))
    cupy = pytest.importorskip("cupy")
    dev = [cupy.asarray(x) for x in inputs]
    got = lgb.predict_many(boosters, dev, starts, nums, raw_score=True)
    for b, x, st, nm, g in zip(boosters, inputs, starts, nums, got, strict=True):
        assert isinstance(g, cupy.ndarray)
        np.testing.assert_array_equal(
            cupy.asnumpy(g),
            b.predict(x, device="cuda", start_iteration=st, num_iteration=nm, raw_score=True),
        )


@requires_cuda
def test_predict_many_refuses_mixed_inputs(zoo):
    booster, X = zoo["regression"]
    assert lgb.predict_many([], X) == []
    with pytest.raises(TypeError, match="all float32 or all float64"):
        lgb.predict_many([booster, booster], [X.astype(np.float32), X.astype(np.float64)])
    with pytest.raises(ValueError, match="2 boosters, 3 inputs"):
        lgb.predict_many([booster, booster], [X, X, X])
    cupy = pytest.importorskip("cupy")
    with pytest.raises(TypeError, match="all numpy arrays or all device arrays"):
        lgb.predict_many([booster, booster], [X, cupy.asarray(X)])


@requires_cuda
def test_dataframe_cuda_and_auto_routing(monkeypatch):
    """Pandas DataFrames route to CUDA under device='cuda' and device=None (auto-CUDA), matching CPU bit-for-bit."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(31)
    X = rng.normal(size=(1500, 6)).astype(np.float32)
    y = X[:, 0] - 0.5 * X[:, 2] + 0.2 * X[:, 4]
    cols = [f"f{i}" for i in range(6)]
    df_f32 = pd.DataFrame(X, columns=cols)
    df_f64 = pd.DataFrame(X.astype(np.float64), columns=cols)
    df_i16 = pd.DataFrame((X * 100).astype(np.int16), columns=cols)
    df_mixed = pd.DataFrame(
        {
            "f0": X[:, 0].astype(np.float32),
            "f1": X[:, 1].astype(np.float64),
            "f2": (X[:, 2] * 10).astype(np.int32),
            "f3": pd.array(X[:, 3], dtype="Float32"),
            "f4": X[:, 4].astype(np.float32),
            "f5": X[:, 5].astype(np.float32),
        }
    )

    booster = lgb.train(
        _base("cuda", objective="regression"),
        lgb.Dataset(df_f32, y),
        num_boost_round=12,
    )

    # 1. Explicit device='cuda' (deterministic=True) matches device='cpu' bit-for-bit across DataFrame dtypes
    for df in (df_f32, df_f64, df_i16, df_mixed):
        cpu = booster.predict(df, device="cpu")
        booster.cuda_predict_stats = None
        gpu = booster.predict(df, device="cuda", deterministic=True)
        assert booster.cuda_predict_stats is not None
        np.testing.assert_array_equal(gpu, cpu)

    # 2. validate_features=True on CUDA DataFrame path
    np.testing.assert_array_equal(
        booster.predict(df_f32, device="cuda", deterministic=True, validate_features=True),
        booster.predict(df_f32, device="cpu", validate_features=True),
    )
    df_bad_names = df_f32.rename(columns={"f0": "wrong_name"})
    with pytest.raises(lgb.basic.FalcataError, match="Expected 'f0' at position 0"):
        booster.predict(df_bad_names, device="cuda", validate_features=True)

    # 3. Auto-CUDA routing (device=None) respects cost rule and stays bit-identical to CPU
    cpu_ref = booster.predict(df_f32, device="cpu")
    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", float("inf"))
    booster.cuda_predict_stats = None
    np.testing.assert_array_equal(booster.predict(df_f32), cpu_ref)
    assert booster.cuda_predict_stats is None
    assert booster._last_auto_predict["device"] == "cpu"

    monkeypatch.setitem(basic._AUTO_CUDA_COST, "margin", 0.0)
    booster.cuda_predict_stats = None
    np.testing.assert_array_equal(booster.predict(df_f32), cpu_ref)
    assert booster.cuda_predict_stats is not None
    assert booster._last_auto_predict["device"] == "cuda"

    # 4. Categorical DataFrame parity on CUDA
    df_cat = df_f32.copy()
    df_cat["f0"] = pd.Categorical(rng.integers(0, 4, size=len(df_cat)))
    bst_cat = lgb.train(
        _base("cuda", objective="regression"),
        lgb.Dataset(df_cat, y),
        num_boost_round=10,
    )
    np.testing.assert_array_equal(
        bst_cat.predict(df_cat, device="cuda", deterministic=True),
        bst_cat.predict(df_cat, device="cpu"),
    )
    bst_cat.cuda_predict_stats = None
    np.testing.assert_array_equal(bst_cat.predict(df_cat), bst_cat.predict(df_cat, device="cpu"))
    assert bst_cat.cuda_predict_stats is not None

    # 5. Sklearn estimator trained on CUDA predicting on DataFrame
    reg = lgb.FalcataRegressor(n_estimators=10, device_type="cuda", verbose=-1, random_state=3).fit(df_f32, y)
    np.testing.assert_array_equal(reg.predict(df_f32), reg.predict(df_f32, device="cpu"))

    # 6. Extra predict types (raw_score, pred_leaf, pred_early_stop, multiclass) on CUDA & pred_contrib staying on CPU
    for kw in ({"raw_score": True}, {"pred_leaf": True}, {"pred_early_stop": True}):
        booster.cuda_predict_stats = None
        np.testing.assert_array_equal(booster.predict(df_f32, **kw), booster.predict(df_f32, device="cpu", **kw))
        assert booster.cuda_predict_stats is not None
    booster.cuda_predict_stats = None
    np.testing.assert_array_equal(
        booster.predict(df_f32.iloc[:32], pred_contrib=True),
        booster.predict(df_f32.iloc[:32], device="cpu", pred_contrib=True),
    )
    assert booster.cuda_predict_stats is None

    y_mc = np.digitize(X[:, 0], [-0.5, 0.5]).astype(np.int32)
    bst_mc = lgb.train(
        _base("cuda", objective="multiclass", num_class=3),
        lgb.Dataset(df_f32, y_mc),
        num_boost_round=8,
    )
    bst_mc.cuda_predict_stats = None
    np.testing.assert_array_equal(bst_mc.predict(df_f32), bst_mc.predict(df_f32, device="cpu"))
    assert bst_mc.cuda_predict_stats is not None

    # 7. Single-block _data_from_pandas fast path edge cases (bool, float16, int64, uint64, nullable NA, cat mismatch)
    for dt in (np.bool_, np.float16, np.int64, np.uint64):
        arr = np.abs(X[:64]).astype(dt) if dt in (np.uint64, np.bool_) else X[:64].astype(dt)
        df_dt = pd.DataFrame(arr, columns=cols)
        np.testing.assert_array_equal(
            booster.predict(df_dt, device="cuda", deterministic=True),
            booster.predict(df_dt, device="cpu"),
        )
    df_na_int = pd.DataFrame({c: pd.array([1, pd.NA, 3, 4], dtype="Int64") for c in cols})
    np.testing.assert_array_equal(
        booster.predict(df_na_int, device="cuda", deterministic=True),
        booster.predict(df_na_int, device="cpu"),
    )
    # Categorical-count mismatch on single-block numeric DF raises ValueError cleanly
    with pytest.raises(ValueError, match="categorical_feature do not match"):
        bst_cat.predict(df_f32)
    # Zero-column, zero-row, datetime, timedelta, complex, and object DataFrames raise cleanly
    with pytest.raises(lgb.basic.FalcataError, match="number of features"):
        booster.predict(pd.DataFrame(index=range(4)))
    with pytest.raises(ValueError, match="2 dimensional and non empty"):
        booster.predict(pd.DataFrame(columns=cols))
    for bad_col in (
        pd.date_range("2020-01-01", periods=len(df_f32)),
        pd.to_timedelta(np.arange(len(df_f32)), unit="s"),
        X[:, 0] + 1j,
        "bad",
    ):
        df_bad = df_f32.copy()
        df_bad["f0"] = bad_col
        with pytest.raises(ValueError, match="pandas dtypes must be"):
            booster.predict(df_bad)
        with pytest.raises(ValueError, match="pandas dtypes must be"):
            booster.predict(df_bad, device="cuda")

    # 8. CPU-routed DataFrame auto-predict must NEVER initialize CUDA (fresh subprocess check)
    sub_code = r"""
import json, os, numpy as np, pandas as pd, falcata as lgb
from falcata import basic
rng = np.random.default_rng(0)
X = rng.normal(size=(128, 4)).astype(np.float32)
y = X[:, 0] - X[:, 1]
bst = lgb.train({"objective": "regression", "verbose": -1, "device_type": "cpu", "num_threads": 2},
                lgb.Dataset(X, y), num_boost_round=4)
bst.params["device_type"] = "cuda"
probed = False
orig_probe = basic._cuda_predictor_usable
def spy_probe():
    global probed
    probed = True
    return orig_probe()
basic._cuda_predictor_usable = spy_probe
df_num = pd.DataFrame(X[:8], columns=["a", "b", "c", "d"])
df_mix = pd.DataFrame({
    "a": X[:8, 0], "b": X[:8, 1].astype(np.float64), "c": np.arange(8, dtype=np.int32), "d": X[:8, 3]
})
df_obj = df_num.copy(); df_obj["a"] = "x"
bst.predict(df_num)
bst.predict(df_mix)
try:
    bst.predict(df_obj)
except ValueError:
    pass
nvidia_fds = []
if os.path.isdir("/proc/self/fd"):
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
            if t.startswith("/dev/nvidia"):
                nvidia_fds.append(t)
        except OSError:
            pass
print("DF_CUDA_STATE " + json.dumps({"probed": probed, "nvidia_fds": nvidia_fds}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("DF_CUDA_STATE ")]
    assert lines, proc.stdout + proc.stderr
    st = json.loads(lines[-1].removeprefix("DF_CUDA_STATE "))
    assert not st["probed"], "CPU-routed DataFrame auto-predict probed CUDA"
    assert not st["nvidia_fds"], f"CPU-routed DataFrame auto-predict opened NVIDIA fds: {st['nvidia_fds']}"

# coding: utf-8
"""Dataset construction's host buffers on CUDA never change the Dataset.

Three cuda_plan keys decide how construction from host arrays handles its buffers, and none may change a byte of the
Dataset:
  - pin_bins (auto|always|never): whether the group bin storage is page-locked. auto page-locks only when
    num_groups < 4 (where CUDAColumnData skips batched pinned staging, e.g. the "tall" shape) and
    num_groups x num_data <= 8 GB; for num_groups >= 4 or never, it uses pageable huge-page-aligned storage.
  - construct_staging_pool: the GPU binner's page-locked staging blocks are kept for the next construct in the process
    (best fit). The blocks a construct reuses hold the previous construct's bytes.
  - construct_h2d_overlap: the binner's chunk upload runs on its own stream.
  - unified_memory: on integrated GPUs that read host memory in place, page-locked blocks are registered malloc memory.
The saved binary of every construct must equal the default build's and the host binning path's (gpu_construct:off,
which also fills the 4-bit odd-nibble buffer that the GPU path never touches), byte for byte, and a short training on
it the same model.
"""

import os
import re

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
    "num_leaves": 31,
    "max_depth": 6,
    "learning_rate": 0.1,
    "verbosity": -1,
    "seed": 5,
    "num_threads": 8,
}
# quantized training: integer histogram sums, so equal Datasets train equal models run to run
QUANT = {"quant_mode": "stochastic"}

# (rows, columns, distinct values, dtype, max_bin): 4-bit and 8-bit groups, odd row counts (the pad nibble), the LUT
# (int8) and float binning kernels
SHAPES = {
    "nibble": (30_003, 300, 6, np.int8, 15),
    "byte": (20_001, 40, 200, np.float32, 255),
    "small": (5_001, 7, 12, np.float64, 15),
    # 2.2 MB groups: one transparent huge page (2 MB on x86-64) or more, so pin_bins:never takes the aligned path
    "tall": (2_200_001, 3, 100, np.float32, 255),
}

PLANS = [
    "auto",
    "auto,pin_bins:always",
    "auto,pin_bins:never",
    "auto,zerocopy_cols:always",
    "auto,zerocopy_cols:never",
    "auto,construct_staging_pool:off",
    "auto,construct_h2d_overlap:off",
    "auto,unified_memory:off",
    "auto,pin_bins:always,construct_staging_pool:off,construct_h2d_overlap:off",
    "auto,gpu_construct:off",
]


def _data(shape, seed=0):
    rows, cols, values, dtype, _ = SHAPES[shape]
    rng = np.random.default_rng(seed)
    X = rng.integers(0, values, size=(rows, cols)).astype(dtype)
    y = X[:, :3].astype(np.float64) @ rng.standard_normal(3) + rng.standard_normal(rows)
    return X, y


def _params(shape, plan):
    return {**BASE, **QUANT, "max_bin": SHAPES[shape][4], "cuda_plan": plan}


def _binary(X, y, params, path):
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=False)
    ds.construct()
    ds.save_binary(path)
    return ds, path.read_bytes()


def _model(params, ds, rounds=5):
    # the parameter dump records the plan string itself
    model = flc.train(params, ds, num_boost_round=rounds).model_to_string()
    return re.sub(r"^\[cuda_plan: .*\]$", "", model, flags=re.M)


@_REQUIRES_CUDA
@pytest.mark.parametrize("shape", ["nibble", "byte", "tall"])
def test_construct_plan_keys_are_bit_identical_cuda(shape, tmp_path):
    """Every buffer key, alone and all off together, and the host binning path build the default's Dataset and train
    its model."""
    X, y = _data(shape)
    ref_ds, ref = _binary(X, y, _params(shape, "auto"), tmp_path / "ref.bin")
    ref_model = _model(_params(shape, "auto"), ref_ds)
    for i, plan in enumerate(PLANS[1:]):
        ds, blob = _binary(X, y, _params(shape, plan), tmp_path / f"{i}.bin")
        assert blob == ref, f"{shape}: the saved binary differs under {plan}"
        assert _model(_params(shape, plan), ds) == ref_model, f"{shape}: the model differs under {plan}"


@_REQUIRES_CUDA
def test_staging_pool_reuse_across_shapes_cuda(tmp_path):
    """One process constructs shapes that shrink and grow, so the pooled staging blocks are reused with a previous
    construct's bytes in them, handed to requests of other sizes, and dropped for larger ones. Each construct saves
    the bytes of the same matrix built with fresh staging blocks and of the host binning path."""
    order = ["byte", "small", "nibble", "small", "byte", "nibble", "small"]
    pooled = []
    for i, shape in enumerate(order):
        X, y = _data(shape, seed=i)
        pooled.append(_binary(X, y, _params(shape, "auto"), tmp_path / f"pool{i}.bin")[1])
    for i, shape in enumerate(order):
        X, y = _data(shape, seed=i)
        for plan in ("auto,construct_staging_pool:off", "auto,gpu_construct:off"):
            blob = _binary(X, y, _params(shape, plan), tmp_path / f"ref{i}.bin")[1]
            assert pooled[i] == blob, f"construct {i} ({shape}) differs from its {plan} build"


@_REQUIRES_CUDA
def test_validation_dataset_follows_its_own_unified_memory_key_cuda(tmp_path):
    """A Dataset with a reference takes unified_memory from its own cuda_plan, not from the plan its reference left
    behind, and staging blocks allocated under the other value are not reused: every combination, in one process,
    builds the host path's bytes."""
    X, y = _data("byte")
    Xv, yv = _data("byte", seed=1)
    host = flc.Dataset(X, label=y, params=_params("byte", "auto,gpu_construct:off"), free_raw_data=False).construct()
    ref_path = tmp_path / "ref.bin"
    host.create_valid(Xv, label=yv, params=_params("byte", "auto,gpu_construct:off")).construct().save_binary(ref_path)
    for i, train_plan in enumerate(["auto", "auto,unified_memory:off"]):
        train = flc.Dataset(X, label=y, params=_params("byte", train_plan), free_raw_data=False).construct()
        for j, plan in enumerate(
            ["auto,unified_memory:off", "auto", "auto,unified_memory:off,construct_staging_pool:off", "auto"]
        ):
            path = tmp_path / f"{i}{j}.bin"
            train.create_valid(Xv, label=yv, params=_params("byte", plan)).construct().save_binary(path)
            assert path.read_bytes() == ref_path.read_bytes(), f"train {train_plan}, validation {plan}"


@_REQUIRES_CUDA
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16])
@pytest.mark.parametrize("order", ["C", "F"])
def test_misaligned_host_matrix_cuda(dtype, order, tmp_path):
    """A contiguous matrix that starts at an odd address builds the Dataset of its aligned copy, also where the device
    could read the host's memory in place: its kernels load whole elements, so such input is staged."""
    X, y = _data("byte")
    X = np.asarray(X, dtype=dtype, order=order)
    raw = np.empty(X.nbytes + 1, dtype=np.uint8)
    odd = np.ndarray(X.shape, dtype=dtype, buffer=raw, offset=1, order=order)
    odd[:] = X
    assert not odd.flags.aligned
    aligned = _binary(X, y, _params("byte", "auto"), tmp_path / "aligned.bin")[1]
    assert _binary(odd, y, _params("byte", "auto"), tmp_path / "odd.bin")[1] == aligned


def test_pin_bins_plan_key_parses():
    """pin_bins takes auto|always|never; anything else is refused (the plan is resolved at Dataset construction, so
    this needs no GPU)."""
    X, y = _data("small")
    for good in ("auto", "always", "never"):
        p = {**BASE, "device_type": "cpu", "cuda_plan": f"auto,pin_bins:{good}"}
        flc.Dataset(X, label=y, params=p).construct()
    for bad in ("on", "off", "sometimes"):
        p = {**BASE, "device_type": "cpu", "cuda_plan": f"auto,pin_bins:{bad}"}
        with pytest.raises(flc.basic.FalcataError, match="cuda_plan: bad value"):
            flc.Dataset(X, label=y, params=p).construct()


class _ArraySeq(flc.Sequence):
    def __init__(self, arr: np.ndarray, batch_size: int = 5000):
        self._arr = arr
        self.batch_size = batch_size

    def __getitem__(self, idx):
        return self._arr[idx]

    def __len__(self) -> int:
        return len(self._arr)


def test_zerocopy_cols_plan_key_parses():
    """zerocopy_cols takes auto|always|never; anything else is refused (including Sequence validation)."""
    X, y = _data("small")
    for good in ("auto", "always", "never"):
        p = {**BASE, "device_type": "cpu", "cuda_plan": f"auto,zerocopy_cols:{good}"}
        flc.Dataset(X, label=y, params=p).construct()
    for bad in ("on", "off", "sometimes"):
        p = {**BASE, "device_type": "cpu", "cuda_plan": f"auto,zerocopy_cols:{bad}"}
        with pytest.raises(flc.basic.FalcataError, match="cuda_plan: bad value"):
            flc.Dataset(X, label=y, params=p).construct()
    # Verify Python Sequence validation forwards cuda_plan to FLC_DatasetCreateByReferenceEx.
    tr = flc.Dataset(
        X, label=y, params={**BASE, "device_type": "cpu", "cuda_plan": "auto,zerocopy_cols:always"}
    ).construct()
    bad_seq = {**BASE, "device_type": "cpu", "cuda_plan": "auto,zerocopy_cols:bogus"}
    with pytest.raises(flc.basic.FalcataError, match="cuda_plan: bad value"):
        tr.create_valid(_ArraySeq(X, batch_size=256), label=y, params=bad_seq).construct()


@_REQUIRES_CUDA
def test_validation_dataset_zerocopy_cols_override_cuda():
    """Opposing train/valid zerocopy_cols overrides (dense & Sequence) construct and score identically on CUDA."""
    X, y = _data("byte")
    Xv, yv = _data("byte", seed=2)

    ref_train = flc.Dataset(X, label=y, params=_params("byte", "auto,zerocopy_cols:never")).construct()
    ref_valid = ref_train.create_valid(Xv, label=yv, params=_params("byte", "auto,zerocopy_cols:never")).construct()
    ref_evals: dict = {}
    flc.train(
        {**_params("byte", "auto,zerocopy_cols:never"), "objective": "regression", "metric": "l2"},
        ref_train,
        num_boost_round=5,
        valid_sets=[ref_valid],
        valid_names=["v"],
        callbacks=[flc.record_evaluation(ref_evals)],
    )
    for train_zc, valid_zc in (("always", "never"), ("never", "always"), ("always", "auto")):
        tr = flc.Dataset(X, label=y, params=_params("byte", f"auto,zerocopy_cols:{train_zc}")).construct()
        va = tr.create_valid(Xv, label=yv, params=_params("byte", f"auto,zerocopy_cols:{valid_zc}")).construct()
        va_seq = tr.create_valid(
            _ArraySeq(Xv), label=yv, params=_params("byte", f"auto,zerocopy_cols:{valid_zc}")
        ).construct()
        for tag, vset in (("dense", va), ("seq", va_seq)):
            evals: dict = {}
            flc.train(
                {**_params("byte", f"auto,zerocopy_cols:{train_zc}"), "objective": "regression", "metric": "l2"},
                tr,
                num_boost_round=5,
                valid_sets=[vset],
                valid_names=["v"],
                callbacks=[flc.record_evaluation(evals)],
            )
            assert evals["v"]["l2"] == ref_evals["v"]["l2"], f"train={train_zc}, valid={valid_zc}, tag={tag}"


@_REQUIRES_CUDA
def test_keep_training_booster_free_dataset_multiclass_cuda():
    """Dropping the training Dataset while a multiclass Booster holds InitViewOf() views must not UAF on teardown."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((2048, 8)).astype(np.float32)
    y = rng.integers(0, 4, size=2048)
    params = {
        "device_type": "cuda",
        "objective": "multiclass",
        "num_class": 4,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "num_threads": 2,
    }
    booster = flc.train(
        params,
        flc.Dataset(X, label=y, params=params),
        num_boost_round=4,
        keep_training_booster=True,
    )
    booster.free_dataset()
    preds = booster.predict(X[:16])
    assert preds.shape == (16, 4)
    assert np.all(np.isfinite(preds))
    del booster

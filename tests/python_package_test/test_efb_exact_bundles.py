# coding: utf-8
"""Exclusive feature bundling must not move rows to the other side of a split.

Without bagging every training row is in exactly one leaf of every tree, so
routing the training matrix through the model by its raw values
(``pred_leaf``) must reproduce each leaf's recorded ``leaf_count``. Two
defects in the bundle search broke that whenever features shared a group:

1. a single-value group admitted up to ``total_sample_cnt / 10000`` sampled
   rows on which two of its features are both off their most frequent bin
   (LightGBM's tolerance). Such a row keeps the bin of only one of them, so
   the other feature's splits sent it the wrong way in training;
2. ``BinMapper::FindBin`` sorted the sampled values in place, after which the
   search paired the value of one row with the row id of another when it
   worked out which rows of a column are off the most frequent bin (needed
   when that bin is not the zero bin, e.g. a column that is mostly 0.5 or
   mostly 1). The search then saw the wrong rows and bundled columns that
   really collide.

Each case below fired one of them on the CPU and on CUDA before the fix.
"""

import os

import numpy as np
import pytest
from scipy import sparse

import falcata as lgb

_DEVICES = ["cpu"] + (["cuda"] if os.environ.get("TASK", "") == "cuda" else [])


def _conflict_data(rng, n):
    # two sparse 0/1 columns whose ones overlap on 5 rows: within the old
    # n / 10000 tolerance, so they used to share a single-value group
    x = np.zeros((n, 4), np.float32)
    a = rng.choice(n, n // 50, replace=False)
    rest = np.setdiff1d(np.arange(n), a)
    b = np.concatenate([rng.choice(rest, n // 50 - 5, replace=False), a[:5]])
    x[a, 0] = 1
    x[b, 1] = 1
    x[:, 2] = rng.standard_normal(n)
    x[:, 3] = rng.standard_normal(n)
    y = 5 * x[:, 0] + x[:, 1] + 0.1 * rng.standard_normal(n)
    return x, y


def _pairing_data(rng, n):
    # column 0 is 0 (5%), 0.5 (90%) or 1 (5%): its most frequent bin is not the
    # zero bin. Column 1 is 1 on a quarter of the early rows where column 0 is
    # 1; with the values sorted under their row ids the search saw the late
    # rows of column 0 instead and bundled the two
    x = np.zeros((n, 4), np.float32)
    x[:, 0] = rng.choice([0.0, 0.5, 1.0], size=n, p=[0.05, 0.9, 0.05])
    ones = np.where(x[:, 0] == 1.0)[0]
    early = ones[ones < n // 2]
    x[early[: len(early) // 4], 1] = 1
    x[:, 2] = rng.standard_normal(n)
    x[:, 3] = rng.standard_normal(n)
    y = 3 * x[:, 1] - 2 * (x[:, 0] == 1) + 0.1 * rng.standard_normal(n)
    return x, y


def _one_hot_data(rng, n):
    # truly exclusive columns (a 12-level one-hot block) beside dense noise:
    # these must still bundle
    level = rng.integers(0, 12, size=n)
    x = np.zeros((n, 14), np.float32)
    x[np.arange(n), level] = 1
    x[:, 12] = rng.standard_normal(n)
    x[:, 13] = rng.standard_normal(n)
    y = (level % 3 == 0) * 2.0 + x[:, 12] + 0.1 * rng.standard_normal(n)
    return x, y


def _leaf_counts(node, out):
    if "leaf_index" in node:
        out[node["leaf_index"]] = node.get("leaf_count", 0)
    else:
        _leaf_counts(node["left_child"], out)
        _leaf_counts(node["right_child"], out)
    return out


def _misplaced_rows(booster, x):
    leaves = booster.predict(x, pred_leaf=True)
    moved = 0
    for t, info in enumerate(booster.dump_model()["tree_info"]):
        recorded = _leaf_counts(info["tree_structure"], {})
        routed = np.bincount(leaves[:, t].astype(int), minlength=len(recorded))
        want = np.array([recorded.get(i, 0) for i in range(len(routed))])
        moved += int(np.abs(routed - want).sum()) // 2
    return moved


def _num_groups(dataset, tmp_path):
    path = tmp_path / "dump.txt"
    dataset._dump_text(path)
    with open(path) as f:
        for line in f:
            if line.startswith("num_groups:"):
                return int(line.split(":")[1])
    raise AssertionError("no num_groups in the dataset dump")


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", ["conflict", "pairing", "one_hot"])
def test_bundled_rows_follow_their_raw_values(case, device, tmp_path):
    rng = np.random.default_rng(0)
    x, y = {"conflict": _conflict_data, "pairing": _pairing_data, "one_hot": _one_hot_data}[case](rng, 100_000)
    params = {
        "objective": "regression",
        "num_leaves": 8,
        "min_data_in_leaf": 1,
        "learning_rate": 0.3,
        "device_type": device,
        "enable_bundle": True,
        "verbose": -1,
        "seed": 1,
    }
    dataset = lgb.Dataset(x, label=y, params=params, free_raw_data=False)
    booster = lgb.train(params, dataset, num_boost_round=10)
    assert _misplaced_rows(booster, x) == 0
    if case == "one_hot":
        assert _num_groups(dataset, tmp_path) < x.shape[1]  # the exclusive columns still share groups


@pytest.mark.parametrize("device", _DEVICES)
def test_out_of_sample_efb_collision_is_split_and_exact(device, tmp_path):
    """Regression for #634: collisions outside bin_construct_sample_cnt must not misroute rows."""
    rng = np.random.default_rng(0)
    n = 250_000
    level = rng.integers(0, 4, size=n)
    x_clean = np.zeros((n, 6), dtype=np.float32)
    x_clean[np.arange(n), level] = 1.0
    x_clean[:, 4] = rng.standard_normal(n)
    x_clean[:, 5] = rng.standard_normal(n)

    # Plant 5 colliding rows (col 0 == 1 and col 1 == 1) that miss the 50k sample.
    x = x_clean.copy()
    cand = np.where(level == 0)[0]
    x[cand[5:10], 1] = 1.0
    y = (5.0 * x[:, 0] + 3.0 * x[:, 1] + x[:, 4] + 0.1 * rng.standard_normal(n)).astype(np.float32)
    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 1,
        "learning_rate": 0.3,
        "device_type": device,
        "enable_bundle": True,
        "bin_construct_sample_cnt": 50_000,
        "verbose": -1,
        "seed": 1,
    }
    clean_ds = lgb.Dataset(x_clean, label=y, params=params, free_raw_data=False).construct()
    dataset = lgb.Dataset(x, label=y, params=params, free_raw_data=False).construct()
    # Clean one-hot block packs cols 0..3 into 1 group (+2 dense cols = 3 groups);
    # the colliding dataset must eject col 1 into its own group (4 groups total).
    assert _num_groups(clean_ds, tmp_path) == 3
    assert _num_groups(dataset, tmp_path) == 4

    # Validation set built from the post-ejection reference must construct and score cleanly.
    valid_ds = lgb.Dataset(x[:2000], label=y[:2000], reference=dataset, params=params)
    booster = lgb.train(params, dataset, num_boost_round=10, valid_sets=[valid_ds])
    assert _misplaced_rows(booster, x) == 0

    # Also verify linear_tree=True (raw_data_ remapping after feature ejection) on CPU.
    if device == "cpu":
        lt_params = {**params, "linear_tree": True, "num_leaves": 8, "min_data_in_leaf": 20}
        lt_ds = lgb.Dataset(x, label=y, params=lt_params, free_raw_data=False).construct()
        assert _num_groups(lt_ds, tmp_path) == 4
        lt_bst = lgb.train(lt_params, lt_ds, num_boost_round=4)
        preds = lt_bst.predict(x[:100])
        assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("device", _DEVICES)
def test_out_of_sample_true_one_hot_stays_bundled(device, tmp_path):
    """Exclusive columns above bin_construct_sample_cnt remain bundled and exact."""
    rng = np.random.default_rng(11)
    n = 250_000
    x, y = _one_hot_data(rng, n)
    params = {
        "objective": "regression",
        "num_leaves": 8,
        "min_data_in_leaf": 1,
        "learning_rate": 0.3,
        "device_type": device,
        "enable_bundle": True,
        "bin_construct_sample_cnt": 50_000,
        "verbose": -1,
        "seed": 1,
    }
    dataset = lgb.Dataset(x, label=y, params=params, free_raw_data=False)
    booster = lgb.train(params, dataset, num_boost_round=8)
    assert _misplaced_rows(booster, x) == 0
    assert _num_groups(dataset, tmp_path) < x.shape[1]


@pytest.mark.parametrize("device", _DEVICES)
def test_out_of_sample_partial_multi_bundle_and_dense_staging(device, tmp_path):
    """When one bundle collides and another does not, only the colliding bundle splits.

    Also covers host fallback (gpu_construct:off on CUDA) and is_enable_sparse=False.
    """
    rng = np.random.default_rng(7)
    n = 250_000
    lvl0 = rng.integers(0, 4, size=n)
    lvl1 = rng.integers(0, 5, size=n)
    x = np.zeros((n, 11), dtype=np.float32)
    x[np.arange(n), lvl0] = 1.0
    x[np.arange(n), 4 + lvl1] = 1.0
    x[:, 9] = rng.standard_normal(n)
    x[:, 10] = rng.standard_normal(n)
    # Plant out-of-sample collisions in bundle 1 only (cols 4 & 5).
    cand = np.where(lvl1 == 0)[0]
    x[cand[10:20], 5] = 1.0
    y = (3.0 * x[:, 0] + 5.0 * x[:, 4] + 2.0 * x[:, 5] + x[:, 9]).astype(np.float32)

    variants = [{}, {"is_enable_sparse": False}]
    if device == "cuda":
        variants.append({"cuda_plan": "gpu_construct:off"})
    for extra in variants:
        params = {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 1,
            "learning_rate": 0.3,
            "device_type": device,
            "enable_bundle": True,
            "bin_construct_sample_cnt": 50_000,
            "verbose": -1,
            "seed": 1,
            **extra,
        }
        ds = lgb.Dataset(x, label=y, params=params, free_raw_data=False).construct()
        # 1 clean bundle (cols 0..3) + 1 bundle minus col 5 + ejected col 5 + 2 dense = 5 groups.
        assert _num_groups(ds, tmp_path) == 5
        bst = lgb.train(params, ds, num_boost_round=8)
        assert _misplaced_rows(bst, x) == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_out_of_sample_int8_lut_and_multi_chunk_from_mats(device, tmp_path):
    """Covers LUT-encoded int8 and multi-matrix FromMats with out-of-sample collisions."""
    rng = np.random.default_rng(19)
    n = 250_000
    lvl = rng.integers(0, 4, size=n)
    x_clean = np.zeros((n, 8), dtype=np.int8)
    x_clean[np.arange(n), lvl] = 1
    x_clean[:, 4:8] = rng.integers(0, 5, size=(n, 4), dtype=np.int8)

    x_col = x_clean.copy()
    # Place collisions in the second half so multi-chunk FromMats hits them in chunk 2.
    cand = np.where(lvl[125_000:] == 0)[0] + 125_000
    x_col[cand[5:15], 1] = 1
    y = (4.0 * x_col[:, 0] + 3.0 * x_col[:, 1] + x_col[:, 4]).astype(np.float32)

    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 1,
        "learning_rate": 0.3,
        "device_type": device,
        "enable_bundle": True,
        "bin_construct_sample_cnt": 50_000,
        "verbose": -1,
        "seed": 1,
    }
    ds_clean = lgb.Dataset(x_clean, label=y, params=params, free_raw_data=False).construct()
    assert _num_groups(ds_clean, tmp_path) == 5

    ds_col = lgb.Dataset(x_col, label=y, params=params, free_raw_data=False).construct()
    assert _num_groups(ds_col, tmp_path) == 6
    bst_col = lgb.train(params, ds_col, num_boost_round=8)
    assert _misplaced_rows(bst_col, x_col) == 0

    x_col_f32 = x_col.astype(np.float32)
    ds_mats = lgb.Dataset(
        [x_col_f32[:125_000], x_col_f32[125_000:]], label=y, params=params, free_raw_data=False
    ).construct()
    assert _num_groups(ds_mats, tmp_path) == 6
    bst_mats = lgb.train(params, ds_mats, num_boost_round=8)
    assert _misplaced_rows(bst_mats, x_col_f32) == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_out_of_sample_csr_and_wide_16bit_bundle(device, tmp_path):
    """Covers CSR sparse ingestion and 16-bit (>256 bins) EFB bundle packing."""
    rng = np.random.default_rng(23)
    n = 120_000
    # 270 mutually exclusive binary columns -> 271 bins in one bundle -> 16-bit DenseBin.
    num_oh = 270
    lvl = rng.integers(0, num_oh, size=n)
    rows = np.arange(n, dtype=np.int32)
    cols = lvl.astype(np.int32)
    vals = np.ones(n, dtype=np.float32)

    # Plant 5 out-of-sample collisions between col 0 and col 1.
    cand = np.where(lvl == 0)[0][5:10]
    rows_col = np.concatenate([rows, cand.astype(np.int32)])
    cols_col = np.concatenate([cols, np.ones(len(cand), dtype=np.int32)])
    vals_col = np.ones(len(rows_col), dtype=np.float32)

    x_clean_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, num_oh))
    x_col_csr = sparse.csr_matrix((vals_col, (rows_col, cols_col)), shape=(n, num_oh))
    x_col_dense = x_col_csr.toarray()
    y = (5.0 * x_col_dense[:, 0] + 3.0 * x_col_dense[:, 1] + 0.1 * rng.standard_normal(n)).astype(np.float32)

    params = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 1,
        "learning_rate": 0.3,
        "max_bin": 511,
        "device_type": device,
        "enable_bundle": True,
        "bin_construct_sample_cnt": 25_000,
        "verbose": -1,
        "seed": 1,
    }
    ds_clean = lgb.Dataset(x_clean_csr, label=y, params=params, free_raw_data=False).construct()
    clean_groups = _num_groups(ds_clean, tmp_path)
    # CPU packs all 270 binary cols into one 16-bit DenseBin bundle; CUDA caps
    # single-value bundles at 256 bins (2 bundles here).
    assert clean_groups == (2 if device == "cuda" else 1)

    ds_col = lgb.Dataset(x_col_csr, label=y, params=params, free_raw_data=False).construct()
    assert _num_groups(ds_col, tmp_path) == clean_groups + 1
    bst = lgb.train(params, ds_col, num_boost_round=8)
    assert _misplaced_rows(bst, x_col_dense) == 0

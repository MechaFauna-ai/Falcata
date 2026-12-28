# coding: utf-8
"""Identical CUDA FeaturePool fits give byte-identical pools, and CPU and CUDA resolve equal operators alike."""

import os

import numpy as np
import pytest

from falcata.feature_pool import FeaturePool

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda",
)

N_REPEATS = 25
KOP_RATIO = "3"


def _data(n_classes, n=30_000):
    """a / b explains y and b is positive: ratio and signed_ratio have the same value on every row."""
    rng = np.random.default_rng(1265)
    y = rng.integers(0, max(n_classes, 2), n).astype(np.float64)
    b = rng.uniform(1.0, 3.0, n)
    a = (y + 0.5 * rng.normal(size=n)) * b
    g_small = rng.integers(0, 5, n)  # groups over many summation tiles
    g_large = rng.integers(0, 1500, n)  # groups inside a tile and across a tile border
    c = rng.normal(size=5)[g_small] + rng.normal(size=1500)[g_large] + rng.normal(size=n)
    c[rng.random(n) < 0.05] = np.nan
    low_card = rng.integers(0, 12, n)
    X = np.column_stack([a, b, c, low_card, g_small, g_large]).astype(np.float64)
    if n_classes == 1:
        y = a / b
    return X, y, (rng.permutation(n) % 5).astype(np.uint8)


def _fit(X, y, folds, n_classes, device):
    pool = FeaturePool(
        max_interactions=4,
        max_groupby_pairs=8,
        max_freq_cols=2,
        enable_row_stats=2,
        svd_rank=0,
        min_interaction_gain=0.0,
        device=device,
    )
    Z = pool.fit_transform(
        X,
        y,
        numeric_cols=[0, 1, 2, 3],
        categorical_cols=[4, 5],
        num_classes=n_classes,
        fold_ids=folds,
        copy_orig=False,
        dtype=np.float64,
    )
    return pool.to_string(), Z


def _field(text, name):
    return next(line for line in text.splitlines() if line.startswith(name + "=")).partition("=")[2]


@pytest.mark.parametrize(
    ("n_classes", "use_folds"),
    [(4, True), (40, True), (40, False), (1, True), (1, False)],
)
def test_cuda_feature_pool_fits_are_byte_identical(n_classes, use_folds):
    X, y, folds = _data(n_classes)
    folds = folds if use_folds else None
    text, Z = _fit(X, y, folds, n_classes, "cuda")
    assert _field(text, "inter_op")
    assert _field(text, "gb_global_mean")
    for _ in range(N_REPEATS - 1):
        text_i, Z_i = _fit(X, y, folds, n_classes, "cuda")
        assert text_i == text
        assert Z_i.tobytes() == Z.tobytes()


@pytest.mark.parametrize(
    ("n_classes", "use_folds"),
    [(4, True), (4, False), (40, True), (40, False), (1, True), (1, False)],
)
def test_equal_operators_go_to_the_first_one_on_cpu_and_cuda(n_classes, use_folds):
    X, y, folds = _data(n_classes)
    folds = folds if use_folds else None
    text_cpu, Z_cpu = _fit(X, y, folds, n_classes, "cpu")
    text_gpu, Z_gpu = _fit(X, y, folds, n_classes, "cuda")
    for name in ("inter_col0", "inter_col1", "inter_op", "gb_cat_col", "gb_num_col"):
        assert _field(text_gpu, name) == _field(text_cpu, name)
    # ratio(a, b) and signed_ratio(a, b) tie; the first one in the candidate order wins.
    col0, col1, ops = (_field(text_gpu, name).split() for name in ("inter_col0", "inter_col1", "inter_op"))
    tied = [op for i, op in enumerate(ops) if (col0[i], col1[i]) == ("0", "1")]
    assert tied == [KOP_RATIO]
    # The group sums cover groups inside a tile, across a tile border and over many tiles.
    for name in ("gb_global_mean", "gb_global_std"):
        np.testing.assert_allclose(
            np.array(_field(text_gpu, name).split(), dtype=np.float64),
            np.array(_field(text_cpu, name).split(), dtype=np.float64),
            rtol=1e-11,
        )
    # Generated features pass through float32, so a last-bit difference of a mean can show up as 1e-7.
    np.testing.assert_allclose(Z_gpu, Z_cpu, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("n_classes", [1, 4, 40])
@pytest.mark.parametrize("use_folds", [True, False])
def test_wide_tables_select_the_same_pairs_on_cpu_and_cuda(n_classes, use_folds):
    """More than 80 equal pairs compete at the 80-pair linear pre-screen cutoff."""
    X, y, folds = _data(n_classes, n=5000)
    # 12 copies of (a, b) produce > 80 tied qualifying (a_i, b_j) pairs across all six cases.
    X = np.tile(X[:, :2], (1, 12))
    pools = []
    for device in ("cpu", "cuda", "cuda"):
        pool = FeaturePool(
            max_interactions=80, max_groupby_pairs=0, max_freq_cols=0, enable_row_stats=0, svd_rank=0, device=device
        )
        pool.fit_transform(
            X,
            y,
            numeric_cols=list(range(X.shape[1])),
            categorical_cols=[],
            num_classes=n_classes,
            fold_ids=folds if use_folds else None,
        )
        pools.append(pool.to_string())
    assert len(_field(pools[0], "inter_op").split()) == 80
    assert pools[1] == pools[2]
    for name in ("inter_col0", "inter_col1", "inter_op"):
        assert _field(pools[1], name) == _field(pools[0], name)


@pytest.mark.parametrize("use_folds", [True, False])
def test_group_sums_over_three_tile_levels_match_numpy(use_folds):
    """One group spans hundreds of 256-row tiles between groups of one row; the tiles need three levels."""
    n, n_single, n_mid, mid, prior = 100_000, 900, 20, 500, 1.0
    assert n > 256 * 128  # more than 256 partial sums after the first level
    rng = np.random.default_rng(1417)
    big = n - 2 * n_single - n_mid * mid
    size = np.concatenate([np.ones(n_single, int), [big], np.ones(n_single, int), np.full(n_mid, mid)])
    code = np.repeat(np.arange(len(size)), size)
    # The groups of 500 rows cross a tile border and have another mean, so that the column is selected.
    x = 100.0 + rng.normal(size=n) + 3.0 * (code > 2 * n_single)
    order = rng.permutation(n)
    code, x = code[order], x[order]
    X = np.column_stack([x, code]).astype(np.float64)
    folds = (np.arange(n) % 5).astype(np.uint8) if use_folds else None

    def fit(device):
        pool = FeaturePool(
            max_interactions=0,
            max_groupby_pairs=1,
            groupby_prior=prior,
            max_freq_cols=0,
            enable_row_stats=0,
            svd_rank=0,
            device=device,
        )
        Z = pool.fit_transform(
            X, x, numeric_cols=[0], categorical_cols=[1], fold_ids=folds, copy_orig=False, dtype=np.float64
        )
        return pool.to_string(), Z

    text, Z = fit("cuda")
    text_again, Z_again = fit("cuda")
    assert text_again == text
    assert Z_again.tobytes() == Z.tobytes()
    # Generated features pass through float32, so a last-bit difference of a mean can show up as 1e-7.
    np.testing.assert_allclose(Z, fit("cpu")[1], rtol=1e-6, atol=1e-6)

    # Reference in extended precision, mixed with the global statistics as the pool does.
    xl = x.astype(np.longdouble)
    cnt = np.bincount(code)
    mean = np.zeros(len(cnt), dtype=np.longdouble)
    np.add.at(mean, code, xl)
    mean /= cnt
    var = np.zeros(len(cnt), dtype=np.longdouble)
    np.add.at(var, code, (xl - mean[code]) ** 2)
    var /= cnt
    mean0 = xl.mean()
    var0 = ((xl - mean0) ** 2).mean()
    mu = (cnt * mean + prior * mean0) / (cnt + prior)
    sd = np.sqrt((cnt * (var + (mean - mu) ** 2) + prior * (var0 + (mean0 - mu) ** 2)) / (cnt + prior))

    def values(name):
        return np.array(_field(text, name).split(), dtype=np.float64)

    assert len(values("gb_table_keys")) == len(size)
    np.testing.assert_allclose(values("gb_global_mean"), [float(mean0)], rtol=1e-13)
    np.testing.assert_allclose(values("gb_global_std"), [float(np.sqrt(var0))], rtol=1e-13)
    np.testing.assert_allclose(values("gb_table_mean"), mu.astype(np.float64), rtol=1e-13)
    np.testing.assert_allclose(values("gb_table_std"), sd.astype(np.float64), rtol=1e-12)


def test_pseudo_categorical_oof_many_folds_is_byte_identical():
    """Pseudo-categorical OOF with >8 folds across multiple 4096-row tiles repeats byte for byte."""
    rng = np.random.default_rng(99)
    n = 30_000
    x0 = rng.normal(size=n)
    x1 = 2.0 * np.sin(x0) + 0.5 * rng.normal(size=n)
    x2 = rng.uniform(1.0, 5.0, size=n)
    y = x1 + 0.3 * x0 * x2 + 0.2 * rng.normal(size=n)
    X = np.column_stack([x0, x1, x2]).astype(np.float64)
    folds = (rng.permutation(n) % 11).astype(np.uint8)

    def fit(device):
        pool = FeaturePool(
            max_interactions=3,
            max_groupby_pairs=4,
            max_freq_cols=0,
            enable_row_stats=1,
            svd_rank=0,
            device=device,
        )
        Z = pool.fit_transform(
            X,
            y,
            numeric_cols=[0, 1, 2],
            categorical_cols=[],
            num_classes=1,
            fold_ids=folds,
            copy_orig=False,
            dtype=np.float64,
        )
        return pool.to_string(), Z

    text, Z = fit("cuda")
    assert _field(text, "gb_global_mean")
    for _ in range(N_REPEATS - 1):
        text_i, Z_i = fit("cuda")
        assert text_i == text
        assert Z_i.tobytes() == Z.tobytes()
    text_cpu, Z_cpu = fit("cpu")
    for name in ("gb_cat_col", "gb_num_col"):
        assert _field(text, name) == _field(text_cpu, name)
    np.testing.assert_allclose(Z, Z_cpu, rtol=1e-6, atol=1e-6)

# coding: utf-8
"""paired_group_bootstrap against explicit row expansion of the groups each replicate draws."""

import ctypes
import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, _has_metal_predictor, _safe_call

HAS_METAL = _has_metal_predictor()
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(os.getenv("TASK") != "cuda", reason="needs CUDA")),
    pytest.param("metal", marks=pytest.mark.skipif(not HAS_METAL, reason="needs Metal")),
]


def draw(num_groups, seed, replicate):
    out = np.empty(num_groups, dtype=np.int32)
    _safe_call(
        _LIB.FLC_GroupBootstrapDraw(
            ctypes.c_int32(num_groups),
            ctypes.c_uint64(seed),
            ctypes.c_int32(replicate),
            out.ctypes.data_as(ctypes.c_void_p),
        )
    )
    return out


def reference_score(metric, y, p, w):
    """The metric on explicit rows, or None where it is undefined."""
    y, p, w = (np.asarray(v, dtype=np.longdouble)[w > 0] for v in (y, p, w))
    if len(w) == 0:
        return None
    if metric == "rmse":
        return float(np.sqrt((w * (p - y) ** 2).sum() / w.sum()))
    if (y == y[0]).all() or (p == p[0]).all():
        return None
    y = y - y[0]
    p = p - p[0]
    y = y - (w * y).sum() / w.sum()
    p = p - (w * p).sum() / w.sum()
    return float((w * y * p).sum() / np.sqrt((w * y * y).sum() * (w * p * p).sum()))


def check_against_expansion(y, a, b, groups, weight, metric, device, seed, num_replicates=25, tolerance=1e-10):
    result = flc.paired_group_bootstrap(
        y,
        a,
        b,
        groups,
        sample_weight=weight,
        metric=metric,
        num_replicates=num_replicates,
        confidence_level=0.8,
        seed=seed,
        device=device,
        return_replicates=True,
    )
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=np.float64)
    ids = np.arange(len(y)) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(ids == g) for g in np.unique(ids)]
    assert result.num_groups == len(members)
    assert result.num_zero_weight_groups == sum(not (w[m] > 0).any() for m in members)
    scale = max(1.0, np.abs(np.concatenate([y, a, b])[np.tile(w > 0, 3)]).max()) if metric == "rmse" else 1.0
    np.testing.assert_allclose(result.score_a, reference_score(metric, y, a, w), rtol=0, atol=tolerance * scale)
    np.testing.assert_allclose(result.score_b, reference_score(metric, y, b, w), rtol=0, atol=tolerance * scale)
    diffs, excluded = [], [0, 0, 0]
    for r in range(num_replicates):
        rows = np.concatenate([members[g] for g in draw(len(members), seed, r)])
        expected = [reference_score(metric, y[rows], p[rows], w[rows]) for p in (a, b)]
        if None in expected:
            assert np.isnan(result.replicate_scores[r]).all()
            kept = rows[w[rows] > 0]
            excluded[0 if len(kept) == 0 else 1 if (y[kept] == y[kept[0]]).all() else 2] += 1
        else:
            np.testing.assert_allclose(result.replicate_scores[r], expected, rtol=0, atol=tolerance * scale)
            diffs.append(expected[1] - expected[0])
    assert result.num_valid_replicates == len(diffs)
    assert excluded == [
        result.num_excluded_zero_weight,
        result.num_excluded_constant_label,
        result.num_excluded_constant_prediction,
    ]
    spread = [result.standard_error, result.lower, result.upper]
    if len(diffs) < 2:
        assert np.isnan(spread).all()
    else:
        expected = [np.std(diffs, ddof=1), *np.quantile(diffs, [0.1, 0.9])]
        np.testing.assert_allclose(spread, expected, rtol=0, atol=4 * tolerance * scale)
    return result


def make_data(rng, num_rows, num_groups):
    groups = rng.integers(0, num_groups, num_rows)
    y = rng.normal(size=num_rows) + rng.normal(size=num_groups)[groups]
    return y, y + rng.normal(size=num_rows), 3 * y + 5 + 4 * rng.normal(size=num_rows), groups


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["rmse", "pearson"])
def test_matches_row_expansion_on_uneven_groups(metric, device):
    y = np.array([1.0, 2.0, 4.0, 3.0, 0.0, 5.0, 2.5, 7.0])
    a = np.array([1.5, 1.0, 4.5, 3.0, 1.0, 4.0, 2.0, 5.0])
    b = np.array([0.0, 2.0, 3.0, 3.5, 0.5, 6.0, 3.0, np.nan])
    weight = np.array([1.0, 0.5, 2.0, 0.0, 3.0, 1.0, 0.25, 0.0])
    groups = np.array([7, -2, 7, 7, 30, -2, 7, 9])  # the last group has no weight, and a NaN that must be ignored
    result = check_against_expansion(y, a, b, groups, weight, metric, device, seed=5, num_replicates=200)
    assert result.num_zero_weight_groups == 1
    assert any(len(set(draw(4, 5, r))) < 4 for r in range(200))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["rmse", "pearson"])
def test_paired_properties(metric, device):
    rng = np.random.default_rng(1)
    y, a, b, groups = make_data(rng, 3000, 200)
    options = {"metric": metric, "num_replicates": 300, "seed": 9, "device": device}
    same = flc.paired_group_bootstrap(y, a, a, groups, **options)
    assert (same.difference, same.standard_error, same.lower, same.upper) == (0.0, 0.0, 0.0, 0.0)
    forward = flc.paired_group_bootstrap(y, a, b, groups, **options)
    swapped = flc.paired_group_bootstrap(y, b, a, groups, **options)
    assert forward.standard_error > 0
    assert forward.lower < forward.difference < forward.upper
    assert swapped.difference == -forward.difference
    assert swapped.standard_error == forward.standard_error
    assert (swapped.lower, swapped.upper) == (-forward.upper, -forward.lower)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["rmse", "pearson"])
def test_one_group_per_row_is_the_ordinary_paired_bootstrap(metric, device):
    rng = np.random.default_rng(2)
    y, a, b, _ = make_data(rng, 400, 10)
    options = {"metric": metric, "num_replicates": 100, "device": device, "return_replicates": True}
    by_row = check_against_expansion(y, a, b, None, None, metric, device, seed=0)
    assert by_row.num_groups == 400
    rows = flc.paired_group_bootstrap(y, a, b, **options)
    explicit = flc.paired_group_bootstrap(y, a, b, np.arange(400), **options)
    np.testing.assert_array_equal(rows.replicate_scores, explicit.replicate_scores)


@pytest.mark.parametrize("device", DEVICES)
def test_degenerate_replicates_are_counted_and_left_out(device):
    # three groups: label constant within each, A constant except in the last group, one group without weight
    y = np.array([1e8, 1e8, 2e8, 2e8, 5.0])
    a = np.array([0.1, 0.1, 0.1, 0.3, 9.0])
    b = np.array([0.7, 0.2, 0.4, 0.9, 9.0])
    result = check_against_expansion(
        y, a, b, [0, 0, 1, 1, 2], np.array([1.0, 2.0, 3.0, 1.0, 0.0]), "pearson", device, seed=3, num_replicates=300
    )
    assert result.num_excluded_zero_weight > 0
    assert result.num_excluded_constant_label > 0
    assert result.num_valid_replicates > 0
    prediction = check_against_expansion(
        np.arange(4.0), np.array([1.0, 1.0, 1.0, 2.0]), np.arange(4.0) ** 2, None, None, "pearson", device, seed=3
    )
    assert prediction.num_excluded_constant_prediction > 0


@pytest.mark.parametrize("device", DEVICES)
def test_pearson_stays_accurate_when_a_replicate_misses_the_dominant_group(device):
    # one huge group far away sets the global centre and scale; replicates without it are recentred
    rng = np.random.default_rng(4)
    y, a, b, groups = make_data(rng, 300, 6)
    far = groups == 0
    for values in (y, a, b):
        values[far] += 1e6
    check_against_expansion(y, a, b, groups, None, "pearson", device, seed=1, num_replicates=60, tolerance=1e-8)


def test_pearson_ignores_units_and_weight_scale():
    rng = np.random.default_rng(5)
    y, a, b, groups = make_data(rng, 500, 40)
    weight = rng.exponential(size=500)
    base = flc.paired_group_bootstrap(y, a, b, groups, sample_weight=weight, metric="pearson", device="cpu")
    other = flc.paired_group_bootstrap(
        1e200 * y, 1e-200 * a, 7 - 3 * b, groups, sample_weight=1e250 * weight, metric="pearson", device="cpu"
    )
    assert other.score_a == pytest.approx(base.score_a, abs=1e-12)
    assert other.score_b == pytest.approx(-base.score_b, abs=1e-12)


def test_large_offsets_and_extreme_magnitudes():
    y = np.array([0.0, 2.0, 0.0, 2.0])
    groups = [0, 0, 1, 1]
    result = flc.paired_group_bootstrap(y, y + 1e16, y, groups, metric="pearson", device="cpu", num_replicates=20)
    assert result.score_a == result.score_b == pytest.approx(1)
    assert result.difference == result.standard_error == 0
    a, b = np.array([0.0, 1.0, 5.0, 2.0]), np.zeros(4)
    base = flc.paired_group_bootstrap(b, a, b, device="cpu", num_replicates=50)
    for unit in (1e200, 1e-200, 1e307):
        scaled = flc.paired_group_bootstrap(b, a * unit, b, device="cpu", num_replicates=50)
        assert scaled.standard_error / unit == pytest.approx(base.standard_error)
        assert scaled.lower / unit == pytest.approx(base.lower)
    # the scale of one prediction does not affect the score of the other
    assert flc.paired_group_bootstrap(b, a, a * 1e200, device="cpu").score_a == pytest.approx(base.score_a)


def test_list_of_integers_around_the_signed_limit_keeps_its_groups():
    ids = [1, 2**63, 2**63 + 1]
    result = flc.paired_group_bootstrap([1, 2, 3], [1, 2, 4], [0, 1, 1], ids, device="cpu", num_replicates=20)
    assert result.num_groups == 3
    with pytest.raises(ValueError, match="missing"):
        flc.paired_group_bootstrap([1, 2, 3], [1, 2, 4], [0, 1, 1], ["A", np.nan, "nan"], device="cpu")
    with pytest.raises(TypeError, match="not supported between"):
        flc.paired_group_bootstrap([1, 2, 3], [1, 2, 4], [0, 1, 1], [1, "1", 2], device="cpu")


def test_group_mean_that_is_not_representable():
    y, groups = np.array([0.0, 1, 0, 0]), [0, 0, 1, 1]
    a = np.array([1 - 2.0**-53, 1, 0, 0])
    scores = flc.paired_group_bootstrap(
        y, a, y, groups, metric="pearson", device="cpu", num_replicates=50, return_replicates=True
    ).replicate_scores
    only_first = np.array([(draw(2, 0, r) == 0).all() for r in range(50)])
    assert only_first.any()
    np.testing.assert_allclose(scores[only_first], 1)


def test_point_score_with_a_far_away_first_row():
    y = np.array([1, 1e-17, 1e-17])
    weight = [1e-50, 1, 1]
    result = flc.paired_group_bootstrap(y, y, y, sample_weight=weight, metric="pearson", device="cpu", num_replicates=9)
    assert result.score_a == pytest.approx(1)


def test_group_ids_of_any_sortable_type():
    rng = np.random.default_rng(6)
    y, a, b, groups = make_data(rng, 300, 12)
    unsigned = groups.astype(np.uint64) + np.uint64(2**63)
    results = [
        flc.paired_group_bootstrap(y, a, b, ids, device="cpu", num_replicates=50)
        for ids in (groups, groups - 2**62, groups * 2**58, unsigned, unsigned.astype(">u8"), groups + 0.5)
        + (np.array([f"id{g:03d}" for g in groups]), groups.astype(np.int8))
    ]
    assert all(r == results[0] for r in results)


def test_cuda_and_auto_agree_with_cpu():
    if os.getenv("TASK") != "cuda":
        pytest.skip("needs CUDA")
    rng = np.random.default_rng(8)
    y, a, b, groups = make_data(rng, 200000, 60000)  # several blocks per replicate
    for metric in ("rmse", "pearson"):
        cpu, cuda, auto = (
            flc.paired_group_bootstrap(
                y, a, b, groups, metric=metric, num_replicates=64, device=device, return_replicates=True
            )
            for device in ("cpu", "cuda", "auto")
        )
        np.testing.assert_allclose(cuda.replicate_scores, cpu.replicate_scores, rtol=1e-12)
        np.testing.assert_array_equal(cuda.replicate_scores, auto.replicate_scores)


def test_metal_and_auto_agree_with_cpu():
    if not HAS_METAL:
        pytest.skip("needs Metal")
    rng = np.random.default_rng(8)
    # 1. Above the 50M-draw auto crossover (60,000 groups * 1,000 reps = 60M draws) + multi-part blocks
    y, a, b, groups = make_data(rng, 200000, 60000)
    for metric in ("rmse", "pearson"):
        cpu, metal, auto = (
            flc.paired_group_bootstrap(
                y, a, b, groups, metric=metric, num_replicates=1000, device=device, return_replicates=True
            )
            for device in ("cpu", "metal", "auto")
        )
        np.testing.assert_allclose(metal.replicate_scores, cpu.replicate_scores, rtol=1e-12)
        np.testing.assert_array_equal(auto.replicate_scores, metal.replicate_scores)

    # 2. Multi-batch command buffer loop (> kMaxBlocksPerCB=16384 blocks)
    y_mb, a_mb, b_mb = np.arange(5.0), np.array([0.0, 2.0, 1.0, 4.0, 3.0]), np.array([0.5, 1.5, 2.5, 3.5, 4.5])
    for metric in ("rmse", "pearson"):
        c_mb = flc.paired_group_bootstrap(
            y_mb, a_mb, b_mb, metric=metric, num_replicates=20000, seed=3, device="cpu", return_replicates=True
        )
        m_mb = flc.paired_group_bootstrap(
            y_mb, a_mb, b_mb, metric=metric, num_replicates=20000, seed=3, device="metal", return_replicates=True
        )
        np.testing.assert_allclose(m_mb.replicate_scores, c_mb.replicate_scores, rtol=1e-12, equal_nan=True)
        assert m_mb.num_valid_replicates == c_mb.num_valid_replicates

    # 3. Pathological FP64 precision & underflow edge cases (replicate_scores + exclusion counts!)
    edge_cases = [
        # Extreme 1e-50 weight (6 valid of 9)
        (
            np.array([1.0, 1e-17, 1e-17]),
            np.array([1.0, 1e-17, 1e-17]),
            np.array([1.0, 1e-17, 1e-17]),
            None,
            [1e-50, 1.0, 1.0],
            "pearson",
            9,
            0,
        ),
        # RMSE small-error squared underflow (A=[1e30, 1, 1], B=[1e30, 0, 0])
        (np.zeros(3), np.array([1e30, 1.0, 1.0]), np.array([1e30, 0.0, 0.0]), None, None, "rmse", 32, 0),
        # Pearson squared-term underflow (y=[1e23, 1, 2, 3, 4])
        (
            np.array([1e23, 1.0, 2.0, 3.0, 4.0]),
            np.array([1e23, 1.0, 2.0, 3.0, 4.0]),
            np.array([1e23, 2.0, 1.0, 4.0, 3.0]),
            None,
            None,
            "pearson",
            64,
            0,
        ),
        # 53-bit vs 49-bit between-group mean difference ([0.0, 0.3, 0.1 + 0.2])
        (
            np.array([0.0, 0.3, 0.1 + 0.2]),
            np.array([0.0, 0.3, 0.1 + 0.2]),
            np.array([0.0, 0.3, 0.1 + 0.2]),
            None,
            None,
            "pearson",
            32,
            0,
        ),
        # Non-representable group mean (1 - 2^-53)
        (
            np.array([0.0, 1.0, 0.0, 0.0]),
            np.array([1.0 - 2.0**-53, 1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.0]),
            [0, 0, 1, 1],
            None,
            "pearson",
            50,
            0,
        ),
        # Large 1e16 offset
        (
            np.array([0.0, 2.0, 0.0, 2.0]),
            np.array([0.0, 2.0, 0.0, 2.0]) + 1e16,
            np.array([0.0, 2.0, 0.0, 2.0]),
            [0, 0, 1, 1],
            None,
            "pearson",
            20,
            0,
        ),
    ]
    for ye, ae, be, ge, we, met, reps, sd in edge_cases:
        rc = flc.paired_group_bootstrap(
            ye,
            ae,
            be,
            ge,
            sample_weight=we,
            metric=met,
            num_replicates=reps,
            seed=sd,
            device="cpu",
            return_replicates=True,
        )
        rm = flc.paired_group_bootstrap(
            ye,
            ae,
            be,
            ge,
            sample_weight=we,
            metric=met,
            num_replicates=reps,
            seed=sd,
            device="metal",
            return_replicates=True,
        )
        assert rm.num_valid_replicates == rc.num_valid_replicates
        assert rm.num_excluded_zero_weight == rc.num_excluded_zero_weight
        assert rm.num_excluded_constant_label == rc.num_excluded_constant_label
        assert rm.num_excluded_constant_prediction == rc.num_excluded_constant_prediction
        np.testing.assert_allclose(rm.replicate_scores, rc.replicate_scores, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_rejects_invalid_input():
    y = np.arange(4.0)
    with pytest.raises(flc.basic.FalcataError, match="at least 2 groups"):
        flc.paired_group_bootstrap(y, y, y, [1, 1, 1, 1], device="cpu")
    with pytest.raises(flc.basic.FalcataError, match="label is constant"):
        flc.paired_group_bootstrap(np.ones(4), y, y, metric="pearson", device="cpu")
    with pytest.raises(flc.basic.FalcataError, match="prediction B is constant"):
        flc.paired_group_bootstrap(y, y, np.ones(4), metric="pearson", device="cpu")
    with pytest.raises(flc.basic.FalcataError, match="every row has weight zero"):
        flc.paired_group_bootstrap(y, y, y, sample_weight=np.zeros(4), device="cpu")
    if not HAS_METAL:
        with pytest.raises(flc.basic.FalcataError, match="[Mm]etal"):
            flc.paired_group_bootstrap(y, y, y, device="metal")
    with pytest.raises(ValueError, match="missing"):
        flc.paired_group_bootstrap(y, y, y, [0.0, 1.0, np.nan, 2.0], device="cpu")


def random_case(rng):
    num_rows = int(rng.integers(3, 80))
    num_groups = int(rng.integers(2, num_rows + 1))
    groups = rng.integers(0, num_groups, num_rows)
    groups[:2] = [0, 1]
    kind = rng.integers(4)
    if kind == 0:  # few distinct values: ties and degenerate replicates
        y, a, b = rng.integers(0, 3, (3, num_rows)).astype(np.float64)
    else:
        y, a, b = rng.normal(size=(3, num_rows)) * 10.0 ** rng.integers(-3, 4, (3, 1))
        y, a, b = np.stack([y, a, b]) + rng.choice([0.0, 1.0, 1e4], (3, 1))
        if kind == 1:  # heavy tails
            y = np.sinh(np.clip(y, -9, 9))
            b = b**3
    weight = None
    if rng.random() < 0.7:
        weight = rng.exponential(size=num_rows) * (rng.random(num_rows) < 0.7) * 10.0 ** rng.integers(-5, 6)
        for values in (y, a, b):
            values[(weight == 0) & (rng.random(num_rows) < 0.2)] = np.nan
    if rng.random() < 0.3:
        groups = groups * 10**12 - 3
    return y, a, b, groups, weight


def run_fuzz(seed, device):
    rng = np.random.default_rng(seed)
    y, a, b, groups, weight = random_case(rng)
    metric = ["rmse", "pearson"][rng.integers(2)]
    w = np.ones(len(y)) if weight is None else weight
    if any(reference_score(metric, y, p, w) is None for p in (a, b)):
        with pytest.raises(flc.basic.FalcataError, match="constant|weight zero"):
            flc.paired_group_bootstrap(y, a, b, groups, sample_weight=weight, metric=metric, device=device)
        return
    check_against_expansion(y, a, b, groups, weight, metric, device, seed=int(rng.integers(2**63)), tolerance=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_fuzz(device):
    for seed in range(40):
        run_fuzz(seed, device)

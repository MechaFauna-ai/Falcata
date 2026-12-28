"""Reconciliation of the sign probabilities of a signed hurdle model (FLC_HurdleReconcile)."""

import os

import numpy as np
import pytest

import falcata as flc

POLICIES = ("report", "mean_preserving", "proportional")
requires_cuda = pytest.mark.skipif(os.environ.get("TASK") != "cuda", reason="needs a CUDA build and TASK=cuda")


def _reference(p_pos, p_neg, a, b, policy):
    """Independent implementation of the issue's formulas in extended precision, for inputs of shape (rows, seeds)."""
    p_pos, p_neg, a, b = (np.asarray(v, dtype=np.longdouble).reshape(len(v), -1) for v in (p_pos, p_neg, a, b))
    p_plus, p_minus = p_pos.mean(axis=1), p_neg.mean(axis=1)
    m_plus, m_minus = (p_pos * a).mean(axis=1), (p_neg * b).mean(axis=1)
    a = np.divide(m_plus, p_plus, out=np.zeros_like(p_plus), where=p_plus > 0)
    b = np.divide(m_minus, p_minus, out=np.zeros_like(p_minus), where=p_minus > 0)
    # Rows this close to a sum of one are rounding, see the C API documentation. Rows within rounding of that limit may
    # fall on either side of it, so the count is a range.
    limit = (p_pos.shape[1] + 2) * np.finfo(np.float64).eps
    excess = np.maximum(p_plus + p_minus - 1, 0)
    counts = (np.count_nonzero(excess > limit + 2e-15), np.count_nonzero(excess > max(limit - 2e-15, 0)))
    excess[excess <= limit] = 0
    over = excess > 0
    if policy == "mean_preserving":
        total = a + b
        half = np.full_like(total, 0.5)
        pos_share = np.divide(b, total, out=half.copy(), where=total > 0)
        neg_share = np.divide(a, total, out=half.copy(), where=total > 0)
        p_plus, p_minus = p_plus - excess * pos_share, p_minus - excess * neg_share
    elif policy == "proportional":
        scale = np.where(over, p_plus + p_minus, 1)
        p_plus, p_minus = p_plus / scale, p_minus / scale
    zero = 1 - p_plus - p_minus
    if policy != "report":
        zero[over] = 0
    return (
        np.stack([p_minus, zero, p_plus], axis=1),
        np.stack([b, a], axis=1),
        p_plus * a - p_minus * b,
        counts,
        excess.max(initial=0),
    )


def _assert_matches_reference(res, heads, policy, scale=1.0):
    masses, means, signed_mean, counts, max_excess = _reference(*heads, policy)
    np.testing.assert_allclose(res.masses, masses.astype(np.float64), rtol=0, atol=2e-14)
    np.testing.assert_allclose(res.cond_means, means.astype(np.float64), rtol=1e-13, atol=0)
    np.testing.assert_allclose(res.signed_mean, signed_mean.astype(np.float64), rtol=0, atol=2e-14 * scale)
    assert counts[0] <= res.excess_count <= counts[1]
    assert res.max_excess == pytest.approx(float(max_excess), abs=2e-14)


def test_issue_example():
    """p_pos=0.8, p_neg=0.6, means +2 and -1: 2/3 and 1/3 keep the prediction 1, normalizing gives 0.714286."""
    heads = ([0.8], [0.6], [2.0], [1.0])
    report = flc.reconcile_hurdle(*heads)
    np.testing.assert_allclose(report.masses, [[0.6, -0.4, 0.8]], atol=1e-15)
    np.testing.assert_allclose(report.signed_mean, [1.0], atol=1e-15)
    kept = flc.reconcile_hurdle(*heads, policy="mean_preserving")
    np.testing.assert_allclose(kept.masses, [[1 / 3, 0.0, 2 / 3]], atol=1e-15)
    np.testing.assert_allclose(kept.signed_mean, [1.0], atol=1e-15)
    scaled = flc.reconcile_hurdle(*heads, policy="proportional")
    np.testing.assert_allclose(scaled.signed_mean, [0.714286], atol=1e-6)
    for res in (report, kept, scaled):
        assert res.excess_count == 1
        assert res.max_excess == pytest.approx(0.4)
        np.testing.assert_array_equal(res.cond_means, [[1.0, 2.0]])


def test_million_random_pairs_and_edge_cases():
    """The issue's acceptance run: default_rng(404), a million uniform pairs plus edge cases."""
    rng = np.random.default_rng(404)
    n = 1_000_000
    p_pos, p_neg = rng.uniform(size=n), rng.uniform(size=n)
    a, b = rng.uniform(0, 3, size=n), rng.uniform(0, 3, size=n)
    edges = np.array(
        [
            [0, 0, 1, 1],  # no sign mass
            [1, 1, 0, 0],  # both magnitudes zero
            [1, 1, 3, 0],  # one magnitude zero
            [0, 1, 0, 2],  # a missing sign
            [1, 1e-12, 3, 3],  # extreme probabilities
            [0.25, 0.75, 1, 1],  # exactly coherent
        ]
    )
    heads = [np.concatenate([v, e]) for v, e in zip((p_pos, p_neg, a, b), edges.T, strict=True)]
    before = [h.copy() for h in heads]
    res = flc.reconcile_hurdle(*heads, policy="mean_preserving")
    for h, h0 in zip(heads, before, strict=True):
        np.testing.assert_array_equal(h, h0)
    original = heads[0] * heads[2] - heads[1] * heads[3]
    np.testing.assert_array_equal(res.signed_mean, original)
    implied = res.masses[:, 2] * res.cond_means[:, 1] - res.masses[:, 0] * res.cond_means[:, 0]
    assert np.abs(implied - original).max() <= 1e-15
    assert res.masses.min() >= 0.0
    assert np.abs(res.masses.sum(axis=1) - 1.0).max() <= 5e-16
    _assert_matches_reference(res, heads, "mean_preserving")
    np.testing.assert_array_equal(
        res.masses[n:], [[0, 1, 0], [0.5, 0, 0.5], [0, 0, 1], [1, 0, 0]] + res.masses[-2:].tolist()
    )
    np.testing.assert_array_equal(res.masses[-1], [0.75, 0.0, 0.25])
    # Rows that were already coherent come back bit for bit.
    valid = heads[0] + heads[1] <= 1
    np.testing.assert_array_equal(res.masses[valid][:, [2, 0]], np.stack(heads[:2], axis=1)[valid])


def test_small_masses_keep_their_precision():
    """A tiny magnitude leaves its sign a tiny mass, not zero: a zero would give that class an infinite log loss."""
    res = flc.reconcile_hurdle([1.0], [1.0], [1.0], [1e-17], policy="mean_preserving")
    np.testing.assert_allclose(res.masses, [[1e-17, 0.0, 1.0]], rtol=1e-15, atol=0)
    res = flc.reconcile_hurdle([0.5], [np.nextafter(0.5, 0)], [1.0], [1.0])
    assert res.masses[0, 1] == 2.0**-54


def test_swapping_the_signs_mirrors_the_result():
    """Exchanging the two signs mirrors the masses and negates the mean exactly."""
    rng = np.random.default_rng(1)
    p, q = rng.uniform(size=(2, 5000, 3))
    a, b = rng.exponential(size=(2, 5000, 3))
    for policy in POLICIES:
        one = flc.reconcile_hurdle(p, q, a, b, policy=policy)
        two = flc.reconcile_hurdle(q, p, b, a, policy=policy)
        np.testing.assert_array_equal(one.masses, two.masses[:, ::-1])
        np.testing.assert_array_equal(one.signed_mean, -two.signed_mean)


@pytest.mark.parametrize("policy", POLICIES)
def test_seed_permutations(policy):
    """The order of the seeds changes rounding only, and never what counts as excess."""
    rng = np.random.default_rng(2)
    p, q = rng.uniform(size=(2, 4000, 7))
    q[:2000] = 1.0 - p[:2000]  # coherent in every seed: must never be reported, whatever the summation order
    a, b = rng.exponential(size=(2, 4000, 7))
    base = flc.reconcile_hurdle(p, q, a, b, policy=policy)
    assert base.excess_count == np.count_nonzero((p + q)[2000:].mean(axis=1) > 1)
    for _ in range(5):
        order = rng.permutation(7)
        res = flc.reconcile_hurdle(*(v[:, order] for v in (p, q, a, b)), policy=policy)
        assert res.excess_count == base.excess_count
        np.testing.assert_allclose(res.masses, base.masses, rtol=0, atol=5e-15)
        np.testing.assert_allclose(res.signed_mean, base.signed_mean, rtol=0, atol=5e-15)


def test_pooling_is_not_the_mean_of_reconciled_seeds():
    """Pool first, reconcile once: a seed's own excess does not matter when the pooled row is coherent."""
    res = flc.reconcile_hurdle([[0.9, 0.1]], [[0.9, 0.1]], [[1.0, 5.0]], [[2.0, 2.0]], policy="mean_preserving")
    assert res.excess_count == 0
    np.testing.assert_allclose(res.masses, [[0.5, 0.0, 0.5]], atol=1e-15)
    np.testing.assert_allclose(res.cond_means, [[2.0, 1.4]], atol=1e-15)


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [
        (0, np.nan, "1 probabilities not finite"),
        (1, np.inf, "1 probabilities not finite"),
        (0, 1.0000001, r"1 probabilities outside \[0, 1\]"),
        (1, -1e-9, r"1 probabilities outside \[0, 1\]"),
        (2, np.nan, "1 magnitudes not finite"),
        (3, np.inf, "1 magnitudes not finite"),
        (3, -0.5, "1 magnitudes negative"),
    ],
)
@pytest.mark.parametrize("policy", POLICIES)
def test_invalid_values_are_rejected_not_reconciled(index, value, message, policy):
    """Invalid inputs are an error under every policy, separate from the excess report."""
    heads = [np.full(9000, v) for v in (0.8, 0.6, 2.0, 1.0)]
    heads[index][8123] = value
    with pytest.raises(flc.basic.FalcataError, match=f"{message}.*first invalid row 8123"):
        flc.reconcile_hurdle(*heads, policy=policy)


def test_arguments():
    """Wrong shapes and policies raise before the native call; no rows is a valid input."""
    with pytest.raises(ValueError, match="policy"):
        flc.reconcile_hurdle([0.5], [0.5], [1.0], [1.0], policy="normalize")
    with pytest.raises(ValueError, match="same shape"):
        flc.reconcile_hurdle([0.5, 0.5], [0.5], [1.0], [1.0])
    with pytest.raises(ValueError, match="n_seeds"):
        flc.reconcile_hurdle(*(np.ones((2, 2, 2)),) * 4)
    with pytest.raises(ValueError, match="masked"):
        flc.reconcile_hurdle(np.ma.array([0.5, 0.5], mask=[0, 1]), *(np.full(2, 0.5),) * 3)
    with pytest.raises(TypeError, match="real numbers"):
        flc.reconcile_hurdle(np.array([0.5 + 1j]), [0.5], [1.0], [1.0])
    empty = flc.reconcile_hurdle(*(np.empty((0, 3)),) * 4)
    assert empty.masses.shape == (0, 3)
    assert (empty.excess_count, empty.max_excess) == (0, 0.0)


def _random_case(rng):
    n, k = int(rng.choice([1, 2, 17, 300, 5000, 20000])), int(rng.integers(1, 9))
    shape = (n, k) if k > 1 or rng.random() < 0.5 else (n,)
    dtype = rng.choice([np.float32, np.float64])
    scale = float(10.0 ** rng.integers(-3, 4))
    heads = []
    for i in range(4):
        v = rng.beta(*rng.choice([0.2, 1.0, 5.0], size=2), size=shape) if i < 2 else rng.exponential(scale, size=shape)
        v[rng.random(shape) < rng.choice([0.0, 0.2])] = 0.0
        if i < 2:
            v[rng.random(shape) < rng.choice([0.0, 0.2])] = 1.0
        heads.append(np.asarray(v, dtype=dtype, order=rng.choice(["C", "F"])))
    if rng.random() < 0.2:
        heads[1] = np.asarray(1 - heads[0].astype(np.float64), dtype=dtype)
    if rng.random() < 0.2:
        heads[int(rng.integers(4))] = heads[0].astype(np.float64)  # mixed types (also a magnitude below one)
    if rng.random() < 0.2:
        heads = [h[::-1] for h in heads]
    return heads, max(1.0, *(float(h.max()) for h in heads[2:]))


@pytest.mark.parametrize("seed", range(int(os.environ.get("HURDLE_FUZZ_CASES", "40"))))
def test_fuzz_against_reference(seed):
    """Random shapes, layouts, types and extreme rows against the extended-precision reference."""
    rng = np.random.default_rng([1069, seed])
    heads, scale = _random_case(rng)
    for policy in POLICIES:
        res = flc.reconcile_hurdle(*heads, policy=policy, num_threads=int(rng.integers(0, 5)))
        _assert_matches_reference(res, heads, policy, scale)
        if policy != "report":
            assert res.masses.min() >= 0.0


def _to_device(library, array):
    if library == "cupy":
        cupy = pytest.importorskip("cupy")
        return cupy.asarray(array)
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch without CUDA")
    return torch.as_tensor(array.copy(), device="cuda")  # torch takes no negative strides


def _to_host(array):
    return array.get() if hasattr(array, "get") else array.cpu().numpy()


@requires_cuda
@pytest.mark.parametrize("library", ["cupy", "torch"])
def test_device_inputs_stay_on_device_and_match_cpu(library):
    """Device arrays give device arrays with the bits of the CPU result."""
    for seed in range(int(os.environ.get("HURDLE_FUZZ_CASES", "40"))):
        heads, _ = _random_case(np.random.default_rng([1069, seed]))
        device_heads = [_to_device(library, h) for h in heads]
        for policy in POLICIES:
            host = flc.reconcile_hurdle(*heads, policy=policy)
            res = flc.reconcile_hurdle(*device_heads, policy=policy)
            for name in ("masses", "cond_means", "signed_mean"):
                got = getattr(res, name)
                assert type(got) is type(device_heads[0])
                np.testing.assert_array_equal(_to_host(got), getattr(host, name), err_msg=f"{seed} {policy} {name}")
            assert (res.excess_count, res.max_excess) == (host.excess_count, host.max_excess)


@requires_cuda
@pytest.mark.parametrize("library", ["cupy", "torch"])
def test_device_input_errors(library):
    """Mixed placements and invalid device values are errors, never a copy to the CPU."""
    heads = [_to_device(library, np.full(1000, v)) for v in (0.8, 0.6, 2.0, 1.0)]
    with pytest.raises(TypeError, match="all be host arrays or all be CUDA arrays"):
        flc.reconcile_hurdle(heads[0], np.full(1000, 0.6), heads[2], heads[3])

    class Foreign:  # another producer: its stream cannot be ordered with the conversions
        __cuda_array_interface__ = heads[1].__cuda_array_interface__

    with pytest.raises(TypeError, match="four CuPy arrays or four PyTorch"):
        flc.reconcile_hurdle(heads[0], Foreign(), heads[2], heads[3])
    heads[1][77] = 2.0
    with pytest.raises(flc.basic.FalcataError, match="outside .*first invalid row 77"):
        flc.reconcile_hurdle(*heads, policy="mean_preserving")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_four_models_end_to_end_and_after_reload(device, tmp_path):
    """Two binary and two magnitude models per seed; saved and reloaded heads reconcile to the same bits."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 6))
    y = X[:, 0] + rng.normal(size=3000)
    y[np.abs(y) < 0.05] = 0.0
    X_test = rng.normal(size=(1000, 6))
    pos, neg = y > 0, y < 0

    def predictions(models):
        p = [np.column_stack([m.predict(X_test) for m in heads]) for heads in models]
        return p[0], p[1], np.maximum(p[2], 0), np.maximum(p[3], 0)

    models = [[], [], [], []]
    for seed in range(3):
        params = {"device_type": device, "num_leaves": 15, "bagging_fraction": 0.7, "bagging_freq": 1, "verbose": -1}
        params["seed"] = seed
        jobs = [
            ({"objective": "binary"}, X, pos.astype(float)),
            ({"objective": "binary"}, X, neg.astype(float)),
            ({"objective": "regression"}, X[pos], y[pos]),
            ({"objective": "regression"}, X[neg], -y[neg]),
        ]
        for heads, (extra, X_head, y_head) in zip(models, jobs, strict=True):
            heads.append(flc.train({**params, **extra}, flc.Dataset(X_head, y_head), num_boost_round=20))
    raw = flc.reconcile_hurdle(*predictions(models))
    res = flc.reconcile_hurdle(*predictions(models), policy="mean_preserving")
    assert raw.excess_count == res.excess_count > 0
    np.testing.assert_array_equal(res.signed_mean, raw.signed_mean)
    implied = res.masses[:, 2] * res.cond_means[:, 1] - res.masses[:, 0] * res.cond_means[:, 0]
    np.testing.assert_allclose(implied, raw.signed_mean, rtol=0, atol=1e-14)
    np.testing.assert_allclose(res.masses.sum(axis=1), 1.0, rtol=0, atol=1e-15)

    reloaded = []
    for h, heads in enumerate(models):
        for s, m in enumerate(heads):
            m.save_model(tmp_path / f"{h}_{s}.txt")
        reloaded.append([flc.Booster(model_file=tmp_path / f"{h}_{s}.txt") for s in range(3)])
    again = flc.reconcile_hurdle(*predictions(reloaded), policy="mean_preserving")
    np.testing.assert_array_equal(again.masses, res.masses)
    np.testing.assert_array_equal(again.signed_mean, res.signed_mean)

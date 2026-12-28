# coding: utf-8
"""Fixed family-balanced regression blends with an explicit normalization order (#1077)."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, FalcataError
from falcata.ensemble import select_and_merge_ensemble

SWITCHES = [(False, False), (False, True), (True, False), (True, True)]


def _z_params(v, w):
    mean = np.average(v, weights=w)
    return mean, np.sqrt(np.average((v - mean) ** 2, weights=w))


def _explicit_blend(train, w, test, groups, z_members, z_groups, member_w=None, group_w=None):
    """Independent reference: do the steps on whole columns, never flattening them."""
    keep = w > 0
    train, w = train[keep], w[keep]
    group_w = np.ones(len(groups)) if group_w is None else np.asarray(group_w, dtype=float)
    total = np.zeros(len(test))
    for members, mass in zip(groups, group_w, strict=True):
        if mass == 0:
            continue
        shares = np.ones(len(members)) if member_w is None else np.asarray([member_w[j] for j in members], dtype=float)
        u_train, u_test = np.zeros(len(train)), np.zeros(len(test))
        for j, share in zip(members, shares / shares.sum(), strict=True):
            a, b = train[:, j], test[:, j]
            if z_members:
                mean, sd = _z_params(a, w)
                constant = np.ptp(a) == 0
                a, b = (0 * a, 0 * b) if constant else ((a - mean) / sd, (b - mean) / sd)
            u_train, u_test = u_train + share * a, u_test + share * b
        if z_groups:
            mean, sd = _z_params(u_train, w)
            constant = np.ptp(u_train) <= 1e-13 * (1 + np.abs(u_train).max())
            u_test = 0 * u_test if constant else (u_test - mean) / sd
        total += mass / group_w.sum() * u_test
    return total


def test_issue_example():
    P = np.array([[0, 2, 1], [1, 2, 0], [2, 6, 1], [3, 2, 4]], dtype=float)
    groups = {"ab": ["a", "b"], "c": ["c"]}
    a, b, c = P.T

    def z(v):
        return (v - v.mean()) / v.std()

    u = (a + b) / 2
    raw = flc.fit_group_balanced_blend(P, groups, candidate_ids="abc")
    np.testing.assert_array_equal(raw.weights, [0.25, 0.25, 0.5])
    assert raw.intercept == 0.0
    assert raw.oof_metric is None

    sel = flc.fit_group_balanced_blend(P, groups, candidate_ids="abc", standardize_groups=True)
    np.testing.assert_allclose(sel.weights, [0.25 / u.std(), 0.25 / u.std(), 0.5 / c.std()], rtol=1e-14)
    np.testing.assert_allclose(P @ sel.weights + sel.intercept, (z(u) + z(c)) / 2, atol=1e-14)
    np.testing.assert_allclose(sel.oof_prediction, (z(u) + z(c)) / 2, atol=1e-14)

    both = flc.fit_group_balanced_blend(
        P, groups, candidate_ids="abc", standardize_members=True, standardize_groups=True
    )
    other = (z((z(a) + z(b)) / 2) + z(c)) / 2
    np.testing.assert_allclose(P @ both.weights + both.intercept, other, atol=1e-14)
    assert abs(sel.oof_prediction - both.oof_prediction).max() == pytest.approx(0.1317921803, abs=1e-9)

    # The existing mean still weights columns, not groups.
    mean = flc.select_ensemble_weights(P, np.arange(4.0), task="regression", method="mean")
    np.testing.assert_array_equal(mean.weights, np.full(3, 1 / 3))
    assert mean.intercept == 0.0


@pytest.mark.parametrize(("z_members", "z_groups"), SWITCHES)
def test_replicates_do_not_add_mass_and_scale_is_removed(z_members, z_groups):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 500))
    kw = {"standardize_members": z_members, "standardize_groups": z_groups}
    single = flc.fit_group_balanced_blend(np.c_[a, b], {0: [0], 1: [1]}, **kw)
    repeated = flc.fit_group_balanced_blend(np.c_[a, a, a, a, a, b], {0: range(5), 1: [5]}, **kw)
    np.testing.assert_allclose(repeated.oof_prediction, single.oof_prediction, atol=1e-13)
    np.testing.assert_allclose(repeated.weights[:5], single.weights[0] / 5, rtol=1e-12)
    if z_members or z_groups:
        rescaled = flc.fit_group_balanced_blend(np.c_[1e3 * a + 7, b], {0: [0], 1: [1]}, **kw)
        np.testing.assert_allclose(rescaled.oof_prediction, single.oof_prediction, atol=1e-12)


@pytest.mark.parametrize(("z_members", "z_groups"), SWITCHES)
def test_held_out_rows_do_not_affect_their_own_moments(z_members, z_groups):
    rng = np.random.default_rng(1)
    n = 9000  # more than one block
    P = rng.normal(size=(n, 5)) * [1, 5, 0.1, 2, 3] + [0, 1, 2, 3, 4]
    folds = rng.integers(0, 4, size=n)
    groups = {"x": [0, 3, 4], "y": [1], "z": [2]}
    kw = {"standardize_members": z_members, "standardize_groups": z_groups, "fold_ids": folds}
    base = flc.fit_group_balanced_blend(P, groups, **kw)

    # Perturb half of fold 2. The other half of the fold must keep its predictions bit for bit.
    hit = np.flatnonzero(folds == 2)[::2]
    rest = np.setdiff1d(np.flatnonzero(folds == 2), hit)
    Q = P.copy()
    Q[hit] = Q[hit] * 1e6 + 1e8
    moved = flc.fit_group_balanced_blend(Q, groups, **kw)
    np.testing.assert_array_equal(moved.oof_prediction[rest], base.oof_prediction[rest])
    if z_members or z_groups:
        assert not np.array_equal(moved.weights, base.weights)  # the deployment fit does use them
        assert not np.array_equal(moved.oof_prediction[folds == 1], base.oof_prediction[folds == 1])

    # Weight 0 on the held-out rows gives the same training-side moments: the way to fit one custom split.
    split = flc.fit_group_balanced_blend(P, groups, **{**kw, "fold_ids": None}, sample_weight=(folds != 2) * 1.0)
    np.testing.assert_allclose(
        (P @ split.weights + split.intercept)[folds == 2], base.oof_prediction[folds == 2], atol=1e-12
    )


def test_constant_columns_and_groups_contribute_nothing():
    rng = np.random.default_rng(2)
    a = rng.normal(size=300)
    P = np.c_[a, np.full(300, 0.1), -a + 1e-3]
    res = flc.fit_group_balanced_blend(P, {"a": [0], "const": [1], "b": [2]}, standardize_groups=True)
    assert res.weights[1] == 0.0
    assert res.weights[0] == pytest.approx(1 / 3 / a.std())  # the lost mass is not given to the others
    res = flc.fit_group_balanced_blend(P, {"a": [0, 1], "b": [2]}, standardize_members=True)
    assert res.weights[1] == 0.0
    assert res.weights[0] == pytest.approx(1 / 4 / a.std())
    # Members that cancel leave a group mean that is constant up to rounding.
    for z_members in (False, True):
        res = flc.fit_group_balanced_blend(
            P, {"cancel": [0, 2], "const": [1]}, standardize_members=z_members, standardize_groups=True
        )
        np.testing.assert_array_equal(res.weights, 0.0)
        assert res.intercept == 0.0
    # Without standardization a constant is an ordinary column.
    res = flc.fit_group_balanced_blend(P, {"a": [0], "const": [1], "b": [2]})
    np.testing.assert_array_equal(res.weights, np.full(3, 1 / 3))
    # Constant only on the training side of one fold.
    folds = np.arange(300) % 3
    P[folds != 1, 1] = 5.0
    res = flc.fit_group_balanced_blend(P, {"a": [0], "k": [1], "b": [2]}, standardize_groups=True, fold_ids=folds)
    assert res.weights[1] != 0.0
    without = _explicit_blend(P[folds != 1], np.ones(200), P[folds == 1], [[0], [1], [2]], False, True)
    np.testing.assert_allclose(res.oof_prediction[folds == 1], without, atol=1e-12)


def test_moments_survive_cancellation():
    # Standardized members that cancel exactly, although their fitted moments are rounded.
    x = np.arange(1000) % 2.0
    both = {"standardize_members": True, "standardize_groups": True}
    for scale in (-0.1, -3e7, -1e-9):
        res = flc.fit_group_balanced_blend(np.c_[x, scale * x], {"g": [0, 1]}, **both)
        np.testing.assert_array_equal(res.weights, 0.0)
    noise = np.random.default_rng(6).normal(size=200_000) + 100
    res = flc.fit_group_balanced_blend(np.c_[noise, -0.3 * noise + 5], {"g": [0, 1]}, **both)
    np.testing.assert_array_equal(res.weights, 0.0)

    # An outlier with almost no weight, first or last, must not hide the variance.
    for v in (np.r_[0.0, np.full(4095, 0.1)], np.r_[1e8, np.arange(4095) % 2]):
        w = np.r_[1e-10, np.ones(4095)]
        first = flc.fit_group_balanced_blend(v[:, None], {"g": [0]}, standardize_members=True, sample_weight=w)
        last = flc.fit_group_balanced_blend(v[::-1, None], {"g": [0]}, standardize_members=True, sample_weight=w[::-1])
        mean, sd = _z_params(v.astype(np.longdouble), w.astype(np.longdouble))
        np.testing.assert_allclose([first.weights[0], last.weights[0]], float(1 / sd), rtol=1e-9)


def test_extreme_scales():
    both = {"standardize_members": True, "standardize_groups": True}
    offset = 2.0**42 + np.array([[-1.0], [1.0]])  # a large offset is not a constant column
    np.testing.assert_allclose(flc.fit_group_balanced_blend(offset, {0: [0]}, **both).oof_prediction, [-1, 1])
    with pytest.raises(FalcataError, match="too small"):
        flc.fit_group_balanced_blend(np.array([[0.0], [1e-200]]), {0: [0]}, **both)
    heavy = flc.fit_group_balanced_blend([[1.0], [3.0]], {0: [0]}, sample_weight=[5e307, 5e307], y=[4, 6])
    assert heavy.oof_metric == pytest.approx(3.0)
    copies = np.repeat(2.0**48 + np.array([[-1.0], [1.0]]), 16, axis=1)  # replication is not cancellation
    assert flc.fit_group_balanced_blend(copies, {0: range(16)}, **both).weights.min() > 0
    x = np.array([[1.0], [3.0], [5.0], [7.0]]) * 1e-9
    for held_out_weight in (1.0, 1e306):  # does not reach the training side
        w = [1.0, 1.0, held_out_weight, held_out_weight]
        res = flc.fit_group_balanced_blend(
            x, {0: [0]}, standardize_members=True, sample_weight=w, fold_ids=[0, 0, 1, 1]
        )
        np.testing.assert_allclose(res.oof_prediction[2:], [3, 5])


def test_weights_of_zero():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(200, 4))
    kw = {"standardize_members": True, "standardize_groups": True}
    base = flc.fit_group_balanced_blend(P[:, :2], {"a": [0], "b": [1]}, **kw)
    dropped = flc.fit_group_balanced_blend(
        P, {"a": [0, 2], "b": [1], "c": [3]}, member_weights={2: 0.0}, group_weights={"c": 0.0}, **kw
    )
    np.testing.assert_array_equal(dropped.weights, [base.weights[0], base.weights[1], 0.0, 0.0])
    assert dropped.intercept == base.intercept
    excluded = flc.fit_group_balanced_blend(P, {"a": [0], "b": [1]}, exclude=[2, 3], **kw)
    np.testing.assert_array_equal(excluded.weights, dropped.weights)

    # Rows with weight 0 do not affect the moments, but they do get a prediction.
    w = np.r_[np.ones(150), np.zeros(50)]
    Q = P.copy()
    Q[150:] *= 1e5
    groups = {"a": [0, 1], "b": [2, 3]}
    got = flc.fit_group_balanced_blend(Q, groups, sample_weight=w, y=Q[:, 0], **kw)
    want = flc.fit_group_balanced_blend(P[:150], groups, y=P[:150, 0], **kw)
    np.testing.assert_allclose(got.weights, want.weights, rtol=1e-13)
    assert got.oof_metric == pytest.approx(want.oof_metric)
    np.testing.assert_allclose(got.oof_prediction, Q @ got.weights + got.intercept, atol=1e-9)

    # Integer weights are repeated rows, and only relative weights matter.
    reps = rng.integers(0, 4, size=200)
    weighted = flc.fit_group_balanced_blend(P, groups, sample_weight=reps, **kw)
    expanded = flc.fit_group_balanced_blend(np.repeat(P, reps, axis=0), groups, **kw)
    np.testing.assert_allclose(weighted.weights, expanded.weights, rtol=1e-12)
    scaled = flc.fit_group_balanced_blend(P, groups, sample_weight=reps * 0.37, **kw)
    np.testing.assert_allclose(scaled.weights, weighted.weights, rtol=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"groups": {"a": [0, 1]}}, "candidate 2 has no group"),
        ({"groups": {"a": [0, 1], "b": [1, 2]}}, "candidate 1 is listed more than once"),
        ({"groups": {"a": [0, 1, 2]}, "exclude": [2]}, "candidate 2 is listed more than once"),
        ({"groups": {"a": [0, 1, 2], "b": []}}, "group 1 has no members"),
        ({"groups": {}}, "must be > 0"),
        ({"groups": {"a": [0, 1, 2, 9]}}, "Unknown IDs in groups"),
        ({"member_weights": {9: 1.0}}, "Unknown IDs in member_weights"),
        ({"group_weights": {"z": 1.0}}, "Unknown IDs in group_weights"),
        ({"member_weights": {0: 0.0, 1: 0.0}}, "member weights of group 0"),
        ({"member_weights": {0: -1.0}}, "member_weights"),
        ({"group_weights": {"a": np.nan}}, "group_weights"),
        ({"groups": {"a": [0, 1]}, "exclude": [2], "member_weights": {2: np.nan}}, "member_weights"),
        ({"group_weights": {"a": 0.0, "b": 0.0}}, "group_weights"),
        ({"candidate_ids": ["x", "x", "y"]}, "unique IDs"),
        ({"sample_weight": np.zeros(6)}, "sum of sample weights"),
        ({"sample_weight": -np.ones(6)}, "sample_weight"),
        ({"sample_weight": np.full(6, 1e308)}, "sum of sample weights must be finite"),
        ({"fold_ids": np.zeros(6, dtype=int)}, "no training rows"),
        ({"fold_ids": [0, 0, 0, 1, 1, 1], "sample_weight": [1, 1, 1, 0, 0, 0]}, "no training rows"),
        ({"y": np.zeros(5)}, "y length"),
        ({"y": np.full(6, np.nan)}, "must be finite"),
        ({"oof_raw": np.full((6, 3), np.nan)}, "must be finite"),
        ({"oof_raw": np.arange(18.0).reshape(6, 3) * 1e200, "standardize_groups": True}, "too large"),
    ],
)
def test_invalid_input(kwargs, match):
    args = {"oof_raw": np.arange(18.0).reshape(6, 3) ** 2, "groups": {"a": [0, 1], "b": [2]}, **kwargs}
    with pytest.raises((ValueError, FalcataError), match=match):
        flc.fit_group_balanced_blend(args.pop("oof_raw"), args.pop("groups"), **args)


def test_mapping_weights_must_be_scalars():
    P = np.arange(12.0).reshape(6, 2) ** 2
    with pytest.raises((TypeError, ValueError)):
        flc.fit_group_balanced_blend(P, {"a": [0], "b": [1]}, group_weights={"a": [1, 2], "b": [3, 4]})


def test_dataframe_columns_are_the_default_ids():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"m1": [0.0, 1, 2], "m2": [1.0, 0, 5], "m3": [2.0, 2, 1]})
    res = flc.fit_group_balanced_blend(df, {"solo": ["m3"], "pair": ["m2", "m1"]})
    np.testing.assert_array_equal(res.weights, [0.25, 0.25, 0.5])


def fuzz_case(seed):
    """Compare one random configuration with the explicit reference."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([3, 10, 100, 4097, 9000]))
    m = int(rng.integers(1, 13))
    P = rng.normal(size=(n, m)) * 10.0 ** rng.integers(-4, 5, size=m)
    P += rng.choice([0, 1, 100], size=m) * np.abs(P).max(axis=0)
    if m > 2 and rng.random() < 0.3:
        P[:, 1] = P[:, 0]
    if rng.random() < 0.3:
        P[:, rng.integers(m)] = rng.normal()
    P = P.astype(rng.choice([np.float32, np.float64]))
    P = np.asfortranarray(P) if rng.random() < 0.5 else P
    labels = rng.integers(0, rng.integers(1, m + 1), size=m)
    groups = {f"g{k}": rng.permutation(np.flatnonzero(labels == k)) for k in rng.permutation(np.unique(labels))}
    members = list(groups.values())
    z_members, z_groups = (bool(b) for b in rng.integers(0, 2, size=2))
    w = rng.choice([None, "float", "zeros"])
    if w is not None:
        w = rng.exponential(size=n) * (rng.random(n) < (0.6 if w == "zeros" else 1.0))
    member_w = rng.exponential(size=m) if rng.random() < 0.3 else None
    group_w = rng.exponential(size=len(groups)) if rng.random() < 0.3 else None
    folds = rng.permutation(np.arange(n) % rng.integers(2, 7)) * 3 if rng.random() < 0.7 else None
    ww = np.ones(n) if w is None else w
    parts = [np.ones(n, dtype=bool)] if folds is None else [folds == f for f in np.unique(folds)]
    if not all((ww * (part if folds is None else ~part)).sum() > 0 for part in parts):
        return False
    y = rng.normal(size=n)
    kw = {
        "standardize_members": z_members,
        "standardize_groups": z_groups,
        "sample_weight": w,
        "fold_ids": folds,
        "member_weights": None if member_w is None else dict(enumerate(member_w)),
        "group_weights": None if group_w is None else dict(zip(groups, group_w, strict=True)),
        "y": y,
    }
    got = flc.fit_group_balanced_blend(P, groups, num_threads=1, **kw)
    again = flc.fit_group_balanced_blend(P, groups, num_threads=5, **kw)
    np.testing.assert_array_equal(got.weights, again.weights)
    np.testing.assert_array_equal(got.oof_prediction, again.oof_prediction)
    assert (got.intercept, got.oof_metric) == (again.intercept, again.oof_metric)

    X = P.astype(np.float64)
    ref = (members, z_members, z_groups, member_w, group_w)
    scale = 1.0 if (z_members or z_groups) else np.abs(X).max()
    if n <= 10 and z_members and z_groups:
        # A few rows can make a standardized group cancel by chance, which magnifies rounding.
        scale = 1e3
    deploy = _explicit_blend(X, ww, X, *ref)
    atol = 1e-9 * max(scale, np.abs(deploy).max())
    np.testing.assert_allclose(X @ got.weights + got.intercept, deploy, atol=atol, rtol=0)
    oof = np.empty(n)
    for part in parts:
        train = part if folds is None else ~part
        oof[part] = _explicit_blend(X[train], ww[train], X[part], *ref)
    np.testing.assert_allclose(got.oof_prediction, oof, atol=1e-9 * max(scale, np.abs(oof).max()), rtol=0)
    assert got.oof_metric == pytest.approx(np.sqrt(np.average((oof - y) ** 2, weights=ww)), rel=1e-6)
    return True


def test_fuzz_against_explicit_reference():
    assert sum(fuzz_case(seed) for seed in range(60)) > 50


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(("z_members", "z_groups"), SWITCHES)
def test_merged_booster_matches_the_explicit_blend(tmp_path, monkeypatch, device, z_members, z_groups):
    if device == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("needs a CUDA build")
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1500, 6))
    y = X[:, 0] * 3 + np.sin(X[:, 1]) + 20 + rng.normal(size=1500) * 0.1
    boosters = []
    for k, extra in enumerate([{}, {}, {}, {"learning_rate": 0.02}, {"boosting": "rf", "num_leaves": 7}]):
        params = {
            "objective": "regression", "verbosity": -1, "seed": k, "bagging_fraction": 0.7, "bagging_freq": 1,
            "device_type": device, **extra,
        }  # fmt: skip
        boosters.append(flc.train(params, flc.Dataset(X[:1000], y[:1000]), num_boost_round=12))
    calib, new = X[:1000], X[1000:]
    P = np.column_stack([b.predict(calib) for b in boosters])
    groups = {"replicates": [0, 1, 2], "slow": [3], "rf": [4]}
    res = flc.fit_group_balanced_blend(P, groups, standardize_members=z_members, standardize_groups=z_groups)

    P_new = np.column_stack([b.predict(new) for b in boosters])
    want = _explicit_blend(P, np.ones(1000), P_new, list(groups.values()), z_members, z_groups)
    np.testing.assert_allclose(P_new @ res.weights + res.intercept, want, atol=1e-10)

    merged = flc.merge_boosters(boosters, weights=res.weights, intercept=res.intercept)
    loaded = [merged, flc.Booster(model_str=merged.model_to_string())]
    for name in ("blend.txt", "blend.falb"):
        merged.save_model(tmp_path / name)
        loaded.append(flc.Booster(model_file=tmp_path / name))
    order = rng.permutation(len(new))
    cuda_calls = []
    native = _LIB.FLC_BoosterPredictForMatCUDA
    monkeypatch.setattr(_LIB, "FLC_BoosterPredictForMatCUDA", lambda *a: cuda_calls.append(1) or native(*a))
    for bst in loaded:
        pred = bst.predict(new, device=device)
        np.testing.assert_allclose(pred, want, rtol=0, atol=1e-6 if device == "cuda" else 1e-10)
        np.testing.assert_array_equal(bst.predict(new[order], device=device), pred[order])
        single = np.concatenate([bst.predict(new[i : i + 1], device=device) for i in range(20)])
        np.testing.assert_allclose(single, pred[:20], rtol=0, atol=1e-6 if device == "cuda" else 1e-12)
        batched = np.concatenate([bst.predict(part, device=device) for part in np.array_split(new, 7)])
        np.testing.assert_allclose(batched, pred, rtol=0, atol=1e-6 if device == "cuda" else 1e-12)
    # Per model: all rows, shuffled rows, 20 single rows and 7 batches, all on the requested device.
    assert len(cuda_calls) == (len(loaded) * 29 if device == "cuda" else 0)


def test_mean_still_matches_a_plain_average():
    rng = np.random.default_rng(5)
    P, y = rng.normal(size=(5000, 7)), rng.normal(size=5000)
    res = select_and_merge_ensemble(P, y, task="regression", method="mean")
    np.testing.assert_array_equal(res["weights"], np.full(7, 1 / 7))
    assert res["intercept"] == 0.0
    equal = flc.fit_group_balanced_blend(P, {j: [j] for j in range(7)}, y=y)
    np.testing.assert_array_equal(equal.weights, res["weights"])
    assert equal.oof_metric == pytest.approx(res["oof_metric"], rel=1e-12)

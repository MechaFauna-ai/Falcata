"""``Ensemble`` with ranking objectives on the CPU (``FLC_EnsembleTrainCPUEx3``)."""

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB, FalcataError, _c_str, _safe_call
from falcata.ensemble import (
    _POLICY_FOLD_MASK,
    _VALID_METRIC_NDCG,
    Bags,
    Bootstrap,
    Ensemble,
    Subsample,
    _run_ensemble_train_cuda,
)
from falcata.imbalance import build_row_mult

RANKING_OBJECTIVES = ["lambdarank", "rank_xendcg", "query_softmax", "yetirank"]


def _make_ranking(n_queries=40, p=6, seed=0, weighted=False, min_size=1, max_size=25):
    rng = np.random.default_rng(seed)
    group = rng.integers(min_size, max_size + 1, size=n_queries)
    n = int(group.sum())
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = np.clip(np.floor(X[:, 0] + 0.5 * X[:, 1] + 0.4 * rng.standard_normal(n) + 1.5), 0, 4).astype(np.float32)
    qid = np.repeat(np.arange(n_queries), group)
    w = rng.uniform(0.5, 2.0, size=n_queries).astype(np.float32)[qid] if weighted else None
    return X, y, group, qid, w


def _params(objective="lambdarank", **extra):
    return {
        "device_type": "cpu",
        "objective": objective,
        "eval_at": [5],
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 2,
        "verbose": -1,
        **extra,
    }


def _dataset(X, y, group, w=None):
    return flc.Dataset(
        X, label=y, group=group, weight=w, params={"device_type": "cpu", "min_data_in_leaf": 5, "verbose": -1}
    )


def _train_on_queries(params, X, y, group, qid, w, keep_queries, rounds, row_mult=None):
    """Train one ordinary Booster on the given queries, binned like the whole Dataset."""
    rows = np.flatnonzero(np.isin(qid, keep_queries))
    sub = _dataset(X, y, group, w).construct().subset(rows)
    booster = flc.Booster(params, sub)
    if row_mult is not None:
        booster.set_row_mult(row_mult[rows])
    for _ in range(rounds):
        booster.update()
    return booster


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("objective", RANKING_OBJECTIVES)
def test_ranking_folds_match_separate_training(objective, weighted):
    X, y, group, qid, w = _make_ranking(seed=1, weighted=weighted)
    fold_of_query = np.random.default_rng(2).permutation(len(group)) % 3
    fold_ids = fold_of_query[qid].astype(np.uint8)
    params = _params(objective)
    ens = Ensemble(params, members=Bags(3), num_boost_round=8)
    ens.fit(_dataset(X, y, group, w), fold_ids=fold_ids, return_oof=True, collect_valid_metrics=True)

    assert ens.valid_metrics_.shape == (8, 3)
    for k in range(3):
        train_queries = np.flatnonzero(fold_of_query != k)
        expected = _train_on_queries(params, X, y, group, qid, w, train_queries, 8)
        held_out = fold_ids == k
        pred = expected.predict(X[held_out], raw_score=True, num_iteration=-1)
        np.testing.assert_array_equal(ens.boosters_[k].predict(X[held_out], raw_score=True, num_iteration=-1), pred)
        np.testing.assert_allclose(ens.oof_predictions_[held_out], pred, rtol=1e-12, atol=1e-12)
        valid = flc.Dataset(
            X[held_out],
            label=y[held_out],
            group=group[fold_of_query == k],
            weight=None if w is None else w[held_out],
            reference=_dataset(X, y, group, w).construct(),
        )
        expected.add_valid(valid, "valid")
        ((_, name, ndcg, higher_better),) = [r for r in expected.eval_valid() if r[1] == "ndcg@5"]
        assert higher_better
        np.testing.assert_allclose(ens.valid_metrics_[-1, k], ndcg, rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("rows", [Subsample(0.6), Bootstrap()])
@pytest.mark.parametrize("with_folds", [False, True])
def test_ranking_row_sampling_masks_rows_but_keeps_queries_whole(rows, with_folds):
    X, y, group, qid, w = _make_ranking(seed=3, weighted=True)
    fold_of_query = np.arange(len(group)) % 2
    fold_ids = fold_of_query[qid].astype(np.uint8) if with_folds else None
    seed = 11
    params = _params()
    ens = Ensemble(params, members=Bags(2, rows=rows, seeds="shared", base_seed=seed), num_boost_round=6)
    ens.fit(_dataset(X, y, group, w), fold_ids=fold_ids)

    mult = build_row_mult(num_data=len(y), rows=rows, seed=seed)
    for k in range(2):
        m = mult.copy()
        if with_folds:
            m[fold_ids == k] = 0
        keep = np.unique(qid[m > 0])
        expected = _train_on_queries(params, X, y, group, qid, w, keep, 6, row_mult=m)
        np.testing.assert_array_equal(ens.boosters_[k].predict(X, raw_score=True), expected.predict(X, raw_score=True))


def test_ranking_base_row_mult_composes_with_folds():
    X, y, group, qid, w = _make_ranking(seed=8, weighted=True)
    fold_ids = (np.arange(len(group)) % 2)[qid].astype(np.uint8)
    base = np.random.default_rng(9).integers(0, 4, len(y)).astype(np.uint8)
    ens = Ensemble(_params(), members=Bags(2), num_boost_round=6)
    ens.fit(_dataset(X, y, group, w), fold_ids=fold_ids, base_row_mult=base)
    for k in range(2):
        m = np.where(fold_ids == k, 0, base).astype(np.uint8)
        expected = _train_on_queries(_params(), X, y, group, qid, w, np.unique(qid[m > 0]), 6, row_mult=m)
        np.testing.assert_array_equal(ens.boosters_[k].predict(X), expected.predict(X))


def test_ranking_explicit_train_ranges():
    X, y, group, qid, w = _make_ranking(seed=10, weighted=True)
    bounds = np.concatenate([[0], np.cumsum(group)])
    fold_ids = np.full(len(y), 255, dtype=np.uint8)
    fold_ids[bounds[20] : bounds[30]] = 0
    fold_ids[bounds[30] :] = 1

    def fit(starts, ends):
        return _run_ensemble_train_cuda(
            train_set=_dataset(X, y, group, w),
            base_params=_params(),
            member_overrides=[{}, {}],
            member_row_policies=[_POLICY_FOLD_MASK] * 2,
            member_fold_ids=[0, 1],
            member_row_params=[1.0, 1.0],
            member_row_stochastic=[1, 1],
            member_seeds=[1, 2],
            member_max_iterations=[-1, -1],
            fold_ids=fold_ids,
            base_row_mult=None,
            shared_feature_sampling=False,
            num_boost_round=6,
            early_stopping_rounds=0,
            early_stopping_mode=0,
            return_oof=False,
            oof_raw_score=True,
            valid_metric_kind=_VALID_METRIC_NDCG,
            use_cpu=True,
            member_train_starts=[int(v) for v in starts],
            member_train_ends=[int(v) for v in ends],
        )

    res = fit([bounds[0], bounds[5]], [bounds[20], bounds[28]])
    for k, queries in enumerate([range(20), range(5, 28)]):
        expected = _train_on_queries(_params(), X, y, group, qid, w, np.array(queries), 6)
        np.testing.assert_array_equal(res["boosters"][k].predict(X), expected.predict(X))
    wide = int(np.flatnonzero(group[:19] > 1)[0])
    with pytest.raises(FalcataError, match="splits ranking query"):
        fit([bounds[wide] + 1, bounds[0]], [bounds[20], bounds[30]])


def test_ranking_base_row_mult_of_whole_queries_equals_dropping_them():
    X, y, group, qid, _ = _make_ranking(seed=4)
    keep = np.arange(len(group)) % 4 != 1
    ens = Ensemble(_params(), members=Bags(1), num_boost_round=6)
    ens.fit(_dataset(X, y, group), base_row_mult=keep[qid].astype(np.uint8))
    expected = _train_on_queries(_params(), X, y, group, qid, None, np.flatnonzero(keep), 6)
    np.testing.assert_array_equal(ens.boosters_[0].predict(X), expected.predict(X))


@pytest.mark.parametrize("mode", ["mean", "per_fold"])
def test_ranking_early_stopping_maximizes_ndcg(mode):
    X, y, group, qid, _ = _make_ranking(n_queries=60, seed=5)
    fold_ids = (np.arange(len(group)) % 3)[qid].astype(np.uint8)
    ens = Ensemble(_params(), members=Bags(3), num_boost_round=60)
    ens.fit(
        _dataset(X, y, group),
        fold_ids=fold_ids,
        early_stopping_rounds=5,
        early_stopping_mode=mode,
        return_oof=True,
        collect_valid_metrics=True,
    )
    metrics = ens.valid_metrics_
    if mode == "mean":
        curve = metrics.mean(axis=1)
        assert ens.global_best_iteration_ == int(np.argmax(curve)) + 1
        assert len(curve) == ens.global_best_iteration_ + 5
    for k in range(3):
        best = ens.best_iterations_[k]
        if mode == "per_fold":
            assert metrics[best - 1, k] == metrics[:, k].max()
        held_out = fold_ids == k
        np.testing.assert_allclose(
            ens.oof_predictions_[held_out],
            ens.boosters_[k].predict(X[held_out], num_iteration=best),
            rtol=1e-12,
            atol=1e-12,
        )


def test_query_dataset_with_other_objective_ignores_the_groups():
    X, y, group, qid, w = _make_ranking(seed=6, weighted=True)
    params = _params("regression")
    fold_ids = (np.arange(len(y)) % 2).astype(np.uint8)  # cuts through queries
    fits = []
    for g in (group, None):
        ens = Ensemble(params, members=Bags(2, rows=Bootstrap()), num_boost_round=5)
        fits.append(ens.fit(_dataset(X, y, g, w), fold_ids=fold_ids, return_oof=True))
    np.testing.assert_array_equal(fits[0].oof_predictions_, fits[1].oof_predictions_)


@pytest.mark.parametrize(
    ("objective", "override"),
    [("yetirank", {"objective_seed": [1, 2]}), ("query_softmax", {"query_softmax_beta": [1.0, 2.0]})],
)
def test_ranking_members_with_different_training_parameters_merge(objective, override):
    X, y, group, _, _ = _make_ranking(seed=11)
    ens = Ensemble(_params(objective), members=Bags(2), overrides=override, num_boost_round=5)
    ens.fit(_dataset(X, y, group))
    mean = np.mean([b.predict(X) for b in ens.boosters_], axis=0)
    np.testing.assert_allclose(ens.predict(X), mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ens.to_booster().predict(X), mean, rtol=1e-10, atol=1e-12)


def test_concurrent_fits_keep_their_own_label_gain():
    X, y, group, qid, _ = _make_ranking(n_queries=80, seed=12)
    fold_ids = (np.arange(len(group)) % 2)[qid].astype(np.uint8)

    def fit(label_gain):
        ens = Ensemble(_params(label_gain=label_gain, num_threads=1), members=Bags(2), num_boost_round=25)
        return ens.fit(_dataset(X, y, group), fold_ids=fold_ids, collect_valid_metrics=True).valid_metrics_

    gains = [[0, 1, 2, 3, 4], [0, 1, 3, 7, 15], [0, 5, 6, 7, 8, 9], [0, 1, 10, 100, 1000]]
    expected = [fit(g) for g in gains]
    with ThreadPoolExecutor(len(gains)) as pool:
        for _ in range(3):
            for got, want in zip(pool.map(fit, gains), expected, strict=True):
                np.testing.assert_array_equal(got, want)


def test_ranking_groups_must_cover_every_row():
    """A native subset can keep whole queries plus the tail of the last one, which no group describes."""
    X, y = np.random.default_rng(14).standard_normal((40, 3)), np.arange(40) % 3
    full = _dataset(X, y, [10] * 4).construct()
    sub = _dataset(X, y, [10] * 4).construct()
    rows = np.r_[0:20, 35:40].astype(np.int32)
    whole = sub._handle
    handle = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_DatasetGetSubset(
            full._handle,
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(len(rows)),
            _c_str("device_type=cpu verbose=-1"),
            ctypes.byref(handle),
        )
    )
    sub._handle = handle
    try:
        with pytest.raises(FalcataError, match="groups cover 20 of the Dataset.s 25 rows"):
            Ensemble(_params(), members=Bags(1), num_boost_round=1).fit(sub)
    finally:
        _safe_call(_LIB.FLC_DatasetFree(handle))
        sub._handle = whole


def test_ranking_rejections():
    X, y, group, qid, _ = _make_ranking(seed=7)
    whole = (np.arange(len(group)) % 2)[qid].astype(np.uint8)
    split = (np.arange(len(y)) % 2).astype(np.uint8)

    def fit(params, group=group, members=None, **kwargs):
        Ensemble(params, members=members or Bags(2), num_boost_round=2).fit(_dataset(X, y, group), **kwargs)

    with pytest.raises(FalcataError, match="requires Dataset query group metadata"):
        fit(_params(), group=None)
    with pytest.raises(FalcataError, match="split query"):
        fit(_params(), fold_ids=split)
    fractional = y.copy()
    fractional[whole == 0] += 0.5  # in the fold no member validates on
    with pytest.raises(FalcataError, match="label should be int type"):
        Ensemble(_params("rank_xendcg"), members=Bags(1), num_boost_round=2).fit(
            _dataset(X, fractional, group), fold_ids=whole, member_fold_ids=[1]
        )
    with pytest.raises(FalcataError, match="single eval_at"):
        fit(_params(eval_at=[1, 3]), fold_ids=whole)
    with pytest.raises(FalcataError, match="boosting=gbdt"):
        fit(_params(boosting="dart"))
    with pytest.raises(FalcataError, match="eval_at must match"):
        fit(_params(), members=[{}, {"eval_at": 3}])
    with pytest.raises(FalcataError, match="model_shrink_rate"):
        fit(_params(model_shrink_rate=0.3))
    with pytest.raises(FalcataError, match="model_shrink_rate"):
        fit(_params(nesterov=True))
    with pytest.raises(FalcataError, match="member 0: ranking with row sampling"):
        fit(_params(data_sample_strategy="goss"), members=Bags(2, rows=Bootstrap()))
    with pytest.raises(FalcataError, match="label_gain must match"):
        fit(_params(), members=[{}, {"label_gain": "0,1,2,3,4"}])


@pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only test")
@pytest.mark.parametrize("rows", [None, Subsample(0.6), Bootstrap()])
@pytest.mark.parametrize("objective", ["lambdarank", "query_softmax"])
def test_ranking_cpu_and_cuda_agree(objective, rows):
    X, y, group, qid, w = _make_ranking(n_queries=200, seed=13, weighted=True)
    fold_ids = (np.arange(len(group)) % 3)[qid].astype(np.uint8)
    fits = {}
    for device in ("cpu", "cuda"):
        extra = {"quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"} if device == "cuda" else {}
        params = _params(objective, device_type=device, **extra)
        ds = flc.Dataset(X, label=y, group=group, weight=w, params={"device_type": device, "verbose": -1})
        fits[device] = Ensemble(params, members=Bags(3, rows=rows), num_boost_round=10).fit(ds, fold_ids=fold_ids)
    for cpu, cuda in zip(fits["cpu"].boosters_, fits["cuda"].boosters_, strict=True):
        first = [b.predict(X, num_iteration=1, device="cpu") for b in (cpu, cuda)]
        np.testing.assert_allclose(first[0], first[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(fits["cpu"].valid_metrics_, fits["cuda"].valid_metrics_, atol=0.02)

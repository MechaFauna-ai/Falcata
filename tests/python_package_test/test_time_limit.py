# coding: utf-8
"""Tests for native C++/CUDA wall-clock time_limit across Ensemble, NeuralTabularModel, and DiverseEnsemble."""

import os
import time
import warnings

import numpy as np
import pytest

import falcata as flc
from falcata.diverse_ensemble import DiverseEnsemble, ModelSpec
from falcata.ensemble import Bags, Ensemble, train_fold_members
from falcata.neural_tabular import NeuralTabularModel

CUDA_ENABLED = os.environ.get("TASK", "").lower() == "cuda"


def _make_binary_data(n: int = 800, p: int = 16, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    logits = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(np.float32)
    return X, y


def _make_regression_data(n: int = 800, p: int = 16, seed: int = 43):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] ** 2 + 0.3 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def _make_multiclass_data(n: int = 750, p: int = 14, n_classes: int = 3, seed: int = 44):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    scores = np.column_stack(
        [
            1.5 * X[:, 0] - 0.8 * X[:, 1],
            -1.2 * X[:, 0] + 1.3 * X[:, 2],
            0.7 * X[:, 1] - 1.1 * X[:, 2] + 0.5 * X[:, 3],
        ]
    )
    y = np.argmax(scores + 0.3 * rng.standard_normal((n, n_classes)), axis=1).astype(np.float32)
    return X, y


@pytest.mark.parametrize("bad_tl", [0, 0.0, -1.0, float("nan"), float("inf"), -float("inf"), True, False, "10"])
def test_time_limit_validation_errors(bad_tl):
    X, y = _make_binary_data(n=100, p=6, seed=1)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()
    with pytest.raises((ValueError, TypeError)):
        Ensemble(params={"objective": "binary", "device_type": "cpu"}, members=Bags(k=2), num_boost_round=5).fit(
            ds, time_limit=bad_tl
        )
    with pytest.raises((ValueError, TypeError)):
        train_fold_members(
            train_set=ds,
            base_params={"objective": "binary", "device_type": "cpu"},
            member_overrides=[{}, {}],
            member_fold_ids=[0, 1],
            member_max_iterations=[5, 5],
            member_early_stopping_rounds=[0, 0],
            fold_ids=(np.arange(100) % 2).astype(np.uint8),
            num_boost_round=5,
            time_limit=bad_tl,
        )
    with pytest.raises((ValueError, TypeError)):
        NeuralTabularModel(task="binary", device_type="cpu", time_limit=bad_tl)
    with pytest.raises((ValueError, TypeError)):
        DiverseEnsemble(task="binary", device_type="cpu", time_limit=bad_tl)


def _fit_with_mid_run_time_limit(
    fit_fn,
    *,
    is_stopped_early,
    all_started,
    is_flag_set,
    initial_limit: float,
    check_partial=None,
    max_attempts: int = 5,
):
    """Run ``fit_fn(limit)`` until the deadline fires after every member/fold has started.

    Never retries when the time limit flag is False or when training ran all rounds;
    those are genuine failures. Retries with a 4x larger limit only when the deadline
    stopped training before every member completed its first round.
    """
    limit = float(initial_limit)
    for attempt in range(max_attempts):
        res = fit_fn(limit)
        assert is_flag_set(res) is True, f"time_limit={limit:g}s did not set time_limit_reached"
        assert is_stopped_early(res), f"time_limit={limit:g}s did not stop before all rounds"
        if check_partial is not None:
            check_partial(res)
        if all_started(res):
            return res
        if attempt + 1 < max_attempts:
            warnings.warn(
                f"time_limit={limit:g}s expired before every member trained a tree; retrying with {limit * 4.0:g}s",
                stacklevel=2,
            )
            limit *= 4.0
    raise AssertionError(
        f"time_limit expired before every member trained a tree after {max_attempts} attempts (final limit={limit:g}s)"
    )


def _probe_seconds(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return max(time.perf_counter() - t0, 1e-3)


def test_ensemble_cpu_time_limit_stops_early_and_preserves_parity():
    X, y = _make_binary_data(n=1500, p=20, seed=7)
    fids = (np.arange(len(y)) % 5).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()
    base_params = {
        "objective": "binary",
        "device_type": "cpu",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "num_threads": 2,
        "verbose": -1,
    }

    ens_ref = Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=25).fit(
        ds, fold_ids=fids, return_oof=True, time_limit=None
    )
    ens_gen = Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=25).fit(
        ds, fold_ids=fids, return_oof=True, time_limit=300.0
    )
    assert ens_ref.time_limit_reached_ is False
    assert ens_gen.time_limit_reached_ is False
    np.testing.assert_allclose(ens_ref.oof_predictions_, ens_gen.oof_predictions_, rtol=0.0, atol=0.0)

    # Zero-effective budget: deadline fires before round 1 with 0 trees and NaN OOF.
    ens_zero = Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=50).fit(
        ds, fold_ids=fids, early_stopping_rounds=0, return_oof=True, time_limit=1e-5
    )
    assert ens_zero.time_limit_reached_ is True
    assert len(ens_zero.boosters_) == 5
    assert all(b.num_trees() == 0 for b in ens_zero.boosters_)
    assert all(it == 0 for it in ens_zero.best_iterations_)
    assert ens_zero.valid_metrics_ is not None
    assert ens_zero.valid_metrics_.shape == (0, 5)
    assert ens_zero.oof_predictions_ is not None
    assert np.isnan(ens_zero.oof_predictions_).all()
    assert np.all(np.isfinite(ens_zero.predict(X[:40])))

    def _check_partial_ensemble(ens):
        assert ens.oof_predictions_ is not None
        assert ens.valid_metrics_ is not None
        for m, b in enumerate(ens.boosters_):
            mask = fids == m
            nt = b.num_trees()
            if nt == 0:
                assert np.isnan(ens.oof_predictions_[mask]).all()
            else:
                assert np.all(np.isfinite(ens.oof_predictions_[mask]))
            assert ens.best_iterations_[m] == 0

    # Mid-run deadline: probe 1 round so the initial budget scales to this machine, and use a
    # round count far larger than the budget so it always stops strictly before completion.
    max_rounds = 800
    t_one = _probe_seconds(
        lambda: Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=1).fit(
            ds, fold_ids=fids, early_stopping_rounds=0, return_oof=True, time_limit=None
        )
    )
    ens_tight = _fit_with_mid_run_time_limit(
        lambda lim: Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=max_rounds).fit(
            ds,
            fold_ids=fids,
            early_stopping_rounds=0,
            return_oof=True,
            time_limit=lim,
        ),
        is_flag_set=lambda e: e.time_limit_reached_,
        is_stopped_early=lambda e: sum(b.num_trees() for b in e.boosters_) < 5 * max_rounds,
        all_started=lambda e: all(b.num_trees() > 0 for b in e.boosters_),
        check_partial=_check_partial_ensemble,
        initial_limit=max(0.05, 4.0 * t_one),
    )
    assert ens_tight.valid_metrics_.shape == (max(b.num_trees() for b in ens_tight.boosters_), 5)
    assert ens_tight.best_iterations_ == [0] * 5
    assert np.all(np.isfinite(ens_tight.oof_predictions_))
    assert np.all(np.isfinite(ens_tight.predict(X[:40])))

    # Same deadline behavior with per-fold early-stopping tracking enabled (patience high enough
    # that the time limit, not early stopping, ends the run).
    ens_es = _fit_with_mid_run_time_limit(
        lambda lim: Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=max_rounds).fit(
            ds,
            fold_ids=fids,
            early_stopping_rounds=max_rounds,
            early_stopping_mode="per_fold",
            return_oof=True,
            time_limit=lim,
        ),
        is_flag_set=lambda e: e.time_limit_reached_,
        is_stopped_early=lambda e: sum(b.num_trees() for b in e.boosters_) < 5 * max_rounds,
        all_started=lambda e: all(b.num_trees() > 0 for b in e.boosters_),
        initial_limit=max(0.05, 4.0 * t_one),
    )
    assert ens_es.valid_metrics_ is not None
    assert max(ens_es.best_iterations_) <= ens_es.valid_metrics_.shape[0]
    assert np.all(np.isfinite(ens_es.oof_predictions_))
    assert np.all(np.isfinite(ens_es.predict(X[:40])))


def test_train_fold_members_cpu_time_limit_multiclass():
    X, y = _make_multiclass_data(n=900, p=14, n_classes=3, seed=13)
    fids = (np.arange(len(y)) % 3).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"device_type": "cpu", "verbose": -1}).construct()
    base_params = {
        "objective": "multiclass",
        "num_class": 3,
        "device_type": "cpu",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "num_threads": 2,
        "verbose": -1,
    }
    n_members = 9
    n_classes = 3

    def _run_tfm(max_iters: int, time_limit: float | None):
        return train_fold_members(
            train_set=ds,
            base_params=base_params,
            member_overrides=[{"seed": i} for i in range(n_members)],
            member_fold_ids=[i % 3 for i in range(n_members)],
            member_max_iterations=[max_iters] * n_members,
            member_early_stopping_rounds=[0] * n_members,
            member_oof_groups=[i // 3 for i in range(n_members)],
            num_oof_groups=3,
            fold_ids=fids,
            num_boost_round=max_iters,
            early_stopping_rounds=0,
            num_classes=n_classes,
            return_oof=True,
            time_limit=time_limit,
        )

    # Zero-effective budget: engine keeps the deadline even before round 1, returning 0-tree
    # usable boosters and NaN OOF entries for every unstarted CV member.
    res_zero = _run_tfm(50, 1e-5)
    assert res_zero["time_limit_reached"] is True
    assert len(res_zero["boosters"]) == n_members
    assert res_zero["total_trees_trained"] == 0
    assert all(b.num_trees() == 0 for b in res_zero["boosters"])
    assert all(it == 0 for it in res_zero["best_iterations"])
    assert res_zero["oof_predictions"] is not None
    assert res_zero["oof_predictions"].shape == (len(y), 3, n_classes)
    assert np.isnan(res_zero["oof_predictions"]).all()
    for b in res_zero["boosters"]:
        pz = b.predict(X[:20])
        assert pz.shape == (20, n_classes)
        assert np.all(np.isfinite(pz))

    def _check_partial_tfm(res):
        assert len(res["boosters"]) == n_members
        assert res["oof_predictions"] is not None
        assert res["oof_predictions"].shape == (len(y), 3, n_classes)
        assert sum(b.num_trees() for b in res["boosters"]) == res["total_trees_trained"]
        for m, b in enumerate(res["boosters"]):
            assert b.num_trees() % n_classes == 0
            assert res["best_iterations"][m] == b.num_trees() // n_classes
            mask = fids == (m % 3)
            grp = m // 3
            if b.num_trees() == 0:
                assert np.isnan(res["oof_predictions"][mask, grp, :]).all()
            else:
                assert np.all(np.isfinite(res["oof_predictions"][mask, grp, :]))

    # Mid-run deadline: scale initial budget to 8x a 1-round run across all 9 sequential members
    # (so fair slicing rem / (n_members - m) leaves room for every member to complete >= 1 round)
    # while keeping max_rounds far above what completes within the budget.
    max_rounds = 400
    t_one = _probe_seconds(lambda: _run_tfm(1, None))
    res = _fit_with_mid_run_time_limit(
        lambda lim: _run_tfm(max_rounds, lim),
        is_flag_set=lambda r: r["time_limit_reached"],
        is_stopped_early=lambda r: all(b.num_trees() < n_classes * max_rounds for b in r["boosters"]),
        all_started=lambda r: all(b.num_trees() > 0 for b in r["boosters"]),
        check_partial=_check_partial_tfm,
        initial_limit=max(0.05, 8.0 * t_one),
    )
    assert np.all(np.isfinite(res["oof_predictions"]))
    for b in res["boosters"]:
        preds = b.predict(X[:20])
        assert preds.shape == (20, n_classes)
        assert np.all(np.isfinite(preds))
        np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-5)


def test_neural_tabular_cpu_time_limit():
    X, y = _make_binary_data(n=600, p=12, seed=19)
    fids = (np.arange(len(y)) % 3).astype(np.int32)

    def _run_nt(max_epochs: int, time_limit: float | None):
        return NeuralTabularModel(
            task="binary",
            k_members=4,
            hidden_dim=64,
            max_epochs=max_epochs,
            device_type="cpu",
            num_threads=2,
            time_limit=time_limit,
        ).fit_cv(X, None, y, fids)

    nt_zero = _run_nt(200, 1e-5)
    assert nt_zero.time_limit_reached_ is True
    assert nt_zero.oof_ is not None
    assert np.all(np.isfinite(nt_zero.oof_))
    p0 = nt_zero.predict(X[:50])
    assert p0.shape == (50,)
    assert np.all(np.isfinite(p0))
    assert np.all((p0 >= 0.0) & (p0 <= 1.0))

    t_one = _probe_seconds(lambda: _run_nt(1, None))
    nt = _run_nt(200, max(0.05, 4.0 * t_one))
    assert nt.time_limit_reached_ is True
    assert nt.oof_ is not None
    assert np.all(np.isfinite(nt.oof_))
    preds = nt.predict(X[:50])
    assert preds.shape == (50,)
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 0.0) & (preds <= 1.0))


@pytest.mark.parametrize("batch_mode", ["all_at_once", "by_family"])
def test_diverse_ensemble_cpu_time_limit_binary_and_export(batch_mode):
    X, y = _make_binary_data(n=800, p=16, seed=23)
    max_rounds = 400

    def _make_specs(rounds: int):
        return [
            ModelSpec(
                name=f"gbdt_{i}", params={"num_leaves": 15 + 4 * i, "learning_rate": 0.03}, num_boost_round=rounds
            )
            for i in range(6)
        ]

    t_one = _probe_seconds(
        lambda: DiverseEnsemble(
            task="binary",
            specs=_make_specs(1),
            nfold=3,
            batch_mode=batch_mode,
            device_type="cpu",
            base_params={"num_threads": 2},
            early_stopping_rounds=0,
            rff_kernel=False,
            neural_tabular=False,
            meta_learner="linear",
            time_limit=None,
        ).fit(X, y)
    )
    de = _fit_diverse_until_time_limit(
        X,
        y,
        initial_limit=max(0.1, 4.0 * t_one),
        task="binary",
        specs=_make_specs(max_rounds),
        nfold=3,
        batch_mode=batch_mode,
        device_type="cpu",
        base_params={"num_threads": 2},
        early_stopping_rounds=0,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
    )
    assert de.time_limit_reached_ is True
    assert len(de.family_boosters_) >= 1
    assert sum(b.num_trees() for f_bsts in de.family_boosters_ for b in f_bsts) < 6 * 3 * max_rounds
    probs = de.predict(X[:40])
    assert probs.shape == (40,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    # Pure-tree compiled booster export must remain valid after early time_limit stop.
    # Every surviving selected family must have complete non-zero folds (no incomplete OOF leaks).
    for f_bsts in de.family_boosters_:
        assert len(f_bsts) >= de.nfold_
        assert all(b.num_trees() > 0 for b in f_bsts)
    bst = de.to_booster()
    assert bst is not None
    bst_preds = bst.predict(X[:40])
    assert np.all(np.isfinite(bst_preds))


def _fit_diverse_until_time_limit(X, y, *, initial_limit: float = 1.0, max_attempts: int = 4, **params):
    """Fit under a short time limit, growing it if a busy machine expired before any family completed."""
    limit = float(initial_limit)
    for attempt in range(max_attempts):
        try:
            return DiverseEnsemble(time_limit=limit, **params).fit(X, y)
        except flc.basic.FalcataError as err:
            if "expired before any complete" not in str(err):
                raise
            if attempt + 1 >= max_attempts:
                raise
            warnings.warn(
                f"no family completed within time_limit={limit:g}, retrying with {limit * 4.0:g}",
                stacklevel=2,
            )
            limit *= 4.0
    raise AssertionError("unreachable")


def test_pr29_review_regressions_stage1_log1p_special_only_and_legacy_pickle():
    # H3: Stage-1 timeout where no candidate finishes all folds must fall back cleanly instead of Fatal.
    Xm, ym = _make_multiclass_data(n=300, p=8, n_classes=3, seed=51)
    specs_mc = [
        ModelSpec(name=f"mc_{i}", params={"num_leaves": 15, "learning_rate": 0.05}, num_boost_round=200)
        for i in range(4)
    ]
    de_s1 = DiverseEnsemble(
        task="multiclass",
        num_class=3,
        specs=specs_mc,
        nfold=3,
        successive_halving=True,
        stage2_top_k=2,
        stage1_rounds=100,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
        time_limit=6.0,
    ).fit(Xm, ym)
    assert np.all(np.isfinite(de_s1.predict(Xm[:20])))

    # H4 + H5: log1p-only specs under by_family and tight time_limit must not crash Duan smearing or skip all families.
    Xr, yr_raw = _make_regression_data(n=300, p=8, seed=53)
    yr = np.exp(0.2 * yr_raw).astype(np.float32)
    specs_log = [
        ModelSpec(name="log_0", params={"num_leaves": 15}, num_boost_round=150, target_transform="log1p"),
        ModelSpec(name="log_1", params={"num_leaves": 31}, num_boost_round=150, target_transform="log1p"),
    ]
    de_log = _fit_diverse_until_time_limit(
        Xr,
        yr,
        task="regression",
        specs=specs_log,
        nfold=3,
        batch_mode="by_family",
        device_type="cpu",
        base_params={"num_threads": 2},
        early_stopping_rounds=0,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
    )
    assert np.all(np.isfinite(de_log.predict(Xr[:20])))
    assert len(de_log.specs_) >= 1

    # L1: Legacy unpickled state dicts missing time_limit can still be refitted cleanly.
    nt = NeuralTabularModel(task="binary", k_members=2, hidden_dim=32, max_epochs=3, device_type="cpu", num_threads=2)
    st_nt = nt.__getstate__()
    st_nt.pop("time_limit", None)
    st_nt.pop("time_limit_reached_", None)
    nt2 = NeuralTabularModel.__new__(NeuralTabularModel)
    nt2.__setstate__(st_nt)
    Xb, yb = _make_binary_data(n=120, p=6, seed=59)
    nt2.fit_cv(Xb, None, yb, (np.arange(120) % 3).astype(np.int32))
    assert np.all(np.isfinite(nt2.predict(Xb[:10])))

    de_old = DiverseEnsemble(
        task="binary",
        specs=[ModelSpec(name="g0", params={"num_leaves": 7}, num_boost_round=10)],
        nfold=2,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
    )
    st_de = de_old.__getstate__()
    st_de.pop("time_limit", None)
    st_de.pop("time_limit_reached_", None)
    de_old2 = DiverseEnsemble.__new__(DiverseEnsemble)
    de_old2.__setstate__(st_de)
    de_old2.fit(Xb, yb)
    assert np.all(np.isfinite(de_old2.predict(Xb[:10])))


def test_diverse_ensemble_cpu_time_limit_regression_and_multiclass():
    Xr, yr = _make_regression_data(n=600, p=12, seed=29)
    # An impossibly tiny deadline must raise cleanly rather than fitting selector on empty OOF.
    with pytest.raises(flc.basic.FalcataError, match="expired before any complete"):
        DiverseEnsemble(
            task="regression",
            preset="fast",
            nfold=3,
            num_boost_round=300,
            early_stopping_rounds=0,
            device_type="cpu",
            base_params={"num_threads": 2},
            rff_kernel=False,
            neural_tabular=False,
            meta_learner="linear",
            time_limit=1e-5,
        ).fit(Xr, yr)

    max_rounds = 600
    de_r_probe = None

    def _probe_r():
        nonlocal de_r_probe
        de_r_probe = DiverseEnsemble(
            task="regression",
            preset="fast",
            nfold=3,
            num_boost_round=1,
            early_stopping_rounds=0,
            device_type="cpu",
            base_params={"num_threads": 2},
            rff_kernel=False,
            neural_tabular=False,
            meta_learner="linear",
            time_limit=None,
        ).fit(Xr, yr)

    t_one_r = _probe_seconds(_probe_r)
    assert de_r_probe is not None
    n_fams_r = len(de_r_probe.family_boosters_)
    de_r = _fit_diverse_until_time_limit(
        Xr,
        yr,
        initial_limit=max(0.25, 4.0 * t_one_r),
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=max_rounds,
        early_stopping_rounds=0,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
    )
    assert de_r.time_limit_reached_ is True
    assert len(de_r.family_boosters_) >= 1
    assert len(de_r.family_boosters_) < n_fams_r or any(
        b.num_trees() < max_rounds for f_bsts in de_r.family_boosters_ for b in f_bsts
    )
    for f_bsts in de_r.family_boosters_:
        assert len(f_bsts) >= de_r.nfold_
        assert all(b.num_trees() > 0 for b in f_bsts)
    pr = de_r.predict(Xr[:30])
    assert pr.shape == (30,)
    assert np.all(np.isfinite(pr))

    Xm, ym = _make_multiclass_data(n=600, p=12, n_classes=3, seed=31)
    de_m_probe = None

    def _probe_m():
        nonlocal de_m_probe
        de_m_probe = DiverseEnsemble(
            task="multiclass",
            num_class=3,
            preset="fast",
            nfold=3,
            num_boost_round=1,
            early_stopping_rounds=0,
            device_type="cpu",
            base_params={"num_threads": 2},
            rff_kernel=False,
            neural_tabular=False,
            time_limit=None,
        ).fit(Xm, ym)

    t_one_m = _probe_seconds(_probe_m)
    assert de_m_probe is not None
    n_fams_m = len(de_m_probe.family_boosters_)
    de_m = _fit_diverse_until_time_limit(
        Xm,
        ym,
        initial_limit=max(0.25, 4.0 * t_one_m),
        task="multiclass",
        num_class=3,
        preset="fast",
        nfold=3,
        num_boost_round=max_rounds,
        early_stopping_rounds=0,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
    )
    assert de_m.time_limit_reached_ is True
    assert len(de_m.family_boosters_) >= 1
    assert len(de_m.family_boosters_) < n_fams_m or any(
        b.num_trees() < 3 * max_rounds for f_bsts in de_m.family_boosters_ for b in f_bsts
    )
    for f_bsts in de_m.family_boosters_:
        assert len(f_bsts) >= de_m.nfold_
        assert all(b.num_trees() > 0 for b in f_bsts)
    pm = de_m.predict(Xm[:30])
    assert pm.shape == (30, 3)
    assert np.all(np.isfinite(pm))
    np.testing.assert_allclose(pm.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
def test_ensemble_cuda_time_limit_and_parity():
    X, y = _make_binary_data(n=8000, p=24, seed=101)
    fids = (np.arange(len(y)) % 5).astype(np.uint8)
    ds = flc.Dataset(X, label=y, params={"device_type": "cuda", "verbose": -1}).construct()
    base_params = {
        "objective": "binary",
        "device_type": "cuda",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbose": -1,
    }

    ens_ref = Ensemble(params=base_params, members=Bags(k=5, base_seed=5), num_boost_round=30).fit(
        ds, fold_ids=fids, return_oof=True, time_limit=None
    )
    ens_gen = Ensemble(params=base_params, members=Bags(k=5, base_seed=5), num_boost_round=30).fit(
        ds, fold_ids=fids, return_oof=True, time_limit=300.0
    )
    assert ens_ref.time_limit_reached_ is False
    assert ens_gen.time_limit_reached_ is False
    np.testing.assert_allclose(ens_ref.oof_predictions_, ens_gen.oof_predictions_, rtol=0.0, atol=0.0)

    # Mix Phase-1 leaf-wise + Phase-2 oblivious members under tight GPU time_limit.
    mixed_members = []
    for i in range(10):
        mixed_members.append({"num_leaves": 31, "seed": i})
    for i in range(10):
        mixed_members.append({"tree_growth": "oblivious", "max_depth": 6, "seed": 100 + i})
    m_fids = [i % 5 for i in range(20)]
    m_grps = [i // 5 for i in range(20)]

    # Zero-effective budget: stops before round 1 with 0 trees and NaN OOF.
    ens_zero = Ensemble(params=base_params, members=mixed_members, num_boost_round=50).fit(
        ds,
        fold_ids=fids,
        member_fold_ids=m_fids,
        member_oof_groups=m_grps,
        return_oof=True,
        time_limit=1e-5,
    )
    assert ens_zero.time_limit_reached_ is True
    assert sum(b.num_trees() for b in ens_zero.boosters_[:10]) == 0
    assert sum(b.num_trees() for b in ens_zero.boosters_[10:]) == 0
    assert ens_zero.oof_predictions_ is not None
    assert np.isnan(ens_zero.oof_predictions_).all()
    assert np.all(np.isfinite(ens_zero.predict(X[:64])))

    # Mid-run deadline: warm up and probe 1 round, then run with a round count far above the budget.
    max_rounds = 2000
    t_one = _probe_seconds(
        lambda: Ensemble(params=base_params, members=mixed_members, num_boost_round=1).fit(
            ds,
            fold_ids=fids,
            member_fold_ids=m_fids,
            member_oof_groups=m_grps,
            return_oof=True,
            time_limit=None,
        )
    )
    ens_tight = _fit_with_mid_run_time_limit(
        lambda lim: Ensemble(params=base_params, members=mixed_members, num_boost_round=max_rounds).fit(
            ds,
            fold_ids=fids,
            member_fold_ids=m_fids,
            member_oof_groups=m_grps,
            return_oof=True,
            time_limit=lim,
        ),
        is_flag_set=lambda e: e.time_limit_reached_,
        is_stopped_early=lambda e: sum(b.num_trees() for b in e.boosters_) < 20 * max_rounds,
        # H1 regression check: Phase-2 oblivious members must actually receive their 15% reserved budget.
        all_started=lambda e: (
            sum(b.num_trees() for b in e.boosters_[:10]) > 0 and sum(b.num_trees() for b in e.boosters_[10:]) > 0
        ),
        initial_limit=max(0.5, 2.0 * t_one),
    )
    assert ens_tight.oof_predictions_ is not None
    preds = ens_tight.predict(X[:64])
    assert np.all(np.isfinite(preds))


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
def test_neural_tabular_cuda_time_limit():
    X, y = _make_binary_data(n=4000, p=20, seed=103)
    fids = (np.arange(len(y)) % 5).astype(np.int32)

    def _run_nt(max_epochs: int, time_limit: float | None):
        return NeuralTabularModel(
            task="binary",
            k_members=8,
            hidden_dim=192,
            max_epochs=max_epochs,
            device_type="cuda",
            time_limit=time_limit,
        ).fit_cv(X, None, y, fids)

    nt_zero = _run_nt(300, 1e-5)
    assert nt_zero.time_limit_reached_ is True
    assert nt_zero.oof_ is not None
    assert np.all(np.isfinite(nt_zero.oof_))
    p0 = nt_zero.predict(X[:64])
    assert p0.shape == (64,)
    assert np.all(np.isfinite(p0))
    assert np.all((p0 >= 0.0) & (p0 <= 1.0))

    t_one = _probe_seconds(lambda: _run_nt(1, None))
    nt = _run_nt(300, max(0.2, 4.0 * t_one))
    assert nt.time_limit_reached_ is True
    assert nt.oof_ is not None
    assert np.all(np.isfinite(nt.oof_))
    preds = nt.predict(X[:64])
    assert preds.shape == (64,)
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 0.0) & (preds <= 1.0))


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
@pytest.mark.parametrize("preset", ["fast", "standard", "max"])
def test_diverse_ensemble_cuda_time_limit_presets(preset):
    X, y = _make_binary_data(n=5000, p=20, seed=107)
    if preset == "fast":
        with pytest.raises(flc.basic.FalcataError, match="expired before any complete"):
            DiverseEnsemble(
                task="binary",
                preset=preset,
                nfold=5,
                device_type="cuda",
                time_limit=1e-5,
            ).fit(X, y)

    de = _fit_diverse_until_time_limit(
        X,
        y,
        initial_limit=2.0,
        task="binary",
        preset=preset,
        nfold=5,
        device_type="cuda",
    )
    assert de.time_limit_reached_ is True
    assert len(de.family_boosters_) >= 1
    for f_bsts in de.family_boosters_:
        assert len(f_bsts) >= de.nfold_
        assert all(b.num_trees() > 0 for b in f_bsts)
    probs = de.predict(X[:100])
    assert probs.shape == (100,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))

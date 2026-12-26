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

    # Tight deadline on a heavy CPU ensemble: must stop early with consistent valid_metrics & finite OOF.
    t0 = time.perf_counter()
    ens_tight = Ensemble(params=base_params, members=Bags(k=5, base_seed=11), num_boost_round=800).fit(
        ds, fold_ids=fids, early_stopping_rounds=25, early_stopping_mode="per_fold", return_oof=True, time_limit=0.15
    )
    dt = time.perf_counter() - t0
    assert ens_tight.time_limit_reached_ is True
    assert dt < 5.0
    assert ens_tight.oof_predictions_ is not None
    assert ens_tight.valid_metrics_ is not None
    assert max(ens_tight.best_iterations_) <= ens_tight.valid_metrics_.shape[0]
    assert sum(b.num_trees() for b in ens_tight.boosters_) < 5 * 800
    preds = ens_tight.predict(X[:40])
    assert np.all(np.isfinite(preds))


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
    res = train_fold_members(
        train_set=ds,
        base_params=base_params,
        member_overrides=[{"seed": i} for i in range(9)],
        member_fold_ids=[i % 3 for i in range(9)],
        member_max_iterations=[400] * 9,
        member_early_stopping_rounds=[0] * 9,
        member_oof_groups=[i // 3 for i in range(9)],
        num_oof_groups=3,
        fold_ids=fids,
        num_boost_round=400,
        early_stopping_rounds=0,
        num_classes=3,
        return_oof=True,
        time_limit=0.15,
    )
    assert res["time_limit_reached"] is True
    assert len(res["boosters"]) == 9
    assert res["oof_predictions"] is not None
    # Fair per-member slicing ensures every fold trains >= 1 tree so OOF stays finite and balanced.
    assert all(b.num_trees() > 0 for b in res["boosters"])
    assert np.all(np.isfinite(res["oof_predictions"]))


def test_neural_tabular_cpu_time_limit():
    X, y = _make_binary_data(n=600, p=12, seed=19)
    fids = (np.arange(len(y)) % 3).astype(np.int32)
    nt = NeuralTabularModel(
        task="binary",
        k_members=4,
        hidden_dim=64,
        max_epochs=200,
        device_type="cpu",
        num_threads=2,
        time_limit=0.12,
    ).fit_cv(X, None, y, fids)
    assert nt.time_limit_reached_ is True
    assert nt.oof_ is not None
    assert np.all(np.isfinite(nt.oof_))
    preds = nt.predict(X[:50])
    assert preds.shape == (50,)
    assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("batch_mode", ["all_at_once", "by_family"])
def test_diverse_ensemble_cpu_time_limit_binary_and_export(batch_mode):
    X, y = _make_binary_data(n=800, p=16, seed=23)
    specs = [
        ModelSpec(name=f"gbdt_{i}", params={"num_leaves": 15 + 4 * i, "learning_rate": 0.03}, num_boost_round=400)
        for i in range(6)
    ]
    t0 = time.perf_counter()
    de = DiverseEnsemble(
        task="binary",
        specs=specs,
        nfold=3,
        batch_mode=batch_mode,
        device_type="cpu",
        base_params={"num_threads": 2},
        early_stopping_rounds=0,
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
        time_limit=0.25,
    ).fit(X, y)
    dt = time.perf_counter() - t0
    assert de.time_limit_reached_ is True
    assert dt < 8.0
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


def _fit_diverse_until_time_limit(X, y, **params):
    """Fit under a short time limit, a longer one if a busy machine used up 1 s before any family was trained."""
    for time_limit in (1.0, 4.0):
        try:
            return DiverseEnsemble(time_limit=time_limit, **params).fit(X, y)
        except flc.basic.FalcataError as err:
            if "expired before any complete" not in str(err):
                raise
            warnings.warn(
                f"no family completed within time_limit={time_limit}, retrying with a longer one", stacklevel=2
            )
    return DiverseEnsemble(time_limit=16.0, **params).fit(X, y)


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

    de_r = _fit_diverse_until_time_limit(
        Xr,
        yr,
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=600,
        early_stopping_rounds=0,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
        meta_learner="linear",
    )
    assert de_r.time_limit_reached_ is True
    for f_bsts in de_r.family_boosters_:
        assert len(f_bsts) >= de_r.nfold_
        assert all(b.num_trees() > 0 for b in f_bsts)
    pr = de_r.predict(Xr[:30])
    assert pr.shape == (30,)
    assert np.all(np.isfinite(pr))

    Xm, ym = _make_multiclass_data(n=600, p=12, n_classes=3, seed=31)
    de_m = _fit_diverse_until_time_limit(
        Xm,
        ym,
        task="multiclass",
        num_class=3,
        preset="fast",
        nfold=3,
        num_boost_round=600,
        early_stopping_rounds=0,
        device_type="cpu",
        base_params={"num_threads": 2},
        rff_kernel=False,
        neural_tabular=False,
    )
    assert de_m.time_limit_reached_ is True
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

    t0 = time.perf_counter()
    ens_tight = Ensemble(params=base_params, members=mixed_members, num_boost_round=2000).fit(
        ds,
        fold_ids=fids,
        member_fold_ids=m_fids,
        member_oof_groups=m_grps,
        return_oof=True,
        time_limit=1.0,
    )
    dt = time.perf_counter() - t0
    assert ens_tight.time_limit_reached_ is True
    assert dt < 6.0
    assert ens_tight.oof_predictions_ is not None
    # H1 regression check: Phase-2 oblivious members must actually receive their 15% reserved budget.
    leaf_trees = sum(b.num_trees() for b in ens_tight.boosters_[:10])
    ob_trees = sum(b.num_trees() for b in ens_tight.boosters_[10:])
    assert leaf_trees > 0
    assert ob_trees > 0
    preds = ens_tight.predict(X[:64])
    assert np.all(np.isfinite(preds))


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
def test_neural_tabular_cuda_time_limit():
    X, y = _make_binary_data(n=4000, p=20, seed=103)
    fids = (np.arange(len(y)) % 5).astype(np.int32)
    nt = NeuralTabularModel(
        task="binary",
        k_members=8,
        hidden_dim=192,
        max_epochs=300,
        device_type="cuda",
        time_limit=0.25,
    ).fit_cv(X, None, y, fids)
    assert nt.time_limit_reached_ is True
    assert nt.oof_ is not None
    assert np.all(np.isfinite(nt.oof_))
    preds = nt.predict(X[:64])
    assert preds.shape == (64,)
    assert np.all(np.isfinite(preds))


@pytest.mark.skipif(not CUDA_ENABLED, reason="CUDA tests require TASK=cuda")
@pytest.mark.parametrize("preset", ["fast", "standard", "max"])
def test_diverse_ensemble_cuda_time_limit_presets(preset):
    X, y = _make_binary_data(n=5000, p=20, seed=107)
    t0 = time.perf_counter()
    de = DiverseEnsemble(
        task="binary",
        preset=preset,
        nfold=5,
        device_type="cuda",
        time_limit=2.0,
    ).fit(X, y)
    dt = time.perf_counter() - t0
    assert dt < 15.0
    probs = de.predict(X[:100])
    assert probs.shape == (100,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))

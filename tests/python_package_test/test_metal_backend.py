"""Comprehensive regression and parity tests for the Apple Silicon Metal backend."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score  # type: ignore[import-untyped]

import falcata as flc
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Apple Silicon Metal backend is not available in this build/host",
)


def _md5_trees(bst: flc.Booster) -> str:
    s = bst.model_to_string()
    return hashlib.md5(s.split("\nparameters:")[0].encode()).hexdigest()


def _train(
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    rounds: int = 20,
    categorical_feature: Any = "auto",
    **extra: Any,
) -> flc.Booster:
    params: dict[str, Any] = {
        "objective": "regression",
        "verbose": -1,
        "seed": 7,
        "num_threads": 4,
        "device_type": device,
    }
    params.update(extra)
    ds_keys = (
        "max_bin",
        "device_type",
        "verbose",
        "max_bin_by_feature",
        "zero_as_missing",
        "use_missing",
    )
    ds_params = {k: v for k, v in params.items() if k in ds_keys}
    ds = flc.Dataset(X, label=y, categorical_feature=categorical_feature, params=ds_params)
    return flc.train(params, ds, num_boost_round=rounds)


def _split_features(tree: dict[str, Any]) -> list[tuple[int, Any, Any, Any]]:
    out: list[tuple[int, Any, Any, Any]] = []
    stack = [tree["tree_structure"]]
    while stack:
        n = stack.pop()
        if "split_feature" in n:
            out.append(
                (
                    n["split_feature"],
                    n.get("threshold"),
                    n.get("default_left"),
                    n.get("missing_type"),
                )
            )
            stack.append(n["left_child"])
            stack.append(n["right_child"])
    return out


def _rmse(a: Any, b: Any) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def test_metal_no_narrow_features_max_bin_511() -> None:
    """All features >256 bins (empty GPU feature set) must train cleanly without segfault."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8000, 6)).astype(np.float32)
    y = X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=8000)
    bst_m = _train(X, y, "metal", rounds=5, max_bin=511, num_leaves=15)
    bst_c = _train(X, y, "cpu", rounds=5, max_bin=511, num_leaves=15)
    assert bst_m.num_trees() == 5
    assert abs(_rmse(bst_m.predict(X, device="cpu"), y) - _rmse(bst_c.predict(X, device="cpu"), y)) < 0.05


def test_metal_mixed_narrow_wide_no_stale_split() -> None:
    """Sampling only wide features on a tree must never reuse a previous tree's GPU split."""
    rng = np.random.default_rng(2)
    n = 10000
    narrow = rng.integers(0, 10, size=n).astype(float)
    wide = rng.normal(size=n)
    X = np.c_[narrow, wide]
    y = narrow + 3.0 * wide + 0.1 * rng.normal(size=n)
    both = 0
    for seed in range(5):
        b = _train(
            X,
            y,
            "metal",
            rounds=40,
            max_bin=511,
            feature_fraction=0.5,
            num_leaves=15,
            min_data_in_leaf=5,
            seed=seed,
        )
        both += sum(1 for t in b.dump_model()["tree_info"] if len({f for f, *_ in _split_features(t)}) > 1)
    assert both == 0


def test_metal_nan_vs_rest_split() -> None:
    """Pure NaN-indicator signal must find the non-NaN-left / NaN-right split."""
    rng = np.random.default_rng(3)
    n = 20000
    x0 = rng.normal(size=n)
    miss = rng.random(n) < 0.3
    x0[miss] = np.nan
    X = np.c_[x0, rng.normal(size=(n, 3))]
    y = miss.astype(float) + 0.05 * rng.normal(size=n)
    b_cpu = _train(X, y, "cpu", rounds=1, num_leaves=2, learning_rate=1.0, min_data_in_leaf=20)
    b_met = _train(X, y, "metal", rounds=1, num_leaves=2, learning_rate=1.0, min_data_in_leaf=20)
    sf_cpu = _split_features(b_cpu.dump_model()["tree_info"][0])[0]
    sf_met = _split_features(b_met.dump_model()["tree_info"][0])[0]
    assert sf_met[0] == sf_cpu[0] == 0
    assert sf_met[2] is False
    assert sf_met[3] == "NaN"
    assert abs(_rmse(b_met.predict(X, device="cpu"), y) - _rmse(b_cpu.predict(X, device="cpu"), y)) < 1e-3


def test_metal_quant_none_outlier_precision() -> None:
    """quant_mode='none' with extreme outliers must dynamically preserve precision via int64."""
    rng = np.random.default_rng(4)
    n = 120_000
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = X[:, 0] + np.sin(2.0 * X[:, 1]) + 0.5 * X[:, 2] * X[:, 3] + 0.1 * rng.normal(size=n)
    out = rng.random(n) < 0.0005
    y[out] += rng.choice([-1.0, 1.0], size=int(out.sum())) * 1000.0
    Xt = rng.normal(size=(20_000, 8)).astype(np.float32)
    yt = Xt[:, 0] + np.sin(2.0 * Xt[:, 1]) + 0.5 * Xt[:, 2] * Xt[:, 3]
    b_cpu = _train(X, y, "cpu", rounds=50, num_leaves=31, learning_rate=0.1, quant_mode="none")
    b_met = _train(X, y, "metal", rounds=50, num_leaves=31, learning_rate=0.1, quant_mode="none")
    rmse_cpu = _rmse(b_cpu.predict(Xt, device="cpu"), yt)
    rmse_met = _rmse(b_met.predict(Xt, device="cpu"), yt)
    assert rmse_met <= rmse_cpu * 1.08


def test_metal_quant_bins_large_no_overflow() -> None:
    """Large quant_bins (e.g. 4096 stochastic / 512 fixedpoint) must not overflow int32 histograms."""
    rng = np.random.default_rng(5)
    n = 600_000
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=n) > 0).astype(float)
    Xt = rng.normal(size=(20_000, 6)).astype(np.float32)
    yt = (Xt[:, 0] + Xt[:, 1] * Xt[:, 2] > 0).astype(float)
    for qmode, qb in (("stochastic", 4096), ("fixedpoint", 512)):
        b = _train(
            X,
            y,
            "metal",
            rounds=25,
            objective="binary",
            num_leaves=31,
            quant_mode=qmode,
            quant_bins=qb,
        )
        auc_val = float(roc_auc_score(yt, b.predict(Xt, device="cpu")))
        assert auc_val > 0.96, f"{qmode} quant_bins={qb} collapsed to AUC={auc_val:.4f}"


def test_metal_forced_splits(tmp_path: Path) -> None:
    """forcedsplits_filename must force the root split on Metal identically to CPU."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(10000, 5)).astype(np.float32)
    y = X[:, 0] + 0.1 * rng.normal(size=10000)
    fs = tmp_path / "forced.json"
    fs.write_text(json.dumps({"feature": 3, "threshold": 0.5}), encoding="utf-8")
    b_cpu = _train(X, y, "cpu", rounds=1, forcedsplits_filename=str(fs))
    b_met = _train(X, y, "metal", rounds=1, forcedsplits_filename=str(fs))
    r_cpu = b_cpu.dump_model()["tree_info"][0]["tree_structure"]
    r_met = b_met.dump_model()["tree_info"][0]["tree_structure"]
    assert r_met["split_feature"] == 3
    assert r_met["threshold"] == pytest.approx(r_cpu["threshold"], rel=1e-12)


def test_metal_quant_train_renew_leaf() -> None:
    """quant_train_renew_leaf=True must recompute exact unquantized leaf outputs."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20000, 5)).astype(np.float32)
    y = X[:, 0] * 3.0 + X[:, 1] + 0.1 * rng.normal(size=20000)
    b_no = _train(
        X,
        y,
        "metal",
        rounds=10,
        max_depth=5,
        num_leaves=31,
        quant_mode="stochastic",
        quant_train_renew_leaf=False,
    )
    b_yes = _train(
        X,
        y,
        "metal",
        rounds=10,
        max_depth=5,
        num_leaves=31,
        quant_mode="stochastic",
        quant_train_renew_leaf=True,
    )
    assert _md5_trees(b_no) != _md5_trees(b_yes)
    # Also test hybrid path (max_depth=-1)
    bh_no = _train(
        X,
        y,
        "metal",
        rounds=10,
        num_leaves=31,
        quant_mode="stochastic",
        quant_train_renew_leaf=False,
    )
    bh_yes = _train(
        X,
        y,
        "metal",
        rounds=10,
        num_leaves=31,
        quant_mode="stochastic",
        quant_train_renew_leaf=True,
    )
    assert _md5_trees(bh_no) != _md5_trees(bh_yes)


def test_metal_extra_trees_reproducible() -> None:
    """extra_trees=True must be bit-identical across repeated runs."""
    rng = np.random.default_rng(8)
    X = rng.normal(size=(15000, 10)).astype(np.float32)
    y = X[:, 0] + X[:, 1] ** 2 + 0.1 * rng.normal(size=15000)
    hashes = {_md5_trees(_train(X, y, "metal", rounds=15, num_leaves=31, extra_trees=True)) for _ in range(4)}
    assert len(hashes) == 1


def test_metal_device_tree_and_concurrent_multiclass_parity() -> None:
    """CompleteDeviceTree (numerical + categorical) and concurrent multiclass must match CPU & be deterministic."""
    rng = np.random.default_rng(9)
    n = 30000
    X = rng.normal(size=(n, 12)).astype(np.float32)
    X[:, 10] = rng.integers(0, 15, size=n).astype(np.float32)
    X[:, 11] = rng.integers(0, 8, size=n).astype(np.float32)
    X[:, :10][rng.random((n, 10)) < 0.08] = np.nan
    signal = np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2]) + 0.3 * (X[:, 10] % 3)
    y_bin = (signal + 0.4 * rng.normal(size=n) > 0.3).astype(float)
    Xt = rng.normal(size=(10000, 12)).astype(np.float32)
    Xt[:, 10] = rng.integers(0, 15, size=10000).astype(np.float32)
    Xt[:, 11] = rng.integers(0, 8, size=10000).astype(np.float32)
    sig_t = Xt[:, 0] + Xt[:, 1] * Xt[:, 2] + 0.3 * (Xt[:, 10] % 3)
    yt_bin = (sig_t > 0.3).astype(float)

    # CompleteDeviceTree with categoricals (max_depth=6, num_leaves=63)
    b_cpu = _train(
        X,
        y_bin,
        "cpu",
        rounds=40,
        objective="binary",
        max_depth=6,
        num_leaves=63,
        categorical_feature=[10, 11],
    )
    b_met1 = _train(
        X,
        y_bin,
        "metal",
        rounds=40,
        objective="binary",
        max_depth=6,
        num_leaves=63,
        categorical_feature=[10, 11],
    )
    b_met2 = _train(
        X,
        y_bin,
        "metal",
        rounds=40,
        objective="binary",
        max_depth=6,
        num_leaves=63,
        categorical_feature=[10, 11],
    )
    assert _md5_trees(b_met1) == _md5_trees(b_met2)
    auc_cpu = float(roc_auc_score(yt_bin, b_cpu.predict(Xt, device="cpu")))
    auc_met = float(roc_auc_score(yt_bin, b_met1.predict(Xt, device="cpu")))
    # One-sided: near-tied splits differ, and over seeds the AUC on Metal is as often higher as it is lower.
    assert auc_met > auc_cpu - 0.005

    # Concurrent multiclass (7 classes, depth-6 device tree)
    yc = np.digitize(signal, [-1.5, -0.8, -0.3, 0.3, 0.8, 1.5])
    ytc = np.digitize(sig_t, [-1.5, -0.8, -0.3, 0.3, 0.8, 1.5])
    mc_cpu = _train(
        X[:, :10],
        yc,
        "cpu",
        rounds=30,
        objective="multiclass",
        num_class=7,
        max_depth=6,
        num_leaves=63,
    )
    mc_met1 = _train(
        X[:, :10],
        yc,
        "metal",
        rounds=30,
        objective="multiclass",
        num_class=7,
        max_depth=6,
        num_leaves=63,
    )
    mc_met2 = _train(
        X[:, :10],
        yc,
        "metal",
        rounds=30,
        objective="multiclass",
        num_class=7,
        max_depth=6,
        num_leaves=63,
    )
    assert _md5_trees(mc_met1) == _md5_trees(mc_met2)
    ll_cpu = float(log_loss(ytc, mc_cpu.predict(Xt[:, :10], device="cpu"), labels=list(range(7))))
    ll_met = float(log_loss(ytc, mc_met1.predict(Xt[:, :10], device="cpu"), labels=list(range(7))))
    assert abs(ll_met - ll_cpu) < 0.02


def test_metal_predictor_bit_identical_deterministic_and_auto() -> None:
    """deterministic=True and device=None auto-routing must be bit-identical to CPU."""
    rng = np.random.default_rng(10)
    n, f = 30000, 20
    X = rng.normal(size=(n, f)).astype(np.float32)
    y = X[:, 0] * 50.0 + np.sin(X[:, 1]) * 20.0 + X[:, 2] * X[:, 3] + rng.normal(size=n)
    Xt32 = rng.normal(size=(50000, f)).astype(np.float32)
    Xt64 = Xt32.astype(np.float64)

    # Pure numerical model -> hits N8 + Eytzinger fast path AND n8_det_1t deterministic path
    bm = _train(X, y, "metal", rounds=120, max_depth=6, num_leaves=63)
    for Xt in (Xt32, Xt64):
        for raw in (True, False):
            cpu = bm.predict(Xt, device="cpu", raw_score=raw)
            det = bm.predict(Xt, device="metal", raw_score=raw, deterministic=True)
            auto = bm.predict(Xt, raw_score=raw)
            assert np.array_equal(det, cpu)
            assert np.array_equal(auto, cpu)
        # Fast mode (Eytzinger / N8) accuracy check
        cpu_r = bm.predict(Xt, device="cpu", raw_score=True)
        fast_r = bm.predict(Xt, device="metal", raw_score=True, deterministic=False)
        np.testing.assert_allclose(fast_r, cpu_r, rtol=1e-4, atol=5e-3)
        # Leaf index exact match
        leaf_cpu = bm.predict(Xt[:5000], device="cpu", pred_leaf=True)
        leaf_met = bm.predict(Xt[:5000], device="metal", pred_leaf=True)
        assert np.array_equal(leaf_met, leaf_cpu)

    # Binary + Multiclass normal predictions (tests sigmoid & softmax ConvertOnHost exact bit-identity)
    yb = (y > 0.0).astype(float)
    bb = _train(X, yb, "metal", rounds=60, objective="binary", max_depth=6, num_leaves=63)
    assert np.array_equal(
        bb.predict(Xt32, device="metal", deterministic=True),
        bb.predict(Xt32, device="cpu"),
    )
    assert np.array_equal(bb.predict(Xt32), bb.predict(Xt32, device="cpu"))

    ym = np.digitize(y, [-20.0, 0.0, 20.0])
    bmc = _train(
        X,
        ym,
        "metal",
        rounds=40,
        objective="multiclass",
        num_class=4,
        max_depth=6,
        num_leaves=63,
    )
    assert np.array_equal(
        bmc.predict(Xt32, device="metal", deterministic=True),
        bmc.predict(Xt32, device="cpu"),
    )
    assert np.array_equal(bmc.predict(Xt32), bmc.predict(Xt32, device="cpu"))


def test_metal_predictor_denormal_threshold() -> None:
    """Float-denormal thresholds (e.g. XGBoost nextafterf(0, -inf)) must not misroute zeros."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(10000, 4)).astype(np.float32)
    X[:, 0] = np.where(rng.random(10000) < 0.5, 0.0, np.abs(X[:, 0]) + 0.5)
    y = (X[:, 0] > 0.25) * 5.0 + 0.1 * rng.normal(size=10000)
    b = _train(X, y, "cpu", rounds=1, num_leaves=2, learning_rate=1.0)
    s2 = re.sub(
        r"(Tree=0\n(?:.*\n)*?threshold=)[^\n]+",
        r"\1-1.4012984643248171e-45",
        b.model_to_string(),
        count=1,
    )
    b2 = flc.Booster(model_str=s2)
    probe = np.zeros((10000, 4), dtype=np.float32)
    probe[:, 1:] = rng.normal(size=(10000, 3))
    cpu = b2.predict(probe, device="cpu", raw_score=True)
    met_det = b2.predict(probe, device="metal", raw_score=True, deterministic=True)
    met_fast = b2.predict(probe, device="metal", raw_score=True, deterministic=False)
    assert np.array_equal(met_det, cpu)
    np.testing.assert_allclose(met_fast, cpu, rtol=1e-6, atol=1e-6)


def test_metal_post_prune_gamma() -> None:
    """post_prune_gamma > 0 must prune low-gain splits on Metal."""
    rng = np.random.default_rng(12)
    X = rng.normal(size=(8000, 6)).astype(np.float32)
    y = X[:, 0] + rng.normal(size=8000)
    b_unpruned = _train(X, y, "metal", rounds=5, max_depth=6, num_leaves=63, post_prune_gamma=0.0)
    b_pruned = _train(X, y, "metal", rounds=5, max_depth=6, num_leaves=63, post_prune_gamma=50.0)
    leaves_u = sum(t["num_leaves"] for t in b_unpruned.dump_model()["tree_info"])
    leaves_p = sum(t["num_leaves"] for t in b_pruned.dump_model()["tree_info"])
    assert leaves_p < leaves_u


def test_metal_renew_tree_output_objectives_and_breiman_rf() -> None:
    """Objectives requiring RenewTreeOutputForClass (quantile/L1) and rf_breiman_leaves must work on Metal."""
    rng = np.random.default_rng(14)
    X = rng.normal(size=(4000, 8)).astype(np.float32)
    y = X[:, 0] + 0.5 * X[:, 1] + 0.2 * rng.normal(size=4000)
    for obj in ("quantile", "regression_l1", "huber"):
        b_c = _train(X, y, "cpu", rounds=15, objective=obj, max_depth=5, num_leaves=31)
        b_m = _train(X, y, "metal", rounds=15, objective=obj, max_depth=5, num_leaves=31)
        assert abs(_rmse(b_m.predict(X, device="cpu"), y) - _rmse(b_c.predict(X, device="cpu"), y)) < 0.1
    yb = (y > 0.0).astype(float)
    brf_c = _train(
        X,
        yb,
        "cpu",
        rounds=15,
        objective="binary",
        boosting="rf",
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.8,
        rf_breiman_leaves=True,
    )
    brf_m = _train(
        X,
        yb,
        "metal",
        rounds=15,
        objective="binary",
        boosting="rf",
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.8,
        rf_breiman_leaves=True,
    )
    auc_c = float(roc_auc_score(yb, brf_c.predict(X, device="cpu")))
    auc_m = float(roc_auc_score(yb, brf_m.predict(X, device="cpu")))
    assert abs(auc_m - auc_c) < 0.02


def test_metal_monotone_methods_penalty_and_cegb_lazy_parity() -> None:
    """Non-basic monotone methods, monotone_penalty, and cegb_penalty_feature_lazy run natively on Metal."""
    rng = np.random.default_rng(13)
    X = rng.normal(size=(600, 4)).astype(np.float32)
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.1 * rng.normal(size=600)
    for extra_params in (
        {"monotone_constraints": [1, -1, 0, 0], "monotone_constraints_method": "intermediate"},
        {"monotone_constraints": [1, -1, 0, 0], "monotone_constraints_method": "advanced"},
        {"monotone_constraints": [1, -1, 0, 0], "monotone_penalty": 1.0},
        {"cegb_penalty_feature_lazy": [0.1, 0.2, 0.05, 0.0]},
    ):
        bc = _train(X, y, "cpu", rounds=6, **extra_params)
        bm = _train(X, y, "metal", rounds=6, **extra_params)
        pc = bc.predict(X, device="cpu")
        pm = bm.predict(X, device="metal")
        np.testing.assert_allclose(pm, pc, atol=1e-4, rtol=1e-3)


def test_metal_multiclass_unsplittable_continues_cleanly() -> None:
    """Concurrent Metal multiclass must pop discarded trees via PopModelTree without crashing."""
    rng = np.random.default_rng(15)
    X = rng.normal(size=(4000, 6)).astype(np.float32)
    y = ((X[:, 0] > 0.0).astype(int) + 2 * (X[:, 1] > 0.0).astype(int)).astype(int)
    # High min_gain_to_split lets initial rounds split, then stops cleanly while flc.train keeps calling update().
    b = _train(
        X,
        y,
        "metal",
        rounds=15,
        objective="multiclass",
        num_class=4,
        max_depth=4,
        num_leaves=15,
        min_gain_to_split=50.0,
        learning_rate=0.5,
    )
    assert 0 < b.current_iteration() < 15
    preds = b.predict(X[:100], device="cpu")
    assert preds.shape == (100, 4)
    assert np.all(np.isfinite(preds))


def test_metal_predictor_sparse_oblique_fallback_parity() -> None:
    """Sparse-oblique models must fall back cleanly to CPU on large batches instead of mis-evaluating."""
    rng = np.random.default_rng(16)
    X = rng.normal(size=(1500, 8)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0.0).astype(float)
    b = _train(
        X,
        y,
        "cpu",
        rounds=15,
        objective="binary",
        split_axis="sparse_oblique",
        oblique_k=2,
        max_depth=4,
        num_leaves=15,
    )
    # Batch size > 4096 rows * trees to ensure we enter MetalPredictor::Predict GPU gate.
    Xt = rng.normal(size=(2000, 8)).astype(np.float32)
    cpu = b.predict(Xt, device="cpu", raw_score=True)
    met = b.predict(Xt, device="metal", raw_score=True, deterministic=True)
    assert np.array_equal(met, cpu)


def test_metal_predictor_near_zero_kzero_threshold_parity() -> None:
    """Inputs with |x| <= kZeroThreshold (1e-35) must match CPU PrepareDenseRow sanitization."""
    rng = np.random.default_rng(17)
    X = rng.normal(size=(8000, 4)).astype(np.float32)
    y = (X[:, 0] > 0.0).astype(float) * 5.0
    b = _train(X, y, "cpu", rounds=1, num_leaves=2, learning_rate=1.0)
    s2 = re.sub(
        r"(Tree=0\n(?:.*\n)*?threshold=)[^\n]+",
        r"\g<1>0.0",
        b.model_to_string(),
        count=1,
    )
    b2 = flc.Booster(model_str=s2)
    for dtype in (np.float32, np.float64):
        probe = np.full((8000, 4), 5e-36, dtype=dtype)
        cpu = b2.predict(probe, device="cpu", raw_score=True)
        met_det = b2.predict(probe, device="metal", raw_score=True, deterministic=True)
        met_fast = b2.predict(probe, device="metal", raw_score=True, deterministic=False)
        assert np.array_equal(met_det, cpu)
        np.testing.assert_allclose(met_fast, cpu, rtol=1e-6, atol=1e-6)


def test_metal_predictor_interactions_shape_and_c_api_router() -> None:
    """Explicit device='metal' pred_interactions must return 3D shape matching CPU, and C API router must work."""
    rng = np.random.default_rng(18)
    X = rng.normal(size=(500, 4)).astype(np.float32)
    y = X[:, 0] * X[:, 1] + 0.1 * rng.normal(size=500)
    b = _train(X, y, "cpu", rounds=5, max_depth=3, num_leaves=7)
    inter_cpu = b.predict(X[:10], pred_interactions=True, device="cpu")
    inter_met = b.predict(X[:10], pred_interactions=True, device="metal")
    assert inter_met.shape == inter_cpu.shape == (10, 5, 5)
    np.testing.assert_allclose(inter_met, inter_cpu, rtol=1e-12, atol=1e-12)
    # Exercise C API Metal auto-routing decision via _auto_predict_on_metal_shape
    assert not b._auto_predict_on_metal_shape(
        nrow=10, ncol=4, in_itemsize=4, predict_type=0, start_iteration=0, num_iteration=-1
    )
    assert b._auto_predict_on_metal_shape(
        nrow=500000, ncol=4, in_itemsize=4, predict_type=0, start_iteration=0, num_iteration=-1
    )


def test_metal_leaf_wise_unbounded_depth_structure() -> None:
    """When num_leaves binds (max_depth=-1), Metal must grow strictly leaf-wise matching CPU."""
    rng = np.random.default_rng(19)
    X = rng.normal(size=(4000, 8)).astype(np.float32)
    y = np.where(X[:, 0] > 0.0, 4.0 * X[:, 1] + 2.0 * np.maximum(X[:, 2], 0.0), 0.05 * X[:, 3])
    b_cpu = _train(X, y, "cpu", rounds=5, max_depth=-1, num_leaves=15, deterministic=True)
    b_met = _train(X, y, "metal", rounds=5, max_depth=-1, num_leaves=15, quant_mode="none", deterministic=True)
    np.testing.assert_allclose(b_met.predict(X, device="cpu"), b_cpu.predict(X, device="cpu"), rtol=1e-3, atol=1e-2)

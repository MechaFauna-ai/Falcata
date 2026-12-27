#!/usr/bin/env python3
"""Correctness gate for Falcata Metal backend vs CPU reference.

Supports both direct CLI execution (including ``--cpu-only`` for verifying the
gate harness before Metal is compiled in) and ``pytest`` execution (set
``FALCATA_GATE_CPU_ONLY=1`` for CPU-only mode).

Coverage:
  - Objectives: regression, binary, multiclass, rf (boosting="rf")
  - Edge cases & params: NaN missing values, zero_as_missing=True, categorical
    features, feature_fraction=0.3, bagging_fraction=0.7 + bagging_freq=1,
    lambda_l1=1.0, lambda_l2=2.0, min_data_in_leaf=50, path_smooth=1.0,
    max_depth=-1 vs max_depth=6, quant_mode in ("none", "fixedpoint", "stochastic")
  - Determinism: two identical Metal runs produce bit-identical tree MD5
  - Serialization interop: Metal-trained model saves to text & FALB binary,
    reloads, and predicts identically on CPU
  - Prediction parity: model.predict(X, device="metal") vs device="cpu" on
    float32 and float64 (including NaNs, categoricals, pred_leaf, raw_score,
    iteration slices)
"""

import argparse
import fnmatch
import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PY_PKG = _REPO_ROOT / "python-package"
if str(_PY_PKG) not in sys.path:
    sys.path.insert(0, str(_PY_PKG))

import falcata as lgb  # noqa: E402


def _is_cpu_only() -> bool:
    return os.environ.get("FALCATA_GATE_CPU_ONLY", "").strip().lower() in ("1", "true", "yes")


def _tree_md5(model_str: str) -> str:
    return hashlib.md5(model_str.split("\nparameters:", maxsplit=1)[0].encode("utf-8")).hexdigest()


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    order = np.argsort(y_score, kind="mergesort")
    s = y_score[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) * 0.5, ends - starts)
    return float((ranks[pos].sum() - n_pos * (n_pos - 1) * 0.5) / (n_pos * n_neg))


def _eval_metric(objective: str, y_true: np.ndarray, preds: np.ndarray) -> Tuple[str, float]:
    eps = 1e-12
    if objective == "regression":
        rmse = float(np.sqrt(np.mean((preds.astype(np.float64) - y_true.astype(np.float64)) ** 2)))
        return "rmse", rmse
    if objective == "binary":
        return "auc", _roc_auc(y_true, preds)
    if objective == "multiclass":
        yt = y_true.astype(np.int64)
        p = np.clip(preds.astype(np.float64), eps, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        return "multi_logloss", float(-np.mean(np.log(p[np.arange(len(yt)), yt])))
    raise ValueError(f"Unsupported objective: {objective}")


def _make_synthetic_data(
    *,
    n: int = 4000,
    m: int = 16,
    objective: str = "regression",
    num_class: int = 4,
    nan_frac: float = 0.0,
    zero_frac: float = 0.0,
    cat_cols: Optional[List[int]] = None,
    cat_cards: Optional[List[int]] = None,
    dtype: Any = np.float32,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m)).astype(np.float64)
    if m > 2:
        X[:, 1:] = 0.8 * X[:, 1:] + 0.35 * X[:, :-1]

    cat_cols = list(cat_cols or [])
    cat_cards = list(cat_cards or [16] * len(cat_cols))
    cat_set = set(cat_cols)

    if zero_frac > 0.0:
        for j in range(m):
            if j not in cat_set:
                zmask = rng.random(n) < zero_frac
                X[zmask, j] = 0.0

    # Non-linear signal across numerical columns
    num_cols = [j for j in range(m) if j not in cat_set]
    w = rng.standard_normal(len(num_cols)) / max(np.sqrt(len(num_cols)), 1.0)
    sig = X[:, num_cols] @ w
    if len(num_cols) >= 3:
        sig += 0.6 * np.sin(X[:, num_cols[0]] * 1.4) * np.maximum(X[:, num_cols[1]], 0.0)
        sig += 0.4 * np.where(X[:, num_cols[2]] > 0.0, X[:, num_cols[0]] ** 2, -np.abs(X[:, num_cols[1]]))

    for j, card in zip(cat_cols, cat_cards):
        probs = 1.0 / (np.arange(1, card + 1) ** 1.1)
        probs /= probs.sum()
        codes = rng.choice(card, size=n, p=probs)
        eff = rng.standard_normal(card) * 0.5
        sig += eff[codes]
        X[:, j] = codes.astype(np.float64)

    if objective == "regression":
        y = sig + 0.25 * np.std(sig) * rng.standard_normal(n)
    elif objective == "binary":
        logits = 2.2 * (sig - np.median(sig)) / max(float(np.std(sig)), 1e-6)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        y = (rng.random(n) < probs).astype(np.float64)
    elif objective == "multiclass":
        logits = np.empty((n, num_class), dtype=np.float64)
        for c in range(num_class):
            wc = rng.standard_normal(len(num_cols)) / max(np.sqrt(len(num_cols)), 1.0)
            logits[:, c] = X[:, num_cols] @ wc + (0.4 * sig if c % 2 == 0 else -0.3 * sig)
            if cat_cols:
                eff_c = rng.standard_normal(cat_cards[0]) * 0.4
                logits[:, c] += eff_c[X[:, cat_cols[0]].astype(int)]
        logits += 0.35 * rng.standard_normal(logits.shape)
        y = np.argmax(logits, axis=1).astype(np.float64)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    if nan_frac > 0.0:
        nmask = rng.random(X.shape) < nan_frac
        X[nmask] = np.nan

    k = int(n * 0.8)
    X_tr = np.ascontiguousarray(X[:k], dtype=dtype)
    y_tr = np.ascontiguousarray(y[:k], dtype=np.float32)
    X_te = np.ascontiguousarray(X[k:], dtype=dtype)
    y_te = np.ascontiguousarray(y[k:], dtype=np.float32)
    return X_tr, y_tr, X_te, y_te


@dataclass
class CaseSpec:
    name: str
    objective: str = "regression"
    num_class: int = 1
    rounds: int = 25
    n: int = 4000
    m: int = 16
    nan_frac: float = 0.0
    zero_frac: float = 0.0
    cat_cols: List[int] = field(default_factory=list)
    cat_cards: List[int] = field(default_factory=list)
    extra_params: Dict[str, Any] = field(default_factory=dict)
    quant_mode: str = "none"
    metric_tol: float = 0.025
    seed: int = 123


PARITY_CASES: List[CaseSpec] = [
    # Objectives
    CaseSpec("obj_regression", objective="regression", rounds=30, nan_frac=0.05),
    CaseSpec("obj_binary", objective="binary", rounds=30, nan_frac=0.05),
    CaseSpec("obj_multiclass", objective="multiclass", num_class=5, rounds=20, nan_frac=0.03),
    CaseSpec(
        "obj_rf",
        objective="binary",
        rounds=20,
        extra_params={
            "boosting": "rf",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "feature_fraction": 0.7,
        },
        metric_tol=0.04,
    ),
    # Edge cases & regularization / sampling params
    CaseSpec("edge_nan_heavy", objective="regression", rounds=25, nan_frac=0.20),
    CaseSpec(
        "edge_zero_as_missing",
        objective="binary",
        rounds=25,
        zero_frac=0.45,
        extra_params={"zero_as_missing": True},
    ),
    CaseSpec(
        "edge_categorical",
        objective="binary",
        rounds=25,
        m=15,
        nan_frac=0.04,
        cat_cols=[0, 5, 12],
        cat_cards=[8, 35, 90],
        extra_params={"max_cat_threshold": 32},
    ),
    CaseSpec(
        "edge_feature_fraction_03",
        objective="regression",
        rounds=30,
        m=30,
        extra_params={"feature_fraction": 0.3},
        metric_tol=0.035,
    ),
    CaseSpec(
        "edge_bagging",
        objective="binary",
        rounds=25,
        extra_params={"bagging_fraction": 0.7, "bagging_freq": 1},
        metric_tol=0.035,
    ),
    CaseSpec(
        "edge_reg_l1_l2_min_leaf_path_smooth",
        objective="regression",
        rounds=30,
        extra_params={
            "lambda_l1": 1.0,
            "lambda_l2": 2.0,
            "min_data_in_leaf": 50,
            "path_smooth": 1.0,
        },
    ),
    CaseSpec(
        "edge_depth_unbounded",
        objective="binary",
        rounds=25,
        extra_params={"max_depth": -1, "num_leaves": 31},
    ),
    CaseSpec(
        "edge_depth_6",
        objective="binary",
        rounds=25,
        extra_params={"max_depth": 6, "num_leaves": 63},
    ),
    # Quant modes on Metal vs CPU full-precision reference
    CaseSpec("quant_none", objective="binary", rounds=25, nan_frac=0.03, quant_mode="none", metric_tol=0.02),
    CaseSpec(
        "quant_fixedpoint",
        objective="binary",
        rounds=25,
        nan_frac=0.03,
        quant_mode="fixedpoint",
        metric_tol=0.025,
    ),
    CaseSpec(
        "quant_fixedpoint_multiclass",
        objective="multiclass",
        num_class=6,
        rounds=20,
        nan_frac=0.03,
        quant_mode="fixedpoint",
        extra_params={"bagging_fraction": 0.7, "bagging_freq": 1},
        metric_tol=0.035,
    ),
    CaseSpec(
        "quant_stochastic",
        objective="binary",
        rounds=25,
        nan_frac=0.03,
        quant_mode="stochastic",
        metric_tol=0.05,
    ),
]


def _train_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    case: CaseSpec,
    device: str,
) -> lgb.Booster:
    params: Dict[str, Any] = {
        "objective": case.objective,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "max_bin": 255,
        "device_type": device,
        "num_threads": 4,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
    }
    if case.objective == "multiclass":
        params["num_class"] = case.num_class
    params.update(case.extra_params)

    if device == "cpu":
        # CPU reference is always full-precision deterministic.
        params["quant_mode"] = "none"
        params["deterministic"] = True
    else:
        params["quant_mode"] = case.quant_mode
        if case.quant_mode == "none":
            params["deterministic"] = True

    cat_feat: Any = case.cat_cols if case.cat_cols else "auto"
    ds = lgb.Dataset(X_tr, label=y_tr, params=params, categorical_feature=cat_feat)
    ds.construct()
    return lgb.train(params, ds, num_boost_round=case.rounds)


def _assert_valid_model(bst: lgb.Booster, case: CaseSpec, preds: np.ndarray) -> None:
    per_iter = case.num_class if case.objective == "multiclass" else 1
    expected_max = case.rounds * per_iter
    n_trees = bst.num_trees()
    assert 0 < n_trees <= expected_max, f"{case.name}: unexpected tree count {n_trees} (max {expected_max})"
    assert n_trees % per_iter == 0, f"{case.name}: partial iteration {n_trees} not divisible by {per_iter}"
    assert np.all(np.isfinite(preds)), f"{case.name}: non-finite predictions"
    assert float(np.std(preds)) > 0.0, f"{case.name}: constant predictions"


def run_parity_case(case: CaseSpec, cpu_only: bool = False) -> str:
    X_tr, y_tr, X_te, y_te = _make_synthetic_data(
        n=case.n,
        m=case.m,
        objective=case.objective,
        num_class=case.num_class,
        nan_frac=case.nan_frac,
        zero_frac=case.zero_frac,
        cat_cols=case.cat_cols,
        cat_cards=case.cat_cards,
        seed=case.seed,
    )

    bst_cpu = _train_model(X_tr, y_tr, case, device="cpu")
    pred_cpu = bst_cpu.predict(X_te, device="cpu")
    assert isinstance(pred_cpu, np.ndarray)
    _assert_valid_model(bst_cpu, case, pred_cpu)
    mname, val_cpu = _eval_metric(case.objective, y_te, pred_cpu)

    # Sanity check CPU model actually learned signal
    if case.objective == "binary":
        assert val_cpu > 0.65, f"{case.name}: weak CPU AUC={val_cpu:.4f}"
    elif case.objective == "regression":
        assert val_cpu < float(np.std(y_te)), f"{case.name}: CPU RMSE={val_cpu:.4f} >= std(y)"

    if cpu_only:
        return f"cpu {mname}={val_cpu:.5f} trees={bst_cpu.num_trees()}"

    bst_metal = _train_model(X_tr, y_tr, case, device="metal")
    pred_metal_on_cpu = bst_metal.predict(X_te, device="cpu")
    assert isinstance(pred_metal_on_cpu, np.ndarray)
    _assert_valid_model(bst_metal, case, pred_metal_on_cpu)
    _, val_metal = _eval_metric(case.objective, y_te, pred_metal_on_cpu)

    if case.objective == "binary":
        gap = abs(val_metal - val_cpu)
    else:
        gap = abs(val_metal - val_cpu) / max(abs(val_cpu), 1e-6)

    assert gap <= case.metric_tol, (
        f"{case.name} ({case.quant_mode}): {mname} metal={val_metal:.5f} vs cpu={val_cpu:.5f} "
        f"(gap={gap:.5f} > tol={case.metric_tol})"
    )
    return f"cpu {mname}={val_cpu:.5f}, metal {mname}={val_metal:.5f}, gap={gap:.5f}"


def run_determinism_check(cpu_only: bool = False) -> str:
    X_tr, y_tr, _, _ = _make_synthetic_data(
        n=3000, m=15, objective="binary", nan_frac=0.05, cat_cols=[0], cat_cards=[24], seed=777
    )
    if cpu_only:
        c = CaseSpec("det_cpu", objective="binary", rounds=20, cat_cols=[0], cat_cards=[24], quant_mode="none")
        b1 = _train_model(X_tr, y_tr, c, device="cpu")
        b2 = _train_model(X_tr, y_tr, c, device="cpu")
        m1, m2 = _tree_md5(b1.model_to_string()), _tree_md5(b2.model_to_string())
        assert m1 == m2, f"CPU determinism failed: {m1} != {m2}"
        return f"cpu deterministic md5={m1[:12]}"

    md5s = []
    for qm in ("fixedpoint", "stochastic", "none"):
        c = CaseSpec(f"det_metal_{qm}", objective="binary", rounds=20, cat_cols=[0], cat_cards=[24], quant_mode=qm)
        b1 = _train_model(X_tr, y_tr, c, device="metal")
        b2 = _train_model(X_tr, y_tr, c, device="metal")
        m1, m2 = _tree_md5(b1.model_to_string()), _tree_md5(b2.model_to_string())
        assert m1 == m2, f"Metal determinism failed for quant_mode={qm}: {m1} != {m2}"
        md5s.append(f"{qm}:{m1[:10]}")
    return ", ".join(md5s)


def run_serialization_interop(cpu_only: bool = False) -> str:
    device = "cpu" if cpu_only else "metal"
    cases = [
        CaseSpec("serial_reg", objective="regression", rounds=15, nan_frac=0.05),
        CaseSpec("serial_bin_cat", objective="binary", rounds=15, nan_frac=0.05, cat_cols=[0, 3], cat_cards=[12, 40]),
        CaseSpec("serial_mc", objective="multiclass", num_class=4, rounds=10, nan_frac=0.03),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for c in cases:
            X_tr, y_tr, X_te, _ = _make_synthetic_data(
                n=2000,
                m=12,
                objective=c.objective,
                num_class=c.num_class,
                nan_frac=c.nan_frac,
                cat_cols=c.cat_cols,
                cat_cards=c.cat_cards,
                seed=901,
            )
            bst = _train_model(X_tr, y_tr, c, device=device)
            ref_pred = bst.predict(X_te, device="cpu")
            ref_raw = bst.predict(X_te, raw_score=True, device="cpu")

            txt_path = os.path.join(tmpdir, f"{c.name}.txt")
            falb_path = os.path.join(tmpdir, f"{c.name}.falb")
            bst.save_model(txt_path, format="txt")
            bst.save_model(falb_path, format="falb")

            b_txt = lgb.Booster(model_file=txt_path)
            b_falb = lgb.Booster(model_file=falb_path)
            b_bin = lgb.Booster(model_bin=bst.model_to_binary())

            for tag, loaded in (("txt", b_txt), ("falb", b_falb), ("bin_mem", b_bin)):
                p = loaded.predict(X_te, device="cpu")
                pr = loaded.predict(X_te, raw_score=True, device="cpu")
                assert np.array_equal(ref_pred, p), f"{c.name} {tag}: reloaded CPU normal pred mismatch"
                assert np.array_equal(ref_raw, pr), f"{c.name} {tag}: reloaded CPU raw pred mismatch"
    return f"verified txt + falb + in-mem binary round-trip on {device}"


def run_prediction_parity(cpu_only: bool = False) -> str:
    target_device = "cpu" if cpu_only else "metal"
    specs = [
        ("reg_cat_nan", "regression", 1, [0, 4], [10, 45]),
        ("bin_cat_nan", "binary", 1, [0, 4], [10, 45]),
        ("mc4_cat_nan", "multiclass", 4, [0, 4], [10, 45]),
    ]
    checked = 0
    for tag, obj, n_cls, cats, cards in specs:
        X_tr, y_tr, X_te_f32, _ = _make_synthetic_data(
            n=2500,
            m=14,
            objective=obj,
            num_class=n_cls,
            nan_frac=0.08,
            cat_cols=cats,
            cat_cards=cards,
            dtype=np.float32,
            seed=555 + n_cls,
        )
        _, _, X_te_f64, _ = _make_synthetic_data(
            n=2500,
            m=14,
            objective=obj,
            num_class=n_cls,
            nan_frac=0.08,
            cat_cols=cats,
            cat_cards=cards,
            dtype=np.float64,
            seed=555 + n_cls,
        )
        case = CaseSpec(tag, objective=obj, num_class=n_cls, rounds=15, cat_cols=cats, cat_cards=cards)
        bst = _train_model(X_tr, y_tr, case, device="cpu")

        for dtype_name, X_in in (("f32", X_te_f32), ("f64", X_te_f64)):
            # Normal & raw_score
            for raw in (False, True):
                p_cpu = bst.predict(X_in, raw_score=raw, device="cpu")
                p_dev = bst.predict(X_in, raw_score=raw, device=target_device)
                assert isinstance(p_cpu, np.ndarray)
                assert isinstance(p_dev, np.ndarray)
                tol = 1e-5 if dtype_name == "f32" else 1e-4
                assert np.allclose(p_cpu, p_dev, rtol=tol, atol=tol), (
                    f"{tag}/{dtype_name}/raw={raw}: max diff {np.max(np.abs(p_cpu - p_dev))}"
                )
                checked += 1

            # pred_leaf
            leaf_cpu = bst.predict(X_in, pred_leaf=True, device="cpu")
            leaf_dev = bst.predict(X_in, pred_leaf=True, device=target_device)
            assert isinstance(leaf_cpu, np.ndarray)
            assert isinstance(leaf_dev, np.ndarray)
            if dtype_name == "f32":
                assert np.array_equal(leaf_cpu, leaf_dev), f"{tag}/f32 pred_leaf mismatch"
            else:
                match_rate = float(np.mean(leaf_cpu == leaf_dev))
                assert match_rate >= 0.999, f"{tag}/f64 pred_leaf match rate {match_rate:.5f} < 0.999"
            checked += 1

            # Iteration slices
            for start_it, num_it in ((0, 5), (3, 7)):
                s_cpu = bst.predict(X_in, start_iteration=start_it, num_iteration=num_it, raw_score=True, device="cpu")
                s_dev = bst.predict(
                    X_in, start_iteration=start_it, num_iteration=num_it, raw_score=True, device=target_device
                )
                assert isinstance(s_cpu, np.ndarray)
                assert isinstance(s_dev, np.ndarray)
                tol = 1e-5 if dtype_name == "f32" else 1e-4
                assert np.allclose(s_cpu, s_dev, rtol=tol, atol=tol), (
                    f"{tag}/{dtype_name}/slice({start_it},{num_it}) mismatch"
                )
                sl_cpu = bst.predict(X_in, start_iteration=start_it, num_iteration=num_it, pred_leaf=True, device="cpu")
                sl_dev = bst.predict(
                    X_in, start_iteration=start_it, num_iteration=num_it, pred_leaf=True, device=target_device
                )
                assert isinstance(sl_cpu, np.ndarray)
                assert isinstance(sl_dev, np.ndarray)
                if dtype_name == "f32":
                    assert np.array_equal(sl_cpu, sl_dev), f"{tag}/f32 slice pred_leaf mismatch"
                checked += 1

            # Deterministic flag check on Metal
            if not cpu_only:
                d_cpu = bst.predict(X_in, raw_score=True, device="cpu")
                d_dev = bst.predict(X_in, raw_score=True, device="metal", deterministic=True)
                assert isinstance(d_cpu, np.ndarray)
                assert isinstance(d_dev, np.ndarray)
                if dtype_name == "f32":
                    assert np.array_equal(d_cpu, d_dev), f"{tag}/f32/deterministic=True mismatch"
                else:
                    assert np.allclose(d_cpu, d_dev, rtol=1e-4, atol=1e-4), f"{tag}/f64/deterministic=True mismatch"
                checked += 1

    return f"checked {checked} prediction parity assertions ({target_device} vs cpu)"


def run_fixedpoint_error_feedback_check(cpu_only: bool = False) -> str:
    """Verify fixedpoint sigma-delta error feedback under skewed sample weights + init_score + bagging."""
    n = 6000
    m = 20
    rng = np.random.default_rng(2026)
    X = rng.standard_normal((n, m)).astype(np.float32)
    init = (0.8 * rng.standard_normal(n)).astype(np.float64)
    true_delta = 0.65 * X[:, 0] - 0.55 * X[:, 1] + 0.4 * X[:, 2] * X[:, 3] - 0.35 * np.maximum(X[:, 4], 0.0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(init + true_delta, -20.0, 20.0)))
    y = (rng.random(n) < probs).astype(np.float32)

    # Skewed weights (10% rows at 8.0, 90% at 1.0): plain round-to-nearest truncates small
    # gradients/hessians on weight-1 rows to zero; sigma-delta error feedback stays unbiased.
    w = np.where(rng.random(n) < 0.10, 8.0, 1.0).astype(np.float32)
    k = int(n * 0.8)
    X_tr, y_tr, w_tr, init_tr = X[:k], y[:k], w[:k], init[:k]
    X_te, y_te, init_te = X[k:], y[k:], init[k:]

    base_params: Dict[str, Any] = {
        "objective": "binary",
        "metric": "None",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 32,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "lambda_l2": 5.0,
        "boost_from_average": False,
        "num_threads": 4,
        "seed": 42,
        "deterministic": True,
        "verbose": -1,
    }

    def _fit_ll(device: str, qm: str) -> Tuple[float, str]:
        p = {**base_params, "device_type": device, "quant_mode": qm}
        ds = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, init_score=init_tr, params=p)
        ds.construct()
        bst = lgb.train(p, ds, num_boost_round=80)
        raw = bst.predict(X_te, raw_score=True, device="cpu")
        assert isinstance(raw, np.ndarray)
        prob = np.clip(1.0 / (1.0 + np.exp(-np.clip(init_te + raw, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
        logloss = float(-np.mean(y_te * np.log(prob) + (1.0 - y_te) * np.log(1.0 - prob)))
        return logloss, _tree_md5(bst.model_to_string())

    ll_cpu, _ = _fit_ll("cpu", "none")
    if cpu_only:
        return f"cpu weighted logloss={ll_cpu:.5f}"

    ll_metal_fp, md5_1 = _fit_ll("metal", "fixedpoint")
    _, md5_2 = _fit_ll("metal", "fixedpoint")
    assert md5_1 == md5_2, f"Metal fixedpoint weighted determinism failed: {md5_1} != {md5_2}"
    gap = ll_metal_fp - ll_cpu
    assert abs(gap) <= 0.012, (
        f"Metal fixedpoint weighted logloss={ll_metal_fp:.5f} vs cpu={ll_cpu:.5f} (gap={gap:+.5f} > 0.012)"
    )

    # Exercise reset_parameter on an active fixedpoint Booster on Metal.
    p_init = {**base_params, "device_type": "metal", "quant_mode": "fixedpoint"}
    ds_r = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, init_score=init_tr, params=p_init)
    ds_r.construct()
    bst_r = lgb.Booster(params=p_init, train_set=ds_r)
    for lr in (0.05, 0.03):
        bst_r.reset_parameter({"learning_rate": lr})
        for _ in range(5):
            bst_r.update()
    pred_r = bst_r.predict(X_te, raw_score=True, device="cpu")
    assert isinstance(pred_r, np.ndarray)
    assert np.all(np.isfinite(pred_r))
    return f"cpu ll={ll_cpu:.5f}, metal fp ll={ll_metal_fp:.5f} (gap={gap:+.5f}), md5={md5_1[:10]}"


# ---------------------------------------------------------------------------
# Pytest entrypoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", PARITY_CASES, ids=lambda c: c.name)
def test_metal_training_parity(case: CaseSpec) -> None:
    run_parity_case(case, cpu_only=_is_cpu_only())


def test_metal_determinism() -> None:
    run_determinism_check(cpu_only=_is_cpu_only())


def test_metal_serialization_interop() -> None:
    run_serialization_interop(cpu_only=_is_cpu_only())


def test_metal_prediction_parity() -> None:
    run_prediction_parity(cpu_only=_is_cpu_only())


def test_metal_fixedpoint_error_feedback() -> None:
    run_fixedpoint_error_feedback_check(cpu_only=_is_cpu_only())


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Falcata Metal vs CPU correctness gate")
    ap.add_argument(
        "--cpu-only",
        action="store_true",
        help="Verify the gate harness using CPU-only execution (before Metal backend exists)",
    )
    ap.add_argument("--filter", default="*", help="fnmatch pattern to select test cases")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    cpu_only = args.cpu_only or _is_cpu_only()
    mode_label = "CPU-ONLY" if cpu_only else "METAL vs CPU"
    print(f"=== Falcata Metal Correctness Gate ({mode_label}) ===")

    tests: List[Tuple[str, Any]] = []
    for case in PARITY_CASES:
        tests.append((f"parity/{case.name}", lambda c=case: run_parity_case(c, cpu_only=cpu_only)))
    tests.append(("determinism", lambda: run_determinism_check(cpu_only=cpu_only)))
    tests.append(("serialization_interop", lambda: run_serialization_interop(cpu_only=cpu_only)))
    tests.append(("prediction_parity", lambda: run_prediction_parity(cpu_only=cpu_only)))
    tests.append(("fixedpoint_error_feedback", lambda: run_fixedpoint_error_feedback_check(cpu_only=cpu_only)))

    passed = 0
    failed = 0
    for name, fn in tests:
        if not fnmatch.fnmatch(name, args.filter):
            continue
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {name:<42} {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name:<42} {exc}")
            if args.verbose:
                import traceback

                traceback.print_exc()

    print(f"=== Summary: {passed} passed, {failed} failed ({mode_label}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

import os

import numpy as np
import pytest

import falcata as flc

skip_unless_cuda = pytest.mark.skipif(
    os.getenv("TASK", "").lower() != "cuda",
    reason="CUDA tests require TASK=cuda",
)


def _make_biased_binary(n: int = 2000, n_groups: int = 2, seed: int = 42):
    """Generate a synthetic binary task where group membership correlates with score bias and base rate."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 10)).astype(np.float32)
    s = rng.integers(0, n_groups, size=n, dtype=np.int32)
    group_shift = (s.astype(np.float64) - 0.5 * (n_groups - 1)) * 1.4
    X[:, 0] = (X[:, 0] + group_shift * 0.9).astype(np.float32)
    X[:, 1] = (s.astype(np.float32) + rng.normal(0.0, 0.25, size=n)).astype(np.float32)
    logits = 1.1 * X[:, 2] - 0.9 * X[:, 3] + 0.7 * X[:, 4] + 0.85 * group_shift
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.float32)
    return X, y, s


def _compute_fairness_metrics_numpy(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray,
    threshold: float = 0.5,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    y = (y_true > 0).astype(np.int32)
    pred = (probs >= threshold).astype(np.float64)
    w = np.ones_like(pred, dtype=np.float64) if weights is None else weights.astype(np.float64)
    uniq = np.unique(groups)
    fprs, fnrs, pprs = [], [], []
    for g in uniq:
        m = groups == g
        m_neg = m & (y == 0)
        m_pos = m & (y == 1)
        wn = float(w[m_neg].sum())
        wp = float(w[m_pos].sum())
        wa = float(w[m].sum())
        if wn > 0.0:
            fprs.append(float((w[m_neg] * pred[m_neg]).sum() / wn))
        if wp > 0.0:
            fnrs.append(float((w[m_pos] * (1.0 - pred[m_pos])).sum() / wp))
        if wa > 0.0:
            pprs.append(float((w[m] * pred[m]).sum() / wa))
    fpr_diff = (max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    fnr_diff = (max(fnrs) - min(fnrs)) if len(fnrs) >= 2 else 0.0
    dp_diff = (max(pprs) - min(pprs)) if len(pprs) >= 2 else 0.0
    return {
        "fpr_diff": fpr_diff,
        "fnr_diff": fnr_diff,
        "equalized_odds_diff": max(fpr_diff, fnr_diff),
        "demographic_parity_diff": dp_diff,
    }


def _binary_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = (y_true > 0).astype(np.int32)
    order = np.argsort(probs, kind="mergesort")
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_dataset_constraint_group_lifecycle_and_binary_roundtrip(tmp_path, device):
    X, y, _ = _make_biased_binary(n=120, n_groups=3, seed=11)
    raw_groups = np.array([30, 10, 20] * 40, dtype=np.int32)
    d = flc.Dataset(X, label=y, constraint_group=raw_groups, params={"device_type": device}, free_raw_data=False)
    np.testing.assert_array_equal(d.get_constraint_group(), raw_groups)
    d.construct()
    remapped = d.get_constraint_group()
    assert remapped is not None
    expected = np.array([2, 0, 1] * 40, dtype=np.int32)
    np.testing.assert_array_equal(remapped, expected)

    # Subset preserves and remaps only groups present in subset, and survives .bin roundtrip
    sub_idx = [i for i in range(120) if expected[i] in (0, 2)]
    d_sub = d.subset(sub_idx).construct()
    sub_cg = d_sub.get_constraint_group()
    assert sub_cg is not None
    assert set(sub_cg.tolist()) == {0, 1}

    # Binary .bin save & reload preserves constraint_group
    bin_path = tmp_path / f"fair_{device}.bin"
    d.save_binary(str(bin_path))
    d_reloaded = flc.Dataset(str(bin_path), params={"device_type": device}).construct()
    np.testing.assert_array_equal(d_reloaded.get_constraint_group(), expected)

    # Clearing constraint_group BEFORE construct() on a .bin-backed Dataset is honored
    d_bin_cleared = flc.Dataset(str(bin_path), params={"device_type": device})
    d_bin_cleared.set_constraint_group(None)
    d_bin_cleared.construct()
    assert d_bin_cleared.get_constraint_group() is None

    # Clear after construct
    d.set_constraint_group(None)
    assert d.get_constraint_group() is None

    # Validation errors on bad inputs (both set_constraint_group and generic set_field)
    for bad_arr, pattern in (
        (np.array([0.5, 1.5], dtype=np.float32), "integer dtype"),
        (np.zeros((4, 2), dtype=np.int32), "1-D"),
        (np.array([0, 2**32], dtype=np.int64), "int32"),
    ):
        with pytest.raises(ValueError, match=pattern):
            d.set_constraint_group(bad_arr)
        with pytest.raises(ValueError, match=pattern):
            d.set_field("constraint_group", bad_arr)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_fairgbm_zero_lr_matches_binary_logloss(device):
    X, y, s = _make_biased_binary(n=600, n_groups=2, seed=7)
    base = {
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbosity": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"
        base["cuda_plan"] = "auto,nonquant_deterministic:on"

    d_bin = flc.Dataset(X, label=y, params={"device_type": device})
    d_fair = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": device})

    bst_bin = flc.train({**base, "objective": "binary"}, d_bin, num_boost_round=15)
    bst_fair = flc.train({**base, "objective": "fairgbm", "fairness_multiplier_lr": 0.0}, d_fair, num_boost_round=15)
    np.testing.assert_allclose(bst_fair.predict(X), bst_bin.predict(X), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize("weighted", [False, True])
def test_fairness_metrics_match_numpy_oracle(device, weighted):
    """Unconditional CPU (and CUDA when TASK=cuda) verification of all 4 fairness metrics against NumPy."""
    X, y, s = _make_biased_binary(n=500, n_groups=4, seed=31)
    rng = np.random.default_rng(77)
    w = rng.uniform(0.5, 2.5, size=len(y)).astype(np.float32) if weighted else None

    params = {
        "objective": "binary",
        "device_type": device,
        "sigmoid": 1.3,
        "fairness_threshold": 0.42,
        "metric": ["binary_logloss", "fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 11,
        "verbosity": -1,
    }
    d = flc.Dataset(X, label=y, weight=w, constraint_group=s, params={"device_type": device})
    evals: dict = {}
    bst = flc.train(params, d, num_boost_round=10, valid_sets=[d], callbacks=[flc.record_evaluation(evals)])
    probs = bst.predict(X)
    ref = _compute_fairness_metrics_numpy(y, probs, s, threshold=0.42, weights=w)
    for m_name, ref_val in ref.items():
        np.testing.assert_allclose(evals["training"][m_name][-1], ref_val, rtol=1e-10, atol=1e-10)


@skip_unless_cuda
@pytest.mark.parametrize("constraint", ["equalized_odds", "fpr_parity", "fnr_parity", "demographic_parity"])
@pytest.mark.parametrize("weighted", [False, True])
def test_fairgbm_cpu_cuda_soft_parity(constraint, weighted):
    X, y, s = _make_biased_binary(n=500, n_groups=3, seed=19)
    rng = np.random.default_rng(101)
    w = rng.uniform(0.5, 2.5, size=len(y)).astype(np.float32) if weighted else None

    common = {
        "objective": "fairgbm",
        "fairness_constraint": constraint,
        "fairness_dual_mode": "soft",
        "fairness_multiplier_lr": 0.35,
        "fairness_threshold": 0.45,
        "fairness_slack": 0.01,
        "metric": ["binary_logloss", "fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff"],
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 13,
        "verbosity": -1,
    }
    d_cpu = flc.Dataset(X, label=y, weight=w, constraint_group=s, params={"device_type": "cpu"})
    d_gpu = flc.Dataset(X, label=y, weight=w, constraint_group=s, params={"device_type": "cuda"})

    eval_cpu: dict = {}
    eval_gpu: dict = {}
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        d_cpu,
        num_boost_round=12,
        valid_sets=[d_cpu],
        callbacks=[flc.record_evaluation(eval_cpu)],
    )
    bst_gpu = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
        d_gpu,
        num_boost_round=12,
        valid_sets=[d_gpu],
        callbacks=[flc.record_evaluation(eval_gpu)],
    )
    np.testing.assert_allclose(bst_gpu.predict(X), bst_cpu.predict(X), rtol=1e-6, atol=1e-6)
    for m_name in ("fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff"):
        np.testing.assert_allclose(
            eval_gpu["training"][m_name][-1], eval_cpu["training"][m_name][-1], rtol=1e-9, atol=1e-9
        )


def test_fairgbm_three_group_slack_exact_midpoint_and_round0_order():
    """Verify exact 3-group max-min slack boundary and Algorithm-1 round-0 lambda=0 ordering."""
    n_per = 100
    n = 3 * n_per
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)
    s = np.repeat(np.array([0, 1, 2], dtype=np.int32), n_per)
    y = np.zeros(n, dtype=np.float32)
    y[0::5] = 1.0  # 20 positives, 80 negatives per group

    def _run_with_group_fprs(target_fprs: list[float], slack: float, lr_mul: float, rounds: int):
        init_score = np.full(n, -2.0, dtype=np.float64)
        for g, rate in enumerate(target_fprs):
            neg_idx = np.where((s == g) & (y == 0))[0]
            k = int(round(rate * len(neg_idx)))
            init_score[neg_idx[:k]] = 2.0
        d = flc.Dataset(X, label=y, init_score=init_score, constraint_group=s, params={"device_type": "cpu"})
        params = {
            "objective": "fairgbm",
            "fairness_constraint": "fpr_parity",
            "fairness_dual_mode": "hard",
            "fairness_multiplier_lr": lr_mul,
            "fairness_threshold": 0.5,
            "fairness_slack": slack,
            "boost_from_average": False,
            "device_type": "cpu",
            "num_leaves": 7,
            "learning_rate": 0.1,
            "seed": 1,
            "verbosity": -1,
        }
        return flc.train(params, d, num_boost_round=rounds).predict(X)

    # Algorithm 1 order: round 1 uses lambda^(0)=0 even with non-constant init_score
    p1_lr0 = _run_with_group_fprs([0.0, 0.25, 0.25], slack=0.10, lr_mul=0.0, rounds=1)
    p1_lr1 = _run_with_group_fprs([0.0, 0.25, 0.25], slack=0.10, lr_mul=1.0, rounds=1)
    np.testing.assert_allclose(p1_lr1, p1_lr0, rtol=1e-12, atol=1e-12)

    # Counterexample 1: [0, 0.15, 0.15] with slack=0.10 -> disparity 0.15 > 0.10 -> round 2 MUST activate
    p2_ce1_lr0 = _run_with_group_fprs([0.0, 0.15, 0.15], slack=0.10, lr_mul=0.0, rounds=2)
    p2_ce1_lr1 = _run_with_group_fprs([0.0, 0.15, 0.15], slack=0.10, lr_mul=1.0, rounds=2)
    assert float(np.max(np.abs(p2_ce1_lr1 - p2_ce1_lr0))) > 1e-4

    # Counterexample 2: [0, 0, 0.0875] with slack=0.10 -> disparity 0.0875 < 0.10 -> round 2 MUST stay inactive
    p2_ce2_lr0 = _run_with_group_fprs([0.0, 0.0, 0.0875], slack=0.10, lr_mul=0.0, rounds=2)
    p2_ce2_lr1 = _run_with_group_fprs([0.0, 0.0, 0.0875], slack=0.10, lr_mul=1.0, rounds=2)
    np.testing.assert_allclose(p2_ce2_lr1, p2_ce2_lr0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
@pytest.mark.parametrize(
    ("constraint", "metric_key"),
    [
        ("equalized_odds", "equalized_odds_diff"),
        ("fpr_parity", "fpr_diff"),
        ("fnr_parity", "fnr_diff"),
        ("demographic_parity", "demographic_parity_diff"),
    ],
)
def test_fairgbm_reduces_group_disparity(device, constraint, metric_key):
    X, y, s = _make_biased_binary(n=3000, n_groups=2, seed=23)
    X_tr, y_tr, s_tr = X[:2100], y[:2100], s[:2100]
    X_va, y_va, s_va = X[2100:], y[2100:], s[2100:]

    base = {
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "seed": 42,
        "verbosity": -1,
    }
    d_tr_bin = flc.Dataset(X_tr, label=y_tr, constraint_group=s_tr, params={"device_type": device})
    bst_bin = flc.train({**base, "objective": "binary"}, d_tr_bin, num_boost_round=80)
    p_bin = bst_bin.predict(X_va)
    m_bin = _compute_fairness_metrics_numpy(y_va, p_bin, s_va, threshold=0.5)
    auc_bin = _binary_auc(y_va, p_bin)

    d_tr_fair = flc.Dataset(X_tr, label=y_tr, constraint_group=s_tr, params={"device_type": device})
    bst_fair = flc.train(
        {
            **base,
            "objective": "fairgbm",
            "fairness_constraint": constraint,
            "fairness_multiplier_lr": 0.5,
            "fairness_threshold": 0.5,
        },
        d_tr_fair,
        num_boost_round=80,
    )
    p_fair = bst_fair.predict(X_va)
    m_fair = _compute_fairness_metrics_numpy(y_va, p_fair, s_va, threshold=0.5)
    auc_fair = _binary_auc(y_va, p_fair)

    assert m_bin[metric_key] > 0.10
    assert m_fair[metric_key] < 0.65 * m_bin[metric_key], (
        f"{device} {constraint}: expected {metric_key} to drop significantly "
        f"(baseline={m_bin[metric_key]:.4f}, fairgbm={m_fair[metric_key]:.4f})"
    )
    assert auc_fair > auc_bin - 0.12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=skip_unless_cuda)])
def test_fairgbm_lifecycle_rollback_reset_rejected_iter_and_refit(device):
    X, y, s = _make_biased_binary(n=500, n_groups=2, seed=55)
    params = {
        "objective": "fairgbm",
        "fairness_constraint": "equalized_odds",
        "fairness_multiplier_lr": 0.4,
        "fairness_threshold": 0.5,
        "metric": ["binary_logloss", "fpr_diff", "demographic_parity_diff"],
        "device_type": device,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 9,
        "verbosity": -1,
    }
    if device == "cuda":
        params["quant_mode"] = "none"
        params["cuda_plan"] = "auto,nonquant_deterministic:on"

    # 1. Exact rollback_one_iter restores historical dual multipliers
    d1 = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": device}).construct()
    bst_rb = flc.Booster(params, d1)
    for _ in range(7):
        bst_rb.update()
    bst_rb.rollback_one_iter()
    bst_rb.update()

    d2 = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": device}).construct()
    bst_ref = flc.Booster(params, d2)
    for _ in range(7):
        bst_ref.update()
    np.testing.assert_allclose(bst_rb.predict(X), bst_ref.predict(X), rtol=1e-10, atol=1e-10)

    # 2. Rejected no-split iteration does NOT mutate dual multipliers
    d3 = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": device}).construct()
    bst_rej = flc.Booster(params, d3)
    for _ in range(5):
        bst_rej.update()
    bst_rej.reset_parameter({"min_gain_to_split": 1e9})
    assert bst_rej.update() is True  # empty tree rejected
    assert bst_rej.current_iteration() == 5
    bst_rej.reset_parameter({"min_gain_to_split": 0.0})
    for _ in range(2):
        bst_rej.update()
    np.testing.assert_allclose(bst_rej.predict(X), bst_ref.predict(X), rtol=1e-10, atol=1e-10)

    # 3. Redundant reset_parameter({"sigmoid": 1.0}) and identical set_constraint_group preserve dual state
    d4 = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": device}).construct()
    bst_pres = flc.Booster(params, d4)
    for _ in range(5):
        bst_pres.update()
    bst_pres.reset_parameter({"sigmoid": 1.0})
    d4.set_constraint_group(s)
    for _ in range(2):
        bst_pres.update()
    np.testing.assert_allclose(bst_pres.predict(X), bst_ref.predict(X), rtol=1e-10, atol=1e-10)

    # 4. reset_parameter({"fairness_threshold": 0.9999}) refreshes live fairness metrics immediately
    bst_pres.reset_parameter({"fairness_threshold": 0.9999})
    eval_after = {name: val for _, name, val, _ in bst_pres.eval_train()}
    assert eval_after["fpr_diff"] == 0.0
    assert eval_after["demographic_parity_diff"] == 0.0

    # 5. Model text roundtrip, TreeSHAP, QuickScorer compress, and Booster.refit(constraint_group=...)
    model_str = bst_ref.model_to_string()
    assert "objective=fairgbm" in model_str
    bst_loaded = flc.Booster(model_str=model_str)
    np.testing.assert_allclose(bst_loaded.predict(X), bst_ref.predict(X), rtol=1e-10, atol=1e-10)

    contrib = bst_ref.predict(X[:32], pred_contrib=True, device=device)
    raw = bst_ref.predict(X[:32], raw_score=True, device=device)
    np.testing.assert_allclose(contrib.sum(axis=1), raw, rtol=1e-5, atol=1e-5)

    comp = flc.compress(bst_ref, "quickscorer")
    np.testing.assert_allclose(comp.predict(X[:32]), bst_ref.predict(X[:32]), rtol=1e-5, atol=1e-5)

    bst_refit = bst_ref.refit(X, y, constraint_group=s)
    p_refit = bst_refit.predict(X)
    assert np.all(np.isfinite(p_refit))


def test_fairgbm_many_groups_and_extreme_margins_stability():
    """Verify constant-scale Hessian normalization (G=12, large lr) and cancellation-free extreme margins."""
    X, y, s = _make_biased_binary(n=1200, n_groups=12, seed=88)
    d = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": "cpu"})
    bst = flc.train(
        {
            "objective": "fairgbm",
            "fairness_constraint": "equalized_odds",
            "fairness_multiplier_lr": 25.0,
            "fairness_multiplier_max": 100.0,
            "device_type": "cpu",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "seed": 42,
            "verbosity": -1,
        },
        d,
        num_boost_round=25,
    )
    # Should keep splitting all 25 rounds without Hessian collapse
    assert bst.current_iteration() == 25
    assert np.all(np.isfinite(bst.predict(X)))

    # Extreme margins (+/- 30) remain finite
    init_extreme = np.where(np.arange(len(y)) % 2 == 0, 30.0, -30.0).astype(np.float64)
    d_ext = flc.Dataset(X, label=y, init_score=init_extreme, constraint_group=s, params={"device_type": "cpu"})
    bst_ext = flc.train(
        {
            "objective": "fairgbm",
            "boost_from_average": False,
            "device_type": "cpu",
            "num_leaves": 7,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        d_ext,
        num_boost_round=5,
    )
    assert np.all(np.isfinite(bst_ext.predict(X)))


def test_fairgbm_early_stopping_keep_training_booster_and_row_mult_guard():
    X, y, s = _make_biased_binary(n=900, n_groups=2, seed=64)
    X_tr, y_tr, s_tr = X[:600], y[:600], s[:600]
    X_va, y_va, s_va = X[600:], y[600:], s[600:]
    d_tr = flc.Dataset(X_tr, label=y_tr, constraint_group=s_tr)
    d_va = flc.Dataset(X_va, label=y_va, reference=d_tr, constraint_group=s_va)

    evals: dict = {}
    bst_es = flc.train(
        {
            "objective": "fairgbm",
            "fairness_multiplier_lr": 0.4,
            "metric": "binary_logloss",
            "device_type": "cpu",
            "num_leaves": 31,
            "learning_rate": 0.3,
            "seed": 5,
            "verbosity": -1,
        },
        d_tr,
        num_boost_round=60,
        valid_sets=[d_va],
        keep_training_booster=True,
        callbacks=[flc.early_stopping(4, verbose=False), flc.record_evaluation(evals)],
    )
    assert bst_es.best_iteration > 0
    assert bst_es.current_iteration() == bst_es.best_iteration

    # row_mult must be rejected for objective="fairgbm" (no excluded-row leakage)
    mask = np.ones(len(y_tr), dtype=np.uint8)
    mask[:100] = 0
    with pytest.raises(flc.basic.FalcataError, match="row_mult"):
        flc.train(
            {"objective": "fairgbm", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X_tr, label=y_tr, constraint_group=s_tr),
            num_boost_round=3,
            row_mult=mask,
        )


@skip_unless_cuda
def test_fairgbm_cuda_quantized_and_oblivious():
    X, y, s = _make_biased_binary(n=1200, n_groups=2, seed=77)
    for extra in (
        {"quant_mode": "stochastic"},
        {"quant_mode": "fixedpoint"},
        {"tree_growth": "oblivious", "max_depth": 5},
    ):
        d = flc.Dataset(X, label=y, constraint_group=s, params={"device_type": "cuda"})
        bst = flc.train(
            {
                "objective": "fairgbm",
                "fairness_constraint": "equalized_odds",
                "fairness_multiplier_lr": 0.3,
                "device_type": "cuda",
                "learning_rate": 0.1,
                "seed": 42,
                "verbosity": -1,
                **extra,
            },
            d,
            num_boost_round=25,
        )
        p = bst.predict(X)
        assert np.all(np.isfinite(p))
        assert p.min() >= 0.0
        assert p.max() <= 1.0


@pytest.mark.parametrize(
    ("bad", "msg"),
    [
        ({"fairness_constraint": "bogus"}, "fairness_constraint"),
        ({"fairness_dual_mode": "bogus"}, "fairness_dual_mode"),
        ({"fairness_multiplier_lr": -0.1}, "fairness_multiplier_lr"),
        ({"fairness_threshold": 0.0}, "fairness_threshold"),
        ({"fairness_threshold": 1.0}, "fairness_threshold"),
        ({"fairness_slack": -0.05}, "fairness_slack"),
        ({"fairness_multiplier_max": 0.0}, "fairness_multiplier_max"),
        ({"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1}, "boosting=gbdt"),
        ({"boosting": "dart"}, "boosting=gbdt"),
        ({"nesterov": True}, "nesterov"),
        ({"langevin": True}, "langevin"),
        ({"bagging_by_query": True}, "bagging_by_query"),
        ({"trees_per_gradient": 2}, "trees_per_gradient"),
        ({"focal_gamma": 2.0}, "fairgbm"),
        ({"is_unbalance": True}, "fairgbm"),
    ],
)
def test_fairgbm_validation_guards(bad, msg):
    X, y, s = _make_biased_binary(n=100, n_groups=2, seed=3)
    d = flc.Dataset(X, label=y, constraint_group=s)
    with pytest.raises(flc.basic.FalcataError, match=msg):
        flc.train({"objective": "fairgbm", "device_type": "cpu", "verbosity": -1, **bad}, d, 2)


def test_fairgbm_metadata_and_weight_guards():
    X, y, s = _make_biased_binary(n=100, n_groups=2, seed=3)

    # Missing constraint_group
    with pytest.raises(flc.basic.FalcataError, match="constraint_group"):
        flc.train({"objective": "fairgbm", "device_type": "cpu", "verbosity": -1}, flc.Dataset(X, label=y), 2)

    # Single group
    with pytest.raises(flc.basic.FalcataError, match="at least 2"):
        flc.train(
            {"objective": "fairgbm", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y, constraint_group=np.zeros(len(y), dtype=np.int32)),
            2,
        )

    # Negative sample weights rejected by both objective and metric
    bad_w = np.ones(len(y), dtype=np.float32)
    bad_w[0] = -1.0
    with pytest.raises(flc.basic.FalcataError, match="non-negative"):
        flc.train(
            {"objective": "fairgbm", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y, weight=bad_w, constraint_group=s),
            2,
        )
    with pytest.raises(flc.basic.FalcataError, match="non-negative"):
        flc.train(
            {"objective": "binary", "metric": "fpr_diff", "device_type": "cpu", "verbosity": -1},
            flc.Dataset(X, label=y, weight=bad_w, constraint_group=s),
            2,
            valid_sets=[flc.Dataset(X, label=y, weight=bad_w, constraint_group=s)],
        )

    # Multi-output objectives with fairness metric rejected
    y_mc = np.arange(len(y), dtype=np.float32) % 3
    with pytest.raises(flc.basic.FalcataError, match="Multiclass objective|single-output binary"):
        flc.train(
            {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "fpr_diff",
                "device_type": "cpu",
                "verbosity": -1,
            },
            flc.Dataset(X, label=y_mc, constraint_group=s),
            2,
        )
    with pytest.raises(flc.basic.FalcataError, match="only supports|single-output binary"):
        flc.train(
            {
                "objective": "rmse_with_uncertainty",
                "metric": "fpr_diff",
                "device_type": "cpu",
                "verbosity": -1,
            },
            flc.Dataset(X, label=y, constraint_group=s),
            2,
        )

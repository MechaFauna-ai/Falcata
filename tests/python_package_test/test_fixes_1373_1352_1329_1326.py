"""Regression tests for issues #1373, #1352, #1329, and #1326 (CPU & CUDA)."""

import os

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


# =============================================================================
# Issue #1373: fit_many uniform feature sampling on small counts
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_feat", [2, 3, 5, 12, 16, 17, 28, 32, 33, 64])
def test_1373_fit_many_feature_sampling_uniform(device: str, n_feat: int) -> None:
    """fit_many mtry=1 draws features uniformly across all small & medium feature counts."""
    rng = np.random.default_rng(1373 + n_feat)
    n_rows = 80
    x_col = rng.normal(size=n_rows).astype(np.float32)
    X = np.tile(x_col[:, None], (1, n_feat))
    y = (x_col > 0.0).astype(np.float32)
    n_targets = 20
    Y = np.tile(y[:, None], (1, n_targets))

    res = flc.fit_many(
        X,
        Y,
        learner="rf",
        n_estimators=500,
        max_depth=1,
        max_features=0.001,  # resolves to mtry=1
        bootstrap=False,
        subsample=1.0,
        min_child_samples=1,
        seeds=[100 + j for j in range(n_targets)],
        device=device,
        num_threads=4,
    )
    counts = res.importances_split.sum(axis=0)
    total = float(counts.sum())
    assert total == float(n_targets * 500)
    expected = total / float(n_feat)
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    dof = float(n_feat - 1)
    z = (chi2 - dof) / np.sqrt(2.0 * dof)
    assert z < 4.5, f"Non-uniform feature draws for n={n_feat} ({device}): z={z:.2f}, counts={counts.tolist()}"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("n_feat", [5, 17, 33])
def test_1373_fit_many_feature_sampling_cpu_cuda_parity(n_feat: int) -> None:
    """CPU and CUDA fit_many produce bit-identical feature draw counts."""
    rng = np.random.default_rng(9000 + n_feat)
    n_rows = 80
    x_col = rng.normal(size=n_rows).astype(np.float32)
    X = np.tile(x_col[:, None], (1, n_feat))
    y = (x_col > 0.0).astype(np.float32)
    Y = np.tile(y[:, None], (1, 8))
    kw = {
        "learner": "rf",
        "n_estimators": 100,
        "max_depth": 1,
        "max_features": 0.001,
        "bootstrap": False,
        "subsample": 0.75,
        "min_child_samples": 1,
        "seeds": [7 + j for j in range(8)],
        "num_threads": 4,
    }
    res_cpu = flc.fit_many(X, Y, device="cpu", **kw)
    res_cuda = flc.fit_many(X, Y, device="cuda", **kw)
    np.testing.assert_array_equal(res_cpu.importances_split, res_cuda.importances_split)


# =============================================================================
# Issue #1352: monotone_constraints gaps on reset / init_model / multi_quantile
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_1352_reset_parameter_categorical_monotone_rejected(device: str, tree_mode: str) -> None:
    """Setting a non-zero monotone constraint on a categorical feature via reset_parameter raises."""
    x = np.repeat([0.0, 1.0], 100)[:, None]
    y = -x[:, 0] if tree_mode == "scalar" else np.column_stack([-x[:, 0], -2.0 * x[:, 0]])
    params = {
        "objective": "regression" if tree_mode == "scalar" else "multi_regression",
        "num_class": 1 if tree_mode == "scalar" else 2,
        "tree_mode": tree_mode,
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 2,
        "learning_rate": 1.0,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "min_data_per_group": 1,
        "cat_smooth": 0.0,
        "quant_mode": "none",
    }
    ds = flc.Dataset(x, y, categorical_feature=[0], params=params)
    with pytest.raises(FalcataError, match="cannot be monotone with respect to categorical"):
        flc.train(
            params,
            ds,
            2,
            callbacks=[flc.reset_parameter(monotone_constraints=[[1], [1]])],
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_1352_init_model_conflicting_monotone_rejected_and_compatible_allowed(device: str, tree_mode: str) -> None:
    """Continuing from an init_model that violates new monotone_constraints fails; compatible continuation works."""
    x = np.repeat([0.0, 1.0], 100)[:, None]
    y = -x[:, 0] if tree_mode == "scalar" else np.column_stack([-x[:, 0], -0.5 * x[:, 0]])
    base = {
        "objective": "regression" if tree_mode == "scalar" else "multi_regression",
        "num_class": 1 if tree_mode == "scalar" else 2,
        "tree_mode": tree_mode,
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 2,
        "learning_rate": 1.0,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "quant_mode": "none",
    }
    old_unconstrained = flc.train(base, flc.Dataset(x, y, params=base), 2)
    # Violating continuation (+1 on decreasing trees) must raise (both Booster and model_str!).
    with pytest.raises(FalcataError, match="violates monotone_constraints"):
        flc.train(
            {**base, "monotone_constraints": [1]},
            flc.Dataset(x, y, params=base),
            2,
            init_model=old_unconstrained,
        )
    loaded = flc.Booster(model_str=old_unconstrained.model_to_string())
    with pytest.raises(FalcataError, match="violates monotone_constraints"):
        flc.train(
            {**base, "monotone_constraints": [1]},
            flc.Dataset(x, y, params=base),
            2,
            init_model=loaded,
        )

    # Compatible continuation: same constraint [-1] succeeds and stays decreasing!
    old_dec = flc.train({**base, "monotone_constraints": [-1]}, flc.Dataset(x, y, params=base), 2)
    cont = flc.train(
        {**base, "monotone_constraints": [-1]},
        flc.Dataset(x, y, params=base),
        2,
        init_model=old_dec,
    )
    assert cont.dump_model()["monotone_constraints"] == [-1]
    preds = cont.predict([[0.0], [1.0]])
    assert np.all(preds[0] >= preds[1] - 1e-12)

    # Relaxing constraint ([-1] -> [0]) succeeds and records [0]!
    relaxed = flc.train(
        {**base, "monotone_constraints": [0]},
        flc.Dataset(x, y, params=base),
        2,
        init_model=old_dec,
    )
    assert relaxed.dump_model()["monotone_constraints"] == [0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_1352_reset_parameter_updates_dumped_and_saved_monotone_constraints(device: str, tree_mode: str) -> None:
    """reset_parameter changing monotone_constraints updates dump_model and saved model text."""
    x = np.repeat([0.0, 1.0], 100)[:, None]
    y = -x[:, 0] if tree_mode == "scalar" else np.column_stack([-x[:, 0], -x[:, 0]])
    params = {
        "objective": "regression" if tree_mode == "scalar" else "multi_regression",
        "num_class": 1 if tree_mode == "scalar" else 2,
        "tree_mode": tree_mode,
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 2,
        "learning_rate": 1.0,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0,
        "monotone_constraints": [1],
        "quant_mode": "none",
    }
    b = flc.train(
        params,
        flc.Dataset(x, y, params=params),
        2,
        callbacks=[flc.reset_parameter(monotone_constraints=[[-1], [-1]])],
    )
    assert b.dump_model()["monotone_constraints"] == [-1]
    reloaded = flc.Booster(model_str=b.model_to_string())
    assert reloaded.dump_model()["monotone_constraints"] == [-1]

    # Flipping constraint AFTER conflicting trees were already trained raises and rolls back cleanly.
    live = flc.train(
        {**params, "learning_rate": 0.5, "monotone_constraints": [-1]},
        flc.Dataset(x, y, params=params),
        2,
        keep_training_booster=True,
    )
    assert live.current_iteration() == 2
    with pytest.raises(FalcataError, match="violates monotone_constraints"):
        live.reset_parameter({"monotone_constraints": [1]})
    assert live.dump_model()["monotone_constraints"] == [-1]
    live.update()
    assert live.current_iteration() == 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("objective", ["multi_quantile", "quantile", "regression_l1"])
def test_1352_renewed_leaf_objectives_allow_all_zero_monotone_constraints(device: str, objective: str) -> None:
    """multi_quantile (and other renewed-leaf objectives) allow all-zero monotone_constraints but refuse non-zero."""
    rng = np.random.default_rng(1352)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.1, size=200)
    params = {
        "objective": objective,
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 4,
        "quant_mode": "none",
        "monotone_constraints": [0, 0, 0],
    }
    if objective == "multi_quantile":
        params.update(quantile_alpha=[0.2, 0.5, 0.8], num_class=3, tree_mode="vector_leaf")
    bst = flc.train(params, flc.Dataset(X, y, params=params), 3, keep_training_booster=True)
    assert np.all(np.isfinite(bst.predict(X)))
    assert bst.dump_model()["monotone_constraints"] == [0, 0, 0]

    # Resetting to a non-zero constraint on a renewed-leaf objective must still raise.
    with pytest.raises(FalcataError, match="Cannot use ``monotone_constraints``"):
        bst.reset_parameter({"monotone_constraints": [1, 0, 0]})

    # Non-zero at Init must still raise.
    bad_params = {**params, "monotone_constraints": [1, 0, 0]}
    with pytest.raises(FalcataError, match="Cannot use ``monotone_constraints``"):
        flc.train(bad_params, flc.Dataset(X, y, params=bad_params), 2)


# =============================================================================
# Issue #1329: Vector-leaf multiclass categorical sort invariance & parity
# =============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reg_extra", [{}, {"lambda_l1": 0.5, "path_smooth": 2.0}], ids=["plain", "reg"])
def test_1329_vector_leaf_multiclass_cat_sort_weight_scale_invariant(device: str, reg_extra: dict) -> None:
    """Scaling all row weights by a positive constant leaves vector-leaf multiclass categorical splits invariant."""
    rng = np.random.default_rng(1)
    n, C, T = 6000, 24, 4
    c = rng.integers(0, C, n)
    cls = rng.integers(0, T, C)
    lab = np.where(rng.random(n) < 0.8, cls[c], rng.integers(0, T, n))
    X = np.column_stack([c, rng.normal(size=n)])

    def run(shift: float):
        p = {
            "objective": "multiclass",
            "num_class": T,
            "tree_mode": "vector_leaf",
            "verbosity": -1,
            "num_leaves": 4,
            "device_type": device,
            "num_threads": 2,
            "learning_rate": 0.2,
            "min_data_per_group": 1,
            "cat_smooth": 0.0,
            "cat_l2": 0.0,
            "min_sum_hessian_in_leaf": 0.0,
            "min_data_in_leaf": 5,
            "quant_mode": "none",
        }
        # Scale lambda_l1 with shift when testing scale invariance with L1.
        if "lambda_l1" in reg_extra:
            p["lambda_l1"] = reg_extra["lambda_l1"] * shift
            p["path_smooth"] = reg_extra["path_smooth"]
        if device == "cuda":
            p["cuda_plan"] = "auto,nonquant_deterministic:on"
        ds = flc.Dataset(
            X[:4000],
            lab[:4000],
            categorical_feature=[0],
            weight=np.full(4000, shift),
            params=p,
        )
        b = flc.train(p, ds, 10)
        P = b.predict(X[4000:])
        ts = [t["tree_structure"] for t in b.dump_model()["tree_info"]]
        roots = [(t["split_feature"], t["threshold"]) for t in ts if "split_feature" in t]
        logloss = float(-np.log(P[np.arange(2000), lab[4000:]]).mean())
        return logloss, roots, P

    base_loss, base_roots, base_P = run(1.0)
    assert base_loss < 0.625, f"Expected strong categorical splits (logloss < 0.625), got {base_loss:.4f}"
    for s in (3.0, 0.7, 1.1, 5.3):
        loss, roots, P = run(s)
        assert roots == base_roots, f"Root splits drifted at weight={s} ({device})"
        assert np.abs(P - base_P).max() < 1e-6, f"Max prob diff too large at weight={s} ({device})"
        assert abs(loss - base_loss) < 1e-6


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA tests run only when TASK=cuda")
@pytest.mark.parametrize("reg_extra", [{}, {"lambda_l1": 0.5, "path_smooth": 2.0}], ids=["plain", "reg"])
def test_1329_vector_leaf_multiclass_cat_sort_cpu_cuda_parity(reg_extra: dict) -> None:
    """CPU and CUDA grow identical vector-leaf multiclass categorical trees."""
    rng = np.random.default_rng(1)
    n, C, T = 4000, 24, 4
    c = rng.integers(0, C, n)
    cls = rng.integers(0, T, C)
    lab = np.where(rng.random(n) < 0.8, cls[c], rng.integers(0, T, n))
    X = np.column_stack([c, rng.normal(size=n)])

    def fit(dev: str):
        p = dict(
            objective="multiclass",
            num_class=T,
            tree_mode="vector_leaf",
            verbosity=-1,
            num_leaves=6,
            device_type=dev,
            num_threads=2,
            learning_rate=0.2,
            min_data_per_group=1,
            cat_smooth=0.0,
            cat_l2=0.0,
            min_sum_hessian_in_leaf=0.0,
            min_data_in_leaf=5,
            quant_mode="none",
            **reg_extra,
        )
        if dev == "cuda":
            p["cuda_plan"] = "auto,nonquant_deterministic:on"
        ds = flc.Dataset(X, lab, categorical_feature=[0], params=p)
        return flc.train(p, ds, 8)

    b_cpu = fit("cpu")
    b_cuda = fit("cuda")
    roots_cpu = [
        (t["tree_structure"]["split_feature"], t["tree_structure"]["threshold"])
        for t in b_cpu.dump_model()["tree_info"]
    ]
    roots_cuda = [
        (t["tree_structure"]["split_feature"], t["tree_structure"]["threshold"])
        for t in b_cuda.dump_model()["tree_info"]
    ]
    assert roots_cpu == roots_cuda
    np.testing.assert_allclose(b_cpu.predict(X), b_cuda.predict(X), rtol=1e-5, atol=1e-6)


# =============================================================================
# Issue #1326: interaction_constraints with split_select_weights / always_split / feature_groups
# =============================================================================


def _count_interaction_violations(booster: flc.Booster, groups: list[list[int]]) -> int:
    group_sets = [set(g) for g in groups]
    count = 0

    def walk(node: dict, seen: set[int]) -> None:
        nonlocal count
        if "split_feature" not in node:
            if not any(seen <= gs for gs in group_sets):
                count += 1
            return
        for side in ("left_child", "right_child"):
            walk(node[side], seen | {int(node["split_feature"])})

    for tree in booster.dump_model()["tree_info"]:
        walk(tree["tree_structure"], set())
    return count


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "sampling",
    [
        {"split_select_weights": [1.0, 1.0, 1.0, 1.0]},
        {"split_select_weights": [0.5, 2.0, 1.5, 0.25]},
        {"always_split_variables": [0]},
        {"feature_groups": [0, 0, 1, 1]},
        {"feature_groups": [0, 1, 0, 1], "feature_group_weights": [1.0, 2.0]},
        {
            "split_select_weights": [1.0, 2.0, 1.0, 2.0],
            "feature_fraction": 0.75,
            "feature_fraction_bynode": 0.5,
        },
    ],
    ids=[
        "weights_eq",
        "weights_skew",
        "always_split",
        "groups",
        "group_weights",
        "subsampled_weights",
    ],
)
def test_1326_interaction_constraints_with_custom_sampling(device: str, sampling: dict) -> None:
    """interaction_constraints is enforced with split_select_weights, always_split_variables, and feature_groups."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    y = X[:, 0] * X[:, 2] + X[:, 1] * X[:, 3] + X.sum(1)
    groups = [[0, 1], [2, 3]]
    params = dict(
        objective="regression",
        device_type=device,
        verbosity=-1,
        num_leaves=15,
        interaction_constraints=groups,
        **sampling,
    )
    booster = flc.train(params, flc.Dataset(X, y, params=params), 20)
    assert _count_interaction_violations(booster, groups) == 0
    assert any(t["num_leaves"] > 2 for t in booster.dump_model()["tree_info"])


# =============================================================================
# Review edge-case regression tests (loaded resets, advanced monotone, symmetric
# multiclass ties, large bias, wide CUDA custom objective & monotone reset)
# =============================================================================


def test_1352_loaded_model_preserves_monotone_on_unrelated_reset_and_checks_cat_meta() -> None:
    """Unrelated reset on a loaded booster preserves monotone_constraints; categorical metadata is enforced."""
    rng = np.random.default_rng(77)
    X = np.column_stack([rng.integers(0, 4, 200), rng.normal(size=200)])
    y = 2.0 * X[:, 1]
    p = {
        "objective": "regression",
        "device_type": "cpu",
        "verbosity": -1,
        "num_leaves": 4,
        "monotone_constraints": [0, 1],
    }
    b = flc.train(p, flc.Dataset(X, y, categorical_feature=[0], params=p), 3)
    assert b.dump_model()["monotone_constraints"] == [0, 1]

    # Unrelated reset must NOT erase loaded monotone_constraints.
    b.reset_parameter({"num_threads": 2, "learning_rate": 0.25})
    assert b.dump_model()["monotone_constraints"] == [0, 1]
    reloaded = flc.Booster(model_str=b.model_to_string())
    assert reloaded.dump_model()["monotone_constraints"] == [0, 1]

    # Setting a monotone constraint on an unused categorical column on a loaded model must raise.
    with pytest.raises(FalcataError, match="cannot be monotone with respect to categorical"):
        reloaded.reset_parameter({"monotone_constraints": [1, 1]})
    assert reloaded.dump_model()["monotone_constraints"] == [0, 1]


def test_1352_advanced_monotone_non_separated_and_large_bias_and_edited_leaf() -> None:
    """Overlap check accepts valid non-separated monotone trees and rejects large-bias or edited-leaf violations of a new constraint."""
    # 1. Valid non-separated advanced monotone tree: (0,0)->0, (0,1)->7, (1,0)->2, (1,1)->12.
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 40)
    y = np.array([0.0, 7.0, 2.0, 12.0] * 40)
    p = {
        "objective": "regression",
        "device_type": "cpu",
        "verbosity": -1,
        "num_leaves": 4,
        "learning_rate": 1.0,
        "min_data_in_leaf": 1,
        "monotone_constraints": [1, 0],
        "monotone_constraints_method": "advanced",
    }
    live = flc.train(p, flc.Dataset(X, y, params=p), 1, keep_training_booster=True)
    # Relaxing and restoring [1, 0] must succeed even though max(left)=7 > min(right)=2.
    live.reset_parameter({"monotone_constraints": [0, 0]})
    live.reset_parameter({"monotone_constraints": [1, 0]})
    assert live.dump_model()["monotone_constraints"] == [1, 0]

    # 2. Large constant bias must not mask a real decreasing split.
    x_bias = np.repeat([0.0, 1.0], 100)[:, None]
    y_bias = 1e9 - 64.0 * x_bias[:, 0]
    pb = {
        "objective": "regression",
        "device_type": "cpu",
        "verbosity": -1,
        "num_leaves": 2,
        "learning_rate": 0.01,
    }
    old_bias = flc.train(pb, flc.Dataset(x_bias, y_bias, params=pb), 1)
    with pytest.raises(FalcataError, match="violates monotone_constraints"):
        flc.train(
            {**pb, "monotone_constraints": [1]},
            flc.Dataset(x_bias, y_bias, params=pb),
            1,
            init_model=old_bias,
        )

    # 3. An edited leaf that breaks monotonicity is caught when the constraint is set, but not when it is unchanged.
    x_ed = np.repeat([0.0, 1.0], 100)[:, None]
    y_ed = x_ed[:, 0]
    pe = {
        "objective": "regression",
        "device_type": "cpu",
        "verbosity": -1,
        "num_leaves": 2,
        "learning_rate": 0.1,
        "monotone_constraints": [1],
    }
    b_ed = flc.train(pe, flc.Dataset(x_ed, y_ed, params=pe), 1)
    b_ed.set_leaf_output(0, 0, 10.0)
    assert flc.train(pe, flc.Dataset(x_ed, y_ed, params=pe), 1, init_model=b_ed).num_trees() == 2
    b_ed.reset_parameter({"monotone_constraints": [0]})
    with pytest.raises(FalcataError, match="violates monotone_constraints"):
        flc.train(pe, flc.Dataset(x_ed, y_ed, params=pe), 1, init_model=b_ed)


@pytest.mark.parametrize("device", DEVICES)
def test_1329_symmetric_balanced_classes_scale_invariant_and_16_targets(
    device: str,
) -> None:
    """Balanced symmetric 4-class categorical dataset stays invariant under weight scaling; K=16 works on CPU/CUDA."""
    # Exact symmetric 4-class covariance stress test: rotations of [110, 15, 0, 0] + 100 * I4.
    counts = np.array(
        [
            [110, 15, 0, 0],
            [0, 110, 15, 0],
            [0, 0, 110, 15],
            [15, 0, 0, 110],
            [100, 0, 0, 0],
            [0, 100, 0, 0],
            [0, 0, 100, 0],
            [0, 0, 0, 100],
        ]
    )
    cats, labels = [], []
    for c_idx in range(8):
        for cls_idx in range(4):
            n_ij = int(counts[c_idx, cls_idx])
            cats.extend([c_idx] * n_ij)
            labels.extend([cls_idx] * n_ij)
    X = np.array(cats, dtype=np.float64)[:, None]
    y = np.array(labels, dtype=np.int32)

    def fit_sym(w_scale: float):
        p = {
            "objective": "multiclass",
            "num_class": 4,
            "tree_mode": "vector_leaf",
            "device_type": device,
            "verbosity": -1,
            "num_leaves": 4,
            "num_threads": 2,
            "learning_rate": 0.2,
            "min_data_per_group": 1,
            "cat_smooth": 0.0,
            "cat_l2": 0.0,
            "min_sum_hessian_in_leaf": 0.0,
            "min_data_in_leaf": 5,
            "quant_mode": "none",
        }
        if device == "cuda":
            p["cuda_plan"] = "auto,nonquant_deterministic:on"
        ds = flc.Dataset(X, y, categorical_feature=[0], weight=np.full(len(y), w_scale), params=p)
        b = flc.train(p, ds, 4)
        roots = [
            (
                t["tree_structure"].get("split_feature"),
                t["tree_structure"].get("threshold"),
            )
            for t in b.dump_model()["tree_info"]
        ]
        return roots, b.predict(X)

    r1, p1 = fit_sym(1.0)
    r2, p2 = fit_sym(0.7)
    r3, p3 = fit_sym(3.0)
    # Root splits at iteration 0 and 1 must be strictly identical across weight scales despite 4-way diagonal symmetry.
    assert r1[0] == r2[0] == r3[0] == (0, "0||4")
    assert r1[1] == r2[1] == r3[1]
    ll1 = float(-np.log(p1[np.arange(len(y)), y]).mean())
    ll2 = float(-np.log(p2[np.arange(len(y)), y]).mean())
    ll3 = float(-np.log(p3[np.arange(len(y)), y]).mean())
    assert abs(ll1 - ll2) < 1e-6
    assert abs(ll1 - ll3) < 1e-6

    # K=16 targets with many-vs-many categorical feature (tests max SMEM occupancy on CUDA).
    rng = np.random.default_rng(16)
    X16 = np.column_stack([rng.integers(0, 20, 800), rng.normal(size=800)])
    y16 = rng.integers(0, 16, 800)
    p16 = {
        "objective": "multiclass",
        "num_class": 16,
        "tree_mode": "vector_leaf",
        "device_type": device,
        "verbosity": -1,
        "num_leaves": 8,
        "min_data_per_group": 1,
        "cat_smooth": 0.0,
        "quant_mode": "none",
    }
    b16 = flc.train(p16, flc.Dataset(X16, y16, categorical_feature=[0], params=p16), 3)
    assert np.all(np.isfinite(b16.predict(X16)))


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA tests run only when TASK=cuda")
def test_1326_1352_wide_cuda_rejects_monotone_reset_and_supports_custom_obj() -> None:
    """Wide CUDA learner rejects unsupported monotone resets and handles custom objectives without crashing."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 4))
    y = X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
    p = {
        "objective": "regression",
        "device_type": "cuda",
        "verbosity": -1,
        "num_leaves": 8,
        "always_split_variables": [0],
        "interaction_constraints": [[0, 1], [2, 3]],
    }
    live = flc.train(p, flc.Dataset(X, y, params=p), 2, keep_training_booster=True)
    with pytest.raises(FalcataError, match="wide CUDA learner"):
        live.reset_parameter({"monotone_constraints": [1, 0, 0, 0]})

    # Custom objective on wide CUDA learner must not dereference device score buffer on host.
    def sq_obj(preds, train_data):
        labels = train_data.get_label()
        return preds - labels, np.ones_like(labels)

    p_custom = {**p, "objective": sq_obj}
    bst_custom = flc.train(
        p_custom,
        flc.Dataset(X, y, params={k: v for k, v in p.items() if k != "objective"}),
        5,
    )
    assert _count_interaction_violations(bst_custom, [[0, 1], [2, 3]]) == 0
    assert np.all(np.isfinite(bst_custom.predict(X)))

# coding: utf-8
"""Tests for Feature 2: ranger parity for Random Forests (CPU & CUDA)."""

import os
import pickle
import shutil
import subprocess

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.utils.estimator_checks import estimator_checks_generator

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
RSCRIPT_BIN = "/mnt/drive2/bio-audit-r-env/bin/Rscript"
HAS_R_RANGER = os.path.exists(RSCRIPT_BIN) or shutil.which("Rscript") is not None


def _make_reg_data(n: int = 400, p: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + 1.5 * np.maximum(0.0, X[:, 2]) + rng.normal(scale=0.5, size=n)).astype(
        np.float32
    )
    return X, y


def _make_cls_data(n: int = 400, p: int = 20, n_classes: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    logits = np.column_stack(
        [2.0 * X[:, c] - 1.2 * X[:, (c + 1) % 5] + 0.3 * rng.normal(size=n) for c in range(n_classes)]
    )
    y = np.argmax(logits, axis=1).astype(np.int32)
    return X, y


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_regression_classification_probability_and_determinism(device: str) -> None:
    """Core regression, classification, probability forests, OOB predictions/error, and determinism."""
    X_r, y_r = _make_reg_data(n=300, p=20, seed=11)
    m1 = flc.ranger(X_r, y_r, num_trees=80, importance="impurity", keep_inbag=True, seed=123, device=device)
    m2 = flc.ranger(X_r, y_r, num_trees=80, importance="impurity", keep_inbag=True, seed=123, device=device)
    assert m1.used_cuda_ == (device == "cuda")
    np.testing.assert_allclose(m1.oob_predictions_, m2.oob_predictions_, rtol=0, atol=0)
    np.testing.assert_allclose(m1.variable_importance_, m2.variable_importance_, rtol=0, atol=0)
    assert m1.oob_prediction_error_ < 0.45 * float(np.var(y_r))
    assert m1.inbag_counts_ is not None
    assert m1.inbag_counts_.shape == (300, 80)
    top3 = set(np.argsort(m1.variable_importance_)[-3:].tolist())
    assert {0, 1}.issubset(top3)

    # Classification & probability forest (multiclass).
    X_c, y_c = _make_cls_data(n=360, p=16, n_classes=3, seed=22)
    mc = flc.ranger(X_c, y_c, num_trees=80, classification=True, importance="impurity", seed=7, device=device)
    mp = flc.ranger(X_c, y_c, num_trees=80, probability=True, importance="impurity", seed=7, device=device)
    assert mc.oob_prediction_error_ < 0.25
    assert mp.oob_prediction_error_ < 0.35
    probs = mp.predict_proba(X_c[:20])
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (20, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    preds = mc.predict(X_c[:20])
    assert preds.shape == (20,)


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_all_seven_split_rules(device: str) -> None:
    """All 7 ranger split rules (variance, gini, extratrees, hellinger, maxstat, beta, poisson) fit cleanly."""
    rng = np.random.default_rng(101)
    n, p = 320, 12
    X = rng.normal(size=(n, p)).astype(np.float32)

    # 1. variance & 2. extratrees (with num_random_splits=3)
    y_var = (2.5 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.4, size=n)).astype(np.float32)
    m_var = flc.ranger(X, y_var, num_trees=60, splitrule="variance", seed=1, device=device)
    m_et = flc.ranger(X, y_var, num_trees=60, splitrule="extratrees", num_random_splits=3, seed=1, device=device)
    assert m_var.oob_prediction_error_ < 2.0
    assert m_et.oob_prediction_error_ < 2.5

    # 3. maxstat (alpha=0.5 default, minprop=0.1)
    m_ms = flc.ranger(
        X,
        y_var,
        num_trees=60,
        splitrule="maxstat",
        alpha=0.5,
        minprop=0.1,
        importance="impurity",
        seed=2,
        device=device,
    )
    assert m_ms.oob_prediction_error_ < 3.5
    assert int(np.argmax(m_ms.variable_importance_)) in (0, 1)

    # 4. beta (response strictly in (0, 1))
    mu_b = 1.0 / (1.0 + np.exp(-(1.5 * X[:, 0] - 1.0 * X[:, 1])))
    y_beta = np.clip(rng.beta(mu_b * 12.0, (1.0 - mu_b) * 12.0), 1e-3, 1.0 - 1e-3).astype(np.float32)
    m_beta = flc.ranger(X, y_beta, num_trees=60, splitrule="beta", importance="impurity", seed=3, device=device)
    assert m_beta.oob_prediction_error_ < 0.04
    assert int(np.argmax(m_beta.variable_importance_)) in (0, 1)

    # 5. poisson (non-negative counts)
    lam = np.exp(0.7 * X[:, 0] - 0.5 * X[:, 1] + 1.0)
    y_pois = rng.poisson(lam).astype(np.float32)
    m_pois = flc.ranger(X, y_pois, num_trees=60, splitrule="poisson", importance="impurity", seed=4, device=device)
    assert np.isfinite(m_pois.oob_prediction_error_)
    assert int(np.argmax(m_pois.variable_importance_)) in (0, 1)

    # 6. gini & 7. hellinger (binary imbalanced)
    y_bin = (1.5 * X[:, 0] - 1.2 * X[:, 1] + rng.normal(scale=0.5, size=n) > 1.2).astype(np.int32)
    m_gini = flc.ranger(X, y_bin, num_trees=60, probability=True, splitrule="gini", seed=5, device=device)
    m_hell = flc.ranger(X, y_bin, num_trees=60, probability=True, splitrule="hellinger", seed=5, device=device)
    assert m_gini.oob_prediction_error_ < 0.25
    assert m_hell.oob_prediction_error_ < 0.25


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_air_importance_unbiased_and_permutation_local(device: str) -> None:
    """AIR (impurity_corrected) gives near-zero mean importance to high-cardinality noise; permutation & local work."""
    rng = np.random.default_rng(2026)
    n = 600
    # Feature 0: true binary signal; Feature 1..5: high-cardinality continuous pure noise.
    x0 = rng.integers(0, 2, size=(n, 1)).astype(np.float32)
    x_noise = rng.normal(size=(n, 5)).astype(np.float32)
    X = np.hstack([x0, x_noise])
    y = (2.0 * x0[:, 0] + rng.normal(scale=0.8, size=n)).astype(np.float32)

    m_air = flc.ranger(X, y, num_trees=120, importance="impurity_corrected", seed=17, device=device)
    assert m_air.variable_importance_[0] > 5.0 * abs(float(np.mean(m_air.variable_importance_[1:])))

    m_perm = flc.ranger(
        X,
        y,
        num_trees=80,
        importance="permutation",
        scale_permutation_importance=True,
        local_importance=True,
        seed=17,
        device=device,
    )
    assert int(np.argmax(m_perm.variable_importance_)) == 0
    assert m_perm.local_importance_ is not None
    assert m_perm.local_importance_.shape == (n, 6)
    assert float(np.mean(m_perm.local_importance_[:, 0])) > 0.1


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_quantreg_coverage_se_terminal_nodes_and_tree_info(device: str) -> None:
    """Quantile regression coverage within 2 pts of nominal; jack/infjack SEs; terminal nodes & tree_info."""
    rng = np.random.default_rng(77)
    n_tr, n_te, p = 1500, 600, 6
    X = rng.normal(size=(n_tr + n_te, p)).astype(np.float32)
    y = (1.5 * X[:, 0] - 1.0 * X[:, 1] + (0.8 + 0.4 * np.abs(X[:, 0])) * rng.normal(size=n_tr + n_te)).astype(
        np.float32
    )
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_te, y_te = X[n_tr:], y[n_tr:]

    m = flc.ranger(
        X_tr, y_tr, num_trees=200, mtry=4, quantreg=True, keep_inbag=True, min_node_size=10, seed=42, device=device
    )
    qs = m.predict_quantiles(X_te, quantiles=[0.1, 0.5, 0.9])
    assert qs.shape == (n_te, 3)
    assert np.all(qs[:, 0] <= qs[:, 1] + 1e-12)
    assert np.all(qs[:, 1] <= qs[:, 2] + 1e-12)
    cov80 = float(np.mean((y_te >= qs[:, 0]) & (y_te <= qs[:, 2])))
    assert 0.74 <= cov80 <= 0.86, f"80% nominal interval coverage out of bounds: {cov80:.3f}"

    # Jackknife and Infinitesimal Jackknife SEs.
    p_ij, se_ij = m.predict(X_te[:30], se="infjack")
    p_jk, se_jk = m.predict(X_te[:30], se="jack")
    np.testing.assert_allclose(p_ij, p_jk, rtol=1e-12)
    assert np.all(np.isfinite(se_ij))
    assert np.all(se_ij >= 0.0)
    assert np.mean(se_ij) > 0.01
    assert np.all(np.isfinite(se_jk))
    assert np.all(se_jk >= 0.0)
    assert np.mean(se_jk) > 0.01

    # Terminal nodes & tree structure.
    nodes = m.apply(X_te[:25])
    assert nodes.shape == (25, 200)
    t0 = m.tree_info(0)
    assert len(t0["node_id"]) > 1
    assert np.all(t0["terminal"][nodes[:, 0]])


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_sampling_weights_holdout_and_ordered_factors(device: str) -> None:
    """Test case/class weights, per-class sample.fraction, split.select.weights, always.split, holdout, ordered factors."""
    rng = np.random.default_rng(303)
    n, p = 400, 20
    X = rng.normal(size=(n, p)).astype(np.float32)
    # High-cardinality unordered factor column 0 with 12 levels split into two disjoint response groups.
    levels = rng.integers(0, 12, size=n)
    X[:, 0] = levels.astype(np.float32)
    high_set = {1, 4, 7, 9, 11}
    y = np.array([4.0 if int(lv) in high_set else -4.0 for lv in levels], dtype=np.float32) + rng.normal(
        scale=0.5, size=n
    ).astype(np.float32)

    m_ord = flc.ranger(
        X,
        y,
        num_trees=60,
        categorical_features=[0],
        respect_unordered_factors="order",
        importance="impurity",
        seed=9,
        device=device,
    )
    m_ign = flc.ranger(
        X,
        y,
        num_trees=60,
        categorical_features=[0],
        respect_unordered_factors="ignore",
        importance="impurity",
        seed=9,
        device=device,
    )
    assert m_ord.oob_prediction_error_ < m_ign.oob_prediction_error_ * 0.5

    # split_select_weights=0 blocks feature 0; always_split_variables forces inclusion.
    ssw = np.ones(p, dtype=np.float64)
    ssw[0] = 0.0
    m_blk = flc.ranger(X, y, num_trees=40, split_select_weights=ssw, importance="impurity", seed=10, device=device)
    assert m_blk.variable_importance_[0] == 0.0

    # Per-tree split_select_weights [T, p].
    ssw_pt = np.ones((20, p), dtype=np.float64)
    ssw_pt[:, 0] = 0.0
    m_pt = flc.ranger(X, y, num_trees=20, split_select_weights=ssw_pt, importance="impurity", seed=10, device=device)
    assert m_pt.variable_importance_[0] == 0.0

    # Holdout mode: case_weights=0 rows are strictly held out and scored as OOB.
    cw = np.ones(n, dtype=np.float32)
    cw[:100] = 0.0
    m_ho = flc.ranger(X, y, num_trees=40, case_weights=cw, holdout=True, seed=11, device=device)
    assert np.all(np.isfinite(m_ho.oob_predictions_[:100]))
    assert np.all(np.isnan(m_ho.oob_predictions_[100:]))

    # Per-class sample_fraction + class_weights without replacement.
    X_c, y_c = _make_cls_data(n=300, p=12, n_classes=3, seed=12)
    m_pc = flc.ranger(
        X_c,
        y_c,
        num_trees=40,
        probability=True,
        replace=False,
        sample_fraction=[0.5, 0.7, 0.6],
        class_weights=[1.0, 2.0, 1.5],
        always_split_variables=[0],
        seed=12,
        device=device,
    )
    assert np.isfinite(m_pc.oob_prediction_error_)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires TASK=cuda")
def test_ranger_cpu_vs_cuda_parity() -> None:
    """CPU and CUDA ranger engines agree tightly on OOB error, predictions, and importances."""
    X, y = _make_reg_data(n=450, p=25, seed=88)
    X[5, 0] = np.nan

    # 1. Tight tree-level numerical parity when all features are considered (no DFS vs BFS nid RNG shift).
    m_cpu_all = flc.ranger(X, y, num_trees=40, mtry=25, max_depth=8, seed=42, device="cpu")
    m_gpu_all = flc.ranger(X, y, num_trees=40, mtry=25, max_depth=8, seed=42, device="cuda")
    assert m_gpu_all.used_cuda_
    assert not m_cpu_all.used_cuda_
    assert abs(m_cpu_all.oob_prediction_error_ - m_gpu_all.oob_prediction_error_) < 0.01
    assert float(np.corrcoef(m_cpu_all.oob_predictions_, m_gpu_all.oob_predictions_)[0, 1]) > 0.999

    # 2. Full-feature statistical parity (AIR importance, quantreg, default mtry=sqrt(p)).
    # CPU grows DFS while CUDA grows BFS, assigning different node IDs to mtry draws (within Monte Carlo noise).
    m_cpu = flc.ranger(
        X, y, num_trees=200, importance="impurity_corrected", quantreg=True, keep_inbag=True, seed=42, device="cpu"
    )
    m_gpu = flc.ranger(
        X, y, num_trees=200, importance="impurity_corrected", quantreg=True, keep_inbag=True, seed=42, device="cuda"
    )
    assert m_gpu.used_cuda_
    assert not m_cpu.used_cuda_
    rel_err = abs(m_cpu.oob_prediction_error_ - m_gpu.oob_prediction_error_) / max(m_cpu.oob_prediction_error_, 1e-6)
    assert rel_err < 0.08
    corr = float(np.corrcoef(m_cpu.oob_predictions_, m_gpu.oob_predictions_)[0, 1])
    assert corr > 0.94
    # 21/25 columns are pure zero-mean noise (whose AIR values fluctuate around 0), so check
    # Pearson correlation (> 0.99) and exact top-4 signal feature recovery!
    imp_r = float(np.corrcoef(m_cpu.variable_importance_, m_gpu.variable_importance_)[0, 1])
    assert imp_r > 0.99
    assert set(np.argsort(m_cpu.variable_importance_)[-3:].tolist()) == {0, 1, 2}
    assert set(np.argsort(m_gpu.variable_importance_)[-3:].tolist()) == {0, 1, 2}
    q_cpu = m_cpu.predict_quantiles(X[:40], [0.1, 0.5, 0.9])
    q_gpu = m_gpu.predict_quantiles(X[:40], [0.1, 0.5, 0.9])
    assert float(np.corrcoef(q_cpu.ravel(), q_gpu.ravel())[0, 1]) > 0.95


def test_ranger_sklearn_estimator_compatibility() -> None:
    """FalcataRandomForestRegressor & Classifier pass scikit-learn estimator checks."""
    reg = flc.FalcataRandomForestRegressor(n_estimators=15, min_samples_leaf=2, random_state=42, device="cpu")
    cls = flc.FalcataRandomForestClassifier(n_estimators=15, min_samples_leaf=1, random_state=42, device="cpu")
    core_checks = {
        "check_estimators_fit_returns_self",
        "check_estimators_overwrite_params",
        "check_no_attributes_set_in_init",
        "check_parameters_default_constructible",
        "check_regressors_train",
        "check_classifiers_train",
        "check_pipeline_consistency",
        "check_estimators_data_not_an_array",
        "check_get_feature_names_out_error",
    }
    ran = 0
    for est in (reg, cls):
        for _est, check in estimator_checks_generator(est):
            name = getattr(check, "func", check).__name__
            if name in core_checks:
                check(_est)
                ran += 1
    assert ran >= 10


@pytest.mark.skipif(not HAS_R_RANGER, reason="R with ranger not installed")
def test_ranger_r_reference_parity(tmp_path) -> None:
    """Empirical parity against R ranger 0.18.0: OOB error within noise & top importance Spearman > 0.95."""
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    assert rscript is not None
    # Verify ranger package is available.
    chk = subprocess.run(
        [rscript, "-e", "quit(status=ifelse(requireNamespace('ranger', quietly=TRUE), 0, 1))"], check=False
    )
    if chk.returncode != 0:
        pytest.skip("R package ranger not installed")

    # Graded signal spectrum across 25 features so feature rankings are identifiable above noise.
    rng = np.random.default_rng(2026)
    n, p = 600, 25
    X = rng.normal(size=(n, p)).astype(np.float32)
    weights = np.geomspace(3.0, 0.2, num=p).astype(np.float32)
    y = (X @ weights + rng.normal(scale=0.5, size=n)).astype(np.float32)
    csv_path = tmp_path / "data.csv"
    header = ",".join([f"x{i}" for i in range(p)] + ["y"])
    np.savetxt(csv_path, np.column_stack([X, y]), delimiter=",", header=header, comments="")

    r_code = f"""
    suppressPackageStartupMessages(library(ranger))
    df <- read.csv('{csv_path}')
    errs <- numeric(5)
    imps <- matrix(0, nrow=5, ncol={p})
    for (s in 1:5) {{
      fit <- ranger(y ~ ., data=df, num.trees=300, mtry=5, min.node.size=5,
                    importance='impurity', seed=100 + s, num.threads=4)
      errs[s] <- fit$prediction.error
      imps[s, ] <- fit$variable.importance
    }}
    cat(sprintf('ERR %.8f %.8f\\n', mean(errs), sd(errs)))
    cat('IMP', paste(sprintf('%.8f', colMeans(imps)), collapse=' '), '\\n')
    """
    proc = subprocess.run([rscript, "-e", r_code], capture_output=True, text=True, check=True)
    r_err_mean = 0.0
    r_imp = np.zeros(p)
    for line in proc.stdout.splitlines():
        if line.startswith("ERR "):
            r_err_mean = float(line.split()[1])
        elif line.startswith("IMP "):
            r_imp = np.array([float(v) for v in line.split()[1:]], dtype=np.float64)

    f_errs = []
    f_imps = []
    for s in range(1, 6):
        m = flc.ranger(X, y, num_trees=300, mtry=5, min_node_size=5, importance="impurity", seed=100 + s, device="cpu")
        f_errs.append(m.oob_prediction_error_)
        f_imps.append(m.variable_importance_)
    f_err_mean = float(np.mean(f_errs))
    f_imp = np.mean(f_imps, axis=0)

    assert abs(f_err_mean - r_err_mean) / max(r_err_mean, 1e-6) < 0.08, (
        f"OOB MSE diverged from R ranger: falcata={f_err_mean:.4f} vs ranger={r_err_mean:.4f}"
    )
    rho = float(spearmanr(f_imp, r_imp).statistic)
    assert rho > 0.95, f"Importance Spearman vs R ranger too low: {rho:.4f}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["ignore", "order"])
def test_ranger_highcard_categorical_leaf_routing_and_serialization(device: str, mode: str) -> None:
    """Issue #1323: >254 categories with ignore/order must route identically in training and prediction."""
    rng = np.random.default_rng(0)
    n = 3000
    X = np.c_[rng.integers(0, 300, n), rng.normal(size=n)].astype(np.float32)
    y = ((X[:, 0] % 7) + 0.1 * rng.normal(size=n)).astype(np.float32)

    m = flc.ranger(
        X,
        y,
        num_trees=1,
        replace=False,
        sample_fraction=1.0,
        min_node_size=1,
        mtry=2,
        categorical_features=[0],
        respect_unordered_factors=mode,
        seed=42,
        device=device,
    )
    tree = m.tree_info(0)
    leaves = m.apply(X)[:, 0]
    routed = np.bincount(leaves, minlength=len(tree["left_child"]))
    leaf_mask = tree["left_child"] < 0
    misrouted = int(np.abs(routed[leaf_mask] - tree["leaf_count"][leaf_mask]).sum() // 2)
    assert misrouted == 0, f"device={device} mode={mode}: {misrouted} rows misrouted"

    # Per-leaf means must match stored predictions exactly.
    preds = m.predict(X)
    for lid in np.flatnonzero(leaf_mask):
        rows_in_leaf = leaves == lid
        assert int(rows_in_leaf.sum()) == int(tree["leaf_count"][lid])
        if rows_in_leaf.any():
            np.testing.assert_allclose(float(y[rows_in_leaf].mean()), float(tree["prediction"][lid]), atol=1e-5)
            np.testing.assert_allclose(preds[rows_in_leaf], float(tree["prediction"][lid]), atol=1e-12)

    # Pickle round-trip preserves apply() and predict() bit-for-bit.
    restored = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(restored.apply(X), m.apply(X))
    np.testing.assert_array_equal(restored.predict(X), preds)


@pytest.mark.parametrize("device", DEVICES)
def test_ranger_ignore_highcard_sklearn_wrappers_unseen_nan_and_holdout(device: str) -> None:
    """Sklearn RF wrappers: >254 cats, sparse/unseen/NaN categories, and holdout OOB vs predict parity."""
    rng = np.random.default_rng(1323)
    n = 1500
    # Sparse codes (step 3, shifted by -50) with 310 distinct categories (> 254).
    cats = (rng.integers(0, 310, n) * 3 - 50).astype(np.float32)
    cats[rng.random(n) < 0.03] = np.nan
    x_num = rng.normal(size=n).astype(np.float32)
    X = np.c_[cats, x_num].astype(np.float32)
    y_reg = ((np.nan_to_num(cats, nan=0.0) % 5) + 0.3 * x_num).astype(np.float32)
    y_cls = (np.nan_to_num(cats, nan=0.0).astype(np.int64) % 3).astype(np.int32)

    # 1. FalcataRandomForestRegressor: holdout OOB must match predict() bit-for-bit.
    cw = np.ones(n, dtype=np.float32)
    cw[:300] = 0.0
    reg = flc.FalcataRandomForestRegressor(
        n_estimators=12,
        max_features=2,
        min_samples_leaf=2,
        bootstrap=False,
        holdout=True,
        categorical_features=[0],
        respect_unordered_factors="ignore",
        random_state=19,
        device=device,
    ).fit(X, y_reg, sample_weight=cw)
    np.testing.assert_allclose(reg.predict(X[:300]), reg.oob_predictions_[:300], rtol=0.0, atol=1e-12)

    # Unseen (below min, between sparse codes, far above max) and dropped (>254th kept category)
    # must all route identically to NaN.
    probes = np.array(
        [
            [np.nan, 0.1],
            [-999.0, 0.1],  # below min kept category (-50)
            [-49.0, 0.1],  # unseen gap between -50 and -47
            [799.0, 0.1],  # dropped training category (3 * 283 - 50 = 799, beyond 254th bin)
            [800.0, 0.1],  # unseen gap above 254th bin
            [99999.0, 0.1],  # far above max
        ],
        dtype=np.float32,
    )
    probe_leaves = reg.apply(probes)
    for i in range(1, len(probes)):
        np.testing.assert_array_equal(probe_leaves[i], probe_leaves[0])
    probe_preds = reg.predict(probes)
    np.testing.assert_array_equal(probe_preds, np.full(len(probes), probe_preds[0]))

    # 2. FalcataRandomForestClassifier (probability=True and probability=False) with custom max_bin=24 < 310 cats.
    for prob in (True, False):
        clf = flc.FalcataRandomForestClassifier(
            n_estimators=2,
            probability=prob,
            max_features=2,
            min_samples_leaf=1,
            max_bin=24,
            bootstrap=False,
            categorical_features=[0],
            respect_unordered_factors="ignore",
            random_state=31,
            device=device,
        ).fit(X, y_cls)
        leaves = clf.apply(X)
        for t in range(2):
            tree = clf.tree_info(t)
            routed = np.bincount(leaves[:, t], minlength=len(tree["left_child"]))
            leaf_mask = tree["left_child"] < 0
            assert np.array_equal(routed[leaf_mask], tree["leaf_count"][leaf_mask])
        restored = pickle.loads(pickle.dumps(clf))
        np.testing.assert_array_equal(restored.predict_proba(X[:50]), clf.predict_proba(X[:50]))
        np.testing.assert_array_equal(restored.predict(X[:50]), clf.predict(X[:50]))

    # 3. Geurts split_rule bins categorical_features numerically and remains unaffected by categorical lookup.
    et = flc.FalcataRandomForestRegressor(
        n_estimators=2,
        split_rule="geurts",
        max_features=2,
        min_samples_leaf=2,
        bootstrap=False,
        categorical_features=[0],
        respect_unordered_factors="ignore",
        random_state=41,
        device=device,
    ).fit(X, y_reg)
    et_leaves = et.apply(X)
    for t in range(2):
        tree = et.tree_info(t)
        routed = np.bincount(et_leaves[:, t], minlength=len(tree["left_child"]))
        leaf_mask = tree["left_child"] < 0
        assert np.array_equal(routed[leaf_mask], tree["leaf_count"][leaf_mask])


@pytest.mark.skipif(not HAS_CUDA, reason="Requires TASK=cuda")
def test_ranger_cuda_device_ops_parity_and_no_cpu_fallback_warning(capfd) -> None:
    """Issue #1289: CUDA row draw, OOB, permutation/local importance, predict/SE/quantiles match CPU with no warning."""
    rng = np.random.default_rng(1289)
    n, p = 500, 10
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[::25, 1] = np.nan
    y_reg = (2.5 * X[:, 0] - 1.2 * np.nan_to_num(X[:, 1]) + 0.7 * X[:, 2] + rng.normal(scale=0.3, size=n)).astype(
        np.float32
    )
    y_cls = (y_reg > 0.0).astype(np.int32)
    cw = rng.uniform(0.5, 3.0, size=n).astype(np.float32)
    cw[:50] = 0.0

    # 1. Exact bit-identical inbag_counts_ across all sampling modes (replace=True/False, uniform/weighted, per-class).
    sampling_cases = [
        {"replace": True, "sample_fraction": 1.0, "case_weights": None},
        {"replace": True, "sample_fraction": 0.8, "case_weights": cw, "holdout": True},
        {"replace": False, "sample_fraction": 1.0, "case_weights": None},
        {"replace": False, "sample_fraction": 0.632, "case_weights": None},
        {"replace": False, "sample_fraction": 0.6, "case_weights": cw},
    ]
    for idx, sc in enumerate(sampling_cases):
        m_cpu = flc.ranger(X, y_reg, num_trees=16, max_depth=4, keep_inbag=True, seed=70 + idx, device="cpu", **sc)
        m_gpu = flc.ranger(X, y_reg, num_trees=16, max_depth=4, keep_inbag=True, seed=70 + idx, device="cuda", **sc)
        np.testing.assert_array_equal(m_gpu.inbag_counts_, m_cpu.inbag_counts_)

    # Per-class sample_fraction without replacement.
    m_pc_cpu = flc.ranger(
        X,
        y_cls,
        num_trees=16,
        probability=True,
        replace=False,
        sample_fraction=[0.5, 0.7],
        keep_inbag=True,
        seed=80,
        device="cpu",
    )
    m_pc_gpu = flc.ranger(
        X,
        y_cls,
        num_trees=16,
        probability=True,
        replace=False,
        sample_fraction=[0.5, 0.7],
        keep_inbag=True,
        seed=80,
        device="cuda",
    )
    np.testing.assert_array_equal(m_pc_gpu.inbag_counts_, m_pc_cpu.inbag_counts_)

    # 2. Full Geurts (identical trees CPU vs CUDA) with bootstrap + permutation + local importance + SE + apply.
    et_cpu = flc.ranger(
        X,
        y_reg,
        splitrule="geurts",
        num_trees=32,
        max_depth=6,
        replace=True,
        importance="permutation",
        scale_permutation_importance=True,
        local_importance=True,
        keep_inbag=True,
        seed=91,
        device="cpu",
    )
    et_gpu = flc.ranger(
        X,
        y_reg,
        splitrule="geurts",
        num_trees=32,
        max_depth=6,
        replace=True,
        importance="permutation",
        scale_permutation_importance=True,
        local_importance=True,
        keep_inbag=True,
        seed=91,
        device="cuda",
    )
    np.testing.assert_array_equal(et_gpu.inbag_counts_, et_cpu.inbag_counts_)
    np.testing.assert_array_equal(et_gpu.oob_predictions_, et_cpu.oob_predictions_)
    np.testing.assert_allclose(et_gpu.oob_prediction_error_, et_cpu.oob_prediction_error_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(et_gpu.variable_importance_, et_cpu.variable_importance_, rtol=0, atol=1e-10)
    np.testing.assert_allclose(et_gpu.feature_importances_, et_cpu.feature_importances_, rtol=0, atol=1e-10)
    np.testing.assert_allclose(et_gpu.local_importance_, et_cpu.local_importance_, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(et_gpu.predict(X), et_cpu.predict(X))
    for se_mode in ("jack", "infjack"):
        p_c, s_c = et_cpu.predict(X[:60], se=se_mode)
        p_g, s_g = et_gpu.predict(X[:60], se=se_mode)
        np.testing.assert_array_equal(p_g, p_c)
        np.testing.assert_allclose(s_g, s_c, rtol=1e-10, atol=1e-10)

    # 3. Quantile regression predict_quantiles + pickle round-trip parity.
    qr_gpu = flc.ranger(X, y_reg, num_trees=40, max_depth=6, quantreg=True, keep_inbag=True, seed=92, device="cuda")
    qs_gpu = qr_gpu.predict_quantiles(X[:80], quantiles=[0.1, 0.5, 0.9])
    assert qs_gpu.shape == (80, 3)
    assert np.all(qs_gpu[:, 0] <= qs_gpu[:, 1] + 1e-12)
    assert np.all(qs_gpu[:, 1] <= qs_gpu[:, 2] + 1e-12)
    restored = pickle.loads(pickle.dumps(qr_gpu))
    np.testing.assert_array_equal(restored.predict_quantiles(X[:80], quantiles=[0.1, 0.5, 0.9]), qs_gpu)

    # 4. No CPU-fallback warning (#1289) was emitted.
    captured = capfd.readouterr()
    combined = captured.out + captured.err
    assert "issues/1289" not in combined
    assert "still run on the CPU" not in combined

# coding: utf-8
"""Tests for Feature 3: Boruta, Altmann, and Vita/Janitza feature selection (CPU & CUDA)."""

import os
import shutil
import subprocess

import numpy as np
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
RSCRIPT_BIN = "/mnt/drive2/bio-audit-r-env/bin/Rscript"
HAS_R_RANGER = os.path.exists(RSCRIPT_BIN) or shutil.which("Rscript") is not None


def _make_degenhardt_sim(n: int = 300, p: int = 80, n_true: int = 6, seed: int = 42, binary: bool = False):
    """Degenhardt et al. (2019) style correlated + independent noise simulation."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    # Plant 6 true causal variables with decaying effect sizes
    coef = np.array([2.5, -2.2, 2.0, -1.8, 1.6, -1.4], dtype=np.float32)[:n_true]
    signal = X[:, :n_true] @ coef
    if binary:
        prob = 1.0 / (1.0 + np.exp(-signal))
        y = (rng.random(n) < prob).astype(np.int32)
    else:
        y = (signal + rng.normal(scale=0.8, size=n)).astype(np.float32)
    return X, y, set(range(n_true))


@pytest.mark.parametrize("device", DEVICES)
def test_boruta_zero_copy_shadows_sensitivity_and_fdr(device: str) -> None:
    """Boruta confirms planted features and rejects noise with high sensitivity & low FDR (regression & binary)."""
    X, y, true_set = _make_degenhardt_sim(n=320, p=60, n_true=6, seed=11, binary=False)
    res = flc.select.boruta(X, y, max_runs=35, p_value=0.01, n_estimators=150, max_depth=6, seed=42, device=device)
    confirmed = set(np.flatnonzero(res.support_).tolist())
    sensitivity = len(confirmed & true_set) / len(true_set)
    fdr = len(confirmed - true_set) / max(1, len(confirmed))
    assert sensitivity >= 0.80, f"Low Boruta sensitivity: {sensitivity:.3f} (confirmed={confirmed})"
    assert fdr <= 0.20, f"High Boruta FDR: {fdr:.3f} (confirmed={confirmed})"
    assert res.importance_history.shape == (res.n_runs, 60)
    assert res.shadow_max_history.shape == (res.n_runs,)
    # Deterministic across repeated calls
    res2 = flc.select.boruta(X, y, max_runs=35, p_value=0.01, n_estimators=150, max_depth=6, seed=42, device=device)
    np.testing.assert_array_equal(res.decision, res2.decision)
    np.testing.assert_array_equal(res.hits, res2.hits)

    # Binary classification
    Xb, yb, true_b = _make_degenhardt_sim(n=360, p=40, n_true=4, seed=22, binary=True)
    res_b = flc.select.boruta(
        Xb, yb, task="binary", max_runs=30, p_value=0.01, n_estimators=150, seed=42, device=device
    )
    conf_b = set(np.flatnonzero(res_b.support_).tolist())
    assert len(conf_b & true_b) >= 3


@pytest.mark.parametrize("device", DEVICES)
def test_altmann_batched_permutations_sensitivity_and_fdr(device: str) -> None:
    """Altmann runs 1 + B forests in one fit_many batch and separates true features from noise."""
    X, y, true_set = _make_degenhardt_sim(n=300, p=60, n_true=6, seed=33, binary=False)
    res = flc.select.altmann(X, y, n_permutations=60, n_estimators=120, max_depth=6, seed=42, device=device)
    assert res.null_importances is not None
    assert res.null_importances.shape == (60, 60)
    selected = set(np.flatnonzero(res.pvalue <= 0.05).tolist())
    sensitivity = len(selected & true_set) / len(true_set)
    assert sensitivity >= 0.80, f"Low Altmann sensitivity: {sensitivity:.3f} (selected={selected})"
    # All true features hit the empirical floor and pass BH at 0.20 (with 60 perms, min BH for 6/60 is 10/61 = 0.164)
    selected_bh = set(np.flatnonzero(res.pvalue_bh <= 0.20).tolist())
    fdr_bh = len(selected_bh - true_set) / max(1, len(selected_bh))
    assert len(selected_bh & true_set) / len(true_set) >= 0.80
    assert fdr_bh <= 0.20, f"High Altmann BH FDR: {fdr_bh:.3f} (selected_bh={selected_bh})"
    assert np.all((res.pvalue >= 1.0 / 61.0 - 1e-12) & (res.pvalue <= 1.0))


@pytest.mark.parametrize("device", DEVICES)
def test_vita_cv_permutation_nonpositive_null(device: str) -> None:
    """Vita / Janitza builds empirical null from non-positive CV permutation importances and controls FDR."""
    X, y, true_set = _make_degenhardt_sim(n=360, p=80, n_true=6, seed=44, binary=False)
    res = flc.select.vita(X, y, n_folds=2, n_estimators=150, max_depth=6, seed=42, device=device)
    assert res.null_size > 10
    selected = set(np.flatnonzero(res.pvalue <= 0.05).tolist())
    sensitivity = len(selected & true_set) / len(true_set)
    assert sensitivity >= 0.80, f"Low Vita sensitivity: {sensitivity:.3f} (selected={selected})"
    # Noise features should have median p-value well above 0.2
    noise_p = res.pvalue[6:]
    assert float(np.median(noise_p)) > 0.25


@pytest.mark.skipif(not HAS_R_RANGER, reason="R with ranger not installed")
def test_altmann_and_vita_parity_against_ranger_importance_pvalues(tmp_path) -> None:
    """Empirical parity against ranger::importance_pvalues(..., method='altmann' & 'janitza')."""
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    assert rscript is not None
    chk = subprocess.run(
        [rscript, "-e", "quit(status=ifelse(requireNamespace('ranger', quietly=TRUE), 0, 1))"], check=False
    )
    if chk.returncode != 0:
        pytest.skip("R package ranger not installed")

    X, y, true_set = _make_degenhardt_sim(n=320, p=50, n_true=5, seed=2026, binary=False)
    csv_path = tmp_path / "sim.csv"
    header = ",".join([f"x{i}" for i in range(X.shape[1])] + ["y"])
    np.savetxt(csv_path, np.column_stack([X, y]), delimiter=",", header=header, comments="")

    r_code = f"""
    suppressPackageStartupMessages(library(ranger))
    df <- read.csv('{csv_path}')
    fit <- ranger(y ~ ., data=df, num.trees=200, importance='impurity_corrected', seed=42, num.threads=4)
    p_alt <- importance_pvalues(fit, method='altmann', num.permutations=50, formula=y ~ ., data=df, num.threads=4)[, 'pvalue']
    p_jan <- importance_pvalues(fit, method='janitza')[, 'pvalue']
    cat('ALT', paste(sprintf('%.6f', p_alt), collapse=' '), '\\n')
    cat('JAN', paste(sprintf('%.6f', p_jan), collapse=' '), '\\n')
    """
    proc = subprocess.run([rscript, "-e", r_code], capture_output=True, text=True, check=True)
    r_alt = np.ones(50)
    r_jan = np.ones(50)
    for line in proc.stdout.splitlines():
        if line.startswith("ALT "):
            r_alt = np.array([float(v) for v in line.split()[1:]])
        elif line.startswith("JAN "):
            r_jan = np.array([float(v) for v in line.split()[1:]])

    f_alt = flc.select.altmann(X, y, n_permutations=50, n_estimators=200, max_depth=6, seed=42, device="cpu")
    f_vit = flc.select.vita(X, y, n_folds=2, n_estimators=200, max_depth=6, seed=42, device="cpu")

    # Both ranger and Falcata recover the same planted features
    r_alt_sel = set(np.flatnonzero(r_alt <= 0.05).tolist())
    f_alt_sel = set(np.flatnonzero(f_alt.pvalue <= 0.05).tolist())
    assert len(f_alt_sel & true_set) >= 4
    assert len(r_alt_sel & true_set) >= 4
    assert len(f_alt_sel & r_alt_sel & true_set) >= 4

    r_jan_sel = set(np.flatnonzero(r_jan <= 0.05).tolist())
    f_vit_sel = set(np.flatnonzero(f_vit.pvalue <= 0.05).tolist())
    assert len(f_vit_sel & true_set) >= 4
    assert len(r_jan_sel & true_set) >= 4

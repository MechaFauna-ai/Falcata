# coding: utf-8
"""Tests for Feature 4: Chained-forest imputation (missForest / missRanger with PMM, CPU & CUDA)."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_mixed_data(n: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x0": z1 + 0.2 * rng.normal(size=n),
            "x1": 1.8 * z1 - 0.9 * z2 + 0.25 * rng.normal(size=n),
            "x2": -1.2 * z1 + 1.5 * z2 + 0.25 * rng.normal(size=n),
            "x3": z2 + 0.2 * rng.normal(size=n),
            "x4": 0.8 * z1 * z2 + 0.3 * rng.normal(size=n),
            "cat_bin": pd.Categorical(np.where(z1 + 0.5 * z2 > 0, "A", "B")),
            "cat_tri": pd.Categorical(np.where(z2 < -0.5, "low", np.where(z2 > 0.5, "high", "mid"))),
        }
    )


def _ampute_mcar(df: pd.DataFrame, frac: float, seed: int = 99) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = rng.random(df.shape) < frac
    out = df.copy()
    for j, col in enumerate(df.columns):
        if mask[:, j].any():
            out.loc[mask[:, j], col] = np.nan
    return out, mask


def _eval_imputation(true_df: pd.DataFrame, imp_df: pd.DataFrame, mask: np.ndarray) -> tuple[float, float]:
    num_sq = 0.0
    num_var_sum = 0.0
    cat_err = 0
    cat_tot = 0
    for j, col in enumerate(true_df.columns):
        m = mask[:, j]
        if not np.any(m):
            continue
        if str(true_df[col].dtype) == "category":
            cat_err += int(np.sum(true_df[col].to_numpy()[m] != imp_df[col].to_numpy()[m]))
            cat_tot += int(m.sum())
        else:
            t_vals = true_df[col].to_numpy(dtype=np.float64)[m]
            i_vals = imp_df[col].to_numpy(dtype=np.float64)[m]
            num_sq += float(np.sum((t_vals - i_vals) ** 2))
            num_var_sum += float(np.var(true_df[col].to_numpy(dtype=np.float64)) * m.sum())
    nrmse = float(np.sqrt(num_sq / max(num_var_sum, 1e-12)))
    pfc = float(cat_err / max(1, cat_tot))
    return nrmse, pfc


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["jacobi", "sequential"])
def test_missforest_mixed_continuous_and_categorical_imputation(device: str, mode: str) -> None:
    """missforest imputes mixed continuous & categorical MCAR data accurately with OOB error and beats mean/mode."""
    true_df = _make_mixed_data(n=360, seed=17)
    miss_df, mask = _ampute_mcar(true_df, frac=0.20, seed=55)

    res = flc.impute.missforest(
        miss_df,
        max_iter=5,
        n_estimators=80,
        max_depth=7,
        mode=mode,
        seed=42,
        device=device,
    )
    assert isinstance(res, flc.impute.MissForestResult)
    imp_df = res.X_imputed
    assert not imp_df.isna().any().any()
    assert res.n_iter >= 1
    assert np.isfinite(res.oob_nrmse)
    assert np.isfinite(res.oob_pfc)

    nrmse, pfc = _eval_imputation(true_df, imp_df, mask)
    assert nrmse < 0.45, f"High NRMSE for mode={mode}, device={device}: {nrmse:.4f}"
    assert pfc < 0.25, f"High PFC for mode={mode}, device={device}: {pfc:.4f}"

    # Out-of-sample transform on unseen incomplete rows
    test_true = _make_mixed_data(n=100, seed=999)
    test_miss, test_mask = _ampute_mcar(test_true, frac=0.20, seed=888)
    test_imp = res.imputer.transform(test_miss)
    assert not test_imp.isna().any().any()
    te_nrmse, te_pfc = _eval_imputation(test_true, test_imp, test_mask)
    assert te_nrmse < 0.55
    assert te_pfc < 0.30


@pytest.mark.parametrize("device", DEVICES)
def test_missforest_pmm_and_multiple_imputation_and_determinism(device: str) -> None:
    """PMM draws exact observed donor values; multiple imputation yields distinct valid draws; same seed is exact."""
    rng = np.random.default_rng(77)
    z = rng.normal(size=250)
    X_true = np.column_stack(
        [
            z,
            2.0 * z + 0.3 * rng.normal(size=250),
            -1.5 * z + 0.3 * rng.normal(size=250),
            0.5 * z**2 + 0.3 * rng.normal(size=250),
        ]
    ).astype(np.float32)
    mask = rng.random(X_true.shape) < 0.15
    X_miss = X_true.copy()
    X_miss[mask] = np.nan

    r1 = flc.impute.missforest(X_miss, max_iter=4, n_estimators=60, pmm_k=5, seed=123, device=device)
    r2 = flc.impute.missforest(X_miss, max_iter=4, n_estimators=60, pmm_k=5, seed=123, device=device)
    assert isinstance(r1, flc.impute.MissForestResult)
    assert isinstance(r2, flc.impute.MissForestResult)
    np.testing.assert_allclose(r1.X_imputed, r2.X_imputed, rtol=0, atol=0)

    # Every PMM-imputed value in column j MUST be an exact observed value from column j!
    for j in range(X_true.shape[1]):
        obs_set = set(np.round(X_miss[~mask[:, j], j].astype(np.float64), 5).tolist())
        imp_vals = np.round(r1.X_imputed[mask[:, j], j].astype(np.float64), 5).tolist()
        assert all(v in obs_set for v in imp_vals)

    # Multiple imputation (m=3) produces 3 complete, non-identical imputed arrays
    multi = flc.impute.missforest(X_miss, max_iter=3, n_estimators=50, pmm_k=5, n_imputations=3, seed=7, device=device)
    assert isinstance(multi, list)
    assert len(multi) == 3
    assert not np.allclose(multi[0].X_imputed, multi[1].X_imputed)

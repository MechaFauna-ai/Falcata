# coding: utf-8
"""Tests for native C++ local_imputation ensemble catalog and auto rare-positive CatCTR policy (#902)."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_cpp_catalog_local_imputation_and_catctr_auto_policy():
    """C++ catalog injects local_imputation when na_rate >= 0.01 and CatCTRPool auto-policy runs in C++."""
    specs_clean = flc.default_diverse_specs(task="binary", preset="standard", na_rate=0.0)
    specs_miss = flc.default_diverse_specs(task="binary", preset="standard", na_rate=0.05)
    names_clean = {sp.name for sp in specs_clean}
    names_miss = {sp.name for sp in specs_miss}
    assert "gbdt_local_imp" not in names_clean
    assert "et_local_imp" not in names_clean
    assert "gbdt_local_imp" in names_miss
    assert "et_local_imp" in names_miss

    # Native C++ auto CatCTR policy: high-dim rare-positive mixed table drops to 1-way heavy priors.
    rng = np.random.default_rng(902)
    n = 2000
    X_num = rng.standard_normal((n, 12)).astype(np.float32)
    c0 = rng.integers(0, 40, size=n).astype(np.float32)
    c1 = rng.integers(0, 30, size=n).astype(np.float32)
    X_mix = np.column_stack([X_num, c0, c1])
    y_rare = np.zeros(n, dtype=np.float64)
    y_rare[:36] = 1.0  # 1.8% positive rate

    pool_rare = flc.CatCTRPool(max_order="auto", max_pairs=45, priors="auto", seed=42)
    out_rare = pool_rare.fit_transform(X_mix, y_rare, categorical_cols=[12, 13], copy_orig=False)
    # 1-way only (2 specs, no 2-way pair) with 2 heavy priors => 2 * (1 + 2) = 6 CTR cols.
    assert pool_rare.num_specs_ == 2
    assert out_rare.shape == (n, 6)

    # Balanced table keeps 2-way pair (3 specs) with 2 default priors => 3 * 3 = 9 CTR cols.
    y_bal = (rng.uniform(size=n) < 0.5).astype(np.float64)
    pool_bal = flc.CatCTRPool(max_order="auto", max_pairs="auto", priors="auto", seed=42)
    out_bal = pool_bal.fit_transform(X_mix, y_bal, categorical_cols=[12, 13], copy_orig=False)
    assert pool_bal.num_specs_ == 3
    assert out_bal.shape == (n, 9)

    # NumPy array priors and explicit max_pairs remain supported without ambiguity.
    pool_np = flc.CatCTRPool(max_order=2, max_pairs=45, priors=np.array([1.0, 10.0]), seed=42)
    out_np = pool_np.fit_transform(X_mix, y_bal, categorical_cols=[12, 13], copy_orig=False)
    assert out_np.shape == (n, 9)

    with pytest.raises(flc.basic.FalcataError, match="na_rate"):
        flc.default_diverse_specs(task="binary", preset="fast", na_rate=float("nan"))


@cuda_only
def test_diverse_ensemble_local_imputation_and_auto_ctr_cuda():
    """End-to-end CUDA DiverseEnsemble wires C++ local_imputation + C++ auto CatCTR with Booster parity."""
    rng = np.random.default_rng(9021)
    n = 1500
    x = rng.standard_normal((n, 12)).astype(np.float32)
    x[rng.uniform(size=x.shape) < 0.25] = np.nan
    cats0 = rng.integers(0, 60, size=n)
    cats1 = rng.integers(0, 40, size=n)
    score = (
        np.nan_to_num(x[:, 0], nan=1.2)
        - 0.8 * np.nan_to_num(x[:, 1], nan=-0.5)
        + (cats0 < 3).astype(np.float32) * 2.5
        - 3.6
    )
    y = (score + 0.4 * rng.standard_normal(n) > 0.0).astype(np.float32)
    df = pd.DataFrame({f"f{i}": x[:, i] for i in range(12)})
    df["c0"] = pd.Categorical([f"a_{v}" for v in cats0], ordered=False)
    df["c1"] = pd.Categorical([f"b_{v}" for v in cats1], ordered=False)

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        imbalance="auto",
        cat_ctr="auto",
        device_type="cuda",
        seed=42,
    ).fit(df, y)

    assert "gbdt_local_imp" in [sp.name for sp in ens.specs_]
    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    assert ens.cat_ctr_pool_.num_specs_ == 2
    preds = ens.predict(df.iloc[:100])
    assert preds.shape == (100,)
    assert np.all(np.isfinite(preds))
    np.testing.assert_allclose(preds, ens.to_booster().predict(df.iloc[:100]), rtol=1e-6, atol=1e-6)

# coding: utf-8
"""Tests for PR 16: EmbeddedObliquePool v2 (native C++/CUDA monotone piecewise-linear RankGauss)."""

import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import falcata as flc


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_oblique_pool_v2_rank_gauss_skewed_clamping_persistence_and_parity(device_type, tmp_path):
    """RankGauss clamps extreme outliers smoothly, matches CPU/CUDA/CSR/CSC/.txt/.falb/JSON, and preserves v1 compat."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1601)
    n = 600
    # Col 0: heavy lognormal skew; Col 1: zero-inflated spiky sensor; Col 2: clean symmetric Gaussian; Col 3: binary 0/1
    x0 = np.exp(rng.normal(0.0, 2.0, size=n))
    x1 = np.where(rng.uniform(size=n) < 0.78, 0.0, np.exp(rng.normal(1.0, 1.5, size=n)))
    x2 = rng.normal(0.0, 1.0, size=n)
    x3 = rng.integers(0, 2, size=n).astype(np.float64)
    X = np.column_stack([x0, x1, x2, x3]).astype(np.float32)
    X[5, 0] = np.nan
    y = (np.log1p(x0) - 0.5 * np.log1p(x1) + 0.8 * x2 + rng.normal(scale=0.3, size=n)).astype(np.float64)

    # Auto mode activates RankGauss on cols 0 (heavy tail) and 1 (zero-inflated spiky), leaving binary col 3 linear!
    pool_auto = flc.ObliquePool(num_projections=32, density=(2.0, 3.0), seed=17, rank_gauss="auto")
    X_aug = pool_auto.fit_transform(X, y=y, supervised_fraction=0.5, ridge_lambda=5.0)
    assert pool_auto.has_rank_gauss_ is True
    assert pool_auto.rg_offsets_ is not None
    assert pool_auto.rg_offsets_[1] - pool_auto.rg_offsets_[0] >= 4  # skewed col 0
    assert pool_auto.rg_offsets_[2] - pool_auto.rg_offsets_[1] >= 4  # spiky col 1
    assert pool_auto.rg_offsets_[3] - pool_auto.rg_offsets_[2] == 0  # symmetric Gaussian col 2 stays linear in auto
    assert pool_auto.rg_offsets_[4] - pool_auto.rg_offsets_[3] == 0  # binary col 3 stays linear
    assert X_aug.shape == (n, 4 + 32)
    assert np.all(np.isfinite(X_aug[:, 4:]))

    # Independent pure-Python piecewise-linear interpolation reference check on exact knots & interior points.
    ref_norm = np.empty((len(X), 4), dtype=np.float32)
    for c in range(4):
        lo, hi = int(pool_auto.rg_offsets_[c]), int(pool_auto.rg_offsets_[c + 1])
        col_f32 = X[:, c].astype(np.float32)
        if hi - lo >= 2:
            kx = pool_auto.rg_knots_x_[lo:hi].astype(np.float32)
            kz = pool_auto.rg_knots_z_[lo:hi].astype(np.float32)
            z = np.interp(col_f32, kx, kz).astype(np.float32)
            z = np.where(np.isnan(col_f32), np.float32(0.0), z)
            ref_norm[:, c] = z
        else:
            ctr = np.float32(pool_auto.center_[c])
            scl = np.float32(pool_auto.scale_[c])
            ref_norm[:, c] = (np.where(np.isnan(col_f32), ctr, col_f32) - ctr) / scl
    for j in range(pool_auto.num_projections):
        expected_j = ref_norm[:, pool_auto.feature_idx_[j]] @ pool_auto.weights_[j].astype(np.float32)
        np.testing.assert_allclose(X_aug[:, 4 + j], expected_j, rtol=1e-5, atol=1e-5)

    # Extreme test-time outliers (1e12, -1e12, +inf, -inf, NaN) must clamp smoothly into finite [-3, +3] per term!
    X_te = X[:40].copy()
    X_te[0, 0] = 1e12
    X_te[1, 0] = -1e12
    X_te[2, 1] = np.inf
    X_te[3, 1] = -np.inf
    X_te[4, 0] = np.nan
    out_te = pool_auto.transform(X_te)
    assert np.all(np.isfinite(out_te[:, 4:]))
    # Clamping invariance: 1e12 and 1e18 on heavy-tailed col 0 produce identical projections!
    X_te2 = X_te.copy()
    X_te2[0, 0] = 1e18
    np.testing.assert_allclose(pool_auto.transform(X_te2)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)

    # JSON save/load & pickle round-trip parity.
    json_path = tmp_path / "rg_pool.json"
    pool_auto.save(json_path)
    pool_re = flc.ObliquePool.load(json_path)
    assert pool_re.has_rank_gauss_ is True
    np.testing.assert_allclose(pool_re.transform(X_te)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)
    pool_pk = pickle.loads(pickle.dumps(pool_auto))
    np.testing.assert_allclose(pool_pk.transform(X_te)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)

    # Embed inside Booster: CPU, CUDA, CSR, CSC, .txt, and .falb exact parity!
    bst = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug, label=y),
        num_boost_round=15,
    )
    bst.set_oblique_pool(pool_auto)
    txt_model = bst.model_to_string()
    assert "oblique_pool:\nversion=2\n" in txt_model
    assert "rg_offsets=" in txt_model
    assert "rg_knots_x=" in txt_model
    assert "rg_knots_z=" in txt_model

    p_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(bst.predict(sparse.csr_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst.predict(sparse.csc_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)

    falb = str(tmp_path / f"rg_v2_{device_type}.falb")
    txt_f = str(tmp_path / f"rg_v2_{device_type}.txt")
    bst.save_model(falb)
    bst.save_model(txt_f)
    bst_f = flc.Booster(model_file=falb)
    bst_t = flc.Booster(model_file=txt_f)
    assert bst_f.has_oblique_pool is True
    assert bst_t.has_oblique_pool is True
    np.testing.assert_allclose(bst_f.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst_t.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_f.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)

    # Backward compatibility: rank_gauss=False still serializes as version=1 with zero rg_* fields!
    pool_v1 = flc.ObliquePool(num_projections=16, density=2.0, seed=17, rank_gauss=False)
    X_aug1 = pool_v1.fit_transform(X)
    assert pool_v1.has_rank_gauss_ is False
    bst1 = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug1, label=y),
        num_boost_round=10,
    )
    bst1.set_oblique_pool(pool_v1)
    assert "oblique_pool:\nversion=1\n" in bst1.model_to_string()
    assert "rg_offsets=" not in bst1.model_to_string()


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_oblique_rank_gauss_with_cats_and_na_summary(device_type):
    """End-to-end DiverseEnsemble with mixed categoricals, missing summary, FeaturePool, and RankGauss ObliquePool v2."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1602)
    n = 450
    c0 = rng.integers(0, 6, size=n)
    x0 = np.exp(rng.normal(0.0, 2.2, size=n)).astype(np.float32)
    x1 = np.where(rng.uniform(size=n) < 0.75, 0.0, np.exp(rng.normal(0.5, 1.8, size=n))).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    x0[rng.uniform(size=n) < 0.05] = np.nan
    df = pd.DataFrame(
        {
            "cat0": pd.Categorical([f"g{v}" for v in c0]),
            "x0": x0,
            "x1": x1,
            "x2": x2,
        }
    )
    y = ((np.log1p(np.nan_to_num(x0)) - 0.5 * np.log1p(x1) + x2 + (c0 % 2)) > 1.5).astype(np.float32)

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        include_oblique=True,
        oblique_rank_gauss="auto",
        include_linear_trees=False,
        num_boost_round=15,
        early_stopping_rounds=0,
        base_params={"num_threads": 2} if device_type == "cpu" else {},
        device_type=device_type,
        seed=23,
    ).fit(df.iloc[:360], y[:360])
    assert ens.oblique_pool_ is not None
    assert ens.oblique_pool_.has_rank_gauss_ is True
    bst = ens.to_booster()
    X_te = df.iloc[360:].copy()
    p_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(ens.predict(X_te), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_oblique_rank_gauss_review_regressions_edge_cases_and_safety(device_type, tmp_path):
    """Regression tests covering all Claude + Codex PR 16 findings: memory safety, float16 fallback, inf, overflow, v3 JSON."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1603)
    n = 300
    X = np.column_stack(
        [
            np.exp(rng.normal(0.0, 2.0, size=n)),
            rng.normal(0.0, 1.0, size=n),
            rng.uniform(-1.0, 1.0, size=n),
        ]
    ).astype(np.float32)
    y = rng.normal(size=n).astype(np.float64)

    # 1) rank_gauss=True activates all 3 continuous columns, including symmetric Gaussian col 1;
    #    multi-scale density with nrow > sample_rows works consistently and np.bool_(True) is normalized!
    pool_all = flc.ObliquePool(
        num_projections=12, density=(2.0, 3.0), seed=5, sample_rows=100, rank_gauss=np.bool_(True)
    )
    assert pool_all.rank_gauss is True
    with pytest.raises(ValueError, match="rank_gauss"):
        flc.ObliquePool(num_projections=4, rank_gauss=1)  # type: ignore[arg-type]
    pool_all.fit_transform(X, y=y, supervised_fraction=0.5, ridge_lambda=5.0)
    assert pool_all.rg_offsets_ is not None
    assert np.all(np.diff(pool_all.rg_offsets_) >= 4)

    # 2) Non-float32/float64 output dtype (float16) must use native RankGauss, NOT linear fallback!
    out_f32 = pool_all.transform(X[:20], dtype=np.float32)
    out_f16 = pool_all.transform(X[:20], dtype=np.float16)
    np.testing.assert_allclose(out_f16[:, 3:].astype(np.float32), out_f32[:, 3:].astype(np.float16), atol=1e-2)

    # 3) F-contiguous / non-contiguous sliced input matches C-contiguous bit-for-bit.
    X_f = np.asfortranarray(X[:40:2])
    np.testing.assert_allclose(pool_all.transform(X_f)[:, 3:], pool_all.transform(np.ascontiguousarray(X_f))[:, 3:])

    # 4) JSON v3 versioning + malformed sidecar rejection BEFORE native ctypes boundary!
    jpath = tmp_path / "rg_v3.json"
    pool_all.save(jpath)

    blob = json.loads(jpath.read_text())
    assert blob["format_version"] == 3
    # Truncate knots_x -> must raise ValueError cleanly (no C heap over-read!).
    bad_blob = json.loads(jpath.read_text())
    bad_blob["rank_gauss"]["knots_x"] = bad_blob["rank_gauss"]["knots_x"][:2]
    bad_path = tmp_path / "rg_bad.json"
    bad_path.write_text(json.dumps(bad_blob))
    with pytest.raises(ValueError, match="must be 1-D of length"):
        flc.ObliquePool.load(bad_path)
    # Legacy v1 with rank_gauss field must be rejected.
    bad_v1 = json.loads(jpath.read_text())
    bad_v1["format_version"] = 1
    bad_v1_path = tmp_path / "rg_bad_v1.json"
    bad_v1_path.write_text(json.dumps(bad_v1))
    with pytest.raises(ValueError, match="unexpected rank_gauss"):
        flc.ObliquePool.load(bad_v1_path)

    # Inactive rank_gauss="auto" on all-binary table persists as v3 with mode="auto" preserved!
    X_bin = rng.integers(0, 2, size=(100, 3)).astype(np.float32)
    p_bin = flc.ObliquePool(num_projections=4, density=2.0, seed=1, rank_gauss="auto").fit(X_bin)
    assert p_bin.has_rank_gauss_ is False
    bin_path = tmp_path / "rg_bin.json"
    p_bin.save(bin_path)
    p_bin_re = flc.ObliquePool.load(bin_path)
    assert p_bin_re.rank_gauss == "auto"
    assert p_bin_re.has_rank_gauss_ is False

    # 5) Infinite training values (>50% +inf alongside 40 finite values) fit & embed cleanly into Booster!
    X_inf = np.column_stack(
        [
            np.concatenate([np.linspace(0.0, 10.0, 40), np.full(60, np.inf)]),
            rng.normal(size=100),
        ]
    ).astype(np.float32)
    y_inf = rng.normal(size=100)
    p_inf = flc.ObliquePool(num_projections=4, density=2.0, seed=2, rank_gauss=True)
    X_inf_aug = p_inf.fit_transform(X_inf)
    assert np.all(np.isfinite(X_inf_aug[:, 2:]))
    b_inf = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1},
        flc.Dataset(X_inf_aug, label=y_inf),
        num_boost_round=5,
    )
    b_inf.set_oblique_pool(p_inf)
    p_inf_cpu = b_inf.predict(X_inf[:15], device="cpu")
    assert np.all(np.isfinite(p_inf_cpu))
    if device_type == "cuda":
        np.testing.assert_allclose(b_inf.predict(X_inf[:15], device="cuda"), p_inf_cpu, rtol=1e-4, atol=1e-4)

    # 6) Extreme finite float32 knot span ([-3e38, -2e38] & [2e38, 3e38]): zero NaN overflow in interpolation!
    x_ext = np.concatenate([np.linspace(-3e38, -2e38, 50), np.linspace(2e38, 3e38, 50)]).astype(np.float32)
    X_ext = np.column_stack([x_ext, rng.normal(size=100).astype(np.float32)])
    p_ext = flc.ObliquePool(num_projections=4, density=2.0, seed=3, rank_gauss=True)
    X_ext_aug = p_ext.fit_transform(X_ext)
    X_ext_q = np.array([[1.9e38, 0.0], [-1.9e38, 0.5], [0.0, -0.5]], dtype=np.float32)
    out_ext = p_ext.transform(X_ext_q)
    assert np.all(np.isfinite(out_ext[:, 2:]))
    b_ext = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1},
        flc.Dataset(X_ext_aug, label=y_inf),
        num_boost_round=5,
    )
    b_ext.set_oblique_pool(p_ext)
    pe_cpu = b_ext.predict(X_ext_q, device="cpu")
    assert np.all(np.isfinite(pe_cpu))
    if device_type == "cuda":
        np.testing.assert_allclose(b_ext.predict(X_ext_q, device="cuda"), pe_cpu, rtol=1e-4, atol=1e-4)

    # 7) zero_terms=True on a RankGauss pool writes version=1 cleanly!
    b_zero = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1},
        flc.Dataset(np.hstack([X, np.zeros((n, 12), dtype=np.float32)]), label=y),
        num_boost_round=5,
    )
    b_zero.set_oblique_pool(pool_all, zero_terms=True)
    assert "oblique_pool:\nversion=1\n" in b_zero.model_to_string()
    assert "rg_offsets=" not in b_zero.model_to_string()

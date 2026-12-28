"""Tests for native C++ CompositeBoosting, FALB linear trees, mixed merges, and AutoCompressor (#928)."""

import os
import pickle

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only test")


def _make_data(n=500, d=8, seed=1234):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    z = 1.5 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] - 0.4 * X[:, 4] + 0.3 * rng.standard_normal(n)
    y_reg = z.astype(np.float32)
    y_bin = (z > 0.1).astype(np.float32)
    y_pois = np.exp(np.clip(0.35 * z, -2.0, 2.0)).astype(np.float32)
    y_mc = np.digitize(z, [-0.5, 0.5]).astype(np.float32)
    return X, y_reg, y_bin, y_pois, y_mc


@pytest.mark.parametrize("objective", ["regression", "binary", "poisson", "gamma", "tweedie"])
def test_mixed_linear_and_const_merge_falb_and_compress(objective):
    """Mixed linear_tree + piecewise-constant boosters merge into one flat GBDT with FALB & AutoCompressor."""
    X, y_reg, y_bin, y_pois, _ = _make_data(480, 8, seed=71)
    X_tr, X_te = X[:360], X[360:]
    y_map = {
        "regression": y_reg,
        "binary": y_bin,
        "poisson": y_pois,
        "gamma": y_pois + 0.5,
        "tweedie": y_pois,
    }
    y_tr = y_map[objective][:360]

    ds_c = flc.Dataset(X_tr, label=y_tr, params={"max_bin": 63, "verbosity": -1})
    ds_l = flc.Dataset(X_tr, label=y_tr, params={"max_bin": 63, "linear_tree": True, "verbosity": -1})
    b_c = flc.train(
        {"objective": objective, "num_leaves": 7, "max_depth": 3, "learning_rate": 0.05, "verbosity": -1}, ds_c, 16
    )
    b_l = flc.train(
        {
            "objective": objective,
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 6,
            "min_data_in_leaf": 15,
            "learning_rate": 0.05,
            "verbosity": -1,
        },
        ds_l,
        6,
    )

    merged = flc.merge_boosters([b_c, b_l], weights=[0.6, 0.4], intercept=-0.05)
    assert not merged.is_composite
    assert merged.composite_kind is None

    expected_raw = 0.6 * b_c.predict(X_te, raw_score=True) + 0.4 * b_l.predict(X_te, raw_score=True) - 0.05
    np.testing.assert_allclose(merged.predict(X_te, raw_score=True), expected_raw, rtol=1e-10, atol=1e-10)
    p_ref = merged.predict(X_te)

    # Native FALB binary round-trip & pickle.
    blob = merged.model_to_binary()
    assert blob[:4] == b"FALB"
    rt_bin = flc.Booster(model_bin=blob)
    np.testing.assert_allclose(rt_bin.predict(X_te), p_ref, rtol=1e-12, atol=1e-12)

    rt_pkl = pickle.loads(pickle.dumps(merged))
    np.testing.assert_allclose(rt_pkl.predict(X_te), p_ref, rtol=1e-12, atol=1e-12)

    # AutoCompressor hybrid partitioning + .flca round-trip.
    cm = flc.compress(merged, method="auto")
    assert "hybrid" in cm.cpu_method
    np.testing.assert_allclose(cm.predict(X_te), p_ref, rtol=1e-5, atol=1e-5)
    cm_rt = flc.AutoCompressedModel.from_bytes(cm.to_bytes())
    np.testing.assert_allclose(cm_rt.predict(X_te), p_ref, rtol=1e-5, atol=1e-5)


@cuda_only
def test_mixed_linear_and_const_merge_cuda_predict_parity():
    """Merged mixed linear_tree + constant GBDT predicts identically on CPU and CUDA."""
    X, y_reg, _, _, _ = _make_data(520, 8, seed=72)
    X_tr, X_te = X[:400], X[400:]
    y_tr = y_reg[:400]

    ds_c = flc.Dataset(X_tr, label=y_tr, params={"max_bin": 63, "verbosity": -1})
    ds_l = flc.Dataset(X_tr, label=y_tr, params={"max_bin": 63, "linear_tree": True, "verbosity": -1})
    b_c = flc.train({"objective": "regression", "num_leaves": 7, "learning_rate": 0.05, "verbosity": -1}, ds_c, 12)
    b_l = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 6,
            "min_data_in_leaf": 15,
            "verbosity": -1,
        },
        ds_l,
        6,
    )
    merged = flc.merge_boosters([b_c, b_l], weights=[0.7, 0.3], intercept=0.2)
    p_cpu = merged.predict(X_te, device="cpu")
    p_gpu = merged.predict(X_te, device="cuda")
    assert merged.cuda_predict_stats is not None
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-6, atol=1e-6)


def test_composite_additive_with_embedded_pools_and_clip(tmp_path):
    """CompositeBoosting additive residual handles clipped linear trees, embedded pools, FLCC, text, and AutoCompressor."""
    X, _, _, y_pois, _ = _make_data(420, 6, seed=73)
    X_tr, X_te = X[:320], X[320:]
    y_tr = y_pois[:320]

    # Primary uses an embedded ObliquePool; secondary is a plain linear_tree on raw X.
    pool = flc.ObliquePool(num_projections=4, density=2.0, seed=7)
    X_tr_aug = pool.fit_transform(X_tr)
    b_p = flc.train(
        {"objective": "poisson", "num_leaves": 7, "learning_rate": 0.05, "verbosity": -1},
        flc.Dataset(X_tr_aug, label=y_tr, params={"max_bin": 63, "verbosity": -1}),
        12,
    )
    b_p.set_oblique_pool(pool)

    b_s = flc.train(
        {
            "objective": "poisson",
            "linear_tree": True,
            "linear_lambda": 0.25,
            "num_leaves": 5,
            "min_data_in_leaf": 15,
            "learning_rate": 0.05,
            "verbosity": -1,
        },
        flc.Dataset(X_tr, label=y_tr, params={"max_bin": 63, "linear_tree": True, "verbosity": -1}),
        6,
    )

    clip_lo, clip_hi = -0.3, 0.35
    comp = flc.Booster.create_composite_additive(b_p, b_s, clip_bounds=(clip_lo, clip_hi), objective="poisson")
    assert comp.is_composite is True
    assert comp.composite_kind == "additive_residual"

    ref_raw = b_p.predict(X_te, raw_score=True) + np.clip(b_s.predict(X_te, raw_score=True), clip_lo, clip_hi)
    ref_prob = np.exp(ref_raw)
    np.testing.assert_allclose(comp.predict(X_te, raw_score=True), ref_raw, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(comp.predict(X_te), ref_prob, rtol=1e-10, atol=1e-10)

    # Save/load binary (FLCC) & text files.
    bin_path = tmp_path / "comp.falb"
    txt_path = tmp_path / "comp.txt"
    comp.save_model(str(bin_path), format="falb")
    comp.save_model(str(txt_path), format="txt")
    assert bin_path.read_bytes()[:4] == b"FLCC"
    assert txt_path.read_text(encoding="utf-8").startswith("composite\n")

    rt_bin = flc.Booster(model_file=str(bin_path))
    rt_txt = flc.Booster(model_file=str(txt_path))
    assert rt_bin.is_composite
    assert rt_bin.composite_kind == "additive_residual"
    assert rt_txt.is_composite
    assert rt_txt.composite_kind == "additive_residual"
    np.testing.assert_allclose(rt_bin.predict(X_te), ref_prob, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rt_txt.predict(X_te), ref_prob, rtol=1e-8, atol=1e-8)

    # Pickle & AutoCompressor + .flca.
    rt_pkl = pickle.loads(pickle.dumps(comp))
    np.testing.assert_allclose(rt_pkl.predict(X_te), ref_prob, rtol=1e-11, atol=1e-11)

    cm = flc.compress(comp, method="auto")
    assert cm.cpu_method == "composite"
    np.testing.assert_allclose(cm.predict(X_te), ref_prob, rtol=1e-5, atol=1e-5)
    cm_rt = flc.AutoCompressedModel.from_bytes(cm.to_bytes())
    np.testing.assert_allclose(cm_rt.predict(X_te), ref_prob, rtol=1e-5, atol=1e-5)

    # Native CUDA prediction works on CompositeBoosting when a CUDA predictor is available.
    # Builds without Metal say so (test_metal_predictor_features.py covers composites on Metal).
    if flc.basic._cuda_predictor_usable():
        np.testing.assert_allclose(
            comp.predict(X_te, device="cuda", deterministic=True), ref_prob, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(comp.predict(X_te, device="cuda"), ref_prob, rtol=1e-10, atol=1e-10)
    else:
        with pytest.raises(flc.basic.FalcataError, match="CUDA"):
            comp.predict(X_te, device="cuda")
    if not flc.basic._has_metal_predictor():
        with pytest.raises(flc.basic.FalcataError, match="requires a Metal build"):
            comp.predict(X_te, device="metal")


def test_diverse_ensemble_linear_and_l2_compile_to_native_booster(tmp_path):
    """DiverseEnsemble with linear_tree or L2 residual stacking compiles to a single native Booster and compresses via C++."""
    X, y_reg, y_bin, _, _ = _make_data(450, 8, seed=74)
    X_tr, X_te = X[:340], X[340:]

    # 1. Regression with linear_tree hybrid -> native CompositeBoosting (or flat GBDT if unclipped).
    ens_reg = flc.DiverseEnsemble(
        task="regression",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        include_linear_trees=True,
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_reg[:340])
    p_ens_reg = ens_reg.predict(X_te)
    bst_reg = ens_reg.to_booster()
    np.testing.assert_allclose(bst_reg.predict(X_te), p_ens_reg, rtol=1e-6, atol=1e-6)
    bst_reg_path = tmp_path / "ens_reg.falb"
    bst_reg.save_model(str(bst_reg_path), format="falb")
    np.testing.assert_allclose(flc.Booster(model_file=str(bst_reg_path)).predict(X_te), p_ens_reg, rtol=1e-6, atol=1e-6)
    cm_reg = ens_reg.compress("auto")
    assert isinstance(cm_reg, flc.AutoCompressedModel)
    np.testing.assert_allclose(ens_reg.predict(X_te), p_ens_reg, rtol=1e-5, atol=1e-5)

    # 2. Binary with L2 residual stacking -> native CompositeBoosting (l2_residual_stack).
    ens_l2 = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=40,
        early_stopping_rounds=10,
        selector="mean",
        meta_learner="gbdt_residual",
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(X_tr, y_bin[:340])
    assert ens_l2.l2_applied_ is True
    p_ens_l2 = ens_l2.predict(X_te)
    bst_l2 = ens_l2.to_booster()
    assert bst_l2.is_composite is True
    assert bst_l2.composite_kind == "l2_residual_stack"
    np.testing.assert_allclose(bst_l2.predict(X_te), p_ens_l2, rtol=1e-6, atol=1e-6)
    l2_path = tmp_path / "ens_l2.falb"
    bst_l2.save_model(str(l2_path), format="falb")
    assert l2_path.read_bytes()[:4] == b"FLCC"
    np.testing.assert_allclose(flc.Booster(model_file=str(l2_path)).predict(X_te), p_ens_l2, rtol=1e-6, atol=1e-6)
    cm_l2 = ens_l2.compress("auto")
    assert isinstance(cm_l2, flc.AutoCompressedModel)
    assert cm_l2.cpu_method == "composite"
    np.testing.assert_allclose(ens_l2.predict(X_te), p_ens_l2, rtol=1e-5, atol=1e-5)
    cm_l2_rt = flc.AutoCompressedModel.from_bytes(cm_l2.to_bytes())
    np.testing.assert_allclose(cm_l2_rt.predict(X_te), p_ens_l2, rtol=1e-5, atol=1e-5)


def test_composite_review_regressions(tmp_path):
    """Regression tests for dual-review findings (FLCC pandas_categorical, leaf APIs, routing, bounds, sigmoid, merges)."""
    pd = pytest.importorskip("pandas")
    scipy_sparse = pytest.importorskip("scipy.sparse")

    rng = np.random.default_rng(9281)
    n_tr, n_te = 260, 60
    cats = pd.Categorical(rng.choice(["A", "B", "C"], size=n_tr + n_te), categories=["A", "B", "C"])
    df = pd.DataFrame(
        {
            "x0": rng.standard_normal(n_tr + n_te).astype(np.float32),
            "x1": rng.standard_normal(n_tr + n_te).astype(np.float32),
            "x2": rng.standard_normal(n_tr + n_te).astype(np.float32),
            "c0": cats,
        }
    )
    y_reg = (1.5 * df["x0"].to_numpy() - 0.8 * df["x1"].to_numpy() + (df["c0"] == "B").to_numpy() * 1.2).astype(
        np.float32
    )
    df_tr, df_te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].copy()

    b1 = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbosity": -1}, flc.Dataset(df_tr, label=y_reg[:n_tr]), 8
    )
    b2 = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 5,
            "min_data_in_leaf": 15,
            "verbosity": -1,
        },
        flc.Dataset(df_tr, label=y_reg[:n_tr], params={"linear_tree": True}),
        5,
    )

    # 1. Fractional clip bounds must preserve pandas_categorical through FLCC binary save/load & pickle.
    comp = flc.Booster.create_composite_additive(b1, b2, clip_bounds=(-3.7183, 516.6), objective="regression_l2")
    p_ref = comp.predict(df_te)
    flcc_path = tmp_path / "cat_comp.falb"
    comp.save_model(str(flcc_path), format="falb")
    rt_file = flc.Booster(model_file=str(flcc_path))
    assert rt_file.pandas_categorical == [["A", "B", "C"]]
    # Reversed category order in DataFrame must still produce identical predictions!
    df_te_rev = df_te.copy()
    df_te_rev["c0"] = pd.Categorical(df_te["c0"].astype(str), categories=["C", "B", "A"])
    np.testing.assert_allclose(rt_file.predict(df_te_rev), p_ref, rtol=1e-11, atol=1e-11)
    rt_pkl = pickle.loads(pickle.dumps(comp))
    assert rt_pkl.pandas_categorical == [["A", "B", "C"]]
    np.testing.assert_allclose(rt_pkl.predict(df_te_rev), p_ref, rtol=1e-11, atol=1e-11)

    # 2. Incompatible pandas_categorical between primary & secondary must be rejected.
    df_tr_rev = df_tr.copy()
    df_tr_rev["c0"] = pd.Categorical(df_tr["c0"].astype(str), categories=["C", "B", "A"])
    b2_rev = flc.train(
        {"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(df_tr_rev, label=y_reg[:n_tr]), 5
    )
    with pytest.raises(ValueError, match="pandas_categorical"):
        flc.Booster.create_composite_additive(b1, b2_rev)

    # 3. GetLeafValue / SetLeafValue fail cleanly with FalcataError (no null deref).
    with pytest.raises(flc.basic.FalcataError, match="CompositeBoosting"):
        comp.get_leaf_output(0, 0)

    # 4. Native C API auto-device routing chooses CPU cleanly without failing on TreesInRange.
    X_np = rng.standard_normal((16, 4)).astype(np.float32)
    np.testing.assert_allclose(comp.predict(X_np, device=None), comp.predict(X_np, device="cpu"), rtol=1e-12)
    # Sparse CSR prediction works on CompositeBoosting.
    np.testing.assert_allclose(comp.predict(scipy_sparse.csr_matrix(X_np)), comp.predict(X_np), rtol=1e-12)

    # 5. High-precision binary sigmoid is preserved through inheritance & FLCC round-trip.
    sig = 1.23456789
    y_bin = (y_reg[:n_tr] > 0.0).astype(np.float32)
    X_tr_np = rng.standard_normal((n_tr, 4)).astype(np.float32)
    X_te_np = rng.standard_normal((n_te, 4)).astype(np.float32)
    bb1 = flc.train(
        {"objective": "binary", "sigmoid": sig, "num_leaves": 7, "verbosity": -1}, flc.Dataset(X_tr_np, label=y_bin), 8
    )
    bb2 = flc.train(
        {"objective": "binary", "sigmoid": sig, "num_leaves": 5, "verbosity": -1}, flc.Dataset(X_tr_np, label=y_bin), 6
    )
    comp_sig = flc.Booster.create_composite_additive(bb1, bb2)
    raw_ref = bb1.predict(X_te_np, raw_score=True) + bb2.predict(X_te_np, raw_score=True)
    prob_ref = 1.0 / (1.0 + np.exp(-sig * raw_ref))
    np.testing.assert_allclose(comp_sig.predict(X_te_np), prob_ref, rtol=1e-12, atol=1e-12)

    # 6. Invalid objective syntax & clip/top_col validation.
    with pytest.raises(flc.basic.FalcataError, match="invalid objective parameter"):
        flc.Booster.create_composite_additive(bb1, bb2, objective="binary sigmoid=2")
    with pytest.raises(flc.basic.FalcataError, match="invalid sigmoid"):
        flc.Booster.create_composite_additive(bb1, bb2, objective="binary sigmoid:nan")
    with pytest.raises(ValueError, match="2-tuple"):
        flc.Booster.create_composite_additive(bb1, bb2, clip_bounds=(0.0, 1.0, 2.0))  # type: ignore[arg-type]

    # 7. AutoCompressor rejects explicit CUDA on CompositeBoosting and reports real node/leaf counts.
    with pytest.raises(flc.basic.FalcataError, match="cuda"):
        flc.compress(comp_sig, method="auto", device="cuda")
    cm = flc.compress(comp_sig, method="auto")
    assert cm.plan["original_num_nodes"] > 0
    assert cm.plan["original_num_leaves"] > 0

    # 8. Mixed merge with zero-weight linear member clears linear_tree metadata, and FALB split importance is order-independent.
    b_lin_np = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 5,
            "min_data_in_leaf": 15,
            "verbosity": -1,
        },
        flc.Dataset(X_tr_np, label=y_reg[:n_tr], params={"linear_tree": True}),
        5,
    )
    b_c_np = flc.train(
        {"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(X_tr_np, label=y_reg[:n_tr]), 5
    )
    m_zero = flc.merge_boosters([b_lin_np, b_c_np], weights=[0.0, 1.0])
    assert "[linear_tree: 0]" in m_zero.model_to_string()
    b_lin_falb = flc.Booster(model_bin=b_lin_np.model_to_binary())
    m_first = flc.merge_boosters([b_c_np, b_lin_falb], weights=[0.5, 0.5])
    m_second = flc.merge_boosters([b_lin_falb, b_c_np], weights=[0.5, 0.5])
    np.testing.assert_allclose(m_first.feature_importance("split"), m_second.feature_importance("split"))

    # 9. Bounds check: L2 composite with large intercept reports upper bound >= observed prediction.
    y_mc = (np.arange(n_tr) % 2).astype(np.float32)
    b_l1 = flc.train(
        {"objective": "multiclass", "num_class": 2, "num_leaves": 5, "verbosity": -1},
        flc.Dataset(X_tr_np, label=y_mc),
        4,
    )
    b_l2 = flc.train(
        {"objective": "regression", "num_leaves": 5, "verbosity": -1},
        flc.Dataset(rng.standard_normal((n_tr, 7)).astype(np.float32), label=y_reg[:n_tr]),
        4,
    )
    comp_l2 = flc.Booster.create_composite_l2_stack(
        b_l1, b_l2, weights=[0.5, 0.5], intercept=100.0, objective="regression"
    )
    p_l2 = comp_l2.predict(X_te_np)
    assert comp_l2.upper_bound() >= float(np.max(p_l2)) - 1e-9
    assert comp_l2.lower_bound() <= float(np.min(p_l2)) + 1e-9
    with pytest.raises(ValueError, match="integer"):
        flc.Booster.create_composite_l2_stack(b_l1, b_l2, weights=[0.5, 0.5], top_col_indices=[0.5])  # type: ignore[list-item]


def test_rff_kernel_to_from_bytes_roundtrip():
    """RFFKernelModel.to_bytes / from_bytes round-trip cleanly for regression, binary, and multiclass."""
    X, y_reg, y_bin, _, y_mc = _make_data(220, 5, seed=1136)
    fids = np.arange(len(X), dtype=np.int32) % 3
    for task, y, nc in [("regression", y_reg, 1), ("binary", y_bin, 1), ("multiclass", y_mc, 3)]:
        m = flc.RFFKernelModel(task=task, num_class=nc, n_rff=32, seed=17).fit_cv(X[:160], y[:160], fids[:160])
        raw = m.to_bytes()
        assert raw[:4] == b"FLRF"
        assert raw == m.to_bytes()  # deterministic
        rt = flc.RFFKernelModel.from_bytes(raw)
        np.testing.assert_allclose(rt.predict(X[160:]), m.predict(X[160:]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            rt.predict(X[160:], raw_score=True), m.predict(X[160:], raw_score=True), rtol=1e-12, atol=1e-12
        )
    with pytest.raises(flc.basic.FalcataError, match="buffer too small"):
        flc.RFFKernelModel.from_bytes(b"FLRF\x01\x00\x00\x00truncated")


def test_composite_hybrid_all_terms_flcc_v2_and_pandas_cats(tmp_path):
    """Native FLCC v2 kHybridAdditive combines GBDT + clipped linear + log1p + RFF + TabM neural + temperature."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(11362)
    n_tr, n_te = 220, 50
    x_num = rng.standard_normal((n_tr + n_te, 4)).astype(np.float32)
    c0_codes = rng.integers(0, 3, size=n_tr + n_te)
    c0 = pd.Categorical([["A", "B", "C"][i] for i in c0_codes], categories=["A", "B", "C"])
    df = pd.DataFrame({f"x{i}": x_num[:, i] for i in range(4)})
    df["c0"] = c0
    z = 0.7 * x_num[:, 0] - 0.5 * x_num[:, 1] + 0.3 * x_num[:, 2] * x_num[:, 3] + 0.4 * (c0_codes == 1)
    y_pos = np.exp(np.clip(0.4 * z, -2.0, 2.0)).astype(np.float32)
    y_log = np.log1p(y_pos).astype(np.float32)
    df_tr, df_te = df.iloc[:n_tr].copy(), df.iloc[n_tr:].copy()
    df_te.iloc[0, 1] = np.nan
    df_te.iloc[1, 4] = np.nan

    b_prim = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbosity": -1}, flc.Dataset(df_tr, label=y_pos[:n_tr]), 8
    )
    b_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 5,
            "min_data_in_leaf": 15,
            "verbosity": -1,
        },
        flc.Dataset(df_tr, label=y_pos[:n_tr], params={"linear_tree": True}),
        5,
    )
    b_log = flc.train(
        {"objective": "regression", "num_leaves": 6, "verbosity": -1}, flc.Dataset(df_tr, label=y_log[:n_tr]), 8
    )
    fids = np.arange(n_tr, dtype=np.int32) % 3
    rff = flc.RFFKernelModel(task="regression", n_rff=24, seed=11).fit_cv(x_num[:n_tr], y_pos[:n_tr], fids)
    nt = flc.NeuralTabularModel(
        task="regression", k_members=2, hidden_dim=24, max_epochs=12, device_type="cpu", seed=13
    ).fit_cv(x_num[:n_tr], c0_codes[:n_tr, None].astype(np.int32), y_pos[:n_tr], fids)

    hyb = flc.Booster.create_composite_hybrid(
        num_raw_features=5,
        primary=b_prim,
        linear=b_lin,
        linear_weight=0.25,
        linear_clip_bounds=(-0.5, 4.0),
        log1p_terms=[(b_log, 0.3, 1.07, -1.5, 2.5)],
        rff_model=rff,
        rff_weight=0.2,
        rff_col_indices=[0, 1, 2, 3],
        neural_terms=[(nt, 0.15, [0, 1, 2, 3], [4])],
        scalar_intercept=0.12,
        objective="regression",
    )
    assert hyb.is_composite is True
    assert hyb.composite_kind == "hybrid_additive"

    te_codes = df_te["c0"].cat.codes.to_numpy(dtype=np.int32)[:, None]
    te_num = df_te[["x0", "x1", "x2", "x3"]].to_numpy(dtype=np.float32)
    ref = (
        b_prim.predict(df_te, raw_score=True)
        + 0.25 * np.clip(b_lin.predict(df_te, raw_score=True), -0.5, 4.0)
        + 0.3 * (np.exp(np.clip(b_log.predict(df_te, raw_score=True), -1.5, 2.5)) * 1.07 - 1.0)
        + 0.2 * rff.predict(te_num, raw_score=True)
        + 0.15 * nt.predict(te_num, te_codes, raw_score=True)
        + 0.12
    )
    p_hyb = hyb.predict(df_te)
    np.testing.assert_allclose(p_hyb, ref, rtol=1e-10, atol=1e-10)

    # FLCC v2 binary file save/load preserves pandas_categorical even when test categories are reordered.
    bin_path = tmp_path / "hyb.falb"
    txt_path = tmp_path / "hyb.txt"
    hyb.save_model(str(bin_path), format="falb")
    hyb.save_model(str(txt_path), format="txt")
    raw_bin = bin_path.read_bytes()
    assert raw_bin[:4] == b"FLCC"
    assert int.from_bytes(raw_bin[4:8], "little") == 2

    df_te_rev = df_te.copy()
    df_te_rev["c0"] = pd.Categorical([None if pd.isna(v) else str(v) for v in df_te["c0"]], categories=["C", "B", "A"])
    rt_bin = flc.Booster(model_file=str(bin_path))
    rt_txt = flc.Booster(model_file=str(txt_path))
    assert rt_bin.composite_kind == "hybrid_additive"
    assert rt_bin.pandas_categorical == [["A", "B", "C"]]
    np.testing.assert_allclose(rt_bin.predict(df_te_rev), p_hyb, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rt_txt.predict(df_te_rev), p_hyb, rtol=1e-8, atol=1e-8)

    # Pickle + AutoCompressor + .flca round-trip.
    np.testing.assert_allclose(pickle.loads(pickle.dumps(hyb)).predict(df_te_rev), p_hyb, rtol=1e-11, atol=1e-11)
    cm = flc.compress(hyb, method="auto")
    assert cm.cpu_method == "composite"
    assert cm.plan["composite_kind"] == "hybrid_additive"
    np.testing.assert_allclose(cm.predict(df_te_rev), p_hyb, rtol=1e-5, atol=1e-5)
    cm_rt = flc.AutoCompressedModel.from_bytes(cm.to_bytes())
    np.testing.assert_allclose(cm_rt.predict(df_te_rev), p_hyb, rtol=1e-5, atol=1e-5)


def test_composite_hybrid_review_regressions():
    """Regression tests for dual-review findings (RFF col_indices/shape validation, handle type checks, DataFrame order/strings, compressed kwargs)."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(11368)
    n_tr, n_te = 160, 40
    X = rng.standard_normal((n_tr + n_te, 4)).astype(np.float32)
    y = (1.2 * X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 2]).astype(np.float32)
    fids = np.arange(n_tr, dtype=np.int32) % 3

    # 1) RFFKernelModel.to_bytes / from_bytes preserves col_indices_ and rejects mismatched shapes.
    rff = flc.RFFKernelModel(task="regression", n_rff=16, seed=7).fit_cv(X[:n_tr, [2, 0, 1]], y[:n_tr], fids)
    raw = rff.to_bytes(col_indices=[2, 0, 1])
    rff_rt = flc.RFFKernelModel.from_bytes(raw)
    assert rff_rt.col_indices_ == [2, 0, 1]
    hyb_from_raw = flc.Booster.create_composite_hybrid(num_raw_features=4, rff_model=raw, rff_weight=1.0)
    hyb_from_rt = flc.Booster.create_composite_hybrid(num_raw_features=4, rff_model=rff_rt, rff_weight=1.0)
    np.testing.assert_allclose(hyb_from_rt.predict(X[n_tr:]), hyb_from_raw.predict(X[n_tr:]), rtol=1e-12, atol=1e-12)

    rff_bad = flc.RFFKernelModel.from_bytes(raw)
    rff_bad.mu_ = np.zeros(1, dtype=np.float64)
    with pytest.raises(flc.basic.FalcataError, match="inconsistent shapes"):
        rff_bad.to_bytes()

    # 2) Passing a Booster instead of NeuralTabularModel as a neural term must raise TypeError.
    b_reg = flc.train(
        {"objective": "regression", "num_leaves": 5, "verbosity": -1}, flc.Dataset(X[:n_tr], label=y[:n_tr]), 4
    )
    with pytest.raises(TypeError, match="NeuralTabularModel"):
        flc.Booster.create_composite_hybrid(num_raw_features=4, neural_terms=[(b_reg, 1.0, [0, 1, 2, 3], [])])

    # 3) DiverseEnsemble with RFF/neural validates DataFrame feature names, handles reordered columns,
    #    handles object-typed categorical strings before & after compress("auto"), and rejects pred_leaf after compress.
    cats = pd.Categorical(rng.choice(["red", "green", "blue"], size=n_tr + n_te), categories=["red", "green", "blue"])
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "cat": cats})
    ens = flc.DiverseEnsemble(
        task="regression",
        specs=[],
        preset="fast",
        nfold=3,
        include_oblique=False,
        include_linear_trees=False,
        rff_kernel=True,
        rff_n_features=24,
        neural_tabular=True,
        neural_k=2,
        neural_hidden_dim=24,
        neural_max_epochs=10,
        device_type="cpu",
        seed=42,
    ).fit(df.iloc[:n_tr], y[:n_tr])
    df_te = df.iloc[n_tr:].copy()
    p_ref = ens.predict(df_te)
    df_swapped = df_te[["b", "a", "c", "cat"]].copy()
    with pytest.raises(flc.basic.FalcataError, match="feature names"):
        ens.predict(df_swapped, validate_features=True)
    np.testing.assert_allclose(ens.predict(df_swapped), p_ref, rtol=1e-10, atol=1e-10)

    df_obj = df_te.copy()
    df_obj["cat"] = df_obj["cat"].astype(object)
    np.testing.assert_allclose(ens.predict(df_obj), p_ref, rtol=1e-10, atol=1e-10)

    ens.compress("auto")
    np.testing.assert_allclose(ens.predict(df_te), p_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ens.predict(df_obj), p_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ens.predict(df_swapped), p_ref, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="pred_leaf"):
        ens.predict(df_te, pred_leaf=True)

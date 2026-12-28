# coding: utf-8
"""CUDA prediction parity tests for Issue #1238 Part 1:
1. Sparse-oblique tree models on CUDA predictor
2. Composite models (additive residual, L2 residual stack, hybrid additive) on CUDA predictor
3. CSR, CSC, and Arrow inputs on CUDA predictor
Plus a 100+ trial randomized differential fuzzer against CPU prediction.
"""

import os

import numpy as np
import pytest
from scipy import sparse

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA predictor parity tests require TASK=cuda",
)


@pytest.fixture(autouse=True)
def _require_cuda_predictor():
    # Probe CUDA inside a fixture rather than at module import so pytest --collect-only never initializes CUDA.
    if not flc.basic._cuda_predictor_usable():
        pytest.skip("the CUDA predictor needs a CUDA build and a GPU")


def _make_dataset(rng, n, p, task="regression", inject_nans=False, zero_frac=0.0):
    X = rng.standard_normal((n, p)).astype(np.float32)
    if zero_frac > 0.0:
        X[rng.random(X.shape) < zero_frac] = 0.0
    if inject_nans:
        X[rng.random(X.shape) < 0.08] = np.nan
    s = 0.8 * np.nan_to_num(X[:, 0]) - 1.1 * np.nan_to_num(X[:, 1 % p]) + 0.5 * np.nan_to_num(X[:, 2 % p])
    if p >= 4:
        s = s + 0.4 * np.nan_to_num(X[:, 2]) * np.nan_to_num(X[:, 3])
    if task == "regression":
        y = s.astype(np.float32)
    elif task == "binary":
        y = (s > 0.0).astype(np.float32)
    else:
        q1, q2 = np.quantile(s, [0.33, 0.67])
        y = np.where(s < q1, 0, np.where(s < q2, 1, 2)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("mixed_with_zero_as_missing", [False, True])
def test_sparse_oblique_cuda_vs_cpu_parity(task, mixed_with_zero_as_missing):
    task_id = {"regression": 0, "binary": 1, "multiclass": 2}[task]
    rng = np.random.default_rng(100 + task_id * 10 + int(mixed_with_zero_as_missing))
    X_tr, y_tr = _make_dataset(
        rng, 400, 10, task=task, inject_nans=True, zero_frac=0.2 if mixed_with_zero_as_missing else 0.0
    )
    X_te, _ = _make_dataset(
        rng, 120, 10, task=task, inject_nans=True, zero_frac=0.25 if mixed_with_zero_as_missing else 0.0
    )
    X_te[0, 0] = 1e-37  # below kZeroThreshold -> snaps to 0

    params = {
        "objective": task,
        "device_type": "cuda",
        "split_axis": "sparse_oblique",
        "sparse_oblique_num_projections_exponent": 1.3,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "verbose": -1,
    }
    if task == "multiclass":
        params["num_class"] = 3
    ds = flc.Dataset(
        X_tr,
        label=y_tr,
        params={"min_data_in_leaf": 10, "split_axis": "sparse_oblique"},
    ).construct()
    bst = flc.train(params, ds, num_boost_round=14)
    if mixed_with_zero_as_missing and task != "multiclass":
        # Merge with a zero_as_missing=True standard booster so one model has BOTH zero_as_missing
        # axis-aligned nodes and sparse-oblique nodes!
        params_zam = {
            "objective": task,
            "num_leaves": 12,
            "min_data_in_leaf": 10,
            "learning_rate": 0.1,
            "zero_as_missing": True,
            "verbose": -1,
        }
        bst_zam = flc.train(
            params_zam, flc.Dataset(X_tr, label=y_tr, params={"zero_as_missing": True}), num_boost_round=8
        )
        bst = flc.merge_boosters([bst, bst_zam], weights=[0.5, 0.5])

    for arr in (X_te, np.asfortranarray(X_te), X_te.astype(np.float64), np.asfortranarray(X_te.astype(np.float64))):
        # Exact bit-level parity in deterministic raw & normal modes
        np.testing.assert_array_equal(
            bst.predict(arr, device="cuda", raw_score=True, deterministic=True),
            bst.predict(arr, device="cpu", raw_score=True),
        )
        np.testing.assert_array_equal(
            bst.predict(arr, device="cuda", deterministic=True),
            bst.predict(arr, device="cpu"),
        )
        # Fast pairwise mode tight-fp parity
        np.testing.assert_allclose(
            bst.predict(arr, device="cuda", raw_score=True, deterministic=False),
            bst.predict(arr, device="cpu", raw_score=True),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            bst.predict(arr, device="cuda", deterministic=False),
            bst.predict(arr, device="cpu"),
            rtol=1e-12,
            atol=1e-12,
        )
        # pred_leaf exact int32 equality
        np.testing.assert_array_equal(
            bst.predict(arr, device="cuda", pred_leaf=True),
            bst.predict(arr, device="cpu", pred_leaf=True),
        )

    # pred_early_stop parity
    if task in ("binary", "multiclass"):
        np.testing.assert_array_equal(
            bst.predict(
                X_te,
                device="cuda",
                raw_score=True,
                pred_early_stop=True,
                pred_early_stop_freq=3,
                pred_early_stop_margin=0.4,
            ),
            bst.predict(
                X_te,
                device="cpu",
                raw_score=True,
                pred_early_stop=True,
                pred_early_stop_freq=3,
                pred_early_stop_margin=0.4,
            ),
        )

    # pred_contrib & pred_interactions reject cleanly on oblique trees (matching CPU)
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst.predict(X_te[:8], device="cuda", pred_contrib=True)
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst.predict(X_te[:8], device="cuda", pred_interactions=True)

    # Brute partial dependence runs natively on GPU for sparse-oblique trees and matches CPU
    if not mixed_with_zero_as_missing:
        grid = np.linspace(-1.5, 1.5, 5)
        pdp_cpu = bst.partial_dependence([0], X=X_te, grid_values=[grid], method="brute", raw_score=True, device="cpu")
        pdp_gpu = bst.partial_dependence([0], X=X_te, grid_values=[grid], method="brute", raw_score=True, device="cuda")
        np.testing.assert_allclose(pdp_gpu["average"], pdp_cpu["average"], rtol=1e-12, atol=1e-12)


def test_composite_models_cuda_vs_cpu_parity():
    rng = np.random.default_rng(2026)
    X_tr, y_reg = _make_dataset(rng, 360, 8, task="regression", inject_nans=True)
    _, y_bin = _make_dataset(rng, 360, 8, task="binary")
    y_bin = (y_reg > 0.0).astype(np.float32)
    q1, q2 = np.quantile(y_reg, [0.33, 0.67])
    y_mc = np.where(y_reg < q1, 0, np.where(y_reg < q2, 1, 2)).astype(np.float32)
    X_te, _ = _make_dataset(rng, 100, 8, task="regression", inject_nans=True)

    # 1. Additive residual (binary with clipped linear tree)
    b_bin1 = flc.train(
        {"objective": "binary", "sigmoid": 1.2, "num_leaves": 8, "verbose": -1}, flc.Dataset(X_tr, y_bin), 8
    )
    b_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.2,
            "num_leaves": 6,
            "min_data_in_leaf": 15,
            "verbose": -1,
        },
        flc.Dataset(X_tr, y_reg, params={"linear_tree": True}),
        6,
    )
    comp_add = flc.Booster.create_composite_additive(
        b_bin1, b_lin, clip_bounds=(-2.0, 2.0), objective="binary sigmoid:1.2"
    )

    # 2. L2 residual stack via DiverseEnsemble
    ens_l2 = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=30,
        early_stopping_rounds=8,
        selector="mean",
        meta_learner="gbdt_residual",
        include_oblique=False,
        device_type="cpu",
        seed=42,
    ).fit(np.nan_to_num(X_tr), y_bin)
    comp_l2 = ens_l2.to_booster()
    assert comp_l2.is_composite
    assert comp_l2.composite_kind == "l2_residual_stack"

    # 3. Multiclass hybrid additive with class intercepts & temperature
    b_mc1 = flc.train(
        {"objective": "multiclass", "num_class": 3, "num_leaves": 8, "verbose": -1}, flc.Dataset(X_tr, y_mc), 8
    )
    b_mc2 = flc.train(
        {"objective": "multiclass", "num_class": 3, "num_leaves": 6, "verbose": -1}, flc.Dataset(X_tr, y_mc), 5
    )
    comp_mc = flc.Booster.create_composite_hybrid(
        num_raw_features=8,
        primary=b_mc1,
        linear=b_mc2,
        linear_weight=0.35,
        linear_clip_bounds=(-1.5, 1.5),
        class_intercepts=[0.1, -0.2, 0.05],
        temperature=1.35,
        num_classes=3,
        objective="multiclass num_class:3",
    )

    # 4. Regression hybrid additive with log1p term + scalar intercept
    b_reg1 = flc.train({"objective": "regression", "num_leaves": 8, "verbose": -1}, flc.Dataset(X_tr, y_reg), 8)
    comp_hyb_reg = flc.Booster.create_composite_hybrid(
        num_raw_features=8,
        primary=b_reg1,
        linear=b_lin,
        linear_weight=0.5,
        linear_clip_bounds=(-3.0, 3.0),
        log1p_terms=[(b_reg1, 0.2, 1.04, -5.0, 5.0)],
        scalar_intercept=0.42,
        objective="regression",
    )

    for comp in (comp_add, comp_l2, comp_mc, comp_hyb_reg):
        for arr in (X_te, np.asfortranarray(X_te), X_te.astype(np.float64)):
            for raw in (False, True):
                cpu = comp.predict(arr, device="cpu", raw_score=raw)
                gpu_det = comp.predict(arr, device="cuda", raw_score=raw, deterministic=True)
                gpu_pw = comp.predict(arr, device="cuda", raw_score=raw, deterministic=False)
                auto_p = comp.predict(arr, device="auto", raw_score=raw)
                np.testing.assert_array_equal(gpu_det, cpu)
                np.testing.assert_allclose(gpu_pw, cpu, rtol=1e-10, atol=1e-10)
                np.testing.assert_array_equal(auto_p, cpu)
        # A CUDA build has no Metal predictor, for composites like any other model
        with pytest.raises(flc.basic.FalcataError, match="requires a Metal build"):
            comp.predict(X_te, device="metal")


def test_composite_rff_neural_and_narrow_embedded_pool_cuda_parity():
    """Cover hybrid RFF (device kernel + deterministic), NeuralTabular (<256 and >=256 rows, chunk-size independent),
    and narrow input to a composite whose sub-model has an embedded oblique pool."""
    rng = np.random.default_rng(9876)
    n_tr, p = 360, 8
    X_tr, y_reg = _make_dataset(rng, n_tr, p, task="regression", inject_nans=True)
    fids = (np.arange(n_tr) % 3).astype(np.int32)
    X_te_small, _ = _make_dataset(rng, 64, p, task="regression", inject_nans=True)
    X_te_large, _ = _make_dataset(rng, 320, p, task="regression", inject_nans=True)
    X_te_large[:64] = X_te_small  # shared prefix to assert chunk-size / batch-size independence!

    b_base = flc.train({"objective": "regression", "num_leaves": 8, "verbose": -1}, flc.Dataset(X_tr, y_reg), 8)
    rff = flc.RFFKernelModel(task="regression", n_rff=32, seed=7).fit_cv(X_tr, y_reg.astype(np.float64), fids)
    nt = flc.NeuralTabularModel(
        task="regression", k_members=2, hidden_dim=32, max_epochs=8, patience=4, device_type="cpu", seed=7
    ).fit_cv(X_tr, np.empty((n_tr, 0), dtype=np.int32), y_reg.astype(np.float64), fids)

    comp_rff_nt = flc.Booster.create_composite_hybrid(
        num_raw_features=p,
        primary=b_base,
        rff_model=rff,
        rff_weight=0.35,
        rff_col_indices=list(range(p)),
        neural_terms=[(nt, 0.25, list(range(p)), [])],
        scalar_intercept=0.1,
        objective="regression",
    )

    # Deterministic mode: bit-identical to CPU on both <256 and >=256 rows!
    for X_cur in (X_te_small, X_te_large):
        cpu_det = comp_rff_nt.predict(X_cur, device="cpu", raw_score=True)
        gpu_det = comp_rff_nt.predict(X_cur, device="cuda", raw_score=True, deterministic=True)
        np.testing.assert_array_equal(gpu_det, cpu_det)

    # Fast mode: chunk/batch-size independent across <256 vs >=256 rows, and tight parity with CPU!
    fast_small = comp_rff_nt.predict(X_te_small, device="cuda", raw_score=True, deterministic=False)
    fast_large = comp_rff_nt.predict(X_te_large, device="cuda", raw_score=True, deterministic=False)
    np.testing.assert_allclose(fast_small, fast_large[:64], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        fast_large, comp_rff_nt.predict(X_te_large, device="cpu", raw_score=True), rtol=1e-4, atol=1e-4
    )

    # Composite with embedded oblique pool + narrow input (predict_disable_shape_check=True)
    b_pool = flc.train(
        {
            "objective": "regression",
            "num_leaves": 8,
            "oblique_projection_ratio": 0.5,
            "oblique_num_projections": 4,
            "verbose": -1,
        },
        flc.Dataset(X_tr, y_reg),
        8,
    )
    comp_pool = flc.Booster.create_composite_additive(b_pool, b_base, objective="regression")
    X_narrow = np.ascontiguousarray(X_te_small[:, :4])
    cpu_narrow = comp_pool.predict(X_narrow, device="cpu", predict_disable_shape_check=True)
    gpu_narrow = comp_pool.predict(X_narrow, device="cuda", deterministic=True, predict_disable_shape_check=True)
    np.testing.assert_array_equal(gpu_narrow, cpu_narrow)
    gpu_narrow_f = comp_pool.predict(
        np.asfortranarray(X_narrow), device="cuda", deterministic=True, predict_disable_shape_check=True
    )
    np.testing.assert_array_equal(gpu_narrow_f, cpu_narrow)
    try:
        import pyarrow as pa  # noqa: PLC0415

        tbl_narrow = pa.table({f"f{j}": pa.array(X_narrow[:, j]) for j in range(4)})
        gpu_arrow_narrow = comp_pool.predict(
            tbl_narrow, device="cuda", deterministic=True, predict_disable_shape_check=True
        )
        np.testing.assert_array_equal(gpu_arrow_narrow, cpu_narrow)
    except ImportError:
        pass


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_csr_csc_cuda_vs_cpu_parity(fmt, dtype, idx_dtype):
    rng = np.random.default_rng(31415)
    X_tr, y_tr = _make_dataset(rng, 350, 14, task="binary", zero_frac=0.6)
    X_te, _ = _make_dataset(rng, 110, 14, task="binary", inject_nans=True, zero_frac=0.65)
    X_te[0, :] = 0.0  # empty row

    bst = flc.train(
        {"objective": "binary", "num_leaves": 12, "zero_as_missing": True, "verbose": -1},
        flc.Dataset(X_tr, label=y_tr, params={"zero_as_missing": True}),
        num_boost_round=12,
    )

    sp_cls = sparse.csr_matrix if fmt == "csr" else sparse.csc_matrix
    M = sp_cls(X_te.astype(dtype))
    M.indptr = M.indptr.astype(idx_dtype)

    for raw in (False, True):
        np.testing.assert_array_equal(
            bst.predict(M, device="cuda", raw_score=raw, deterministic=True),
            bst.predict(M, device="cpu", raw_score=raw),
        )
        np.testing.assert_allclose(
            bst.predict(M, device="cuda", raw_score=raw, deterministic=False),
            bst.predict(M, device="cpu", raw_score=raw),
            rtol=1e-12,
            atol=1e-12,
        )
    np.testing.assert_array_equal(
        bst.predict(M, device="cuda", pred_leaf=True),
        bst.predict(M, device="cpu", pred_leaf=True),
    )

    # Empty 0-row matrix
    M_empty = sp_cls((0, 14), dtype=dtype)
    M_empty.indptr = M_empty.indptr.astype(idx_dtype)
    out_empty = bst.predict(M_empty, device="cuda")
    assert out_empty.shape == (0,)

    # Mismatched feature count with predict_disable_shape_check
    M_narrow = sp_cls(X_te[:, :7].astype(dtype))
    M_narrow.indptr = M_narrow.indptr.astype(idx_dtype)
    np.testing.assert_array_equal(
        bst.predict(M_narrow, device="cuda", deterministic=True, predict_disable_shape_check=True),
        bst.predict(M_narrow, device="cpu", predict_disable_shape_check=True),
    )

    # Strided indices array (non-contiguous int32 view)
    M_strided = sp_cls(X_te.astype(dtype))
    M_strided.indptr = M_strided.indptr.astype(idx_dtype)
    if M_strided.indices.size > 0:
        padded = np.empty(M_strided.indices.size * 2, dtype=np.int32)
        padded[0::2] = M_strided.indices
        padded[1::2] = 0
        M_strided.indices = padded[0::2]
        assert not M_strided.indices.flags.c_contiguous
        np.testing.assert_array_equal(
            bst.predict(M_strided, device="cuda", raw_score=True, deterministic=True),
            bst.predict(M_strided, device="cpu", raw_score=True),
        )


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("objective", ["binary", "multiclass"])
def test_sparse_pred_contrib_and_tiny_nonzero_cuda_parity(fmt, objective):
    """Sparse pred_contrib returns matching SciPy CSR/CSC (or list for multiclass), and CSR/Arrow preserve tiny
    nonzero values (1e-37) across numerical splits at 0.0 matching CPU."""
    rng = np.random.default_rng(4242)
    X_tr, y_tr = _make_dataset(rng, 240, 8, task=objective, zero_frac=0.4)
    X_te, _ = _make_dataset(rng, 40, 8, task=objective, zero_frac=0.5)
    params = {"objective": objective, "num_leaves": 8, "verbose": -1}
    if objective == "multiclass":
        params["num_class"] = 3
    bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=6)

    sp_cls = sparse.csr_matrix if fmt == "csr" else sparse.csc_matrix
    is_fmt = sparse.isspmatrix_csr if fmt == "csr" else sparse.isspmatrix_csc
    M = sp_cls(X_te.astype(np.float32))
    cpu_c = bst.predict(M, device="cpu", pred_contrib=True)
    gpu_c = bst.predict(M, device="cuda", pred_contrib=True)
    if objective == "multiclass":
        assert isinstance(gpu_c, list)
        assert len(gpu_c) == 3
        for g_m, c_m in zip(gpu_c, cpu_c, strict=True):
            assert is_fmt(g_m)
            assert g_m.shape == c_m.shape
            np.testing.assert_allclose(g_m.toarray(), c_m.toarray(), rtol=1e-6, atol=1e-6)
    else:
        assert is_fmt(gpu_c)
        assert gpu_c.shape == cpu_c.shape
        np.testing.assert_allclose(gpu_c.toarray(), cpu_c.toarray(), rtol=1e-6, atol=1e-6)

    # Narrow sparse pred_contrib with predict_disable_shape_check=True
    M_narrow = sp_cls(X_te[:, :4].astype(np.float64))
    cpu_nc = bst.predict(M_narrow, device="cpu", pred_contrib=True, predict_disable_shape_check=True)
    gpu_nc = bst.predict(M_narrow, device="cuda", pred_contrib=True, predict_disable_shape_check=True)
    if objective == "multiclass":
        for g_m, c_m in zip(gpu_nc, cpu_nc, strict=True):
            assert is_fmt(g_m)
            assert g_m.shape == c_m.shape
            np.testing.assert_allclose(g_m.toarray(), c_m.toarray(), rtol=1e-11, atol=1e-11)
    else:
        assert is_fmt(gpu_nc)
        assert gpu_nc.shape == cpu_nc.shape
        np.testing.assert_allclose(gpu_nc.toarray(), cpu_nc.toarray(), rtol=1e-11, atol=1e-11)

    # Empty 0-row sparse pred_contrib
    M_empty = sp_cls((0, 8), dtype=np.float32)
    gpu_ec = bst.predict(M_empty, device="cuda", pred_contrib=True)
    if objective == "multiclass":
        assert isinstance(gpu_ec, list)
        assert len(gpu_ec) == 3
        for m in gpu_ec:
            assert is_fmt(m)
            assert m.shape == (0, 9)
    else:
        assert is_fmt(gpu_ec)
        assert gpu_ec.shape == (0, 9)

    # Tiny nonzero (1e-37) across an explicit numerical split at 0.0 on CSR & Arrow (zero_as_missing=False)
    if fmt == "csr" and objective == "binary":
        X_split = np.array([[-1.0], [0.0], [0.0], [1.0], [1.0]] * 20, dtype=np.float32)
        y_split = np.array([0.0, 0.0, 0.0, 1.0, 1.0] * 20, dtype=np.float32)
        bst_zero = flc.train(
            {
                "objective": "regression",
                "num_leaves": 2,
                "min_data_in_leaf": 1,
                "zero_as_missing": False,
                "verbose": -1,
            },
            flc.Dataset(X_split, label=y_split),
            num_boost_round=1,
        )
        X_tiny = np.array([[0.0], [1e-37], [-1e-37], [1.0]], dtype=np.float32)
        M_tiny = sparse.csr_matrix(X_tiny)
        np.testing.assert_array_equal(
            bst_zero.predict(M_tiny, device="cuda", raw_score=True, deterministic=True),
            bst_zero.predict(M_tiny, device="cpu", raw_score=True),
        )
        try:
            import pyarrow as pa  # noqa: PLC0415

            tbl_tiny = pa.table({"f0": pa.array(X_tiny[:, 0])})
            np.testing.assert_array_equal(
                bst_zero.predict(tbl_tiny, device="cuda", raw_score=True, deterministic=True),
                bst_zero.predict(tbl_tiny, device="cpu", raw_score=True),
            )
        except ImportError:
            pass


def test_arrow_cuda_vs_cpu_parity():
    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(271828)
    n_tr, n_te, p = 320, 95, 10
    X_tr, y_tr = _make_dataset(rng, n_tr, p, task="multiclass")
    bst = flc.train(
        {"objective": "multiclass", "num_class": 3, "num_leaves": 12, "verbose": -1},
        flc.Dataset(X_tr, label=y_tr),
        num_boost_round=10,
    )

    # Mixed Arrow types with nulls & multiple chunks!
    cols_c0 = {}
    cols_c1 = {}
    arr_types = [
        pa.int8(),
        pa.int16(),
        pa.int32(),
        pa.int64(),
        pa.uint8(),
        pa.uint16(),
        pa.uint32(),
        pa.float32(),
        pa.float64(),
        pa.bool_(),
    ]
    for j, dt in enumerate(arr_types):
        v0 = [None if (i % 7 == j % 7) else (bool(i & 1) if dt == pa.bool_() else (i * 3 + j) % 12) for i in range(50)]
        v1 = [
            None if (i % 11 == j % 5) else (bool((i + 1) & 1) if dt == pa.bool_() else (i * 5 + j) % 15)
            for i in range(45)
        ]
        cols_c0[f"f{j}"] = pa.array(v0, type=dt)
        cols_c1[f"f{j}"] = pa.array(v1, type=dt)
    tbl = pa.concat_tables([pa.table(cols_c0), pa.table(cols_c1)])
    rb = pa.RecordBatch.from_pydict(cols_c0)

    for obj in (tbl, rb):
        for raw in (False, True):
            np.testing.assert_array_equal(
                bst.predict(obj, device="cuda", raw_score=raw, deterministic=True),
                bst.predict(obj, device="cpu", raw_score=raw),
            )
            np.testing.assert_allclose(
                bst.predict(obj, device="cuda", raw_score=raw, deterministic=False),
                bst.predict(obj, device="cpu", raw_score=raw),
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_array_equal(
            bst.predict(obj, device="cuda", pred_leaf=True),
            bst.predict(obj, device="cpu", pred_leaf=True),
        )
        np.testing.assert_allclose(
            bst.predict(obj, device="cuda", pred_contrib=True),
            bst.predict(obj, device="cpu", pred_contrib=True),
            rtol=1e-11,
            atol=1e-11,
        )

    # All-float32 zero-copy fast path
    tbl_f32 = pa.table({f"f{j}": pa.array(rng.standard_normal(n_te).astype(np.float32)) for j in range(p)})
    np.testing.assert_array_equal(
        bst.predict(tbl_f32, device="cuda", raw_score=True, deterministic=True),
        bst.predict(tbl_f32, device="cpu", raw_score=True),
    )

    # Empty 0-row Arrow table
    tbl_empty = tbl.slice(0, 0)
    assert bst.predict(tbl_empty, device="cuda").shape == (0, 3)


def test_randomized_differential_fuzzer_120_trials():
    """120-trial randomized differential fuzzer across sparse-oblique, composite, CSR/CSC, and Arrow on CUDA vs CPU."""
    try:
        import pyarrow as pa  # noqa: PLC0415
    except ImportError:
        pa = None

    rng = np.random.default_rng(123801)
    # Pre-train a small pool of diverse models once so 120 randomized trials run quickly and cover every combo.
    X_base, y_reg = _make_dataset(rng, 320, 10, task="regression", inject_nans=True, zero_frac=0.25)
    y_bin = (y_reg > 0.0).astype(np.float32)
    q1, q2 = np.quantile(y_reg, [0.33, 0.67])
    y_mc = np.where(y_reg < q1, 0, np.where(y_reg < q2, 1, 2)).astype(np.float32)

    m_ob_reg = flc.train(
        {
            "objective": "regression",
            "device_type": "cuda",
            "split_axis": "sparse_oblique",
            "num_leaves": 12,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        flc.Dataset(X_base, y_reg, params={"min_data_in_leaf": 10, "split_axis": "sparse_oblique"}).construct(),
        10,
    )
    m_ob_bin = flc.train(
        {
            "objective": "binary",
            "device_type": "cuda",
            "split_axis": "sparse_oblique",
            "num_leaves": 12,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        flc.Dataset(X_base, y_bin, params={"min_data_in_leaf": 10, "split_axis": "sparse_oblique"}).construct(),
        10,
    )
    m_ob_mc = flc.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "device_type": "cuda",
            "split_axis": "sparse_oblique",
            "num_leaves": 12,
            "min_data_in_leaf": 10,
            "verbose": -1,
        },
        flc.Dataset(X_base, y_mc, params={"min_data_in_leaf": 10, "split_axis": "sparse_oblique"}).construct(),
        10,
    )
    m_std_zam = flc.train(
        {"objective": "binary", "num_leaves": 12, "zero_as_missing": True, "verbose": -1},
        flc.Dataset(X_base, y_bin, params={"zero_as_missing": True}),
        10,
    )
    m_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "linear_lambda": 0.25,
            "num_leaves": 6,
            "min_data_in_leaf": 15,
            "verbose": -1,
        },
        flc.Dataset(X_base, y_reg, params={"linear_tree": True}),
        6,
    )
    m_comp_add = flc.Booster.create_composite_additive(
        m_ob_bin, m_lin, clip_bounds=(-2.0, 2.0), objective="binary sigmoid:1.0"
    )
    m_comp_hyb = flc.Booster.create_composite_hybrid(
        num_raw_features=10,
        primary=m_ob_reg,
        linear=m_lin,
        linear_weight=0.4,
        linear_clip_bounds=(-2.5, 2.5),
        log1p_terms=[(m_ob_reg, 0.15, 1.03, -4.0, 4.0)],
        scalar_intercept=-0.2,
        objective="regression",
    )

    models = [m_ob_reg, m_ob_bin, m_ob_mc, m_std_zam, m_comp_add, m_comp_hyb]
    input_kinds = ["dense_c", "dense_f", "csr", "csc"] + (["arrow"] if pa is not None else [])

    for trial in range(120):
        model = models[trial % len(models)]
        kind = input_kinds[int(rng.integers(0, len(input_kinds)))]
        n_rows = int(rng.choice([0, 1, 3, 17, 64, 130]))
        dtype = np.float32 if (rng.random() < 0.5) else np.float64
        sparsity = float(rng.choice([0.0, 0.3, 0.75, 0.95]))
        raw_score = bool(rng.integers(0, 2))
        det = bool(rng.integers(0, 2))
        pred_leaf = (not model.is_composite) and (rng.random() < 0.2)

        X = rng.standard_normal((n_rows, 10)).astype(dtype)
        if n_rows > 0:
            if sparsity > 0.0:
                X[rng.random(X.shape) < sparsity] = 0.0
            if rng.random() < 0.7:
                X[rng.random(X.shape) < 0.1] = np.nan
            if rng.random() < 0.3:
                X[0, 0] = dtype(1e-37)

        if kind == "dense_c":
            inp = np.ascontiguousarray(X)
        elif kind == "dense_f":
            inp = np.asfortranarray(X)
        elif kind == "csr":
            inp = sparse.csr_matrix(X)
            if rng.random() < 0.5:
                inp.indptr = inp.indptr.astype(np.int64)
        elif kind == "csc":
            inp = sparse.csc_matrix(X)
            if rng.random() < 0.5:
                inp.indptr = inp.indptr.astype(np.int64)
        else:
            # Arrow table (possibly chunked and with nulls)
            cols = {}
            for j in range(10):
                col = X[:, j]
                mask = np.isnan(col) if n_rows > 0 else np.zeros(0, dtype=bool)
                cols[f"f{j}"] = pa.array(col, mask=mask)
            inp = pa.table(cols)
            if n_rows >= 4 and rng.random() < 0.5:
                mid = n_rows // 2
                inp = pa.concat_tables([inp.slice(0, mid), inp.slice(mid)])

        if pred_leaf:
            got = model.predict(inp, device="cuda", pred_leaf=True)
            ref = model.predict(inp, device="cpu", pred_leaf=True)
            np.testing.assert_array_equal(got, ref)
        else:
            got = model.predict(inp, device="cuda", raw_score=raw_score, deterministic=det)
            ref = model.predict(inp, device="cpu", raw_score=raw_score)
            if det:
                np.testing.assert_array_equal(got, ref)
            else:
                np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)

# coding: utf-8
"""Tests for GPU Ordered Target Statistics (CatCTRPool segmented prefix scan) and rotating feature_views."""

import gc
import os
import weakref
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import FalcataError

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")


def _make_cat_dataset(n: int = 1200, n_cats: int = 4, n_num: int = 3, task: str = "binary", seed: int = 42):
    rng = np.random.RandomState(seed)
    cards = [15, 40, 80, 25][:n_cats]
    X_cats = np.column_stack([rng.randint(0, c, size=n).astype(np.float64) for c in cards])
    # Inject some missing values (NaN) and negative category codes
    X_cats[rng.rand(n, n_cats) < 0.03] = np.nan
    X_cats[rng.rand(n, n_cats) < 0.01] = -2.0
    X_num = rng.randn(n, n_num)
    X = np.ascontiguousarray(np.hstack([X_cats, X_num]), dtype=np.float64)

    # Strong 1-way + 2-way categorical signal
    c0 = np.nan_to_num(X_cats[:, 0], nan=-1.0).astype(np.int64)
    c1 = np.nan_to_num(X_cats[:, 1], nan=-1.0).astype(np.int64)
    w0 = rng.randn(100)
    w1 = rng.randn(100)
    w01 = rng.randn(100)
    signal = (
        1.1 * w0[c0 % 100]
        + 0.9 * w1[c1 % 100]
        + 1.3 * w01[(c0 * 31 + c1) % 100]
        + 0.4 * X_num[:, 0]
        - (0.3 * X_num[:, 1] if n_num > 1 else 0.0)
    )
    if task == "binary":
        prob = 1.0 / (1.0 + np.exp(-signal))
        y = (rng.rand(n) < prob).astype(np.float64)
    elif task == "regression":
        y = (signal + 0.5 * rng.randn(n)).astype(np.float64)
    elif task == "multiclass":
        x1 = X_num[:, 1] if n_num > 1 else X_num[:, 0]
        x2 = X_num[:, 2] if n_num > 2 else -X_num[:, 0]
        logits = np.column_stack([signal, -0.7 * signal + 0.5 * x1, 0.3 * x2])
        logits += 0.4 * rng.randn(n, 3)
        y = np.argmax(logits, axis=1).astype(np.float64)
    else:
        raise ValueError(task)
    return X, y, list(range(n_cats))


# ---------------------------------------------------------------------------
# 1. CPU vs GPU exact parity for fit_ordered_perms & fit_transform
# ---------------------------------------------------------------------------


@_REQUIRES_CUDA
@pytest.mark.parametrize(("task", "num_classes"), [("binary", 1), ("regression", 1), ("multiclass", 3)])
@pytest.mark.parametrize("max_order", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gpu_ordered_perms_matches_cpu_exact(task, num_classes, max_order, weighted, dtype):
    X, y, cat_cols = _make_cat_dataset(n=900, n_cats=4, n_num=2, task=task, seed=101)
    rng = np.random.RandomState(7)
    sw = None
    if weighted:
        sw = rng.uniform(0.2, 3.0, size=len(y))
        # Include exact zero-weight rows to verify causal & table handling
        sw[rng.rand(len(y)) < 0.08] = 0.0

    X_in = X.astype(dtype)
    X_test, _, _ = _make_cat_dataset(n=120, n_cats=4, n_num=2, task=task, seed=202)
    X_test = X_test.astype(dtype)
    # Inject unseen high category codes at test time
    X_test[0, 0] = 9999.0
    X_test[1, 1] = np.nan

    pool_cpu = flc.CatCTRPool(max_order=max_order, priors=(1.0, 10.0), seed=13)
    perms_cpu = pool_cpu.fit_ordered_perms(
        X_in,
        y,
        n_perms=4,
        categorical_cols=cat_cols,
        sample_weight=sw,
        dtype=dtype,
        num_classes=num_classes,
        device="cpu",
    )

    pool_gpu = flc.CatCTRPool(max_order=max_order, priors=(1.0, 10.0), seed=13)
    perms_gpu = pool_gpu.fit_ordered_perms(
        X_in,
        y,
        n_perms=4,
        categorical_cols=cat_cols,
        sample_weight=sw,
        dtype=dtype,
        num_classes=num_classes,
        device="cuda",
    )

    assert len(perms_cpu) == len(perms_gpu) == 4
    assert pool_cpu.num_specs_ == pool_gpu.num_specs_
    assert pool_cpu.num_ctr_features_ == pool_gpu.num_ctr_features_
    assert pool_cpu.total_entries_ == pool_gpu.total_entries_

    atol = 1e-5 if dtype == np.float32 else 1e-11
    rtol = 1e-5 if dtype == np.float32 else 1e-11
    for p in range(4):
        np.testing.assert_allclose(perms_gpu[p], perms_cpu[p], rtol=rtol, atol=atol, equal_nan=True)

    # Full-data transform & serialization parity
    t_cpu = pool_cpu.transform(X_test, dtype=dtype)
    t_gpu = pool_gpu.transform(X_test, dtype=dtype)
    np.testing.assert_allclose(t_gpu, t_cpu, rtol=1e-6, atol=1e-6, equal_nan=True)

    reloaded = flc.CatCTRPool.from_string(pool_gpu.to_string())
    t_reloaded = reloaded.transform(X_test, dtype=dtype)
    np.testing.assert_allclose(t_reloaded, t_gpu, rtol=0.0, atol=0.0, equal_nan=True)


@_REQUIRES_CUDA
@pytest.mark.parametrize("n_perms", [1, 4])
@pytest.mark.parametrize("copy_orig", [True, False])
def test_gpu_fit_transform_matches_cpu(n_perms, copy_orig):
    X, y, cat_cols = _make_cat_dataset(n=700, n_cats=3, n_num=2, task="binary", seed=55)
    pool_cpu = flc.CatCTRPool(max_order=2, priors="auto", n_perms=n_perms, seed=9, device="cpu")
    out_cpu = pool_cpu.fit_transform(X, y, categorical_cols=cat_cols, copy_orig=copy_orig, dtype=np.float64)

    pool_gpu = flc.CatCTRPool(max_order=2, priors="auto", n_perms=n_perms, seed=9, device="cuda")
    out_gpu = pool_gpu.fit_transform(X, y, categorical_cols=cat_cols, copy_orig=copy_orig, dtype=np.float64)

    np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-11, atol=1e-11, equal_nan=True)


@_REQUIRES_CUDA
def test_gpu_ordered_perms_large_spec_chunking():
    """Verify multi-chunk GPU spec processing (many 2-way pairs > 16 specs) matches CPU."""
    X, y, cat_cols = _make_cat_dataset(n=500, n_cats=4, n_num=1, task="multiclass", seed=77)
    # 8 categoricals -> 8 + C(8,2)=28 = 36 specs (forces multiple GPU output chunks)
    X8 = np.hstack([X[:, :4], (X[:, :4] + 3) % 17, X[:, 4:]])
    cats8 = list(range(8))

    pool_cpu = flc.CatCTRPool(max_order=2, max_pairs=30, priors=(1.0, 5.0), seed=3)
    p_cpu = pool_cpu.fit_ordered_perms(X8, y, n_perms=3, categorical_cols=cats8, num_classes=3, device="cpu")

    pool_gpu = flc.CatCTRPool(max_order=2, max_pairs=30, priors=(1.0, 5.0), seed=3)
    p_gpu = pool_gpu.fit_ordered_perms(X8, y, n_perms=3, categorical_cols=cats8, num_classes=3, device="cuda")

    assert pool_gpu.num_specs_ == 36
    for i in range(3):
        np.testing.assert_allclose(p_gpu[i], p_cpu[i], rtol=1e-5, atol=1e-5, equal_nan=True)


def test_ordered_perms_dataframe_and_copy_orig_false():
    pd = pytest.importorskip("pandas")
    X, y, cat_cols = _make_cat_dataset(n=300, n_cats=3, n_num=2, task="binary", seed=19)
    df = pd.DataFrame(X, columns=[f"c{i}" for i in range(3)] + ["n0", "n1"])
    for c in ["c0", "c1", "c2"]:
        df[c] = df[c].fillna(-1).astype(int).astype("category")

    dev = "cuda" if _HAS_CUDA else "cpu"
    pool = flc.CatCTRPool(max_order=2, priors=(1.0,), seed=5)
    perms = pool.fit_ordered_perms(df, y, n_perms=3, copy_orig=True, device=dev)
    assert len(perms) == 3
    for p_df in perms:
        assert isinstance(p_df, pd.DataFrame)
        assert p_df.shape == (len(df), df.shape[1] + pool.num_ctr_features_)

    perms_ctr_only = pool.fit_ordered_perms(df, y, n_perms=2, copy_orig=False, device=dev)
    assert len(perms_ctr_only) == 2
    assert perms_ctr_only[0].shape == (len(df), pool.num_ctr_features_)


# ---------------------------------------------------------------------------
# 2. Strict causality (zero self-leakage) verification on CPU and GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_ordered_perms_strict_causality_multiclass(device):
    """Changing y[r] for row r must NEVER change row r's own OTS features in any permutation."""
    X, y, cat_cols = _make_cat_dataset(n=250, n_cats=3, n_num=1, task="multiclass", seed=31)
    # Use a single 1-way spec so pair ranking cannot change spec ordering
    pool1 = flc.CatCTRPool(max_order=1, priors=(1.0, 5.0), seed=42)
    perms1 = pool1.fit_ordered_perms(
        X, y, n_perms=4, categorical_cols=cat_cols, copy_orig=False, dtype=np.float64, num_classes=3, device=device
    )

    for probe_row in [0, 17, 123, 249]:
        y_mod = y.copy()
        y_mod[probe_row] = (int(y_mod[probe_row]) + 1) % 3
        pool2 = flc.CatCTRPool(max_order=1, priors=(1.0, 5.0), seed=42)
        perms2 = pool2.fit_ordered_perms(
            X,
            y_mod,
            n_perms=4,
            categorical_cols=cat_cols,
            copy_orig=False,
            dtype=np.float64,
            num_classes=3,
            device=device,
        )
        for p in range(4):
            # Row probe_row's own encoding depends ONLY on strictly preceding rows in perm p!
            np.testing.assert_allclose(perms2[p][probe_row], perms1[p][probe_row], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_ordered_perms_strict_causality_scalar_paired_flip(device):
    """For scalar targets, flipping y[a] and y[b] in different categories (preserving global_prior)
    must leave row a's and row b's own OTS features completely unchanged in every permutation."""
    rng = np.random.RandomState(123)
    n = 200
    # Two disjoint categories 0 and 1 on col 0
    X = np.zeros((n, 2), dtype=np.float64)
    X[:100, 0] = 0.0
    X[100:, 0] = 1.0
    X[:, 1] = rng.randn(n)
    y = rng.randn(n)

    pool1 = flc.CatCTRPool(max_order=1, priors=(1.0, 10.0), seed=7)
    perms1 = pool1.fit_ordered_perms(
        X, y, n_perms=4, categorical_cols=[0], copy_orig=False, dtype=np.float64, device=device
    )

    # Shift y[10] by +5.0 (cat 0) and y[110] by -5.0 (cat 1): global mean is bit-identical,
    # and neither row affects its own strictly-causal prefix!
    y2 = y.copy()
    y2[10] += 5.0
    y2[110] -= 5.0
    pool2 = flc.CatCTRPool(max_order=1, priors=(1.0, 10.0), seed=7)
    perms2 = pool2.fit_ordered_perms(
        X, y2, n_perms=4, categorical_cols=[0], copy_orig=False, dtype=np.float64, device=device
    )

    for p in range(4):
        np.testing.assert_allclose(perms2[p][10], perms1[p][10], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(perms2[p][110], perms1[p][110], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Native rotating feature_views in GBDT, RF, DART, vector_leaf, serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_single_feature_view_matches_plain_training(device):
    """Passing feature_views=[dtrain] must match plain flc.train(..., dtrain) identically."""
    X, y, cat_cols = _make_cat_dataset(n=600, n_cats=3, n_num=2, task="binary", seed=11)
    pool = flc.CatCTRPool(max_order=2, priors=(1.0,), seed=3)
    views = pool.fit_ordered_datasets(X, y, n_perms=1, categorical_cols=cat_cols, device=device)

    params = {
        "device_type": device,
        "objective": "binary",
        "tree_structure": "oblivious",
        "max_depth": 5,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 42,
        "verbosity": -1,
    }
    b_plain = flc.train(params, views[0], num_boost_round=25)
    b_view = flc.train(params, views[0], num_boost_round=25, feature_views=[views[0]])

    X_te_ctr = pool.transform(X[:100])
    np.testing.assert_allclose(b_view.predict(X_te_ctr), b_plain.predict(X_te_ctr), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("tree_structure", ["leaf_wise", "oblivious"])
@pytest.mark.parametrize("task", ["binary", "regression", "multiclass"])
def test_rotating_feature_views_gbdt_and_embed_roundtrip(tmp_path: Path, device, tree_structure, task):
    X, y, cat_cols = _make_cat_dataset(n=900, n_cats=4, n_num=2, task=task, seed=42)
    X_tr, y_tr = X[:700], y[:700]
    X_va, y_va = X[700:800], y[700:800]
    X_te = X[800:]

    num_classes = 3 if task == "multiclass" else 1
    pool = flc.CatCTRPool(max_order=2, priors=(1.0, 10.0), seed=17)
    views = pool.fit_ordered_datasets(
        X_tr,
        y_tr,
        n_perms=4,
        categorical_cols=cat_cols,
        num_classes=num_classes,
        device=device,
    )
    assert len(views) == 4

    X_va_ctr = pool.transform(X_va)
    dvalid = flc.Dataset(X_va_ctr, label=y_va, reference=views[0], categorical_feature=cat_cols)

    params = {
        "device_type": device,
        "objective": task,
        "tree_structure": tree_structure,
        "max_depth": 5,
        "num_leaves": 15,
        "learning_rate": 0.08,
        "seed": 7,
        "verbosity": -1,
    }
    if task == "multiclass":
        params["num_class"] = 3

    evals = {}
    booster = flc.train(
        params,
        views[0],
        num_boost_round=32,
        valid_sets=[dvalid],
        feature_views=views,
        callbacks=[flc.record_evaluation(evals)],
    )
    assert booster.current_iteration() == 32

    # Valid loss should improve over training
    metric_name = next(iter(evals["valid_0"]))
    scores = evals["valid_0"][metric_name]
    assert np.isfinite(scores).all()
    assert scores[-1] < scores[0]

    # Attach full-data CatCTRPool and verify 1x raw-input inference + .txt/.falb round-trip
    preds_ctr = booster.predict(pool.transform(X_te))
    booster.set_cat_ctr_pool(pool)
    preds_raw_cpu = booster.predict(X_te, device="cpu")
    np.testing.assert_allclose(preds_raw_cpu, preds_ctr, rtol=1e-5, atol=1e-5)

    if device == "cuda":
        preds_raw_gpu = booster.predict(X_te, device="cuda")
        np.testing.assert_allclose(preds_raw_gpu, preds_raw_cpu, rtol=1e-5, atol=1e-5)

    txt_path = tmp_path / "ots_model.txt"
    falb_path = tmp_path / "ots_model.falb"
    booster.save_model(txt_path)
    booster.save_model(falb_path, format="falb")
    for p in (txt_path, falb_path):
        loaded = flc.Booster(model_file=p)
        np.testing.assert_allclose(loaded.predict(X_te, device=device), preds_raw_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("bagging_freq", [1, 3])
def test_rotating_feature_views_bagging_rf_dart_and_honest(device, bagging_freq):
    X, y, cat_cols = _make_cat_dataset(n=600, n_cats=3, n_num=2, task="binary", seed=23)
    pool = flc.CatCTRPool(max_order=2, priors=(1.0,), seed=5)
    views = pool.fit_ordered_datasets(X, y, n_perms=4, categorical_cols=cat_cols, device=device)
    X_te_ctr = pool.transform(X[:80])

    # 1. GBDT with bagging (both freq=1 and freq=3, including CPU subset bagging when freq=3)
    b_bag = flc.train(
        {
            "device_type": device,
            "objective": "binary",
            "bagging_fraction": 0.65,
            "bagging_freq": bagging_freq,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "seed": 42,
            "verbosity": -1,
        },
        views[0],
        num_boost_round=16,
        feature_views=views,
    )
    assert np.isfinite(b_bag.predict(X_te_ctr)).all()

    # 2. RF with rotating feature_views (verifies DeferTrainScore disabled cleanly)
    b_rf = flc.train(
        {
            "device_type": device,
            "boosting": "rf",
            "objective": "binary",
            "bagging_fraction": 0.7,
            "bagging_freq": bagging_freq,
            "feature_fraction": 0.8,
            "num_leaves": 15,
            "seed": 42,
            "verbosity": -1,
        },
        views[0],
        num_boost_round=16,
        feature_views=views,
        keep_training_booster=True,
    )
    assert np.isfinite(b_rf.eval_train()[0][2])
    assert np.isfinite(b_rf.predict(X_te_ctr)).all()

    # 3. DART with rotating feature_views (verifies birth-view scoring on drop/normalize)
    b_dart = flc.train(
        {
            "device_type": device,
            "boosting": "dart",
            "objective": "binary",
            "drop_rate": 0.25,
            "bagging_fraction": 0.75,
            "bagging_freq": bagging_freq,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "seed": 42,
            "verbosity": -1,
        },
        views[0],
        num_boost_round=16,
        feature_views=views,
    )
    assert np.isfinite(b_dart.predict(X_te_ctr)).all()

    # 4. Honest trees with rotating feature_views
    if bagging_freq == 1:
        b_honest = flc.train(
            {
                "device_type": device,
                "objective": "binary",
                "honest": True,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "seed": 42,
                "verbosity": -1,
            },
            views[0],
            num_boost_round=12,
            feature_views=views,
        )
        assert np.isfinite(b_honest.predict(X_te_ctr)).all()


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
def test_rotating_feature_views_cuda_quant_and_vector_leaf_and_row_mult(quant_mode):
    X, y, cat_cols = _make_cat_dataset(n=600, n_cats=3, n_num=2, task="regression", seed=91)
    pool = flc.CatCTRPool(max_order=2, priors=(1.0,), seed=11)
    views = pool.fit_ordered_datasets(X, y, n_perms=4, categorical_cols=cat_cols, device="cuda")
    X_te_ctr = pool.transform(X[:80])

    # Oblivious + quantized gradients + rotating OTS
    b_obl = flc.train(
        {
            "device_type": "cuda",
            "objective": "regression",
            "tree_structure": "oblivious",
            "max_depth": 5,
            "quant_mode": quant_mode,
            "learning_rate": 0.1,
            "seed": 42,
            "verbosity": -1,
        },
        views[0],
        num_boost_round=20,
        feature_views=views,
    )
    assert np.isfinite(b_obl.predict(X_te_ctr, device="cuda")).all()

    # Vector-leaf multi_quantile + rotating OTS (numeric-only views when quantized)
    mq_views = pool.fit_ordered_datasets(
        X, y, n_perms=4, categorical_cols=cat_cols, device="cuda", categorical_feature=[]
    )
    b_mq = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": [0.1, 0.5, 0.9],
            "quantile_non_crossing": True,
            "tree_mode": "vector_leaf",
            "quant_mode": quant_mode,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "seed": 42,
            "verbosity": -1,
        },
        mq_views[0],
        num_boost_round=16,
        feature_views=mq_views,
    )
    q_pred = b_mq.predict(X_te_ctr, device="cuda")
    assert q_pred.shape == (80, 3)
    assert np.all(np.diff(q_pred, axis=1) >= -1e-12)

    # row_mult + rotating OTS
    if quant_mode == "fixedpoint":
        rng = np.random.RandomState(5)
        rm = rng.choice([0, 1, 2], size=len(y), p=[0.2, 0.6, 0.2]).astype(np.uint8)
        b_rm = flc.train(
            {
                "device_type": "cuda",
                "objective": "regression",
                "quant_mode": quant_mode,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "seed": 42,
                "verbosity": -1,
            },
            views[0],
            num_boost_round=12,
            row_mult=rm,
            feature_views=views,
        )
        assert np.isfinite(b_rm.predict(X_te_ctr, device="cuda")).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_rotating_feature_views_rollback_reset_param_and_clear(device):
    """RollbackOneIter must restore exact training score on the rolled-back tree's birth view."""
    X, y, cat_cols = _make_cat_dataset(n=500, n_cats=3, n_num=2, task="regression", seed=61)
    pool = flc.CatCTRPool(max_order=1, priors=(1.0,), seed=3)
    views = pool.fit_ordered_datasets(X, y, n_perms=4, categorical_cols=cat_cols, device=device)

    params = {
        "device_type": device,
        "objective": "regression",
        "metric": "l2",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "seed": 42,
        "verbosity": -1,
    }
    booster = flc.Booster(params=params, train_set=views[0])
    booster.set_feature_views(views)

    for _ in range(6):
        booster.update()
    loss_at_6 = booster.eval_train()[0][2]

    # Step to iter 7 (grown on view 6 % 4 = 2), then rollback: training loss must match iter 6!
    booster.update()
    booster.rollback_one_iter()
    loss_after_rollback = booster.eval_train()[0][2]
    np.testing.assert_allclose(loss_after_rollback, loss_at_6, rtol=1e-10, atol=1e-10)

    # Reset learning_rate and bagging via reset_parameter while views are active
    booster.reset_parameter({"learning_rate": 0.05, "bagging_fraction": 0.8, "bagging_freq": 2})
    for _ in range(4):
        booster.update()
    assert booster.current_iteration() == 10

    # Refit returns a new refit Booster cleanly without disturbing the active views
    refit_b = booster.refit(pool.transform(X), y)
    assert np.isfinite(refit_b.predict(pool.transform(X[:20]))).all()

    # Clear feature views and verify free_dataset works cleanly
    booster.set_feature_views(None)
    booster.update()
    assert booster.current_iteration() == 11
    booster.free_dataset()


def test_ordered_ts_and_feature_views_validation_errors():
    X, y, cat_cols = _make_cat_dataset(n=200, n_cats=3, n_num=2, task="binary", seed=88)

    with pytest.raises(ValueError, match="device must be"):
        flc.CatCTRPool(device="tpu")

    with pytest.raises(ValueError, match="gpu_device_id"):
        flc.CatCTRPool(gpu_device_id=-1)

    pool = flc.CatCTRPool(max_order=1, seed=1)
    with pytest.raises(ValueError, match="n_perms must be >= 1"):
        pool.fit_ordered_perms(X, y, n_perms=0, categorical_cols=cat_cols, device="cpu")

    if _HAS_CUDA:
        with pytest.raises(FalcataError, match="Ordered Target Statistics"):
            pool.fit_transform(X, y, categorical_cols=cat_cols, fold_ids=np.arange(len(y)) % 3, device="cuda")

    # Misaligned feature_views (different max_bin / no reference) must raise
    views = pool.fit_ordered_datasets(X, y, n_perms=2, categorical_cols=cat_cols, device="cpu")
    bad_ds = flc.Dataset(pool.transform(X), label=y, params={"max_bin": 31, "device_type": "cpu"}).construct()
    booster = flc.Booster(params={"objective": "binary", "device_type": "cpu", "verbosity": -1}, train_set=views[0])
    with pytest.raises(FalcataError, match="incompatible bin mappers"):
        booster.set_feature_views([views[0], bad_ds])

    # Mismatched row count must raise
    short_ds = flc.Dataset(pool.transform(X[:100]), label=y[:100], reference=views[0]).construct()
    with pytest.raises(FalcataError, match="row count"):
        booster.set_feature_views([views[0], short_ds])

    # Non-Dataset element must raise TypeError
    with pytest.raises(TypeError, match="Dataset"):
        booster.set_feature_views([views[0], "not_a_dataset"])  # type: ignore[list-item]

    # trees_per_gradient > 1 must raise
    b_tpg = flc.Booster(
        params={
            "objective": "binary",
            "device_type": "cpu",
            "trees_per_gradient": 2,
            "feature_fraction": 0.8,
            "verbosity": -1,
        },
        train_set=views[0],
    )
    with pytest.raises(FalcataError, match="trees_per_gradient"):
        b_tpg.set_feature_views(views)


def test_ordered_ts_review_regressions():
    """Regression tests for view lifetime, mutation, bagging_freq clear, label-less views, rollback, and RNG seeds."""
    rng = np.random.RandomState(7)
    X = np.arange(200, dtype=np.float64).reshape(-1, 1)
    y = np.sin(X[:, 0] / 10.0)
    base_params = {
        "objective": "regression",
        "device_type": "cpu",
        "verbosity": -1,
        "metric": "l2",
        "num_threads": 2,
        "min_data_in_leaf": 5,
        "learning_rate": 0.3,
    }

    # 1. Updating train_set label in-place must NOT drop Python ownership of attached feature views
    d = flc.Dataset(X, label=y, params=base_params).construct()
    e = flc.Dataset(X[::-1].copy(), label=y, reference=d).construct()
    b = flc.Booster(params=base_params, train_set=d)
    b.set_feature_views([d, e])
    b.update()
    w = weakref.ref(e)
    del e
    gc.collect()
    assert w() is not None
    d.set_label(y + 1.0)
    b.update()
    assert w() is not None
    assert np.isfinite(b.eval_train()[0][2])

    # 2. Clearing feature views after an external-view iteration refuses silent-drift rollback
    #    AND leaves tree weights / predictions completely unmutated (strong exception safety).
    preds_before_rejected_rb = b.predict(X)
    b.set_feature_views(None)
    with pytest.raises(FalcataError, match="detached or replaced"):
        b.rollback_one_iter()
    np.testing.assert_allclose(b.predict(X), preds_before_rejected_rb, rtol=0.0, atol=0.0)

    # 2b. Attaching views after CPU subset-bagging + immediate reset_parameter has no UAF
    p_sub = dict(base_params, bagging_fraction=0.6, bagging_freq=3)
    d_sub = flc.Dataset(X, label=y, params=p_sub).construct()
    e_sub = flc.Dataset(X[::-1].copy(), label=y, reference=d_sub).construct()
    b_sub = flc.Booster(params=p_sub, train_set=d_sub)
    b_sub.update()
    b_sub.set_feature_views([d_sub, e_sub])
    b_sub.reset_parameter({"num_leaves": 30})
    b_sub.update()
    assert np.isfinite(b_sub.eval_train()[0][2])

    # 2c. Resetting training data mid-training preserves iter_birth_views_ alignment
    d_new = flc.Dataset(X.copy(), label=y, reference=d).construct()
    b_rt = flc.Booster(params=base_params, train_set=d)
    b_rt.update()
    b_rt.update()
    b_rt.update(train_set=d_new)
    e_rt = flc.Dataset(X[::-1].copy(), label=y, reference=d_new).construct()
    b_rt.set_feature_views([d_new, e_rt])
    loss_before_ext = b_rt.eval_train()[0][2]
    b_rt.update()  # iter 3 -> e_rt (3 % 2 == 1)
    b_rt.rollback_one_iter()
    np.testing.assert_allclose(b_rt.eval_train()[0][2], loss_before_ext, rtol=1e-10, atol=1e-10)

    # 3. Mutating an attached view Dataset in place via add_features_from raises cleanly
    d2 = flc.Dataset(X, label=y, params=base_params).construct()
    e2 = flc.Dataset(X[::-1].copy(), label=y, reference=d2).construct()
    b2 = flc.Booster(params=base_params, train_set=d2)
    b2.set_feature_views([d2, e2])
    b2.update()
    e2.add_features_from(flc.Dataset(X, label=y, params=base_params).construct())
    with pytest.raises(FalcataError, match="mutated after attachment"):
        b2.update()

    # 4. bagging_freq=3 + clear views syncs active bag onto base tree_learner_ (no score mismatch)
    p_bag = dict(base_params, bagging_fraction=0.6, bagging_freq=3)
    d3 = flc.Dataset(X, label=y, params=p_bag).construct()
    e3 = flc.Dataset(X[::-1].copy(), label=y, reference=d3).construct()
    b3 = flc.Booster(params=p_bag, train_set=d3)
    b3.set_feature_views([d3, e3])
    for _ in range(4):
        b3.update()
    b3.set_feature_views(None)
    b3.update()
    raw_sum = sum(
        b3.predict(X if (i % 2 == 0 or i == 4) else X[::-1].copy(), start_iteration=i, num_iteration=1, raw_score=True)
        for i in range(5)
    )
    np.testing.assert_allclose(b3.eval_train()[0][2], float(np.mean((raw_sum - y) ** 2)), rtol=1e-6, atol=1e-6)

    # 5. Balanced bagging works identically when view e has label=None
    y_bin = (y > 0).astype(np.float64)
    p_bal = dict(
        base_params,
        objective="binary",
        metric="binary_logloss",
        pos_bagging_fraction=0.2,
        neg_bagging_fraction=1.0,
        bagging_freq=1,
    )
    d4 = flc.Dataset(X, label=y_bin, params=p_bal).construct()
    counts = []
    for lbl in (y_bin, None):
        e4 = flc.Dataset(X.copy(), label=lbl, reference=d4).construct()
        b4 = flc.Booster(params=p_bal, train_set=d4)
        b4.set_feature_views([d4, e4])
        b4.update()
        b4.update()
        counts.append(b4.dump_model()["tree_info"][1]["tree_structure"]["internal_count"])
    assert counts[0] == counts[1] < len(y_bin)

    # 6. Independent per-view RNG seeds prevent identical feature_fraction draws across views
    X10 = rng.randn(200, 10)
    p_rf = dict(base_params, boosting="rf", feature_fraction=0.1, min_data_in_leaf=20)
    d5 = flc.Dataset(X10, label=y, params=p_rf).construct()
    e5 = flc.Dataset(X10.copy(), label=y, reference=d5, params=p_rf).construct()
    b5 = flc.train(p_rf, d5, num_boost_round=10, feature_views=[d5, e5])
    feats = [t["tree_structure"]["split_feature"] for t in b5.dump_model()["tree_info"]]
    assert not all(feats[2 * k] == feats[2 * k + 1] for k in range(5))

    # 7. Strong exception safety on failed CatCTRPool.fit_ordered_perms (pandas categories intact)
    pd = pytest.importorskip("pandas")
    df_fwd = pd.DataFrame({"a": pd.Categorical(["a", "a", "b", "b"], categories=["a", "b"])})
    df_rev = pd.DataFrame({"a": pd.Categorical(["a", "a", "b", "b"], categories=["b", "a"])})
    pool = flc.CatCTRPool(max_order=1, priors=(1.0,))
    pool.fit_ordered_perms(df_fwd, [1.0, 1.0, 0.0, 0.0], device="cpu")
    before = pool.transform(df_fwd)
    with pytest.raises(ValueError, match="y length"):
        pool.fit_ordered_perms(df_rev, [1.0], device="cpu")
    after = pool.transform(df_fwd)
    np.testing.assert_allclose(after["__cat_ctr_1"].to_numpy(), before["__cat_ctr_1"].to_numpy(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_cat_ctr_fit_transform_multi_perm_precision_and_refit_safety(device):
    """Multi-perm averaging stays in float64 before float32 cast and failed refits keep prior state."""
    # Canceling large targets that lose precision if rounded to float32 before averaging across perms.
    X = np.array([[0.0], [0.0]], dtype=np.float64)
    y = np.array([499999996.0, -299999996.0], dtype=np.float64)
    pool_cpu = flc.CatCTRPool(max_order=1, priors=(1.0,), n_perms=2, seed=0)
    out_cpu = pool_cpu.fit_transform(X, y, categorical_cols=[0], copy_orig=False, dtype=np.float32, device="cpu")
    pool_dev = flc.CatCTRPool(max_order=1, priors=(1.0,), n_perms=2, seed=0)
    out_dev = pool_dev.fit_transform(X, y, categorical_cols=[0], copy_orig=False, dtype=np.float32, device=device)
    np.testing.assert_allclose(out_dev, out_cpu, rtol=1e-6, atol=1e-6)
    assert float(out_dev[0, 1]) == pytest.approx(1.0, abs=1e-5)

    # Strong exception safety on failed fit_transform refit (handle + pandas categories preserved).
    pd = pytest.importorskip("pandas")
    df_fwd = pd.DataFrame({"a": pd.Categorical(["a", "a", "b", "b"], categories=["a", "b"])})
    df_rev = pd.DataFrame({"a": pd.Categorical(["a", "a", "b", "b"], categories=["b", "a"])})
    pool_safe = flc.CatCTRPool(max_order=1, priors=(1.0,), n_perms=2, seed=0)
    pool_safe.fit_transform(df_fwd, [1.0, 1.0, 0.0, 0.0], device=device)
    before = pool_safe.transform(df_fwd)
    with pytest.raises(ValueError, match="y length"):
        pool_safe.fit_transform(df_rev, [1.0], device=device)
    after = pool_safe.transform(df_fwd)
    np.testing.assert_allclose(after["__cat_ctr_1"].to_numpy(), before["__cat_ctr_1"].to_numpy(), rtol=0.0, atol=0.0)

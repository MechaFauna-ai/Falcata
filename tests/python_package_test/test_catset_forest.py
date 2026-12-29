# coding: utf-8
"""CPU & CUDA tests for native Categorical-Set Decision Forests (arXiv:2009.09991)."""

import gc
import os
import pickle

import numpy as np
import pytest

import falcata as flc

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_skip_if_no_cuda = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA tests require TASK=cuda")


def _make_movielens_like(n: int = 800, seed: int = 42):
    rng = np.random.default_rng(seed)
    genres_vocab = [
        "action",
        "sci-fi",
        "drama",
        "comedy",
        "horror",
        "thriller",
        "romance",
        "animation",
        "documentary",
        "fantasy",
        "noir",
        "musical",
    ]
    n_tags = 60
    genres = []
    tags = []
    X_num = rng.normal(size=(n, 3)).astype(np.float32)
    X_num[rng.random(X_num.shape) < 0.05] = np.nan

    y_reg = np.zeros(n, dtype=np.float64)
    for i in range(n):
        kg = int(rng.integers(0, 4))
        g_row = rng.choice(genres_vocab, size=kg, replace=False).tolist()
        kt = int(rng.integers(0, 5))
        t_row = rng.integers(0, n_tags, size=kt).tolist()
        # Add occasional duplicate tokens to verify deduplication.
        if kt > 0 and i % 7 == 0:
            t_row.append(t_row[0])
        genres.append(g_row)
        tags.append(t_row)

        pos_g = ("sci-fi" in g_row) or ("noir" in g_row)
        neg_g = ("musical" in g_row) or ("horror" in g_row)
        pos_t = (3 in t_row) or (17 in t_row)
        x0 = 0.0 if np.isnan(X_num[i, 0]) else float(X_num[i, 0])
        y_reg[i] = (
            (2.2 if pos_g else 0.0)
            - (1.9 if neg_g else 0.0)
            + (1.5 if pos_t else 0.0)
            + 0.7 * x0
            + rng.normal(0.0, 0.25)
        )

    y_bin = (y_reg > 0.5).astype(np.float64)
    y_multi = np.digitize(y_reg, bins=[-0.5, 1.2]).astype(np.float64)
    return genres, tags, X_num, y_reg, y_bin, y_multi


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
@pytest.mark.parametrize("boosting_type", ["gbdt", "rf"])
def test_catset_forest_regression_binary_multiclass(device, boosting_type):
    genres, tags, X_num, y_reg, y_bin, y_multi = _make_movielens_like(n=900, seed=123)
    tr = slice(0, 700)
    te = slice(700, 900)

    # Regression
    m_reg = flc.CatSetForest(
        objective="regression",
        boosting_type=boosting_type,
        n_estimators=40,
        max_depth=6,
        max_leaves=24,
        subsample=0.85,
        learning_rate=0.15,
        device=device,
        random_state=7,
    ).fit([genres[tr], tags[tr]], y_reg[tr], X_num=X_num[tr])
    p_reg = m_reg.predict([genres[te], tags[te]], X_num=X_num[te])
    rmse = float(np.sqrt(np.mean((p_reg - y_reg[te]) ** 2)))
    assert rmse < 0.75
    assert m_reg.feature_importances_ is not None
    assert m_reg.feature_importances_.shape == (5,)
    assert np.isclose(np.sum(m_reg.feature_importances_), 1.0, atol=1e-6)

    # Binary + predict_proba
    m_bin = flc.CatSetForest(
        objective="binary",
        boosting_type=boosting_type,
        n_estimators=40,
        max_depth=6,
        max_leaves=24,
        subsample=0.85,
        learning_rate=0.15,
        device=device,
        random_state=8,
    ).fit([genres[tr], tags[tr]], y_bin[tr], X_num=X_num[tr])
    p_bin = m_bin.predict([genres[te], tags[te]], X_num=X_num[te])
    proba_bin = m_bin.predict_proba([genres[te], tags[te]], X_num=X_num[te])
    assert proba_bin.shape == (200, 2)
    np.testing.assert_allclose(proba_bin[:, 1], p_bin, atol=1e-12)
    np.testing.assert_allclose(proba_bin.sum(axis=1), 1.0, atol=1e-12)
    acc_bin = float(np.mean((p_bin >= 0.5) == y_bin[te]))
    assert acc_bin > 0.85

    # Multiclass (pure categorical-set, no numerical features)
    m_multi = flc.CatSetForest(
        objective="multiclass",
        boosting_type=boosting_type,
        num_class=3,
        n_estimators=35,
        max_depth=5,
        max_leaves=16,
        subsample=0.85,
        learning_rate=0.15,
        device=device,
        random_state=9,
    ).fit([genres[tr], tags[tr]], y_multi[tr])
    proba_m = m_multi.predict_proba([genres[te], tags[te]])
    assert proba_m.shape == (200, 3)
    np.testing.assert_allclose(proba_m.sum(axis=1), 1.0, atol=1e-9)
    acc_m = float(np.mean(np.argmax(proba_m, axis=1) == y_multi[te]))
    assert acc_m >= 0.70


@_skip_if_no_cuda
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("boosting_type", ["gbdt", "rf"])
def test_catset_forest_exact_cpu_cuda_parity_and_determinism(objective, boosting_type):
    genres, tags, X_num, y_reg, y_bin, y_multi = _make_movielens_like(n=500, seed=404)
    y = {"regression": y_reg, "binary": y_bin, "multiclass": y_multi}[objective]
    kwargs = {
        "objective": objective,
        "boosting_type": boosting_type,
        "num_class": 3 if objective == "multiclass" else None,
        "n_estimators": 15,
        "max_depth": 5,
        "max_leaves": 16,
        "min_samples_leaf": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_token_count": 2,
        "max_selected_items": 8,
        "item_sampling_ratio": 0.9,
        "random_state": 55,
    }
    m_cpu = flc.CatSetForest(device="cpu", **kwargs).fit([genres, tags], y, X_num=X_num)
    m_gpu1 = flc.CatSetForest(device="cuda", **kwargs).fit([genres, tags], y, X_num=X_num)
    m_gpu2 = flc.CatSetForest(device="cuda", **kwargs).fit([genres, tags], y, X_num=X_num)

    p_cpu = m_cpu.predict([genres, tags], X_num=X_num, device="cpu")
    p_gpu1 = m_gpu1.predict([genres, tags], X_num=X_num, device="cuda")
    p_gpu2 = m_gpu2.predict([genres, tags], X_num=X_num, device="cuda")
    p_gpu_on_cpu = m_gpu1.predict([genres, tags], X_num=X_num, device="cpu")

    np.testing.assert_array_equal(p_gpu1, p_gpu2)
    np.testing.assert_allclose(p_gpu1, p_cpu, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(p_gpu1, p_gpu_on_cpu, atol=1e-12, rtol=1e-12)


def test_catset_forest_serialization_oov_empty_and_csr_input(tmp_path):
    genres, tags, X_num, y_reg, _, _ = _make_movielens_like(n=250, seed=99)
    # Test zero-overhead pre-packed CSR tuple for integer column.
    offs = np.zeros(len(tags) + 1, dtype=np.int64)
    flat = []
    for i, row in enumerate(tags):
        flat.extend(row)
        offs[i + 1] = len(flat)
    csr_tags = (offs, np.asarray(flat, dtype=np.int32), 60)

    w = np.linspace(0.5, 1.5, len(y_reg))
    m = flc.CatSetForest(
        objective="regression",
        n_estimators=20,
        max_depth=4,
        max_leaves=12,
        device="cpu",
        random_state=17,
    ).fit([genres, csr_tags], y_reg, X_num=X_num, sample_weight=w)

    # Test unseen OOV string tokens, out-of-range int tokens, and completely empty sets at predict time.
    test_genres = [[], ["unseen_genre", "sci-fi"], ["another_oov"]]
    test_tags = [[], [99999, -5, 3], []]
    test_num = np.array([[0.1, 0.2, 0.3], [np.nan, -0.5, 0.4], [0.0, 0.0, 0.0]], dtype=np.float32)

    p_orig = m.predict([test_genres, test_tags], X_num=test_num)
    assert np.all(np.isfinite(p_orig))

    # Pickle round-trip (preserves string vocab_maps AND registers live finalizer on restored object).
    m_pkl = pickle.loads(pickle.dumps(m))
    assert m_pkl._finalizer is not None
    assert m_pkl._finalizer.alive
    np.testing.assert_array_equal(m_pkl.predict([test_genres, test_tags], X_num=test_num), p_orig)

    # Native FLCS file AND bytes round-trip MUST preserve string vocabularies (including numeric-looking strings!).
    num_str_col = [["12", "007"], ["42"], ["12"], ["42", "99"]] * 25
    y_ns = np.array([1.0, 0.0, 1.0, 0.0] * 25, dtype=np.float64)
    m_str = flc.CatSetForest(objective="binary", n_estimators=15, max_depth=3, device="cpu").fit([num_str_col], y_ns)
    p_str_orig = m_str.predict([[["12"], ["42"], ["unseen_zip"], []]])
    str_file = tmp_path / "catset_str.flcs"
    m_str.save_model(str_file)
    m_str_file = flc.CatSetForest.load_model(str_file, device="cpu")
    m_str_buf = flc.CatSetForest.from_bytes(m_str.to_bytes(), device="cpu")
    np.testing.assert_array_equal(m_str_file.predict([[["12"], ["42"], ["unseen_zip"], []]]), p_str_orig)
    np.testing.assert_array_equal(m_str_buf.predict([[["12"], ["42"], ["unseen_zip"], []]]), p_str_orig)

    # File save/load round-trip on integer/CSR model.
    m_int = flc.CatSetForest(objective="regression", n_estimators=15, max_depth=4, device="cpu").fit(
        [csr_tags], y_reg, X_num=X_num
    )
    out_file = tmp_path / "catset.flcs"
    m_int.save_model(out_file)
    m_loaded = flc.CatSetForest.load_model(out_file, device="cpu")
    np.testing.assert_array_equal(
        m_loaded.predict([csr_tags], X_num=X_num),
        m_int.predict([csr_tags], X_num=X_num),
    )
    assert m_loaded.n_estimators == 15
    assert m_loaded.max_depth == 4
    assert m_loaded.vocab_sizes_ == [60]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_skip_if_no_cuda)])
def test_catset_forest_edge_cases_and_review_regressions(device):
    # 1. RF leaf centering: constant target y=10.0 with default lambda_l2=1.0 must have zero bias toward 0.
    tags_const = [[0, 1], [1, 2], [0], [2]] * 10
    y_const = np.full(40, 10.0, dtype=np.float64)
    m_rf = flc.CatSetForest(
        objective="regression", boosting_type="rf", n_estimators=10, lambda_l2=1.0, device=device
    ).fit([tags_const], y_const)
    np.testing.assert_allclose(m_rf.predict([tags_const]), 10.0, atol=1e-9)

    # 2. Numerical missing-vs-present split with 1 distinct finite value + NaNs.
    X_nan_only = np.array([[np.nan]] * 12 + [[1.0]] * 12, dtype=np.float32)
    y_nan_only = np.array([0.0] * 12 + [1.0] * 12, dtype=np.float64)
    m_nan = flc.CatSetForest(
        objective="regression", n_estimators=5, max_depth=2, learning_rate=0.5, lambda_l2=0.0, device=device
    ).fit(None, y_nan_only, X_num=X_nan_only)
    p_nan = m_nan.predict(None, X_num=X_nan_only)
    assert float(np.mean(p_nan[:12])) < 0.1
    assert float(np.mean(p_nan[12:])) > 0.9

    # 3. Quantile bin edges with max_bins=2 on tied values {0x5, 1x5, 2x10} must find balanced split.
    X_q = np.array([[0.0]] * 5 + [[1.0]] * 5 + [[2.0]] * 10, dtype=np.float32)
    y_q = np.array([0.0] * 10 + [1.0] * 10, dtype=np.float64)
    m_q = flc.CatSetForest(
        objective="regression", n_estimators=5, max_bins=2, learning_rate=0.5, lambda_l2=0.0, device=device
    ).fit(None, y_q, X_num=X_q)
    p_q = m_q.predict(None, X_num=X_q)
    assert float(np.mean(p_q[:10])) < 0.1
    assert float(np.mean(p_q[10:])) > 0.9

    # 4. Small-scale target (1e-12) must not quantize to zero.
    tags_sm = [[0], [1]] * 10
    y_sm = np.array([-1e-12, 1e-12] * 10, dtype=np.float64)
    m_sm = flc.CatSetForest(
        objective="regression",
        n_estimators=1,
        learning_rate=1.0,
        lambda_l2=0.0,
        min_sum_hessian_leaf=0.0,
        device=device,
    ).fit([tags_sm], y_sm)
    p_sm = m_sm.predict([[[0], [1]]])
    np.testing.assert_allclose(p_sm, [-1e-12, 1e-12], rtol=1e-5, atol=1e-17)

    # 5. Generator/iterator rows must not be exhausted before encoding.
    gen_col = ((t for t in (["a"] if i % 2 == 0 else ["b"])) for i in range(20))
    y_gen = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(20)], dtype=np.float64)
    m_gen = flc.CatSetForest(
        objective="regression", n_estimators=5, learning_rate=0.5, lambda_l2=0.0, device=device
    ).fit([gen_col], y_gen)
    p_gen = m_gen.predict([((t for t in r) for r in [["a"], ["b"]])])
    assert p_gen[0] > 0.85
    assert p_gen[1] < 0.15

    # 6. Empty training column + unseen string token at predict time must cleanly treat as OOV.
    m_empty = flc.CatSetForest(objective="regression", n_estimators=2, device=device).fit(
        [[[] for _ in range(12)]], np.zeros(12)
    )
    p_emp = m_empty.predict([[["unseen_tag"], []]])
    np.testing.assert_allclose(p_emp, 0.0, atol=1e-12)

    # 7. Mutating self.objective after multiclass fit must not corrupt prediction buffer;
    #    and objective="l2" alias must reject predict_proba.
    m_mc = flc.CatSetForest(objective="multiclass", num_class=3, n_estimators=3, device=device).fit(
        [[[0], [1], [2]] * 10], np.array([0, 1, 2] * 10, dtype=np.float64)
    )
    m_mc.objective = "regression"
    p_mc = m_mc.predict([[[0], [1], [2]]])
    assert p_mc.shape == (3, 3)

    m_l2 = flc.CatSetForest(objective="l2", n_estimators=2, device=device).fit(
        [[[0], [1]] * 6], np.array([0.0, 1.0] * 6)
    )
    with pytest.raises(flc.basic.FalcataError, match="binary and multiclass"):
        m_l2.predict_proba([[[0], [1]]])

    # 8. Pre-packed CSR int64 overflow must be rejected instead of wrapping to token 0.
    bad_toks = np.array([1 << 32, 1] * 5, dtype=np.int64)
    with pytest.raises(ValueError, match="out of valid range"):
        flc.CatSetForest(objective="regression", n_estimators=1, device=device).fit(
            [(np.arange(11, dtype=np.int64), bad_toks, 2)], np.array([0.0, 1.0] * 5)
        )

    # 9. Out-of-range and negative integer tokens at predict time on CPU and CUDA.
    p_oov = m_l2.predict([[[-99, 100000, 1], []]], device=device)
    assert np.all(np.isfinite(p_oov))


def test_catset_from_bytes_malformed_vocab_no_double_free(tmp_path):
    """Corrupted UTF-8 or NUL bytes in serialized vocabulary must raise cleanly without double-free (#1510)."""
    y = np.arange(60.0) % 7
    sets = [["alpha"] if v > 3 else ["omega"] for v in y]
    orig = flc.CatSetForest(n_estimators=2, device="cpu").fit([sets], y)
    orig_preds = orig.predict([sets])
    raw = orig.to_bytes()
    assert b"alpha" in raw

    # 1. Invalid UTF-8 in vocabulary entry: repeated from_bytes + gc.collect must not abort.
    damaged_utf8 = raw.replace(b"alpha", b"\xfflpha")
    for _ in range(5):
        with pytest.raises(UnicodeDecodeError, match="utf-8"):
            flc.CatSetForest.from_bytes(damaged_utf8, device="cpu")
        gc.collect()

    # 2. Same via load_model from disk.
    bad_path = tmp_path / "damaged_utf8.flcs"
    bad_path.write_bytes(damaged_utf8)
    for _ in range(3):
        with pytest.raises(UnicodeDecodeError, match="utf-8"):
            flc.CatSetForest.load_model(bad_path, device="cpu")
        gc.collect()

    # 3. Embedded NUL byte inside serialized string vocabulary token.
    damaged_nul = raw.replace(b"alpha", b"al\x00ha")
    for _ in range(3):
        with pytest.raises(flc.basic.FalcataError, match="NUL"):
            flc.CatSetForest.from_bytes(damaged_nul, device="cpu")
        gc.collect()

    # 4. Truncated payloads at multiple offsets must raise FalcataError cleanly.
    for cut in (0, 4, 8, len(raw) // 2, len(raw) - 1):
        with pytest.raises(flc.basic.FalcataError, match="DeserializeCatSetForest"):
            flc.CatSetForest.from_bytes(raw[:cut], device="cpu")
    gc.collect()

    # 5. Valid payload still round-trips identically after repeated failed loads.
    restored = flc.CatSetForest.from_bytes(raw, device="cpu")
    np.testing.assert_array_equal(restored.predict([sets]), orig_preds)

    # 6. Failed __setstate__ and failed refit keep an already-fitted model intact.
    state = restored.__getstate__()
    with pytest.raises(UnicodeDecodeError, match="utf-8"):
        restored.__setstate__(dict(state, bytes=damaged_utf8))
    gc.collect()
    np.testing.assert_array_equal(restored.predict([sets]), orig_preds)

    with pytest.raises(UnicodeEncodeError, match="surrogates"):
        restored.fit([[["\ud800"] if v > 3 else ["omega"] for v in y]], y)
    gc.collect()
    np.testing.assert_array_equal(restored.predict([sets]), orig_preds)

    # 7. Repeated valid __setstate__, refit, and unfitted reset cleanly release old handles.
    restored.__setstate__(state)
    np.testing.assert_array_equal(restored.predict([sets]), orig_preds)
    restored.fit([sets], y)
    np.testing.assert_array_equal(restored.predict([sets]), orig_preds)
    restored.__setstate__(flc.CatSetForest(device="cpu").__getstate__())
    gc.collect()

    # 8. Embedded NUL bytes in string tokens are rejected during fit before native persistence.
    with pytest.raises(ValueError, match="NUL"):
        flc.CatSetForest(n_estimators=2, device="cpu").fit([[["a\x00b"] if v > 3 else ["a"] for v in y]], y)

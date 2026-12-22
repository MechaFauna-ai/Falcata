# coding: utf-8
"""CPU & CUDA tests for native Categorical-Set Decision Forests (arXiv:2009.09991)."""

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

    # Pickle round-trip (preserves string vocab_maps too!).
    m_pkl = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m_pkl.predict([test_genres, test_tags], X_num=test_num), p_orig)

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

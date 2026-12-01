# coding: utf-8
"""End-to-end CPU LambdaRank + NDCG determinism, edge-case, and reference parity tests."""

import hashlib

import numpy as np
import pytest

import falcata as flc


def _make_ranking_dataset(groups, n_features=12, seed=42, weighted=False, tie_features=False):
    rng = np.random.default_rng(seed)
    n_rows = int(sum(groups))
    X = rng.standard_normal((n_rows, n_features)).astype(np.float32)
    if tie_features:
        # Quantize features coarsely to induce many score ties (and +/-0.0 scores).
        X = np.round(X * 2.0) / 2.0
    w = rng.standard_normal(n_features).astype(np.float32)
    raw = X @ w + 0.4 * rng.standard_normal(n_rows).astype(np.float32)
    y = np.digitize(raw, np.quantile(raw, [0.4, 0.7, 0.85, 0.95])).astype(np.float32)
    weights = None
    if weighted:
        weights = np.concatenate([np.full(g, rng.uniform(0.5, 2.0), dtype=np.float32) for g in groups])
    return X, y, np.asarray(groups, dtype=np.int32), weights


@pytest.mark.parametrize("lambdarank_norm", [True, False])
@pytest.mark.parametrize("truncation_level", [10, 30, 100])
@pytest.mark.parametrize("eval_at", [[1, 3, 5, 10], [100]])
@pytest.mark.parametrize("weighted", [False, True])
def test_cpu_lambdarank_ndcg_deterministic_and_edge_cases(lambdarank_norm, truncation_level, eval_at, weighted):
    # Mix single-doc, all-equal-label, small, medium, and large (500-doc) queries.
    groups = [1, 10, 25, 50, 100, 500, 30, 15, 1, 80]
    X, y, g, w = _make_ranking_dataset(groups, seed=101, weighted=weighted, tie_features=True)
    # Force query 1 (size 10) to have all-equal labels (0) and query 2 (size 25) all label 2.
    y[1:11] = 0.0
    y[11:36] = 2.0

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": eval_at,
        "lambdarank_norm": lambdarank_norm,
        "lambdarank_truncation_level": truncation_level,
        "device_type": "cpu",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "seed": 7,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 4,
        "verbose": -1,
    }

    md5s = []
    evals_runs = []
    preds_runs = []
    for _ in range(2):
        dtrain = flc.Dataset(X, label=y, group=g, weight=w, free_raw_data=False)
        dvalid = flc.Dataset(X, label=y, group=g, weight=w, reference=dtrain, free_raw_data=False)
        evals = {}
        bst = flc.train(
            params,
            dtrain,
            num_boost_round=6,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[flc.record_evaluation(evals)],
        )
        md5s.append(hashlib.md5(bst.model_to_string().encode("utf-8")).hexdigest())
        evals_runs.append(evals["valid"])
        preds_runs.append(bst.predict(X))

    assert md5s[0] == md5s[1]
    np.testing.assert_array_equal(preds_runs[0], preds_runs[1])
    for metric_name, vals0 in evals_runs[0].items():
        vals1 = evals_runs[1][metric_name]
        assert [float(v).hex() for v in vals0] == [float(v).hex() for v in vals1]
        assert all(0.0 <= v <= 1.0 + 1e-12 for v in vals0)


def test_ndcg_eval_matches_numpy_reference_with_ties_signed_zero_and_large_query():
    groups = [1, 8, 20, 500]
    rng = np.random.default_rng(2026)
    n = sum(groups)
    X = np.zeros((n, 2), dtype=np.float32)
    y = rng.integers(0, 5, size=n).astype(np.float32)
    # All-zero query for query 1
    y[1:9] = 0.0

    # Inject init_score containing exact ties, -0.0, +0.0, and wide dynamic range
    init_score = rng.standard_normal(n).astype(np.float64)
    init_score[::5] = -0.0
    init_score[1::5] = +0.0
    init_score[2::5] = 0.5
    init_score[3::5] = 0.5

    eval_at = [1, 3, 5, 10, 100]
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": eval_at,
        "device_type": "cpu",
        "num_threads": 1,
        "verbose": -1,
    }
    dvalid = flc.Dataset(X, label=y, group=groups, init_score=init_score, free_raw_data=False)
    bst = flc.Booster(params=params, train_set=dvalid)
    eval_tuples = bst.eval_train()
    got_by_name = {name: val for _, name, val, _ in eval_tuples}

    # Pure-NumPy stable-sort reference (descending score, ascending index tie-break).
    label_gain = np.array([(1 << i) - 1 if i > 0 else 0.0 for i in range(31)], dtype=np.float64)
    discounts = 1.0 / np.log2(2.0 + np.arange(1000, dtype=np.float64))

    ref_ndcg = np.zeros(len(eval_at), dtype=np.float64)
    offset = 0
    for cnt in groups:
        q_y = y[offset : offset + cnt].astype(np.int64)
        q_s = init_score[offset : offset + cnt]
        offset += cnt
        # Stable sort descending: sort by (-score) with mergesort (preserves ascending idx on ties & +/-0.0).
        order = np.argsort(-q_s, kind="mergesort")
        ideal_labels = np.sort(q_y)[::-1]
        for j, k in enumerate(eval_at):
            kk = min(k, cnt)
            max_dcg = float(np.sum(label_gain[ideal_labels[:kk]] * discounts[:kk]))
            if max_dcg <= 0.0:
                ref_ndcg[j] += 1.0
            else:
                dcg = float(np.sum(label_gain[q_y[order[:kk]]] * discounts[:kk]))
                ref_ndcg[j] += dcg / max_dcg
    ref_ndcg /= len(groups)

    for j, k in enumerate(eval_at):
        got = got_by_name[f"ndcg@{k}"]
        np.testing.assert_allclose(got, ref_ndcg[j], rtol=1e-13, atol=1e-13)

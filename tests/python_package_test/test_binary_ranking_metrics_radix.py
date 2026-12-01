import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import falcata as flc


def _eval_metric_from_scores(scores, labels, metric, weights=None, num_threads=4):
    n = len(scores)
    x = np.zeros((n, 1), dtype=np.float32)
    dset = flc.Dataset(x, label=labels, weight=weights, init_score=scores)
    params = {
        "device_type": "cpu",
        "objective": "none",
        "metric": metric,
        "num_threads": num_threads,
        "min_data_in_leaf": 1,
        "verbosity": -1,
    }
    booster = flc.Booster(params, train_set=dset)
    return booster.eval_train()[0][2]


@pytest.mark.parametrize("metric", ["auc", "average_precision"])
@pytest.mark.parametrize("n", [1, 2, 10, 4095, 4096, 4097, 20000])
@pytest.mark.parametrize("weighted", [False, True])
def test_binary_ranking_metrics_boundary_and_thread_bit_identity(metric, n, weighted):
    rng = np.random.default_rng(1000 + n)
    scores = rng.standard_normal(n).astype(np.float64)
    labels = (rng.random(n) > 0.4).astype(np.float32)
    weights = rng.uniform(0.1, 2.0, size=n).astype(np.float32) if weighted else None

    val_1t = _eval_metric_from_scores(
        scores, labels, metric, weights=weights, num_threads=1
    )
    val_mt = _eval_metric_from_scores(
        scores, labels, metric, weights=weights, num_threads=4
    )
    assert float(val_1t).hex() == float(val_mt).hex()

    if len(np.unique(labels)) == 2:
        if metric == "auc":
            ref = roc_auc_score(labels, scores, sample_weight=weights)
        else:
            ref = average_precision_score(labels, scores, sample_weight=weights)
        assert val_mt == pytest.approx(ref, rel=1e-7, abs=1e-7)


@pytest.mark.parametrize("metric", ["auc", "average_precision"])
@pytest.mark.parametrize("weighted", [False, True])
def test_binary_ranking_metrics_extreme_and_subnormal_scores(metric, weighted):
    # Note: Dataset init_score sanitizes +/-inf and NaN via Common::AvoidInf;
    # raw +/-inf and NaN scores are exercised directly in C++ gtests.
    n = 8192
    rng = np.random.default_rng(2026)
    pool = np.array(
        [
            -1e300,
            -1e100,
            -1.5,
            -np.finfo(np.float64).tiny,
            -np.nextafter(0.0, 1.0),
            -0.0,
            +0.0,
            np.nextafter(0.0, 1.0),
            np.finfo(np.float64).tiny,
            1.5,
            1e100,
            1e300,
        ],
        dtype=np.float64,
    )
    scores = pool[rng.integers(0, len(pool), size=n)]
    labels = rng.integers(0, 2, size=n).astype(np.float32)
    weights = rng.integers(1, 5, size=n).astype(np.float32) if weighted else None

    val_1t = _eval_metric_from_scores(
        scores, labels, metric, weights=weights, num_threads=1
    )
    val_mt = _eval_metric_from_scores(
        scores, labels, metric, weights=weights, num_threads=4
    )
    assert float(val_1t).hex() == float(val_mt).hex()

    # Replace -0.0 with +0.0 and confirm bit-identical tie-group handling
    scores_pos_zero = scores.copy()
    scores_pos_zero[scores_pos_zero == 0.0] = 0.0
    val_pos_zero = _eval_metric_from_scores(
        scores_pos_zero, labels, metric, weights=weights, num_threads=4
    )
    assert float(val_mt).hex() == float(val_pos_zero).hex()


@pytest.mark.parametrize("metric", ["auc", "average_precision"])
def test_binary_ranking_metrics_ties_and_degenerate_labels(metric):
    n = 10000
    rng = np.random.default_rng(3030)
    labels = (rng.random(n) > 0.3).astype(np.float32)
    weights = rng.uniform(0.25, 4.0, size=n).astype(np.float32)

    # All-tied scores
    all_tied = np.full(n, -0.0, dtype=np.float64)
    v1 = _eval_metric_from_scores(
        all_tied, labels, metric, weights=weights, num_threads=1
    )
    v4 = _eval_metric_from_scores(
        all_tied, labels, metric, weights=weights, num_threads=4
    )
    assert float(v1).hex() == float(v4).hex()

    # All-positive and all-negative labels -> metric returns 1.0
    scores = rng.standard_normal(n).astype(np.float64)
    assert (
        _eval_metric_from_scores(
            scores, np.ones(n, dtype=np.float32), metric, num_threads=4
        )
        == 1.0
    )
    assert (
        _eval_metric_from_scores(
            scores, np.zeros(n, dtype=np.float32), metric, num_threads=4
        )
        == 1.0
    )


@pytest.mark.parametrize("metric", ["auc", "average_precision"])
def test_binary_ranking_metrics_large_scale_and_wide_weights(metric):
    rng = np.random.default_rng(4040)

    # Large N = 500,000 unweighted & weighted bit-identity between 1 and 4 threads
    n_large = 500000
    scores_large = rng.standard_normal(n_large).astype(np.float64)
    labels_large = ((scores_large + rng.standard_normal(n_large)) > 0.0).astype(
        np.float32
    )
    weights_large = rng.uniform(0.1, 2.0, size=n_large).astype(np.float32)

    for w in (None, weights_large):
        v1 = _eval_metric_from_scores(
            scores_large, labels_large, metric, weights=w, num_threads=1
        )
        v4 = _eval_metric_from_scores(
            scores_large, labels_large, metric, weights=w, num_threads=4
        )
        assert float(v1).hex() == float(v4).hex()

    # Wide-range weights trigger exact ParallelSort fallback
    w_wide = np.where(np.arange(20000) % 3 == 0, 1e-10, 1.0).astype(np.float32)
    v_wide = _eval_metric_from_scores(
        scores_large[:20000],
        labels_large[:20000],
        metric,
        weights=w_wide,
        num_threads=4,
    )
    ref_wide = (
        roc_auc_score(labels_large[:20000], scores_large[:20000], sample_weight=w_wide)
        if metric == "auc"
        else average_precision_score(
            labels_large[:20000], scores_large[:20000], sample_weight=w_wide
        )
    )
    assert np.isfinite(v_wide)
    assert v_wide == pytest.approx(ref_wide, rel=1e-7, abs=1e-7)

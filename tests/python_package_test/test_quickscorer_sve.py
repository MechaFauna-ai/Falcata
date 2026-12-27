"""Run twice in fresh processes with FALCATA_EXPERIMENTAL_QS_SVE=0 and 1."""

import numpy as np
import pytest

import falcata as flc
from falcata.compressor import compress_quickscorer


@pytest.mark.parametrize("leaves", [31, 63, 127])
@pytest.mark.parametrize("threads", [1, 14])
def test_quickscorer_predicate_tails(leaves, threads):
    rng = np.random.default_rng(1197 + leaves)
    x = rng.standard_normal((4097, 11)).astype(np.float32)
    y = np.sin(x[:, 0]) + x[:, 3] * x[:, 7]
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": leaves,
            "min_data_in_leaf": 2,
            "num_threads": threads,
            "verbosity": -1,
            "force_col_wise": True,
        },
        flc.Dataset(x, label=y),
        num_boost_round=9,
    )
    scorer = compress_quickscorer(model)
    # One float offset forces unaligned loads. Include infinities and missing values.
    data = np.empty(x.size + 1, dtype=np.float32)[1:].reshape(x.shape)
    data[:] = x
    data[::5, 0] = np.nan
    data[::7, 3] = np.inf
    data[::11, 7] = -np.inf
    for n in (1, 3, 7, 8, 9, 31, 127, len(data)):
        expected = model.predict(data[:n], num_threads=threads, raw_score=True)
        actual = scorer.predict(data[:n], num_threads=threads, raw_score=True)
        np.testing.assert_array_equal(actual, expected)

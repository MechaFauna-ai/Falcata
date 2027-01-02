"""Check the optional SVE path and its portable fallback in fresh processes."""

import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc
from falcata.compressor import compress_quickscorer


@pytest.mark.parametrize("flag", ["0", "1"])
def test_quickscorer_predicate_tails(flag):
    env = dict(os.environ, FALCATA_EXPERIMENTAL_QS_SVE=flag)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    run = subprocess.run(
        [sys.executable, __file__], env=env, check=True, timeout=180, stdout=subprocess.PIPE, text=True
    )
    active = "QuickScorer float32: SVE threshold predicates" in run.stdout
    if flag == "1" and not active and os.environ.get("FALCATA_TEST_EXPECT_SVE") != "1":
        pytest.skip("Build or hardware lacks the optional SVE path")
    assert active == (flag == "1")


def _check(leaves, threads):
    rng = np.random.default_rng(1197 + leaves)
    x = rng.standard_normal((4097, 11)).astype(np.float32)
    y = np.sin(x[:, 0]) + x[:, 3] * x[:, 7]
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": leaves,
            "min_data_in_leaf": 2,
            "num_threads": threads,
            "verbosity": 2,
            "device_type": "cpu",
            "force_col_wise": True,
        },
        flc.Dataset(x, label=y),
        num_boost_round=9,
    )
    scorer = compress_quickscorer(model)
    # Offset the input rows by one float. Feature boundaries vary threshold alignment.
    data = np.empty(x.size + 1, dtype=np.float32)[1:].reshape(x.shape)
    data[:] = x
    data[::5, 0] = np.nan
    data[::7, 3] = np.inf
    data[::11, 7] = -np.inf
    for index, tree in enumerate(model.dump_model()["tree_info"]):
        root = tree["tree_structure"]
        column = root["split_feature"]
        threshold = np.float32(root["threshold"])
        data[3 * index : 3 * index + 3, column] = [
            np.nextafter(threshold, np.float32(-np.inf)),
            threshold,
            np.nextafter(threshold, np.float32(np.inf)),
        ]
    for n in (1, 3, 7, 8, 9, 31, 127, len(data)):
        expected = model.predict(data[:n], device="cpu", num_threads=threads, raw_score=True)
        actual = scorer.predict(data[:n], num_threads=threads, raw_score=True)
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    for leaf_count in (31, 63, 127):
        for thread_count in (1, 14):
            _check(leaf_count, thread_count)

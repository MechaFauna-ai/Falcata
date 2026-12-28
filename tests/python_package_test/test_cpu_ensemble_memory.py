"""Members of a CPU ensemble train in turns and share one set of histograms."""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import falcata as flc


def _data(n_rows, n_features):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, n_features))
    X[:, 0] = rng.integers(0, 12, n_rows)
    X[::7, 1] = np.nan
    y = X[:, 2] + 0.5 * X[:, 3] * X[:, 4] + 0.1 * X[:, 0] + 0.3 * rng.normal(size=n_rows)
    return X, y


BIG = {"num_leaves": 127, "min_data_in_leaf": 2}
SMALL = {"num_leaves": 7, "min_data_in_leaf": 20}
FOREST = {"boosting": "rf", "num_leaves": 255, "min_data_in_leaf": 2, "bagging_freq": 1, "bagging_fraction": 0.6}
# copies the sampled rows into a Dataset of their own, which can lay its histograms out differently
BAGGED = {"num_leaves": 31, "bagging_freq": 1, "bagging_fraction": 0.3}
# keeps two histograms for up to 16 leaves, so it moves them between slots within a tree
TWO_SLOTS = {"tree_growth": "oblivious", "max_depth": 4, "num_leaves": 16, "histogram_pool_size": 0.001}


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_members_train_as_if_alone(quantized, reverse):
    X, y = _data(3000, 10)
    params = {
        "objective": "regression",
        "device_type": "cpu",
        "deterministic": True,
        "num_threads": 2,
        "verbosity": -1,
        "use_quantized_grad": quantized,
        # left open, each member picks row- or column-wise building by a timing test
        "force_col_wise": True,
    }
    members = [BIG, SMALL, FOREST, BAGGED, TWO_SLOTS, dict(BIG, feature_fraction=0.5)]
    # without seeds of its own a member gets them from its position
    members = [dict(m, bagging_seed=3, extra_seed=3, feature_fraction_seed=3) for m in members]
    if reverse:
        members = members[::-1]

    def fit(specs):
        return flc.Ensemble(params=params, members=specs, num_boost_round=8).fit(
            flc.Dataset(X, y, categorical_feature=[0], params=params), member_seeds=[7] * len(specs)
        )

    together = fit(members)
    for member, booster in zip(members, together.boosters_, strict=True):
        alone = fit([member]).boosters_[0]
        np.testing.assert_array_equal(booster.predict(X, raw_score=True), alone.predict(X, raw_score=True))


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="reads the peak memory of the process from /proc"
)
def test_memory_does_not_grow_with_every_member():
    # One member's histograms here are about 200 MB, so twelve members that each kept their own would need 2.4 GB.
    script = textwrap.dedent(
        """
        import numpy as np
        import falcata as flc

        def peak_mb():
            with open("/proc/self/status") as status:
                return next(int(line.split()[1]) for line in status if line.startswith("VmHWM")) / 1024

        rng = np.random.default_rng(0)
        X = rng.normal(size=(1000, 200))
        params = {"objective": "regression", "device_type": "cpu", "num_threads": 2, "verbosity": -1}
        train = flc.Dataset(X, X[:, 0], params=params).construct()
        with open("/proc/self/clear_refs", "w") as refs:
            refs.write("5")
        before = peak_mb()
        # extra_trees=True disables SmallNodeSearch on-demand allocation so all 256 histogram slots allocate up front.
        flc.Ensemble(
            params=params,
            members=[{"num_leaves": 256, "extra_trees": True}] * 12,
            num_boost_round=2,
        ).fit(train)
        print(peak_mb() - before)
        """
    )
    out = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True).stdout
    assert float(out.split()[-1]) < 600

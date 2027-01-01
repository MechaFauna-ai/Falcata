# coding: utf-8
"""A training data swap under the distributed tree learners.

Two local processes each hold every other row. Data binned separately with the same bin bounds can take a larger
histogram layout than the old data, which kept its columns in one bundle: the collective buffers of tree_learner=data
and the global histograms of tree_learner=voting must follow it. The voting learner also picks its local candidates under
min_data_in_leaf and min_sum_hessian_in_leaf divided by the number of machines, which a swap must keep.
"""

import multiprocessing as mp
import socket

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

pytestmark = pytest.mark.skipif(BuildInfo.has_cuda, reason="These tree learners are not supported by CUDA version")


def _free_ports(n):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _params(tree_learner, rank, ports, **extra):
    return {
        "objective": "regression",
        "tree_learner": tree_learner,
        "num_machines": 2,
        "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
        "local_listen_port": ports[rank],
        "pre_partition": True,
        # the Dataset of one machine has too few rows for min_data_in_leaf: keep its features
        "feature_pre_filter": False,
        "num_threads": 1,
        "deterministic": True,
        "verbose": -1,
        **extra,
    }


def _one_hot():
    """101 indicator columns, one per row, so bundling stores them together; every machine holds every column."""
    column = (np.arange(606) // 2) % 101
    x = np.zeros((606, 101))
    x[np.arange(606), column] = 1.0
    return x, (column < 50).astype(float)


def _mostly_ones():
    """The same columns with the same two values, mostly 1, and a target that follows the first three."""
    x = np.random.default_rng(1).choice(2, size=(800, 101), p=[0.1, 0.9]).astype(float)
    return x, x[:, 0] + 0.5 * x[:, 1] + 0.25 * x[:, 2]


def _swap_worker(rank, ports, tree_learner, bundled, queue):
    params = _params(tree_learner, rank, ports, num_leaves=7, min_data_in_leaf=5, min_data_in_bin=1)
    x, y = _one_hot()
    new_x, new_y = _mostly_ones()
    old_params = {**params, "enable_bundle": bundled}
    booster = flc.Booster(params, flc.Dataset(x[rank::2], label=y[rank::2], params=old_params))
    booster.update()
    new_params = {**params, "enable_bundle": False}
    booster.update(train_set=flc.Dataset(new_x[rank::2], label=new_y[rank::2], params=new_params))
    for _ in range(3):
        booster.update()
    queue.put((rank, booster.predict(new_x)))
    booster.free_network()


def _limits_worker(rank, ports, swap, queue):
    num_rows = 160
    x = np.arange(num_rows, dtype=float).reshape(-1, 1)[rank::2]
    y = (x[:, 0] >= num_rows / 2).astype(float)
    params = _params("voting", rank, ports, num_leaves=2, min_data_in_leaf=60)
    train = flc.Dataset(x, label=y, params=params, free_raw_data=False)
    booster = flc.Booster(params, train)
    booster.update()
    if swap:
        booster.update(train_set=flc.Dataset(x, label=y, params=params, reference=train))
    else:
        booster.update()
    queue.put((rank, [tree["num_leaves"] for tree in booster.dump_model()["tree_info"]]))
    booster.free_network()


def _two_workers(target, *args):
    """What the worker of each rank put in the queue."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    ports = _free_ports(2)
    procs = [ctx.Process(target=target, args=(rank, ports, *args, queue)) for rank in range(2)]
    try:
        for p in procs:
            p.start()
        results = dict(queue.get(timeout=120) for _ in procs)
        for p in procs:
            p.join(timeout=60)
    finally:
        # a worker whose peer failed would wait for it until the network's time_out
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join()
    assert [p.exitcode for p in procs] == [0, 0]
    return results


@pytest.mark.parametrize("tree_learner", ["data", "voting"])
def test_swap_to_data_with_a_larger_histogram_layout(tree_learner):
    """The new data gives the same model whether the old data's columns were stored together or one by one."""
    models = [_two_workers(_swap_worker, tree_learner, bundled) for bundled in (False, True)]
    for rank in range(2):
        np.testing.assert_allclose(models[1][rank], models[0][rank], rtol=1e-9)


def test_swap_keeps_the_local_limits():
    assert _two_workers(_limits_worker, False)[0] == [2, 2]
    assert _two_workers(_limits_worker, True)[0] == [2, 2]

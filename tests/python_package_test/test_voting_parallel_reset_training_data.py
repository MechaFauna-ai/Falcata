# coding: utf-8
"""A training data swap keeps the voting-parallel learner's per-machine limits.

VotingParallelTreeLearner picks its local candidates under min_data_in_leaf and min_sum_hessian_in_leaf
divided by the number of machines. Two local processes train with tree_learner=voting and limits that the rows
of one machine cannot meet undivided: swapping in the same rows, binned by reference=, must leave the trees alone.
"""

import multiprocessing as mp
import socket

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

NUM_ROWS = 160


def _free_ports(n):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _worker(rank, ports, swap, queue):
    X = np.arange(NUM_ROWS, dtype=float).reshape(-1, 1)[rank::2]
    y = (X[:, 0] >= NUM_ROWS / 2).astype(float)
    params = {
        "objective": "regression",
        "tree_learner": "voting",
        "num_machines": 2,
        "machines": ",".join(f"127.0.0.1:{p}" for p in ports),
        "local_listen_port": ports[rank],
        "pre_partition": True,
        "num_leaves": 2,
        "min_data_in_leaf": 60,
        # the Dataset of one machine has too few rows for the limit: keep its feature
        "feature_pre_filter": False,
        "num_threads": 1,
        "deterministic": True,
        "verbose": -1,
    }
    train = flc.Dataset(X, label=y, params=params, free_raw_data=False)
    booster = flc.Booster(params, train)
    booster.update()
    if swap:
        booster.update(train_set=flc.Dataset(X, label=y, params=params, reference=train))
    else:
        booster.update()
    queue.put((rank, [tree["num_leaves"] for tree in booster.dump_model()["tree_info"]]))
    booster.free_network()


def _leaves(swap):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    ports = _free_ports(2)
    procs = [ctx.Process(target=_worker, args=(r, ports, swap, queue)) for r in range(2)]
    for p in procs:
        p.start()
    leaves = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    return leaves[0]


@pytest.mark.skipif(BuildInfo.has_cuda, reason="Voting-parallel training is not supported by CUDA version")
def test_swap_keeps_the_local_limits():
    assert _leaves(swap=False) == [2, 2]
    assert _leaves(swap=True) == [2, 2]

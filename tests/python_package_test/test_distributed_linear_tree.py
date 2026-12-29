# coding: utf-8
"""Regression tests for #1491: distributed training must reject linear_tree=true instead of training on one worker."""

import multiprocessing as mp
import socket

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo


def _free_ports(n: int) -> list[int]:
    socks = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _make_data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 3.0 * np.abs(X[:, 0]) + X[:, 1]
    return X, y


@pytest.mark.parametrize("tree_learner", ["serial", "data", "voting", "feature"])
@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if BuildInfo.has_cuda else ["cpu"],
)
def test_linear_tree_rejects_num_machines_gt_1(tree_learner: str, device_type: str):
    X, y = _make_data(200)
    ds = flc.Dataset(X, label=y, params={"linear_tree": True, "device_type": device_type, "verbosity": -1})
    with pytest.raises(flc.basic.FalcataError, match=r"linear_tree=true.*distributed training"):
        flc.train(
            {
                "objective": "regression",
                "linear_tree": True,
                "device_type": device_type,
                "tree_learner": tree_learner,
                "num_machines": 2,
                "num_threads": 1,
                "verbosity": -1,
            },
            ds,
            num_boost_round=5,
        )


def test_linear_tree_single_machine_data_learner_still_works():
    X, y = _make_data(300)
    base = {
        "objective": "regression",
        "linear_tree": True,
        "device_type": "cpu",
        "num_machines": 1,
        "num_threads": 1,
        "deterministic": True,
        "verbosity": -1,
    }
    m_serial = flc.train({**base, "tree_learner": "serial"}, flc.Dataset(X, label=y), num_boost_round=10)
    m_data = flc.train({**base, "tree_learner": "data"}, flc.Dataset(X, label=y), num_boost_round=10)
    np.testing.assert_allclose(m_data.predict(X), m_serial.predict(X), rtol=0, atol=1e-12)


def _network_worker(rank: int, ports: list[int], mode: str, queue: mp.Queue):
    X, y = _make_data(400)
    part = slice(rank * 200, (rank + 1) * 200)
    machines = ",".join(f"127.0.0.1:{p}" for p in ports)
    if mode == "params":
        params = {
            "objective": "regression",
            "linear_tree": True,
            "tree_learner": "data",
            "device_type": "cpu",
            "num_machines": 2,
            "machines": machines,
            "local_listen_port": ports[rank],
            "num_threads": 1,
            "verbosity": -1,
        }
        try:
            flc.train(params, flc.Dataset(X[part], label=y[part], params=params), num_boost_round=5)
            queue.put((rank, None))
        except flc.basic.FalcataError as err:
            queue.put((rank, str(err)))
    elif mode == "pre_init":
        ds = flc.Dataset(
            X[part],
            label=y[part],
            params={"linear_tree": True, "device_type": "cpu", "verbosity": -1},
        ).construct()
        flc.basic._safe_call(
            flc.basic._LIB.FLC_NetworkInit(
                flc.basic._c_str(machines),
                ports[rank],
                120,
                2,
            )
        )
        try:
            try:
                flc.Booster(
                    params={"objective": "regression", "linear_tree": True, "device_type": "cpu", "verbosity": -1},
                    train_set=ds,
                )
                queue.put((rank, None))
            except flc.basic.FalcataError as err:
                queue.put((rank, str(err)))
        finally:
            flc.basic._safe_call(flc.basic._LIB.FLC_NetworkFree())
    elif mode == "post_init":
        ds = flc.Dataset(
            X[part],
            label=y[part],
            params={"linear_tree": True, "device_type": "cpu", "verbosity": -1},
        ).construct()
        booster = flc.Booster(
            params={"objective": "regression", "linear_tree": True, "device_type": "cpu", "verbosity": -1},
            train_set=ds,
        )
        booster.set_network(machines=machines, local_listen_port=ports[rank], listen_time_out=120, num_machines=2)
        try:
            try:
                booster.update()
                queue.put((rank, None))
            except flc.basic.FalcataError as err:
                queue.put((rank, str(err)))
        finally:
            booster.free_network()


@pytest.mark.skipif(BuildInfo.has_mpi, reason="Socket network tests require non-MPI build")
@pytest.mark.parametrize("mode", ["params", "pre_init", "post_init"])
def test_linear_tree_two_process_network_rejected(mode: str):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    ports = _free_ports(2)
    procs = [ctx.Process(target=_network_worker, args=(r, ports, mode, queue)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        results = dict(queue.get(timeout=60) for _ in procs)
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join()
    assert [p.exitcode for p in procs] == [0, 0]
    for rank in (0, 1):
        err = results[rank]
        assert err is not None, f"rank {rank} unexpectedly succeeded"
        assert "linear_tree=true" in err
        assert "distributed training" in err


@pytest.mark.skipif(BuildInfo.has_mpi, reason="Dask socket cluster requires non-MPI build")
def test_dask_linear_tree_multi_worker_rejected_and_single_worker_allowed():
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    distributed = pytest.importorskip("dask.distributed")

    X, y = _make_data(400)
    X = X[np.argsort(X[:, 0])]
    y = 3.0 * np.abs(X[:, 0]) + X[:, 1]
    half = len(X) // 2

    with distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as cluster:
        with distributed.Client(cluster) as client:
            workers = list(client.scheduler_info()["workers"])

            def split(a: np.ndarray):
                parts = [client.scatter(a[i * half : (i + 1) * half], workers=[workers[i]]) for i in range(2)]
                arr = da.concatenate(
                    [da.from_delayed(dask.delayed(np.asarray)(p), (half, *a.shape[1:]), a.dtype) for p in parts]
                )
                arr = client.persist(arr)
                distributed.wait(arr)
                return arr

            dX, dy = split(X), split(y)
            with pytest.raises(flc.basic.FalcataError, match=r"linear_tree=true.*distributed training"):
                flc.DaskFalcataRegressor(
                    client=client,
                    tree_learner="data",
                    n_estimators=10,
                    linear_tree=True,
                    device_type="cpu",
                    num_threads=1,
                    verbosity=-1,
                ).fit(dX, dy)

            # Cluster and worker network state must remain healthy for a subsequent valid distributed fit.
            ok = flc.DaskFalcataRegressor(
                client=client,
                tree_learner="data",
                n_estimators=5,
                linear_tree=False,
                device_type="cpu",
                num_threads=1,
                verbosity=-1,
            ).fit(dX, dy)
            assert int(ok.to_local().booster_.trees_to_dataframe()["count"].iloc[0]) == len(X)

    # Single-worker Dask (num_machines == 1) holds all rows on one machine and continues to work.
    with distributed.LocalCluster(n_workers=1, threads_per_worker=1, dashboard_address=None) as cluster:
        with distributed.Client(cluster) as client:
            dX = da.from_array(X, chunks=(len(X), X.shape[1]))
            dy = da.from_array(y, chunks=(len(y),))
            m_dask = (
                flc.DaskFalcataRegressor(
                    client=client,
                    tree_learner="data",
                    n_estimators=10,
                    linear_tree=True,
                    device_type="cpu",
                    num_threads=1,
                    deterministic=True,
                    verbosity=-1,
                )
                .fit(dX, dy)
                .to_local()
            )
            m_local = flc.FalcataRegressor(
                n_estimators=10,
                linear_tree=True,
                device_type="cpu",
                num_threads=1,
                deterministic=True,
                verbosity=-1,
            ).fit(X, y)
            np.testing.assert_allclose(m_dask.predict(X), m_local.predict(X), rtol=0, atol=1e-12)

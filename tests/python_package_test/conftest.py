import glob
import os

import numpy as np
import pytest


@pytest.fixture(scope="function")
def rng():
    return np.random.default_rng()


@pytest.fixture(scope="function")
def rng_fixed_seed():
    return np.random.default_rng(seed=42)


def _cuda_initialized():
    """Whether this process has initialized the CUDA driver: it then holds /dev/nvidia* open (Linux only)."""
    try:
        return any(os.path.realpath(fd).startswith("/dev/nvidia") for fd in glob.glob("/proc/self/fd/*"))
    except OSError:
        return False


class _NoCudaWhileLoading:
    """Stop a ``--forked`` run at the test file that initializes CUDA while it is loaded.

    The forked tests inherit the initialized driver and cannot use it, so every CUDA test after that would fail with
    "initialization error".
    """

    def pytest_collectreport(self, report):
        if report.nodeid.endswith(".py") and _cuda_initialized():
            pytest.exit(
                f"{report.nodeid} initializes CUDA while pytest loads it, which breaks every CUDA test of a --forked "
                "run; do it inside a test or in a child process",
                returncode=3,
            )


def pytest_configure(config):
    if config.getoption("forked", default=False):
        config.pluginmanager.register(_NoCudaWhileLoading())

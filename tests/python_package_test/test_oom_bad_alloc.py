"""An allocation failure during CPU training must raise an error, not segfault.

AlignmentAllocator::allocate returned the result of _mm_malloc unchecked, so
when memory ran out std::vector wrote to address 0 (SIGSEGV in memset).
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("resource")

_CHILD = textwrap.dedent(
    """
    import os, resource
    import numpy as np
    import falcata as flc

    rng = np.random.default_rng(0)
    num_rows = 20_000
    num_class = 20
    x = rng.normal(size=(num_rows, 8)).astype(np.float32)
    y = rng.integers(0, num_class, size=num_rows).astype(np.float32)
    params = {
        "device_type": "cpu",
        "objective": "multiclass",
        "num_class": num_class,
        "num_threads": 1,
        "num_leaves": 31,
        "verbose": -1,
    }
    dataset = flc.Dataset(x, label=y, params=params)
    dataset.construct()
    vm = int(open("/proc/self/statm").read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
    # ScoreUpdater allocates num_rows * num_class * 8 = 3.2 MiB via AlignmentAllocator
    # and gradients_/hessians_ allocate 1.6 MiB each; sweeping headroom from 1 MiB
    # upward forces an aligned allocation failure right at the start of training.
    for headroom_mb in range(1, 17):
        soft_as = vm + (headroom_mb << 20)
        if hard_as != resource.RLIM_INFINITY:
            soft_as = min(soft_as, hard_as)
        resource.setrlimit(resource.RLIMIT_AS, (soft_as, hard_as))
        try:
            flc.train(params, dataset, num_boost_round=1)
        except flc.basic.FalcataError as err:
            if "bad_alloc" not in str(err):
                raise
            print("CLEAN", headroom_mb, err)
        except MemoryError:
            print("MEMERR", headroom_mb)
        else:
            print("TRAINED", headroom_mb)
            break
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc and RLIMIT_AS")
def test_train_oom_is_a_clean_error():
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072")
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=300, check=False, env=env
    )
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr[-2000:]}"
    assert "CLEAN" in proc.stdout, proc.stdout + proc.stderr[-2000:]

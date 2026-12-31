# coding: utf-8
"""Several machines of one distributed training in one process, one thread each.

The network state of Falcata is per thread, so every thread of `run_machines` plays one machine whose
collectives (`FLC_NetworkInitWithFunctions`) meet at a barrier. Only what dataset construction needs is
there: the all-gather. Reduce-scatter, which training needs, is not.
"""

import ctypes
import threading
from typing import Any, Callable, List, Sequence, Tuple

from falcata import basic
from falcata.basic import _LIB, _safe_call

_I32P = ctypes.POINTER(ctypes.c_int32)
_ALLGATHER = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_int32, _I32P, _I32P, ctypes.c_int, ctypes.c_void_p, ctypes.c_int32
)
_REDUCE_SCATTER = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_int,
    _I32P,
    _I32P,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_void_p,
)
_TIMEOUT_SECONDS = 120


class _Log:
    """Collects the log lines of the native library; the Python wrapper hands all of them to `info`."""

    def __init__(self) -> None:
        self.messages: List[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)

    def warning(self, msg: str) -> None:
        self.messages.append(msg)


def run_machines(num_machines: int, work: Callable[[int], Any]) -> Tuple[List[Any], List[str]]:
    """Run `work(rank)` on `num_machines` machines at once.

    Returns the result of every machine, in rank order, and the lines that the native library logged
    meanwhile, such as "[Falcata] [Warning] ..." (all machines log into one list).
    """
    barrier = threading.Barrier(num_machines, timeout=_TIMEOUT_SECONDS)
    slots: List[bytes] = [b""] * num_machines
    results: List[Any] = [None] * num_machines
    errors: List[BaseException] = []
    log = _Log()
    saved = (basic._LOGGER, basic._INFO_METHOD_NAME, basic._WARNING_METHOD_NAME)
    basic.register_logger(log)

    def machine(rank: int) -> None:
        def allgather(inp, input_size, block_start, block_len, num_block, output, output_size):
            slots[rank] = ctypes.string_at(inp, input_size)
            barrier.wait()
            for block in range(num_block):
                ctypes.memmove(output + block_start[block], slots[block], block_len[block])
            barrier.wait()

        def reduce_scatter(*_args):
            raise NotImplementedError("only dataset construction runs on these machines")

        allgather_callback = _ALLGATHER(allgather)
        reduce_scatter_callback = _REDUCE_SCATTER(reduce_scatter)
        try:
            _safe_call(
                _LIB.FLC_NetworkInitWithFunctions(
                    ctypes.c_int(num_machines),
                    ctypes.c_int(rank),
                    ctypes.cast(reduce_scatter_callback, ctypes.c_void_p),
                    ctypes.cast(allgather_callback, ctypes.c_void_p),
                )
            )
            try:
                results[rank] = work(rank)
            finally:
                _safe_call(_LIB.FLC_NetworkFree())
        except BaseException as error:  # noqa: BLE001 - reported to the caller, the other machines must not wait
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=machine, args=(rank,)) for rank in range(num_machines)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        basic._LOGGER, basic._INFO_METHOD_NAME, basic._WARNING_METHOD_NAME = saved
    if errors:
        raise errors[0]
    return results, log.messages


def split_rows(order: Sequence[int], num_machines: int) -> List[Sequence[int]]:
    """Cut the rows, in the given order, into equal parts, one per machine."""
    size = len(order) // num_machines
    return [order[rank * size : (rank + 1) * size] for rank in range(num_machines)]

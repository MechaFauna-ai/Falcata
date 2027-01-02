# coding: utf-8
"""Ports for the machines of a distributed test.

Standard library only: the command-line tests run without the Python package.
"""

import errno
import random
import socket
from pathlib import Path
from typing import List


def _ports_outside_ephemeral_range() -> List[int]:
    """Unprivileged ports the kernel never hands to outgoing connections, if it says which ones it does."""
    try:
        low, high = map(int, Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split())
    except OSError:
        return []
    ports = [port for port in range(1024, 65536) if not low <= port <= high]
    random.Random().shuffle(ports)  # unaffected by a test's seed
    return ports


def _bind(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError:
        sock.close()
        raise
    return sock


def find_free_ports(n: int) -> List[int]:
    """Find ``n`` distinct free ports.

    A machine binds its port on 0.0.0.0 only after this returns, so ports are probed on that address and,
    where possible, taken from outside the ephemeral range.
    """
    held: List[socket.socket] = []
    try:
        for port in _ports_outside_ephemeral_range():
            if len(held) == n:
                break
            try:
                held.append(_bind(port))
            except OSError as err:
                if err.errno not in (errno.EADDRINUSE, errno.EACCES):
                    raise
        while len(held) < n:
            held.append(_bind(0))  # any free port; a failure here would repeat on every attempt
        return [sock.getsockname()[1] for sock in held]
    finally:
        for sock in held:
            sock.close()

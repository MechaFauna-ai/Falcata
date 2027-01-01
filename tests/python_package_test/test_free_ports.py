# coding: utf-8
import errno

import pytest

from . import free_ports


@pytest.mark.parametrize(("candidates", "successes"), [([], 0), ([], 1), ([65535], 1), ([65534, 65535], 1)])
def test_a_bind_that_keeps_failing_raises_and_closes_every_socket(monkeypatch, candidates, successes):
    opened = []

    class Socket:
        def __init__(self, *args):
            assert len(opened) < 10, "find_free_ports keeps retrying"
            self.closed = False
            opened.append(self)

        def bind(self, address):
            if len(opened) > successes:
                raise OSError(errno.EADDRINUSE, "Address already in use")

        def close(self):
            self.closed = True

    monkeypatch.setattr(free_ports, "_ports_outside_ephemeral_range", lambda: candidates)
    monkeypatch.setattr(free_ports.socket, "socket", Socket)
    with pytest.raises(OSError, match="Address already in use"):
        free_ports.find_free_ports(2)
    assert opened
    assert all(sock.closed for sock in opened)


@pytest.mark.parametrize("candidates", [[], [1]])
def test_ports_are_distinct_without_enough_candidates(monkeypatch, candidates):
    monkeypatch.setattr(free_ports, "_ports_outside_ephemeral_range", lambda: candidates)
    assert len(set(free_ports.find_free_ports(3))) == 3


def test_no_port_needs_no_socket(monkeypatch):
    monkeypatch.setattr(free_ports.socket, "socket", None)
    assert free_ports.find_free_ports(0) == []

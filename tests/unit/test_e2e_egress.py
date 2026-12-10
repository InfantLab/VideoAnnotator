"""The journeys' egress guard refuses and records what leaves the machine (spec 032 FR-009)."""

from __future__ import annotations

import socket

import pytest

from tests.e2e import egress


@pytest.fixture
def guard():
    egress.reset()
    egress.install(fake_hosts={"hosted.example"})
    yield egress
    egress.uninstall()
    egress.reset()


def test_loopback_passes(guard):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    with server, socket.create_connection(server.getsockname(), timeout=2):
        pass
    assert guard.REFUSED == []


def test_an_outside_address_is_refused_and_named(guard):
    with socket.socket() as s, pytest.raises(ConnectionRefusedError):
        s.connect(("203.0.113.5", 443))
    [refused] = guard.REFUSED
    assert (refused.address, refused.port, refused.kind) == (
        "203.0.113.5",
        443,
        "connect",
    )


def test_a_name_lookup_is_refused_without_a_query(guard):
    with pytest.raises(ConnectionRefusedError):
        socket.getaddrinfo("example.org", 443)
    assert [(r.address, r.kind) for r in guard.REFUSED] == [("example.org", "lookup")]


def test_local_names_and_the_fake_host_resolve(guard):
    assert socket.getaddrinfo("localhost", 80)
    [(*_, (address, _port))] = socket.getaddrinfo(
        "hosted.example", 443, socket.AF_INET, socket.SOCK_STREAM
    )
    assert address == egress.FAKE_HOST_ADDRESS
    assert guard.REFUSED == []


def test_reset_clears(guard):
    with socket.socket() as s, pytest.raises(ConnectionRefusedError):
        s.connect(("198.51.100.7", 80))
    guard.reset()
    assert guard.REFUSED == []

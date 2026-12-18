"""Refuse, and record, any connection from this process to a non-local address.

Installed by `tests/e2e/serve.py` in the journeys' server (spec 032 FR-009,
research R3). "Local" is what Ask AI calls local (`videoannotator.endpoints`):
loopback, the private ranges and link-local. Looking a name up counts as
leaving the machine (a DNS query does), so only names that are local by
definition resolve; `fake_hosts` resolve to a documentation address without a
query, for the fake hosted server the journeys talk to through a transport.
"""

from __future__ import annotations

import ipaddress
import socket
import traceback
from dataclasses import asdict, dataclass
from typing import Any

from videoannotator.endpoints import _is_local

# TEST-NET-3 (RFC 5737): never routed, and remote by Ask AI's rules.
FAKE_HOST_ADDRESS = "203.0.113.10"
LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", ""}


@dataclass
class Refused:
    address: str
    port: int | None
    kind: str  # connect | lookup
    stack: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


REFUSED: list[Refused] = []
_fake_hosts: set[str] = set()
_installed = False
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _short_stack() -> str:
    frames = traceback.extract_stack()[:-3]
    ours = [f for f in frames if "videoannotator" in f.filename] or frames[-6:]
    return "".join(traceback.format_list(ours[-6:]))


def _literal(host: str) -> ipaddress._BaseAddress | None:
    try:
        return ipaddress.ip_address(host.strip("[]").split("%", 1)[0])
    except ValueError:
        return None


def _allowed_address(sock: socket.socket, address: Any) -> bool:
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return True  # Unix sockets and the like never leave the machine.
    host = address[0] if isinstance(address, tuple) else str(address)
    return _literal(host) is not None and _is_local(host.strip("[]"))


def _refuse(address: str, port: int | None, kind: str) -> None:
    REFUSED.append(Refused(address, port, kind, _short_stack()))
    raise ConnectionRefusedError(f"egress refused: {address}:{port} (spec 032 FR-009)")


def _connect(self: socket.socket, address: Any) -> None:
    if not _allowed_address(self, address):
        host, port = (
            (address[0], address[1]) if isinstance(address, tuple) else (address, None)
        )
        _refuse(str(host), port, "connect")
    return _real_connect(self, address)


def _connect_ex(self: socket.socket, address: Any) -> int:
    if not _allowed_address(self, address):
        host, port = (
            (address[0], address[1]) if isinstance(address, tuple) else (address, None)
        )
        _refuse(str(host), port, "connect")
    return _real_connect_ex(self, address)


def _getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
    name = host.decode() if isinstance(host, bytes) else (host or "")
    lowered = name.lower().rstrip(".")
    if lowered in _fake_hosts:
        return _real_getaddrinfo(FAKE_HOST_ADDRESS, port, *args, **kwargs)
    literal = _literal(name)
    if (
        literal is not None
        or lowered in LOCAL_NAMES
        or lowered == socket.gethostname().lower()
    ):
        return _real_getaddrinfo(host, port, *args, **kwargs)
    _refuse(name, port if isinstance(port, int) else None, "lookup")


def install(fake_hosts: set[str] | None = None) -> None:
    """Patch this process's sockets; idempotent."""
    global _installed
    _fake_hosts.clear()
    _fake_hosts.update(h.lower() for h in (fake_hosts or set()))
    if _installed:
        return
    socket.socket.connect = _connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
    _installed = True


def uninstall() -> None:
    global _installed
    socket.socket.connect = _real_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _real_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = _real_getaddrinfo
    _installed = False


def reset() -> None:
    REFUSED.clear()

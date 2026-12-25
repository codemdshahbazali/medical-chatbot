import socket

import pytest

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Real models cost money, so any external connection fails the test."""
    connect = socket.socket.connect

    def guarded_connect(self, address):
        # asyncio on Windows needs loopback connections
        if isinstance(address, tuple) and address[0] not in LOOPBACK:
            raise RuntimeError("Tests must not use the network")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

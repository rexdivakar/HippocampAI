"""Webhook SSRF guard: addresses that ``is_private`` misses are still refused."""

from __future__ import annotations

import pytest

from hippocampai.triggers.trigger_manager import (
    _ValidatingSyncBackend,
    validate_webhook_url,
)

# Shared address space 100.64.0.0/10 is not "private" to the ipaddress module,
# but it is internal: carrier-grade NAT, Tailscale nodes, and Alibaba Cloud's
# instance metadata service at 100.100.100.200.
INTERNAL_NOT_PRIVATE = ["100.100.100.200", "100.64.0.1", "100.127.255.254"]


@pytest.fixture(autouse=True)
def _no_private_opt_in(monkeypatch):
    monkeypatch.delenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", raising=False)


@pytest.mark.parametrize("address", INTERNAL_NOT_PRIVATE)
def test_shared_address_space_literal_is_rejected(address):
    with pytest.raises(ValueError, match="private networks"):
        validate_webhook_url(f"http://{address}/latest/meta-data/")


@pytest.mark.parametrize("address", INTERNAL_NOT_PRIVATE)
def test_hostname_resolving_to_shared_address_space_is_rejected(monkeypatch, address):
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", (address, port))],
    )
    with pytest.raises(ValueError, match="private networks"):
        validate_webhook_url("https://webhook.example.com/hook")


def test_rebinding_to_shared_address_space_is_rejected_at_connect(monkeypatch):
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("100.100.100.200", port))],
    )
    backend = _ValidatingSyncBackend(allow_private=False)
    monkeypatch.setattr(backend._inner, "connect_tcp", lambda *a, **k: "connected")
    with pytest.raises(ValueError, match="private networks"):
        backend.connect_tcp("webhook.example.com", 443)


def test_public_address_is_still_allowed(monkeypatch):
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", port))],
    )
    assert validate_webhook_url("https://webhook.example.com/hook") == (
        "https://webhook.example.com/hook"
    )
    assert validate_webhook_url("https://8.8.8.8/hook") == "https://8.8.8.8/hook"


def test_opt_in_still_allows_internal_targets():
    url = "http://100.100.100.200/hook"
    assert validate_webhook_url(url, allow_private=True) == url

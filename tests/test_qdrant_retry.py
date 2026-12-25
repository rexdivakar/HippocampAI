"""Tests for Qdrant retry classification."""

import httpx
import pytest
from qdrant_client.http.exceptions import UnexpectedResponse

from hippocampai.utils.retry import (
    get_qdrant_retry_decorator,
    is_qdrant_transient_failure,
)

pytestmark = pytest.mark.unit


def _http_error(status_code: int) -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=status_code,
        reason_phrase="test",
        content=b"",
        headers=httpx.Headers(),
    )


def test_transient_classification():
    assert is_qdrant_transient_failure(_http_error(429))
    assert is_qdrant_transient_failure(_http_error(500))
    assert is_qdrant_transient_failure(_http_error(503))
    assert is_qdrant_transient_failure(ConnectionError("offline"))
    assert is_qdrant_transient_failure(TimeoutError("slow"))
    assert not is_qdrant_transient_failure(_http_error(400))
    assert not is_qdrant_transient_failure(_http_error(401))
    assert not is_qdrant_transient_failure(_http_error(404))


def test_retries_429_and_5xx_then_succeeds():
    decorator = get_qdrant_retry_decorator(max_attempts=3, min_wait=0, max_wait=0)
    attempts = 0

    @decorator
    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _http_error(429)
        if attempts == 2:
            raise _http_error(503)
        return "ok"

    assert flaky() == "ok"
    assert attempts == 3


def test_does_not_retry_client_errors():
    decorator = get_qdrant_retry_decorator(max_attempts=3, min_wait=0, max_wait=0)
    attempts = 0

    @decorator
    def unauthorized():
        nonlocal attempts
        attempts += 1
        raise _http_error(401)

    with pytest.raises(UnexpectedResponse):
        unauthorized()
    assert attempts == 1


def test_retries_connection_errors_and_exhausts():
    decorator = get_qdrant_retry_decorator(max_attempts=3, min_wait=0, max_wait=0)
    attempts = 0

    @decorator
    def offline():
        nonlocal attempts
        attempts += 1
        raise ConnectionError("still offline")

    with pytest.raises(ConnectionError):
        offline()
    assert attempts == 3

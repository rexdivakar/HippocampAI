"""Secret redaction helpers for logs, audit records and diagnostics."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

REDACTED = "[REDACTED]"

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "hashed_password",
    "passwd",
    "password",
    "private_key",
    "secret",
    "session_token",
    "set_cookie",
    "token",
}

_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+")
_ASSIGNMENT_RE = re.compile(
    r"(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|session[_-]?token|"
    r"password|passwd|secret|authorization)[\"']?\s*[:=]\s*[\"']?)"
    r"([^\s\"',}&]+)"
)
_PROVIDER_KEY_RE = re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{12,}\b|\bghp_[A-Za-z0-9]{20,}\b")


def _is_sensitive_key(key: Any) -> bool:
    normalized = str(key).strip().lower().replace("-", "_")
    if normalized in _SENSITIVE_KEYS:
        return True
    if normalized.endswith(("_token", "_secret", "_password", "_api_key")):
        return True
    return "password" in normalized or "api_key" in normalized


def redact_secrets(text: str) -> str:
    """Redact common credentials/tokens embedded in a string."""
    if not text:
        return text
    redacted = _BEARER_RE.sub(rf"\1{REDACTED}", text)
    redacted = _ASSIGNMENT_RE.sub(rf"\1{REDACTED}", redacted)
    redacted = _PROVIDER_KEY_RE.sub(REDACTED, redacted)
    return redacted


def redact_value(value: Any) -> Any:
    """Recursively return a copy of value with sensitive keys/strings redacted."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            if _is_sensitive_key(key):
                result[key] = REDACTED if item is not None else None
            else:
                result[key] = redact_value(item)
        return result
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value

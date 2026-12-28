"""Regression tests for plain-text audit logging redaction (Phase 47)."""

from __future__ import annotations

import logging
from uuid import uuid4

import pytest

from hippocampai.audit import AuditAction, AuditLogger
from hippocampai.audit.models import AuditSeverity
from hippocampai.utils.redaction import REDACTED

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_api_key_action_plain_logs_omit_key_name_and_api_key_id(caplog):
    audit = AuditLogger()
    user_id = uuid4()
    api_key_id = uuid4()
    key_name = "prod key sk-live-SUPERSECRETKEY123456"

    with caplog.at_level(logging.INFO, logger="hippocampai.audit.logger"):
        event = await audit.log_api_key_action(
            action=AuditAction.API_KEY_CREATE,
            user_id=user_id,
            api_key_id=api_key_id,
            key_name=key_name,
        )

    assert "AUDIT: api_key_create" in caplog.text
    assert str(event.id) in caplog.text
    assert "resource=api_key" in caplog.text
    for sensitive in (key_name, "sk-live-SUPERSECRETKEY123456", str(api_key_id)):
        assert sensitive not in caplog.text

    # The structured audit record keeps identifiers and redacts embedded secrets.
    assert event.api_key_id == api_key_id
    assert event.resource_type == "api_key"
    assert event.resource_id == str(api_key_id)
    assert "prod key" in event.description
    assert "sk-live-SUPERSECRETKEY123456" not in event.description
    assert REDACTED in event.description


@pytest.mark.asyncio
async def test_login_plain_logs_omit_email_and_password(caplog):
    audit = AuditLogger()
    user_id = uuid4()
    user_email = "alice-secret@example.com"
    raw_password = "hunter2-super-secret"
    error_message = f"invalid password={raw_password} Authorization: Bearer leaked-token"

    with caplog.at_level(logging.INFO, logger="hippocampai.audit.logger"):
        event = await audit.log_login(
            user_id=user_id,
            user_email=user_email,
            success=False,
            error_message=error_message,
        )

    assert "AUDIT: login_failed" in caplog.text
    for sensitive in (user_email, raw_password, "leaked-token", "password="):
        assert sensitive not in caplog.text

    assert event.user_email == user_email
    assert event.action == AuditAction.LOGIN_FAILED
    assert event.success is False
    assert event.error_message is not None
    assert raw_password not in event.error_message
    assert "leaked-token" not in event.error_message
    assert REDACTED in event.error_message


@pytest.mark.asyncio
async def test_generic_audit_log_omits_all_identifiers_from_plain_logs(caplog):
    audit = AuditLogger()
    user_id = uuid4()
    user_email = "bob-secret@example.com"
    resource_id = "memory-secret-resource-id"
    raw_password = "correct-horse-battery-staple"

    with caplog.at_level(logging.DEBUG, logger="hippocampai.audit.logger"):
        event = await audit.log(
            action=AuditAction.SYSTEM_ERROR,
            description=f"failed for {user_email} with password={raw_password}",
            user_id=user_id,
            user_email=user_email,
            tenant_id="tenant-secret-value",
            resource_type="memory",
            resource_id=resource_id,
            metadata={"password": raw_password, "safe": "visible"},
            old_value={"session_token": "old-session-token"},
            new_value={"text": f"password={raw_password}"},
            error_message=f"password={raw_password} Authorization: Bearer error-token",
            success=False,
            severity=AuditSeverity.ERROR,
        )

    for sensitive in (
        user_email,
        resource_id,
        raw_password,
        "old-session-token",
        "error-token",
        "tenant-secret-value",
    ):
        assert sensitive not in caplog.text

    # Persisted audit data remains intact and is redacted, not discarded.
    assert "AUDIT: system_error" in caplog.text
    assert event.resource_id == resource_id
    assert event.metadata["password"] == REDACTED
    assert event.metadata["safe"] == "visible"
    assert event.old_value is not None and event.old_value["session_token"] == REDACTED
    assert event.new_value is not None and raw_password not in event.new_value["text"]
    assert event.error_message is not None and raw_password not in event.error_message
    assert raw_password not in event.description
    assert REDACTED in event.description

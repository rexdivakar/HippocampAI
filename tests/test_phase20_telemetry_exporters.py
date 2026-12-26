"""Phase 20 tests: explicit OTLP/Langfuse telemetry exporters."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from hippocampai import telemetry_export
from hippocampai.telemetry import MemoryTelemetry, OperationType

pytestmark = pytest.mark.unit


def _sample_trace() -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "trace_id": "123e4567-e89b-12d3-a456-426614174000",
        "operation": "recall",
        "user_id": "alice",
        "session_id": "s1",
        "start_time": now,
        "end_time": now,
        "duration_ms": 12.5,
        "status": "success",
        "metadata": {"k": 1},
        "result": {"count": 2},
        "events": [
            {
                "span_id": "223e4567-e89b-12d3-a456-426614174001",
                "name": "hybrid_retrieval",
                "timestamp": now,
                "duration_ms": 3.0,
                "status": "success",
                "metadata": {"hits": 2},
            }
        ],
    }


def _sample_invocation() -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "invocation_id": "323e4567-e89b-12d3-a456-426614174002",
        "trace_id": "423e4567-e89b-12d3-a456-426614174003",
        "request_id": "req-1",
        "parent_span_id": None,
        "provider": "openai",
        "requested_model": "gpt-4o-mini",
        "selected_model": "gpt-4o-mini",
        "operation": "recall_generation",
        "workflow_id": "wf-1",
        "agent_id": None,
        "tool_name": None,
        "user_id": "alice",
        "session_id": "s1",
        "tenant_id": "tenant-1",
        "streaming": False,
        "start_time": now,
        "end_time": now,
        "latency_ms": 10.0,
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "estimated_cost": 0.001,
        "status": "success",
        "total_retries": 1,
        "total_fallbacks": 0,
        "attempts": [
            {
                "attempt_id": "523e4567-e89b-12d3-a456-426614174004",
                "attempt_number": 1,
                "provider": "openai",
                "selected_model": "gpt-4o-mini",
                "start_time": now,
                "end_time": now,
                "latency_ms": 10.0,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost": 0.001,
                "status": "success",
                "finish_reason": "stop",
                "metadata": {},
            }
        ],
        "metadata": {},
    }


def test_build_otlp_payload_contains_parent_event_and_llm_spans() -> None:
    payload = telemetry_export.build_otlp_payload(
        [_sample_trace()], [_sample_invocation()], service_version="0.6.1"
    )
    scope = payload["resourceSpans"][0]["scopeSpans"][0]
    spans = scope["spans"]
    assert len(spans) == 4
    by_name = {span["name"]: span for span in spans}
    parent = by_name["recall"]
    event = by_name["hybrid_retrieval"]
    assert event["parentSpanId"] == parent["spanId"]
    assert len(parent["traceId"]) == 32
    assert len(parent["spanId"]) == 16
    llm = by_name["llm.openai.recall_generation"]
    attempt = by_name["llm.attempt.1"]
    assert attempt["parentSpanId"] == llm["spanId"]
    attrs = {a["key"]: a["value"] for a in llm["attributes"]}
    assert attrs["llm.provider"]["stringValue"] == "openai"
    assert attrs["llm.total_tokens"]["intValue"] == "15"


def test_export_otlp_posts_expected_json_and_headers(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, **kwargs: Any) -> FakeResponse:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return FakeResponse()

    monkeypatch.setattr(telemetry_export.httpx, "post", fake_post)
    response = telemetry_export.export_otlp(
        [_sample_trace()],
        endpoint="http://collector:4318",
        headers={"x-test": "1"},
    )
    assert response is not None
    assert captured["url"] == "http://collector:4318/v1/traces"
    assert captured["kwargs"]["headers"]["x-test"] == "1"
    assert captured["kwargs"]["headers"]["Content-Type"] == "application/json"
    spans = captured["kwargs"]["json"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert spans


def test_langfuse_headers_and_endpoint(monkeypatch) -> None:
    headers = telemetry_export.langfuse_headers("pk", "sk")
    expected = base64.b64encode(b"pk:sk").decode()
    assert headers["Authorization"] == f"Basic {expected}"
    assert (
        telemetry_export.langfuse_endpoint("https://langfuse.example")
        == "https://langfuse.example/api/public/otel/v1/traces"
    )
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(ValueError):
        telemetry_export.langfuse_headers()


def test_client_export_methods_use_recorded_telemetry(monkeypatch) -> None:
    from hippocampai.client import MemoryClient

    recorded: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> Any:
        recorded["url"] = url
        recorded["kwargs"] = kwargs

        class Resp:
            def raise_for_status(self) -> None:
                return None

        return Resp()

    monkeypatch.setattr(telemetry_export.httpx, "post", fake_post)
    telemetry = MemoryTelemetry()
    trace_id = telemetry.start_trace(OperationType.REMEMBER, "alice")
    telemetry.add_event(trace_id, "embed", duration_ms=2.0)
    telemetry.end_trace(trace_id, status="success", result={"id": "m1"})

    fake_client = SimpleNamespace(
        telemetry=telemetry,
        config=SimpleNamespace(version="test", embed_model_version="1"),
    )
    fake_client.export_telemetry_otlp = MemoryClient.export_telemetry_otlp.__get__(
        fake_client, type(fake_client)
    )
    fake_client.export_telemetry_langfuse = MemoryClient.export_telemetry_langfuse.__get__(
        fake_client, type(fake_client)
    )
    fake_client.export_telemetry_otlp(
        endpoint="http://collector:4318", include_llm_invocations=False
    )
    spans = recorded["kwargs"]["json"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert {span["name"] for span in spans} == {"remember", "embed"}
    fake_client.export_telemetry_langfuse(
        host="https://lf.example",
        public_key="pk",
        secret_key="sk",
        include_llm_invocations=False,
    )
    assert recorded["url"] == "https://lf.example/api/public/otel/v1/traces"
    assert recorded["kwargs"]["headers"]["Authorization"].startswith("Basic ")

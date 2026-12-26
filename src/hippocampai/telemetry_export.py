"""Optional OpenTelemetry (OTLP) and Langfuse exporters for memory telemetry.

The core SDK stays dependency-light: payload generation is pure Python and
transport uses the already-required ``httpx`` client. Export is explicit
(``client.export_telemetry_otlp()`` / ``client.export_telemetry_langfuse()``)
so no background network calls happen unless an operator configures them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

DEFAULT_SERVICE_NAME = "hippocampai"
DEFAULT_SCOPE_NAME = "hippocampai.telemetry"


def _hex_id(value: Optional[str], length: int, fallback: str) -> str:
    raw = (value or "").strip()
    cleaned = raw.replace("-", "")
    if cleaned and all(ch in "0123456789abcdefABCDEF" for ch in cleaned):
        cleaned = cleaned.lower()
        if len(cleaned) >= length:
            return cleaned[:length]
        return (cleaned + hashlib.sha256(raw.encode()).hexdigest())[:length]
    seed = raw or fallback
    return hashlib.sha256(seed.encode()).hexdigest()[:length]


def _unix_nano(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return str(int(parsed.timestamp() * 1_000_000_000))


def _attr_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    return {"stringValue": json.dumps(value, default=str, sort_keys=True)}


def _attributes(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    attrs: list[dict[str, Any]] = []
    for key, value in mapping.items():
        if value is None:
            continue
        attrs.append({"key": str(key), "value": _attr_value(value)})
    return attrs


def _status(status: Optional[str], error: Optional[str] = None) -> dict[str, Any]:
    if str(status or "").lower() in {"error", "failed", "failure"}:
        result: dict[str, Any] = {"code": 2}
        if error:
            result["message"] = error
        return result
    return {"code": 1}


def build_otlp_payload(
    traces: list[dict[str, Any]],
    llm_invocations: Optional[list[dict[str, Any]]] = None,
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    service_version: Optional[str] = None,
    extra_resource_attributes: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Map exported HippocampAI traces/invocations to OTLP/HTTP JSON."""
    spans: list[dict[str, Any]] = []

    for trace in traces:
        trace_id = _hex_id(trace.get("trace_id"), 32, trace.get("operation", "trace"))
        span_id = _hex_id(f"trace:{trace_id}", 16, trace_id)
        start_ns = _unix_nano(trace.get("start_time")) or str(
            int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
        )
        duration_ms = trace.get("duration_ms") or 0.0
        end_ns = _unix_nano(trace.get("end_time"))
        if end_ns is None:
            start = int(start_ns)
            end_ns = str(start + int(float(duration_ms) * 1_000_000))

        common_attrs: dict[str, Any] = {
            "user_id": trace.get("user_id"),
            "session_id": trace.get("session_id"),
            "operation": trace.get("operation"),
            "duration_ms": trace.get("duration_ms"),
            "hippocampai.trace_id": trace.get("trace_id"),
            "hippocampai.result": trace.get("result"),
            **dict(trace.get("metadata") or {}),
        }
        parent_events = []
        for event in trace.get("events") or []:
            event_span_id = _hex_id(
                event.get("span_id"), 16, f"{trace_id}:{event.get('timestamp')}"
            )
            event_start = _unix_nano(event.get("timestamp")) or start_ns
            event_duration = event.get("duration_ms")
            event_end = (
                str(int(event_start) + int(float(event_duration) * 1_000_000))
                if event_duration is not None
                else event_start
            )
            event_attrs = dict(common_attrs)
            event_attrs.update(dict(event.get("metadata") or {}))
            event_attrs["hippocampai.event"] = event.get("name") or event.get("metadata", {}).get(
                "event_name", ""
            )
            event_status = event.get("status")
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": event_span_id,
                    "parentSpanId": span_id,
                    "name": str(event.get("name") or f"{trace.get('operation', 'event')}.event"),
                    "kind": 1,
                    "startTimeUnixNano": event_start,
                    "endTimeUnixNano": event_end,
                    "attributes": _attributes(event_attrs),
                    "status": _status(event_status, event.get("error")),
                }
            )
            parent_events.append(event_span_id)

        spans.append(
            {
                "traceId": trace_id,
                "spanId": span_id,
                "name": str(trace.get("operation") or "memory.operation"),
                "kind": 1,
                "startTimeUnixNano": start_ns,
                "endTimeUnixNano": end_ns,
                "attributes": _attributes(common_attrs),
                "status": _status(
                    trace.get("status"),
                    trace.get("result", {}).get("error")
                    if isinstance(trace.get("result"), dict)
                    else None,
                ),
            }
        )

    for invocation in llm_invocations or []:
        trace_id = _hex_id(invocation.get("trace_id"), 32, invocation.get("invocation_id") or "llm")
        inv_span_id = _hex_id(
            invocation.get("invocation_id"), 16, f"{trace_id}:llm:{invocation.get('provider')}"
        )
        start_ns = _unix_nano(invocation.get("start_time")) or str(
            int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
        )
        end_ns = _unix_nano(invocation.get("end_time"))
        if end_ns is None:
            latency = invocation.get("latency_ms") or 0.0
            end_ns = str(int(start_ns) + int(float(latency) * 1_000_000))
        parent_span_id = (
            _hex_id(invocation.get("parent_span_id"), 16, trace_id)
            if invocation.get("parent_span_id")
            else ""
        )
        inv_attrs = {
            "hippocampai.invocation_id": invocation.get("invocation_id"),
            "llm.provider": invocation.get("provider"),
            "llm.requested_model": invocation.get("requested_model"),
            "llm.selected_model": invocation.get("selected_model"),
            "llm.operation": invocation.get("operation"),
            "llm.input_tokens": invocation.get("input_tokens"),
            "llm.output_tokens": invocation.get("output_tokens"),
            "llm.total_tokens": invocation.get("total_tokens"),
            "llm.estimated_cost": invocation.get("estimated_cost"),
            "llm.retries": invocation.get("total_retries"),
            "llm.fallbacks": invocation.get("total_fallbacks"),
            "workflow_id": invocation.get("workflow_id"),
            "agent_id": invocation.get("agent_id"),
            "tool_name": invocation.get("tool_name"),
            "user_id": invocation.get("user_id"),
            "session_id": invocation.get("session_id"),
            "tenant_id": invocation.get("tenant_id"),
            **dict(invocation.get("metadata") or {}),
        }
        spans.append(
            {
                "traceId": trace_id,
                "spanId": inv_span_id,
                "parentSpanId": parent_span_id,
                "name": f"llm.{invocation.get('provider', 'unknown')}.{invocation.get('operation', 'call')}",
                "kind": 3,
                "startTimeUnixNano": start_ns,
                "endTimeUnixNano": end_ns,
                "attributes": _attributes(inv_attrs),
                "status": _status(invocation.get("status"), invocation.get("error_message")),
            }
        )
        for attempt in invocation.get("attempts") or []:
            attempt_span_id = _hex_id(
                attempt.get("attempt_id"),
                16,
                f"{inv_span_id}:{attempt.get('attempt_number', 0)}",
            )
            attempt_start = _unix_nano(attempt.get("start_time")) or start_ns
            attempt_end = _unix_nano(attempt.get("end_time"))
            if attempt_end is None:
                latency = attempt.get("latency_ms") or 0.0
                attempt_end = str(int(attempt_start) + int(float(latency) * 1_000_000))
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": attempt_span_id,
                    "parentSpanId": inv_span_id,
                    "name": f"llm.attempt.{attempt.get('attempt_number', 1)}",
                    "kind": 3,
                    "startTimeUnixNano": attempt_start,
                    "endTimeUnixNano": attempt_end,
                    "attributes": _attributes(
                        {
                            "llm.attempt_number": attempt.get("attempt_number"),
                            "llm.provider": attempt.get("provider"),
                            "llm.selected_model": attempt.get("selected_model"),
                            "llm.input_tokens": attempt.get("input_tokens"),
                            "llm.output_tokens": attempt.get("output_tokens"),
                            "llm.estimated_cost": attempt.get("estimated_cost"),
                            "llm.finish_reason": attempt.get("finish_reason"),
                            "hippocampai.attempt_id": attempt.get("attempt_id"),
                            **dict(attempt.get("metadata") or {}),
                        }
                    ),
                    "status": _status(attempt.get("status"), attempt.get("error_message")),
                }
            )

    resource_attrs: dict[str, Any] = {"service.name": service_name}
    if service_version:
        resource_attrs["service.version"] = service_version
    resource_attrs.update(extra_resource_attributes or {})
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _attributes(resource_attrs)},
                "scopeSpans": [
                    {
                        "scope": {"name": DEFAULT_SCOPE_NAME},
                        "spans": spans,
                    }
                ],
            }
        ]
    }


def normalize_otlp_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip().rstrip("/")
    if not endpoint:
        raise ValueError("OTLP endpoint is required")
    if endpoint.endswith("/v1/traces"):
        return endpoint
    if endpoint.endswith("/v1"):
        return endpoint + "/traces"
    return endpoint + "/v1/traces"


def parse_otlp_headers(raw: Optional[str]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for part in (raw or "").split(","):
        if not part.strip():
            continue
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        headers[key.strip()] = value.strip()
    return headers


class OTLPExporter:
    """JSON/HTTP OTLP exporter for HippocampAI telemetry snapshots."""

    def __init__(
        self,
        endpoint: str,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 10.0,
        service_name: str = DEFAULT_SERVICE_NAME,
    ) -> None:
        self.endpoint = normalize_otlp_endpoint(endpoint)
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.timeout = timeout
        self.service_name = service_name
        self.last_payload: Optional[dict[str, Any]] = None

    def export(
        self,
        traces: list[dict[str, Any]],
        llm_invocations: Optional[list[dict[str, Any]]] = None,
        *,
        service_version: Optional[str] = None,
    ) -> httpx.Response:
        payload = build_otlp_payload(
            traces,
            llm_invocations,
            service_name=self.service_name,
            service_version=service_version,
        )
        self.last_payload = payload
        response = httpx.post(
            self.endpoint, json=payload, headers=self.headers, timeout=self.timeout
        )
        response.raise_for_status()
        return response


def langfuse_endpoint(host: Optional[str] = None) -> str:
    base = (host or os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com").rstrip("/")
    if base.endswith("/api/public/otel/v1/traces"):
        return base
    return base + "/api/public/otel/v1/traces"


def langfuse_headers(
    public_key: Optional[str] = None, secret_key: Optional[str] = None
) -> dict[str, str]:
    public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        raise ValueError("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required")
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    return {
        "Authorization": f"Basic {token}",
        "Content-Type": "application/json",
    }


def export_otlp(
    traces: list[dict[str, Any]],
    llm_invocations: Optional[list[dict[str, Any]]] = None,
    *,
    endpoint: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 10.0,
    service_name: str = DEFAULT_SERVICE_NAME,
    service_version: Optional[str] = None,
) -> httpx.Response:
    resolved = (
        endpoint
        or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    )
    if not resolved:
        raise ValueError(
            "OTLP endpoint is required (pass endpoint or set OTEL_EXPORTER_OTLP_ENDPOINT)"
        )
    merged_headers = parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS"))
    merged_headers.update(headers or {})
    return OTLPExporter(
        resolved,
        headers=merged_headers,
        timeout=timeout,
        service_name=service_name,
    ).export(traces, llm_invocations, service_version=service_version)


def export_langfuse(
    traces: list[dict[str, Any]],
    llm_invocations: Optional[list[dict[str, Any]]] = None,
    *,
    host: Optional[str] = None,
    public_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    timeout: float = 10.0,
) -> httpx.Response:
    return OTLPExporter(
        langfuse_endpoint(host),
        headers=langfuse_headers(public_key, secret_key),
        timeout=timeout,
        service_name="hippocampai-langfuse",
    ).export(traces, llm_invocations)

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
import math
import os
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from hippocampai.utils.redaction import redact_value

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
    safe_mapping = redact_value(mapping)
    for key, value in safe_mapping.items():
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


def normalize_otlp_metrics_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip().rstrip("/")
    if not endpoint:
        raise ValueError("OTLP metrics endpoint is required")
    if endpoint.endswith("/v1/metrics"):
        return endpoint
    if endpoint.endswith("/v1/traces"):
        return endpoint[: -len("/v1/traces")] + "/v1/metrics"
    if endpoint.endswith("/v1"):
        return endpoint + "/metrics"
    return endpoint + "/v1/metrics"


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _metric_unit(name: str) -> str:
    if name.endswith("_seconds"):
        return "s"
    if name.endswith("_milliseconds"):
        return "ms"
    if name.endswith("_bytes"):
        return "By"
    return "1"


def _metric_point(labels: dict[str, Any], value: float, now_ns: str) -> dict[str, Any]:
    return {
        "attributes": _attributes(labels),
        "timeUnixNano": now_ns,
        "asDouble": float(value),
    }


def _sum_metric(
    name: str,
    points: list[dict[str, Any]],
    *,
    unit: str,
    monotonic: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "unit": unit,
        "sum": {
            "dataPoints": points,
            "aggregationTemporality": 2,
            "isMonotonic": monotonic,
        },
    }


def _gauge_metric(name: str, points: list[dict[str, Any]], *, unit: str) -> dict[str, Any]:
    return {"name": name, "unit": unit, "gauge": {"dataPoints": points}}


def _build_histogram_metric(
    name: str,
    raw_samples: list[tuple[str, dict[str, Any], Any]],
    *,
    now_ns: str,
) -> Optional[dict[str, Any]]:
    """Convert cumulative Prometheus histogram samples to an OTLP histogram."""
    grouped: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    for sample_name, labels, raw_value in raw_samples:
        value = _finite_float(raw_value)
        if value is None:
            continue
        if sample_name == f"{name}_created":
            continue
        if sample_name not in {
            f"{name}_bucket",
            f"{name}_sum",
            f"{name}_count",
        }:
            continue
        safe_labels = {str(key): str(item) for key, item in labels.items()}
        if sample_name == f"{name}_bucket":
            bound = safe_labels.pop("le", None)
            if bound is None:
                continue
            key = tuple(sorted(safe_labels.items()))
            group = grouped.setdefault(
                key,
                {
                    "labels": safe_labels,
                    "buckets": [],
                    "sum": 0.0,
                    "has_sum": False,
                    "count": 0.0,
                    "has_count": False,
                },
            )
            group["buckets"].append((str(bound), value))
        elif sample_name == f"{name}_sum":
            key = tuple(sorted(safe_labels.items()))
            group = grouped.setdefault(
                key,
                {
                    "labels": safe_labels,
                    "buckets": [],
                    "sum": 0.0,
                    "has_sum": False,
                    "count": 0.0,
                    "has_count": False,
                },
            )
            group["sum"] = value
            group["has_sum"] = True
        else:
            key = tuple(sorted(safe_labels.items()))
            group = grouped.setdefault(
                key,
                {
                    "labels": safe_labels,
                    "buckets": [],
                    "sum": 0.0,
                    "has_sum": False,
                    "count": 0.0,
                    "has_count": False,
                },
            )
            group["count"] = value
            group["has_count"] = True

    data_points: list[dict[str, Any]] = []
    for group in grouped.values():
        parsed_buckets: list[tuple[float, float]] = []
        inf_count: Optional[float] = None
        for bound_text, count in group["buckets"]:
            normalized = bound_text.strip().lower()
            if normalized in {"+inf", "inf", "+infinity", "infinity"}:
                inf_count = count
                continue
            parsed_bound = _finite_float(bound_text)
            if parsed_bound is None:
                continue
            parsed_buckets.append((parsed_bound, count))
        parsed_buckets.sort(key=lambda item: item[0])
        if not parsed_buckets and inf_count is None and not group["has_count"]:
            continue

        cumulative_counts: list[int] = []
        previous = 0.0
        for _, count in parsed_buckets:
            # Prometheus buckets are cumulative; clamp malformed/reset values.
            clamped = max(previous, max(0.0, count))
            cumulative_counts.append(int(round(clamped)))
            previous = clamped
        total_raw = max(
            0.0,
            float(group["count"]) if group["has_count"] else 0.0,
            float(inf_count) if inf_count is not None else 0.0,
            previous,
        )
        total_count = int(round(total_raw))
        bucket_counts: list[int] = []
        previous_int = 0
        for cumulative in cumulative_counts:
            clamped_int = max(previous_int, cumulative)
            bucket_counts.append(clamped_int - previous_int)
            previous_int = clamped_int
        bucket_counts.append(max(0, total_count - previous_int))
        data_points.append(
            {
                "attributes": _attributes(group["labels"]),
                "timeUnixNano": now_ns,
                "count": sum(bucket_counts),
                "sum": float(group["sum"]),
                "bucketCounts": bucket_counts,
                "explicitBounds": [float(bound) for bound, _ in parsed_buckets],
            }
        )
    if not data_points:
        return None
    return {
        "name": name,
        "unit": _metric_unit(name),
        "histogram": {
            "dataPoints": data_points,
            "aggregationTemporality": 2,
        },
    }


def _parse_metric_token(token: str) -> tuple[str, dict[str, str]]:
    token = token.strip()
    if "{" not in token:
        return token, {}
    name, rest = token.split("{", 1)
    if not rest.endswith("}"):
        return name.strip(), {}
    inner = rest[:-1]
    labels: dict[str, str] = {}
    index = 0
    length = len(inner)
    while index < length:
        while index < length and inner[index] in " ,":
            index += 1
        if index >= length:
            break
        key_start = index
        while index < length and inner[index] not in "= ":
            index += 1
        key = inner[key_start:index].strip()
        while index < length and inner[index] in " =":
            index += 1
        if index >= length:
            break
        if inner[index] == '"':
            index += 1
            chars: list[str] = []
            while index < length:
                char = inner[index]
                if char == "\\" and index + 1 < length:
                    next_char = inner[index + 1]
                    chars.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(next_char, next_char))
                    index += 2
                    continue
                if char == '"':
                    index += 1
                    break
                chars.append(char)
                index += 1
            value = "".join(chars)
        else:
            value_start = index
            while index < length and inner[index] != ",":
                index += 1
            value = inner[value_start:index].strip()
        if key:
            labels[key] = value
        while index < length and inner[index] != ",":
            index += 1
        if index < length and inner[index] == ",":
            index += 1
    return name.strip(), labels


def _split_prometheus_sample_line(line: str) -> Optional[tuple[str, dict[str, str], Any]]:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if "{" in stripped:
        in_quotes = False
        escaped = False
        end = -1
        for index, char in enumerate(stripped):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                in_quotes = not in_quotes
                continue
            if char == "}" and not in_quotes:
                end = index
                break
        if end < 0:
            return None
        token = stripped[: end + 1]
        remainder = stripped[end + 1 :].strip()
    else:
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            return None
        token = parts[0]
        remainder = parts[1].strip()
    value_token = remainder.split(None, 1)[0] if remainder else ""
    value = _finite_float(value_token)
    if value is None:
        return None
    name, labels = _parse_metric_token(token)
    if not name:
        return None
    return name, labels, value


def _prometheus_text_to_otlp_metrics_fallback(
    prometheus_text: str,
    now_ns: str,
) -> list[dict[str, Any]]:
    """Dependency-free parser for Prometheus exposition text.

    Handles counter/gauge/histogram families declared with ``# TYPE``. Unknown
    or malformed lines are skipped rather than guessed; non-finite values are
    rejected so exported metrics remain valid.
    """
    type_map: dict[str, str] = {}
    raw_samples: list[tuple[str, dict[str, str], float]] = []
    for raw_line in prometheus_text.splitlines():
        line = raw_line.strip()
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) >= 4:
                type_map[parts[2]] = parts[3].lower()
            continue
        parsed = _split_prometheus_sample_line(line)
        if parsed is not None:
            name, labels, value = parsed
            if value is not None:
                raw_samples.append((name, labels, value))

    counter_points: dict[str, list[dict[str, Any]]] = {}
    gauge_points: dict[str, list[dict[str, Any]]] = {}
    histogram_samples: dict[str, list[tuple[str, dict[str, Any], Any]]] = {}
    for name, labels, value in raw_samples:
        histogram_base: Optional[str] = None
        for suffix in ("_bucket", "_sum", "_count"):
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                if type_map.get(base) == "histogram":
                    histogram_base = base
                    break
        if histogram_base is not None:
            histogram_samples.setdefault(histogram_base, []).append((name, labels, value))
            continue
        sample_type = type_map.get(name)
        if sample_type is None and name.endswith("_total"):
            sample_type = type_map.get(name[: -len("_total")])
        if sample_type == "counter":
            counter_points.setdefault(name, []).append(_metric_point(labels, value, now_ns))
        else:
            gauge_points.setdefault(name, []).append(_metric_point(labels, value, now_ns))

    metrics: list[dict[str, Any]] = []
    for name, points in counter_points.items():
        if points:
            metrics.append(_sum_metric(name, points, unit="1", monotonic=True))
    for name, points in gauge_points.items():
        if points:
            metrics.append(_gauge_metric(name, points, unit=_metric_unit(name)))
    for base, samples in histogram_samples.items():
        metric = _build_histogram_metric(base, samples, now_ns=now_ns)
        if metric is not None:
            metrics.append(metric)
    return metrics


def prometheus_text_to_otlp_metrics(
    prometheus_text: str,
    *,
    service_name: str = DEFAULT_SERVICE_NAME,
    service_version: Optional[str] = None,
    extra_resource_attributes: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Convert Prometheus exposition text to an OTLP/HTTP JSON metrics payload.

    Uses ``prometheus_client``'s parser when installed and a bounded
    dependency-free parser otherwise. Counter, gauge and histogram families map
    to OTLP sum/gauge/histogram metrics; sparse/zero series and failure labels
    are preserved, while NaN/Inf values are omitted and string labels are
    redacted through the shared secret-redaction helpers.
    """
    import time as _time

    now_ns = str(_time.time_ns())
    metrics: list[dict[str, Any]] = []
    families: list[Any] = []
    try:
        from prometheus_client.parser import text_string_to_metric_families

        families = list(text_string_to_metric_families(prometheus_text or ""))
    except Exception:  # noqa: BLE001 - fall back to dependency-free parser below
        families = []
    if not families and prometheus_text:
        metrics = _prometheus_text_to_otlp_metrics_fallback(prometheus_text, now_ns)
    else:
        for family in families:
            family_type = str(getattr(family, "type", "untyped") or "untyped").lower()
            family_name = str(getattr(family, "name", ""))
            samples = list(getattr(family, "samples", []) or [])
            if not family_name or not samples:
                continue
            if family_type == "counter":
                points_by_name: dict[str, list[dict[str, Any]]] = {}
                for sample in samples:
                    if sample.name not in {family_name, f"{family_name}_total"}:
                        continue
                    value = _finite_float(sample.value)
                    if value is None:
                        continue
                    metric_name = str(sample.name)
                    points_by_name.setdefault(metric_name, []).append(
                        _metric_point(dict(sample.labels or {}), value, now_ns)
                    )
                for metric_name, points in points_by_name.items():
                    if points:
                        metrics.append(
                            _sum_metric(metric_name, points, unit="1", monotonic=True)
                        )
            elif family_type in {"gauge", "info", "stateset", "untyped"}:
                points = []
                for sample in samples:
                    if sample.name != family_name:
                        continue
                    value = _finite_float(sample.value)
                    if value is None:
                        continue
                    points.append(_metric_point(dict(sample.labels or {}), value, now_ns))
                if points:
                    metrics.append(
                        _gauge_metric(family_name, points, unit=_metric_unit(family_name))
                    )
            elif family_type == "histogram":
                raw_samples = [
                    (str(sample.name), dict(sample.labels or {}), sample.value)
                    for sample in samples
                ]
                metric = _build_histogram_metric(family_name, raw_samples, now_ns=now_ns)
                if metric is not None:
                    metrics.append(metric)
    resource_attrs: dict[str, Any] = {"service.name": service_name}
    if service_version:
        resource_attrs["service.version"] = service_version
    resource_attrs.update(extra_resource_attributes or {})
    return {
        "resourceMetrics": [
            {
                "resource": {"attributes": _attributes(resource_attrs)},
                "scopeMetrics": [
                    {
                        "scope": {
                            "name": "hippocampai.metrics",
                            "version": service_version or "",
                        },
                        "metrics": metrics,
                    }
                ],
            }
        ]
    }


def export_metrics_otlp(
    prometheus_text: str,
    *,
    endpoint: Optional[str] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 10.0,
    service_name: str = DEFAULT_SERVICE_NAME,
    service_version: Optional[str] = None,
) -> httpx.Response:
    """Export Prometheus metrics to an OTLP/HTTP metrics collector."""
    resolved = (
        endpoint
        or os.getenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    )
    if not resolved:
        raise ValueError(
            "OTLP metrics endpoint is required (pass endpoint or set "
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT/OTEL_EXPORTER_OTLP_ENDPOINT)"
        )
    payload = prometheus_text_to_otlp_metrics(
        prometheus_text,
        service_name=service_name,
        service_version=service_version,
    )
    raw_headers = os.getenv("OTEL_EXPORTER_OTLP_METRICS_HEADERS") or os.getenv(
        "OTEL_EXPORTER_OTLP_HEADERS"
    )
    merged_headers = {
        str(key): str(value)
        for key, value in parse_otlp_headers(raw_headers).items()
        if str(key).strip()
    }
    merged_headers.update(
        {str(key): str(value) for key, value in (headers or {}).items() if str(key).strip()}
    )
    merged_headers.setdefault("Content-Type", "application/json")
    response = httpx.post(
        normalize_otlp_metrics_endpoint(resolved),
        json=payload,
        headers=merged_headers,
        timeout=timeout,
    )
    response.raise_for_status()
    return response

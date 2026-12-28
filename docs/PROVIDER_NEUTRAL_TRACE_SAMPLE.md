# Provider-Neutral Trace Sample

The sanitized example fixture for provider-neutral upstream tracing is
[`examples/traces/provider_trace_example.json`](../examples/traces/provider_trace_example.json).
It is produced/validated by `scripts/validate_llm_tracing.py` and explained in
[provider_tracing.md](provider_tracing.md); see [TELEMETRY.md](TELEMETRY.md#llm-usage-tracing)
for the full telemetry contract. No API keys or provider payloads are included.

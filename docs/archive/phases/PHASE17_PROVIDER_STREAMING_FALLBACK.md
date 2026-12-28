# Phase 17 provider streaming and explicit fallback chains (2026-12-26)

Provider completion slice stacked on Phase 16 (`feat/phase16-observability-request-tracing`).

## What changed

### 1. Streaming chat API

- `BaseLLM.stream_chat(...)` added with a backward-compatible default that
  yields the single non-empty `chat()` result for custom adapters.
- Provider implementations:
  - OpenAI and Groq: `chat.completions.create(..., stream=True)`, yielding delta
    content chunks, final finish reason, optional usage metadata, circuit
    breaker gating/failure accounting and telemetry `streaming=True` +
    time-to-first-token; OpenAI swallows failures/empty output as before, Groq
    propagates errors as before.
  - Anthropic: `messages.stream(...)` context with `text_stream`, final message
    usage/stop reason metadata, breaker and telemetry/TTFT.
  - Ollama: streamed newline-delimited JSON `/api/chat`, yielding message
    content and applying final response usage/finish metadata; breaker and
    telemetry/TTFT.
- Open circuits reject streaming calls before any upstream request.

### 2. Explicit fallback provider chain

- Added `FallbackLLM` (`adapters/fallback.py`) wrapping a primary + fallback
  adapter for `generate`, `chat` and `stream_chat`:
  - Falls back on primary exception or empty output; returns primary output
    untouched when successful; returns empty only when both fail.
  - Does not duplicate fallback output if a primary stream fails after already
    emitting chunks; tracks `last_provider_used`.
- Config fields `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL` (optional;
  disabled by default) and factory construction only when primary and fallback
  can both be explicitly constructed under existing cloud-consent/key rules.
  Missing consent/key/invalid fallback logs a warning and keeps primary-only
  behavior (no silent substitution).

## Local verification

- New tests (`tests/test_phase17_streaming_fallback.py`): **13 passed** —
  OpenAI stream chunks/TTFT/telemetry/failure/open circuit, Anthropic stream
  usage/finish reason/system, Ollama newline JSON stream usage, fallback
  chat/generate/stream behavior, partial stream non-duplication, both-fail
  behavior, factory chain construction, missing key/consent primary-only,
  identity fallback config, env fields.
- Targeted suites (`test_llm_telemetry.py`, `test_provider_factory.py`,
  `test_phase15_provider_circuit_breaker.py`,
  `test_phase7_providers_api_parity.py`): **95 passed** (**108 combined**).
- Local script (`scripts/verify_phase17_local.py`): **9 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1063 passed, 20 skipped, 58 deselected**
  in 579.15s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Telemetry fallback attempts are still separate logical invocations (the
  wrapper does not stitch one invocation with `fallback_reason` metadata);
  provider-specific live endpoint validation (including streaming) and
  timeout/usage-option tuning remain open.
- MCP remote auth/scopes, unified service/client lifecycle live state, job
  history retention/backup coordination, adaptive retention/scoring, poisoning
  and trust controls, retrieval quality optimization, frontend inspection
  console, OTel/Langfuse exporters, distributed Celery/RQ and live PostgreSQL
  validation, benchmark expansion and CI/SBOM/coverage/release gates remain
  tracked in `docs/GAP_REGISTER.md`.

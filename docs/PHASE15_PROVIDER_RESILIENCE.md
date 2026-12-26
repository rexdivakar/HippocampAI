# Phase 15 provider circuit breakers (2026-12-26)

Provider resilience slice stacked on Phase 14 (`feat/phase14-scheduled-maintenance`).

## What changed

- Added thread-safe `CircuitBreaker` in `adapters/resilience.py` with
  closed -> open -> half-open state machine:
  - Opens after `LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD` consecutive failed
    logical invocations.
  - Rejects calls while open with `CircuitOpenError` carrying provider,
    model and `retry_after`.
  - After `LLM_CIRCUIT_BREAKER_RECOVERY_SECONDS`, admits bounded half-open
    trial calls (`LLM_CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS`); successful trial
    resets/closes, failed trial reopens.
  - Disable via `LLM_CIRCUIT_BREAKER_ENABLED=false`; supports injected clock for
    deterministic tests and snapshot diagnostics.
- Per-adapter breaker instances (lazy creation for `__new__`-built objects)
  integrated into OpenAI, Anthropic, Groq and Ollama adapters:
  - Breaker checks happen inside the existing `llm_invocation` telemetry span.
  - Failures are recorded once per failed logical call after retries exhaust.
  - Open-circuit calls avoid upstream network calls and preserve each adapter's
    error contract (OpenAI/Anthropic/Ollama return `""`; Groq raises).
  - Circuit-open errors classify as `circuit_open` in telemetry.
- Config fields/env overrides and `.env.example` entries added. Existing
  telemetry already tracks token usage and optional pricing-based cost
  estimation; no price catalog is invented.

## Local verification

- New tests (`tests/test_phase15_provider_circuit_breaker.py`): **8 passed** —
  breaker open/reject/half-open/reopen/close, disabled no-op, config env
  reading, OpenAI open-circuit short-circuit + recovery + telemetry error
  type, Groq raise contract, Anthropic short-circuit, lazy breaker creation and
  error classification.
- Targeted suites (`test_llm_telemetry.py`, `test_provider_factory.py`,
  `test_phase7_providers_api_parity.py`): **87 passed** (**95 combined**).
- Local script (`scripts/verify_phase15_local.py`): **10 checks passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not
  benchmark" --timeout=60 -q`): **1043 passed, 20 skipped, 58 deselected**
  in 566.44s.
- `ruff check .`, formatting and `git diff --check` passed; disposable local
  Qdrant stopped/deleted; temporary auth/jobs SQLite artifacts removed; remote
  Qdrant 0 collections, Redis DB15/DB14 empty (DB0 untouched).

## Remaining gaps

- Actual token streaming APIs per provider, provider fallback policy beyond
  telemetry metadata, live vLLM/SGLang/OpenRouter/Groq/Anthropic/OpenAI
  endpoint validation, and provider-specific timeout tuning remain open.
- MCP remote auth/scopes, unified service/client live lifecycle state, job
  history retention/backup coordination, adaptive retention/scoring, poisoning
  and trust controls, retrieval optimization, frontend inspection console,
  OTel/Langfuse/stage metrics, distributed Celery/RQ and live PostgreSQL
  validation, benchmarks and CI/SBOM/coverage/release gates remain tracked in
  `docs/GAP_REGISTER.md`.

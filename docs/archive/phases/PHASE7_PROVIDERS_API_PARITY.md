# Phase 7 provider hardening, API/SDK/MCP parity and webhook SSRF guard (2026-12-26)

Implements the Phase 7 slice: explicit OpenAI-compatible provider presets,
FastAPI/RemoteBackend compatibility parity, async SDK wrappers for the newer
memory lifecycle/feedback/context APIs, mounted feature routers with ownership
checks, and SSRF hardening for webhook triggers.

## What changed

### 1. Provider presets and explicit validation

- `create_llm` supports OpenAI-compatible aliases/presets:
  `vllm`, `sglang`, `openrouter`, `deepseek`, `qwen`, `lmstudio`, `litellm`
  (in addition to `openai-compatible`).
- Endpoints resolve from `OPENAI_COMPATIBLE_BASE_URL` or provider-specific
  `<PROVIDER>_BASE_URL`; OpenRouter/DeepSeek have documented default base URLs;
  Qwen/vLLM/SGLang require explicit endpoints.
- Keys resolve from `OPENAI_COMPATIBLE_API_KEY` or `<PROVIDER>_API_KEY`;
  loopback endpoints for local inference servers (vLLM/SGLang/LM Studio/LiteLLM)
  may run without a key (`local-no-key`), remote endpoints and cloud presets
  require one.
- URL validation rejects non-HTTP(S), credentials, query/fragment; cloud consent
  (`ALLOW_CLOUD=true`) remains mandatory and no adapter is constructed when
  disabled.

### 2. API router and RemoteBackend compatibility

- Mounted customer-facing feature routers on the async/standalone FastAPI app
  in addition to the legacy app: context assembly, feedback, bi-temporal facts,
  prospective memory, procedural memory, triggers, sleep consolidation,
  compaction, dashboard, sessions and admin embedding migration.
- Added compatibility endpoints used by `RemoteBackend`/older clients to the
  async app:
  `POST /v1/memories:get`, `PATCH /v1/memories:update`,
  `DELETE /v1/memories:delete`, and `POST /v1/memories/batch/delete`.
- `RemoteBackend.batch_delete_memories` now uses the canonical
  `DELETE /v1/memories/batch` route.
- `LocalBackend.get_memory` now returns the real memory instead of `None`;
  `LocalBackend.remember` preserves metadata (excluding type hint) and exact
  `expires_at` via a follow-up update.
- Route-level ownership checks added as defense in depth for mounted routes:
  bitemporal revise/retract/history/latest, context assembly, trigger
  register/list/delete, procedural list/extract/inject/consolidate, prospective
  create/parse/list/cancel/complete/evaluate/consolidate/expire and dashboard
  stats/activity. Missing/foreign path facts and intents remain non-disclosing
  404s.

### 3. Async SDK parity

- `AsyncMemoryClient` adds thread-offloaded wrappers for newer public APIs:
  `get_memory_async`, `forget_memory_async`, `assemble_context_async`,
  `rate_recall_async`, `get_memory_history_async`, `rollback_memory_async`,
  `preview_consolidation_async`, `consolidate_all_memories_async`,
  retention policy create/list/delete/apply/statistics async variants, and TMS
  `evaluate_belief_async`/`get_belief_state_async`/`revise_belief_async`.
- Existing MCP single-user stdio tools remain unchanged; existing MCP tests
  (27) continue to validate ownership isolation, write locks and outage errors.

### 4. Trigger webhook SSRF hardening

- New `validate_webhook_url` rejects non-HTTP(S), credentials, localhost,
  loopback/private/link-local/reserved/multicast/unspecified IP literals and
  hostnames resolving to them by default; explicit
  `TRIGGER_WEBHOOK_ALLOW_PRIVATE=true` opt-in allows private webhooks.
- Trigger registration validates webhook URLs and returns HTTP 400 on invalid
  configuration; firing re-validates and uses an HTTP client with redirects
  and environment proxies disabled.

## Local verification

- New tests (`tests/test_phase7_providers_api_parity.py`): **26 passed**
  covering provider presets/consent/URL validation, LocalBackend/RemoteBackend
  fixes, async wrapper delegation/surface, mounted OpenAPI paths, mounted HTTP
  auth/ownership and compatibility routes, route ownership checks and webhook
  SSRF guards.
- Local script (`scripts/verify_phase7_local.py`): **15 checks passed** without
  network/Qdrant (provider presets, SSRF guard, async delegation, mounted API
  paths, authenticated context/legacy route behavior).
- Targeted affected suites (`test_provider_factory`,
  `test_remote_backend_endpoints`, `test_security_phase1`, `test_mcp_server`,
  `test_async`, `test_http_tenant_scope`, `test_public_memory_contract`,
  `test_llm_telemetry` + new tests): **159 passed**.
- Full local unit suite (`pytest tests/ -m "not integration and not benchmark"
  --timeout=60 -q`): **977 passed, 20 skipped, 58 deselected** in 573.05s.
- Local disposable Qdrant stopped and storage/temp artifacts deleted; provided
  remote Qdrant remained at 0 collections and Redis DB15/DB14 empty (DB0
  untouched).

## Remaining gaps

- Provider streaming/circuit-breaker/fallback policy and provider cost
  accounting tests remain open; presets are adapter selection, not a guarantee
  that every vendor-specific model feature works.
- Legacy `auth_routes` (weak session signup/validate), global collaboration
  manager, heavy import-time healing/prediction engines, and legacy `api.app`
  remain intentionally unmounted/untouched pending dedicated auth/tenant and
  lifecycle refactors.
- REST pagination/idempotency keys, OpenAPI error contract standardization,
  MCP remote/auth/scope modes, and provider/SDK full method-by-method parity
  audit remain open.
- Frontend inspection console, OTel/Langfuse/retrieval-stage metrics, broad
  retrieval optimization, and final benchmarks/release gates remain later
  phases.

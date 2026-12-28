# Phase 67 — Competitor evaluation readiness

Status: **IMPLEMENTED / TESTED (offline framework); competitor execution BLOCKED locally.**
No real competitor scores, timings, or matched runs are claimed from this
environment. No blocked competitor was replaced by a mock or by a controlled
baseline.

## What exists now

- Central registry: `bench/eval/engines/registry.py`
  - `ENGINE_PINS`, `PACKAGE_PINS`, `ENGINE_SPECS`
  - `engine_availability()` with machine-readable
    `{available, blocked_reason, install_command, required_env, pin, verified, ...}`
  - `comparison_protocol()` with Track A/B fairness metadata, matched-workload
    protocol, index delays, isolation/cleanup rules, and honest local claims
  - `EngineUnavailableError` with exact pin/install/credential/reproduction steps
- CLI:
  - `.venv/bin/python -m bench.eval.engines status`
  - `.venv/bin/python -m bench.eval.engines protocol`
  - Both print JSON, exit `0`, and report `BLOCKED` statuses honestly.
- Real wrappers retained and hardened for existing workflow engines:
  - `bench/eval/engines/mem0.py` (`mem0ai==2.2.1`)
  - `bench/eval/engines/zep.py` (`zep-cloud==4.2.0`, `ZEP_API_KEY`, index delay)
  - `bench/eval/engines/langgraph.py` (`langgraph-checkpoint==4.4.2`, encoder)
- HippocampAI Track B configurations:
  - `hippocampai` — default no-LLM local retrieval config
  - `hippocampai_optimized` — production-preset retrieval parameters
    (`hnsw_m=64`, `ef_construction=512`, `ef_search=256`, `top_k_qdrant=500`,
    `top_k_final=50`, weights `0.50/0.30/0.10/0.10`) with
    `LLM_PROVIDER=none` and `ALLOW_CLOUD=false`
- Explicit blocked-unverified adapters that raise `EngineUnavailableError` and
  never return fake memories/scores:
  - `graphiti` (`bench/eval/engines/graphiti.py`)
  - `letta` (`letta.py`)
  - `memos` (`memos.py`, PyPI distribution **MemoryOS**)
  - `cognee` (`cognee.py`)
  - `supermemory` (`supermemory.py`)
- Tests: `tests/test_phase67_competitor_adapters.py`

## Honest local readiness snapshot

Probe date: 2026-12-28 in the local `.venv` (no competitor packages/credentials/
services installed). Exact output is always authoritative via `status` CLI.

| Engine | Track | Package / pin | pin_status | Adapter | Expected index delay | Local status / blocker |
| --- | --- | --- | --- | --- | --- | --- |
| `hippocampai` | B native | local checkout | local | implemented | 0.0s | **AVAILABLE** |
| `hippocampai_optimized` | B native | local checkout | local | implemented | 0.0s | **AVAILABLE** |
| `langgraph` | B native | `langgraph-checkpoint==4.4.2` + `sentence-transformers==5.7.0` | verified | implemented | 0.0s | **BLOCKED** — package not installed locally |
| `mem0` | B native | `mem0ai==2.2.1` | verified | implemented | 0.0s | **BLOCKED** — package and provider credentials not installed/set (`OPENAI_API_KEY` or `MEM0_CONFIG_JSON`) |
| `zep` | B native | `zep-cloud==4.2.0` | verified | implemented | 1.0s (`ZEP_INDEX_DELAY_S`) | **BLOCKED** — package/`ZEP_API_KEY`/network unavailable locally; hosted SaaS label |
| `graphiti` | B native | `graphiti-core==1.0.1` (+ `neo4j>=5.26,<6`) | verified pin, **unverified adapter/API** | blocked_unverified | unknown until verified | **BLOCKED** — no graphiti-core/Neo4j service locally; historical script API not verified against pinned version |
| `letta` | B native | PyPI `letta` (official name; version unpinned) | **unverified** | blocked_unverified | unknown until verified | **BLOCKED** — no adapter/package/runtime; exact version and env contract must be verified |
| `memos` | B native | PyPI `MemoryOS` (MemTensor; **not** unrelated PyPI `memos`) | **unverified** | blocked_unverified | unknown until verified | **BLOCKED** — no adapter/package/provider config verified |
| `cognee` | B native | PyPI `cognee` (version unpinned) | **unverified** | blocked_unverified | unknown until verified | **BLOCKED** — no adapter/package/graph-vector backend verified |
| `supermemory` | B native | PyPI `supermemory` (official API client; version unpinned) | **unverified** | blocked_unverified | unknown until verified | **BLOCKED** — no adapter/package/`SUPERMEMORY_API_KEY`; hosted vs OSS labels separate |
| `dense_qdrant` | A controlled | `qdrant-client` / local encoder | local | implemented | 0.0s | **AVAILABLE** |
| `bm25_sparse` | A controlled | built-in pure Python BM25 | builtin | implemented | 0.0s | **AVAILABLE** |
| `dense_sparse_hybrid` | A controlled | built-in hybrid over dense+BM25 | builtin | implemented | 0.0s | **AVAILABLE** |
| `raw_history` | A controlled | built-in recency baseline | builtin | implemented | 0.0s | **AVAILABLE** |
| `no_memory` | A controlled | built-in lower bound | builtin | implemented | 0.0s | **AVAILABLE** |

`verified` in `engine_availability()` means **pin metadata and adapter identity
are verified** (`pin_verified and adapter_verified`), not that the engine is
installed or runnable locally. `available` requires an installed import probe,
satisfied required env, an implemented adapter and a non-unverified pin.
`package_installed` is reported separately. Graphiti has a verified workflow pin
but `verified: false`/`adapter_status: blocked_unverified` because its API has
not been verified locally.

Missing package, mismatched pinned version, or missing credentials/API raises
`EngineUnavailableError`; it never returns a placeholder competitor result.
Querying `build_engine("letta"|"memos"|"cognee"|"supermemory"|"graphiti")`
always raises with exact package/pin/install/env/reproduction instructions.

## Fair comparison tracks (kept separate, never merged)

### Track A — controlled records (`A_controlled_retrieval`)

Engines: `raw_history`, `bm25_sparse`, `dense_qdrant`, `dense_sparse_hybrid`,
`no_memory`.

- Identical raw records: one memory record per ingested turn; no extraction,
  consolidation, graph, or reranking beyond the retrieval strategy under test.
- Compare only within Track A when dataset, embedding model/revision
  (`bench/comparison-lock.json` -> `BAAI/bge-small-en-v1.5`), top-k, seed 24012,
  hardware and isolation match.
- Never merge Track A rows into the Track B native-engine leaderboard.

### Track B — native engines (`B_native_memory_engine`)

Engines/configurations: `hippocampai` (default), `hippocampai_optimized`
(production-preset retrieval config), `mem0`, `zep`, `graphiti`, `langgraph`,
`letta`, `memos`, `cognee`, `supermemory`.

- Same dataset turns, embedding model/revision, k=5 scoring code, hardware and
  isolation policy where technically possible; record engine-specific extraction/
  provider/deployment differences.
- Extraction-skipped turns are tracked with synthetic source IDs so retrieval
  misses score honestly.
- Known non-equivalences: Zep Cloud SaaS vs Graphiti/Zep OSS on Neo4j;
  LangGraph `InMemoryStore` is volatile (not production Postgres); Letta is an
  agent runtime, not a drop-in store; Mem0/MemOS/Cognee/Supermemory extraction
  depends on provider config; Supermemory hosted vs OSS must be labelled
  separately.

### Workload, index delays, isolation and cleanup

- Profiles: `smoke` (24 synthetic people, 48 queries), `research` (96 synthetic
  people, 96 queries + optional LongMemEval-S 6-question subset),
  `research-locomo` (research + 2 LoCoMo conversations, 20 questions each).
- Common: embedding `BAAI/bge-small-en-v1.5` (dim 384, revision from
  `bench/comparison-lock.json`), `k=5`, seed `24012`, same machine/hardware.
- Index delays: Zep Cloud workflow sets `ZEP_INDEX_DELAY_S=1.0`; local
  deterministic adapters use `0.0`; all blocked-unverified engines have unknown
  delay until API verification (no guess).
- Isolation/cleanup: fresh UUID per run/sample/user/session (`cmp-`/`bench-`
  prefixes), fresh per-run Qdrant collection, Mem0 history SQLite, Neo4j
  `group_id`, or SaaS user/session/container; delete disposable state after each
  backend; never use production data/credentials. Explicit warmup query must
  return records; positive/negative cross-user isolation controls abort the run
  on failure. Any isolation/warmup failure aborts (not treated as success).

## Reproduction commands

### Offline readiness (always safe, no SDK imports, exit 0 even when blocked)

```bash
.venv/bin/python -m bench.eval.engines status
.venv/bin/python -m bench.eval.engines protocol
.venv/bin/python -m pytest tests/test_phase67_competitor_adapters.py -q
.venv/bin/python -m ruff check bench/eval/engines tests/test_phase67_competitor_adapters.py
```

### Existing workflow engines (require packages + credentials/services)

Pins are taken verbatim from `.github/workflows/memory-comparison.yml` and are
asserted by the Phase 67 tests. Run these only in an isolated disposable
environment; never against production data.

```bash
# Mem0 OSS (pin from workflow)
python -m pip install mem0ai==2.2.1 qdrant-client==1.21.0 \
  sentence-transformers==5.7.0
export OPENAI_API_KEY=...  # or provide provider config via MEM0_CONFIG_JSON
python -m bench.eval.run_eval --dataset synthetic --engine mem0 --no-qa \
  --output reports/mem0

# Zep Cloud (hosted SaaS; separate from Graphiti/OSS)
python -m pip install zep-cloud==4.2.0 qdrant-client==1.21.0
export ZEP_API_KEY=...          # repository secret in workflow
export ZEP_INDEX_DELAY_S=1.0
python -m bench.eval.run_eval --dataset synthetic --engine zep --no-qa \
  --output reports/zep

# LangGraph InMemoryStore (volatile local reference store)
python -m pip install langgraph-checkpoint==4.4.2 sentence-transformers==5.7.0
export BENCH_MODEL_PATH=<pinned BAAI/bge-small-en-v1.5 checkout>
python -m bench.eval.run_eval --dataset synthetic --engine langgraph --no-qa \
  --output reports/langgraph

# Graphiti OSS on Neo4j (pin from workflow; adapter is blocked-unverified until API verified)
python -m pip install graphiti-core==1.0.1 "neo4j>=5.26,<6" \
  "openai>=1.91,<2" qdrant-client==1.21.0 sentence-transformers==5.7.0
# Requires isolated neo4j:5.26-community at bolt://127.0.0.1:7687 and BENCH_MODEL_PATH.
```

The authoritative matched-run path for the five workflow backends is the
isolated `.github/workflows/memory-comparison.yml` matrix
(`hippocampai`, `mem0`, `langgraph`, `graphiti`, `zep`) with disposable Qdrant/
Redis/Neo4j services, pinned model/dataset revisions from
`bench/comparison-lock.json`, and `CI=true` loopback enforcement. It requires
GitHub Actions secrets/services and its outputs are not recreated locally:

```bash
gh workflow run memory-comparison.yml -f profile=smoke
# outputs: comparison-<backend> artifacts + comparison-report; report step validates/plots
```

### Blocked-unverified engines — exact verification/pinning steps

Official package names were checked from PyPI metadata on 2026-12-28:
`letta`, `MemoryOS` (MemTensor; the PyPI `memos` package is unrelated Pensieve),
`cognee`, and `supermemory` (official hosted API client). Exact versions are
intentionally **not guessed**; current builders raise `EngineUnavailableError`
with these steps:

1. Create a clean isolated virtual environment; install the package from the
   official source, record exact `package==version` from `pip freeze` in
   `bench/eval/engines/registry.py` (`pin_status: "verified"` only when an exact
   verified pin is recorded), and record license/service requirements.
2. Confirm required env/provider/server configuration (candidate env names in the
   registry are marked unverified: Letta `LETTA_API_KEY`/`LETTA_BASE_URL`,
   MemOS/Cognee `OPENAI_API_KEY`, Supermemory `SUPERMEMORY_API_KEY`).
3. Implement and verify a real harness `remember`/`recall` adapter; do not
   substitute a mock or controlled baseline. Map skipped extraction turns to
   honest misses and expose per-run cleanup/isolation.
4. Add the backend to the isolated comparison workflow and run
   `gh workflow run memory-comparison.yml -f profile=smoke` (or the equivalent
   isolated job) with credentials supplied only as secrets.
5. Re-run `.venv/bin/python -m bench.eval.engines status`; only mark available
   when the import probe, required env, implemented adapter and verified pin all
   pass.

Graphiti-specific API verification is also blocked locally: the package pin
`graphiti-core==1.0.1` comes from the workflow, but the historical
`bench/compare_graphiti.py` imports (`Graphiti`, `Neo4jDriver`,
`LLMRuntime`/`LLMTransport`, `SearchScope`/`SearchMethod`, etc.) have not been
verified against that pinned version in an isolated Neo4j environment. Verify
those imports/signatures there before promoting the adapter from
`blocked_unverified`.

## Explicit non-claims / blockers

- No local competitor scores, timings, leaderboards, or matched-run results are
  produced or implied by Phase 67. Local status is **BLOCKED** for every optional
  competitor package/credential/service.
- `mem0ai`, `zep-cloud`, `langgraph-checkpoint`, `graphiti-core`, `letta`,
  `MemoryOS`, `cognee`, `supermemory` are not installed in the local `.venv`;
  Zep Cloud API key, Mem0/provider keys, Neo4j, hosted SaaS keys and Letta/MemOS/
  Cognee/Supermemory services/credentials are unavailable locally.
- Graphiti and the four unverified engines are registered as
  `blocked_unverified`, not implemented. `bench/compare_graphiti.py` is retained
  as historical/unverified reproduction code and is not evidence of a verified
  pinned API.
- No competitor run should be published without the isolated workflow/services,
  exact package pins, credentials supplied as secrets, and recorded provenance.

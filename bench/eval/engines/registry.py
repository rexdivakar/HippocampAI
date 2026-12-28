"""Central engine registry, version pins and honest availability probes (Phase 67).

The registry is deliberately import-free for optional competitor SDKs: it only
checks import specs and environment variables so that ``python -m
bench.eval.engines status`` works without installing any competitor package and
never claims a blocked engine is available.

Version pins for the existing comparison workflow engines come directly from
``.github/workflows/memory-comparison.yml``:

- Mem0 OSS: ``mem0ai==2.2.1``
- Zep Cloud: ``zep-cloud==4.2.0``
- LangGraph Store: ``langgraph-checkpoint==4.4.2``
- Graphiti OSS: ``graphiti-core==1.0.1``

Engines that are not present in the isolated comparison workflow (Letta, MemOS,
Cognee, Supermemory) have official package names recorded from PyPI metadata,
but their exact versions are intentionally marked ``pin_status: unverified``:
no version is guessed and no adapter is labelled implemented. Their builders
raise :class:`EngineUnavailableError` with install/credential/reproduction
instructions instead of fabricating memories or scores.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from typing import Any

STATUS_AVAILABLE = "AVAILABLE"
STATUS_BLOCKED = "BLOCKED"

TRACK_A_CONTROLLED = "A_controlled_retrieval"
TRACK_B_NATIVE = "B_native_memory_engine"

# Exact versions pinned by the isolated memory-comparison workflow. Keep these
# in sync with .github/workflows/memory-comparison.yml (asserted by
# tests/test_phase67_competitor_adapters.py).
PACKAGE_PINS: dict[str, str] = {
    "mem0ai": "2.2.1",
    "zep-cloud": "4.2.0",
    "langgraph-checkpoint": "4.4.2",
    "graphiti-core": "1.0.1",
    "qdrant-client": "1.21.0",
    "sentence-transformers": "5.7.0",
    "transformers": "5.27.1",
    "huggingface-hub": "2.8.0",
    "torch": "2.16.0",
}

# Engine key -> exact ``package==version`` pin, or None when no exact version
# is verified for that engine (local/builtin or unverified package).
ENGINE_PINS: dict[str, str | None] = {
    "hippocampai": None,
    "hippocampai_optimized": None,
    "langgraph": "langgraph-checkpoint==4.4.2",
    "mem0": "mem0ai==2.2.1",
    "zep": "zep-cloud==4.2.0",
    "graphiti": "graphiti-core==1.0.1",
    "letta": None,
    "memos": None,
    "cognee": None,
    "supermemory": None,
    "dense_qdrant": None,
    "bm25_sparse": None,
    "dense_sparse_hybrid": None,
    "raw_history": None,
    "no_memory": None,
}


class EngineUnavailableError(RuntimeError):
    """Raised when a competitor engine cannot be executed honestly.

    The error always carries the engine identity, the exact pin/install command
    (or the explicit unverified-pin marker), required environment variables and
    reproduction instructions. Blocked adapters never return synthetic results.
    """

    def __init__(
        self,
        engine: str,
        message: str,
        *,
        reason: str,
        pin: str | None,
        install_command: str | None,
        required_env: list[str],
        reproduction: str,
    ) -> None:
        super().__init__(message)
        self.engine = engine
        self.reason = reason
        self.blocked_reason = reason
        self.pin = pin
        self.install_command = install_command
        self.required_env = list(required_env)
        self.reproduction = reproduction


ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "hippocampai": {
        "label": "HippocampAI (local SDK, default config)",
        "package": "hippocampai",
        "import_name": "hippocampai",
        "pin": None,
        "pin_status": "local",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": (
            "self-hosted OSS; SQLite-first standalone, local/remote Qdrant, "
            "optional PG/Redis/Celery"
        ),
        "infrastructure": (
            "Local source checkout editable install; no external credential is "
            "required for no-LLM retrieval isolation. Use disposable Qdrant "
            "collections and state paths for every benchmark run."
        ),
        "required_env": [],
        "env_alternatives": {},
        "install_command": (
            "pip install -e '.[dev,saas]' qdrant-client==1.21.0 "
            "sentence-transformers==5.7.0"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "default_no_llm_retrieval",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Native memory lifecycle (extraction-free in no-LLM mode, "
            "dedupe/updates, lexical+vector). Existing default benchmark config."
        ),
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic --engine hippocampai "
            "--no-qa --output reports/hippocampai_default"
        ),
        "source_url": "https://github.com/bxw-hub/HippocampAI",
    },
    "hippocampai_optimized": {
        "label": "HippocampAI (local SDK, optimized production-retrieval config)",
        "package": "hippocampai",
        "import_name": "hippocampai",
        "pin": None,
        "pin_status": "local",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": (
            "self-hosted OSS; same stack as default with production-preset "
            "retrieval parameters; LLM/cloud disabled to isolate retrieval"
        ),
        "infrastructure": (
            "Local source checkout editable install; isolated collections/state "
            "required; no external credential for no-LLM mode."
        ),
        "required_env": [],
        "env_alternatives": {},
        "install_command": (
            "pip install -e '.[dev,saas]' qdrant-client==1.21.0 "
            "sentence-transformers==5.7.0"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": (
            "production_preset_no_llm: hnsw_m=64, ef_construction=512, "
            "ef_search=256, top_k_qdrant=500, top_k_final=50, "
            "weight_sim=0.50, weight_rerank=0.30, weight_recency=0.10, "
            "weight_importance=0.10, llm_provider=none, allow_cloud=false"
        ),
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Mirrors MemoryClient's documented 'production' preset retrieval "
            "parameters while forcing LLM_PROVIDER=none and ALLOW_CLOUD=false so "
            "it is a retrieval-configuration ablation against the default config."
        ),
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic "
            "--engine hippocampai_optimized --no-qa "
            "--output reports/hippocampai_optimized"
        ),
        "source_url": "https://github.com/bxw-hub/HippocampAI",
    },
    "langgraph": {
        "label": "LangGraph InMemoryStore",
        "package": "langgraph-checkpoint",
        "import_name": "langgraph",
        "pin": "langgraph-checkpoint==4.4.2",
        "pin_status": "verified",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "in-memory local store (volatile; not production Postgres store)",
        "infrastructure": (
            "Process-local RAM store; same sentence-transformers embedding model "
            "(BENCH_MODEL_PATH/EMBED_MODEL env overrides); no cleanup required "
            "beyond process teardown."
        ),
        "required_env": [],
        "env_alternatives": {},
        "install_command": (
            "pip install langgraph-checkpoint==4.4.2 sentence-transformers==5.7.0"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "in_memory_store_semantic_search",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Uses InMemoryStore semantic search; same embedding env overrides. "
            "Volatile reference store, not LangGraph's production Postgres store."
        ),
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic --engine langgraph "
            "--no-qa --output reports/langgraph"
        ),
        "source_url": "https://github.com/langchain-ai/langgraph",
    },
    "mem0": {
        "label": "Mem0 OSS",
        "package": "mem0ai",
        "import_name": "mem0",
        "pin": "mem0ai==2.2.1",
        "pin_status": "verified",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": (
            "OSS extraction memory; requires configured LLM/embedder provider; "
            "isolated workflow uses local embedder + disabled LLM"
        ),
        "infrastructure": (
            "Optional Qdrant vector store and per-run history SQLite; provider "
            "configuration via OPENAI_API_KEY or MEM0_CONFIG_JSON. Never reuse "
            "collections/history DB across runs."
        ),
        "required_env": ["OPENAI_API_KEY"],
        "env_alternatives": {"OPENAI_API_KEY": ["MEM0_CONFIG_JSON"]},
        "install_command": (
            "pip install mem0ai==2.2.1 qdrant-client==1.21.0 sentence-transformers==5.7.0"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "mem0_oss_extraction_with_provider",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "Extraction may skip turns; skipped turns are tracked as synthetic IDs "
            "so misses score honestly. Provider config must be pinned/recorded."
        ),
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic --engine mem0 "
            "--no-qa --output reports/mem0 (requires mem0ai==2.2.1 and "
            "OPENAI_API_KEY or MEM0_CONFIG_JSON; or run the isolated "
            "memory-comparison workflow backend=mem0)"
        ),
        "source_url": "https://docs.mem0.ai/",
    },
    "zep": {
        "label": "Zep Cloud (SaaS)",
        "package": "zep-cloud",
        "import_name": "zep_cloud",
        "pin": "zep-cloud==4.2.0",
        "pin_status": "verified",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": (
            "SaaS Cloud; requires ZEP_API_KEY and network. Separate label from "
            "self-hosted Graphiti/Zep OSS."
        ),
        "infrastructure": (
            "Hosted service with separate users/sessions per run; async graph/fact "
            "extraction requires an indexing delay (ZEP_INDEX_DELAY_S; workflow "
            "sets 1.0s). Never merge with local OSS Graphiti."
        ),
        "required_env": ["ZEP_API_KEY"],
        "env_alternatives": {},
        "install_command": "pip install zep-cloud==4.2.0 qdrant-client==1.21.0",
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "zep_cloud_hosted",
        "expected_index_delay_s": 1.0,
        "index_delay_env": "ZEP_INDEX_DELAY_S",
        "requires_credentials": True,
        "notes": (
            "Separate SaaS label; async graph/fact extraction may need indexing "
            "delay. Hosted runs require the ZEP_API_KEY repository secret."
        ),
        "reproduction": (
            "ZEP_API_KEY=... python -m bench.eval.run_eval --dataset synthetic "
            "--engine zep --no-qa --output reports/zep (requires zep-cloud==4.2.0; "
            "or run the isolated memory-comparison workflow backend=zep with the "
            "ZEP_API_KEY secret configured)"
        ),
        "source_url": "https://www.getzep.com/",
    },
    "graphiti": {
        "label": "Zep Graphiti OSS (Neo4j)",
        "package": "graphiti-core",
        "import_name": "graphiti_core",
        "pin": "graphiti-core==1.0.1",
        "pin_status": "verified",
        "adapter_status": "blocked_unverified",
        "adapter_verified": False,
        "blocked_detail": (
            "historical bench/compare_graphiti.py imports graphiti_core APIs "
            "(Graphiti, Neo4jDriver, LLMRuntime/LLMTransport, SearchScope/"
            "SearchMethod) whose signatures have not been verified locally "
            "against graphiti-core==1.0.1 in an isolated Neo4j environment"
        ),
        "deployment": (
            "Self-hosted Graphiti OSS against Neo4j; separate label from Zep Cloud"
        ),
        "infrastructure": (
            "Requires isolated Neo4j 5.26 service (bolt://127.0.0.1:7687), "
            "graphiti-core==1.0.1, local embedding model BENCH_MODEL_PATH, and "
            "per-run graph group IDs/cleanup. No hosted credentials substitute."
        ),
        "required_env": [
            "NEO4J_URI",
            "NEO4J_USER",
            "NEO4J_PASSWORD",
            "BENCH_MODEL_PATH",
        ],
        "env_alternatives": {},
        "install_command": (
            'pip install graphiti-core==1.0.1 "neo4j>=5.26,<6" '
            '"openai>=1.91,<2" qdrant-client==1.21.0 sentence-transformers==5.7.0'
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "graphiti_oss_no_llm_neo4j_unverified_adapter",
        "expected_index_delay_s": None,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "BLOCKED-UNVERIFIED adapter: raises EngineUnavailableError; do not "
            "label implemented and do not equate with Zep Cloud. The isolated "
            "memory-comparison workflow graphiti backend and Neo4j service are "
            "the reproduction path for API verification."
        ),
        "reproduction": (
            "Run the isolated Graphiti comparison job: gh workflow run "
            "'memory-comparison.yml' -f profile=smoke (workflow provisions "
            "neo4j:5.26-community and installs graphiti-core==1.0.1, "
            "neo4j>=5.26,<6, openai>=1.91,<2); verify graphiti_core API imports "
            "in that environment and confirm episode visibility delay before "
            "implementing the adapter."
        ),
        "source_url": "https://github.com/getzep/graphiti",
    },
    "letta": {
        "label": "Letta (formerly MemGPT)",
        "package": "letta",
        "import_name": "letta",
        "pin": None,
        "pin_status": "unverified",
        "adapter_status": "blocked_unverified",
        "adapter_verified": False,
        "blocked_detail": (
            "no verified Letta adapter/API in this repository; official PyPI "
            "package name letta is recorded from PyPI metadata but no exact "
            "version or call contract has been verified locally"
        ),
        "deployment": (
            "OSS agent runtime / Letta server (stateful agent platform), not a "
            "drop-in memory store; hosted and local deployments are separate"
        ),
        "infrastructure": (
            "Official PyPI package letta (name verified on PyPI; exact version "
            "unverified). Requires a running Letta agent runtime/server and LLM "
            "provider configuration; env requirements below are unverified and "
            "must be confirmed in an isolated environment."
        ),
        "required_env": ["LETTA_API_KEY"],
        "env_alternatives": {"LETTA_API_KEY": ["LETTA_BASE_URL"]},
        "install_command": (
            "pip install letta  # exact version unverified; record package==version "
            "pin before any matched run"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "letta_agent_runtime_unverified",
        "expected_index_delay_s": None,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "BLOCKED-UNVERIFIED: no real adapter exists; build_engine raises "
            "EngineUnavailableError. Agent runtime and memory store are not the "
            "same contract as a standalone memory engine; requires equal-hardware "
            "adapter/verification before comparison."
        ),
        "reproduction": (
            "Create an isolated environment, install letta, record exact "
            "package==version and verified env requirements, implement a real "
            "harness adapter, add it to the comparison workflow, then run "
            "gh workflow run 'memory-comparison.yml' -f profile=smoke. "
            "Check readiness with: python -m bench.eval.engines status"
        ),
        "source_url": "https://github.com/letta-ai/letta",
    },
    "memos": {
        "label": "MemOS (MemTensor)",
        "package": "MemoryOS",
        "import_name": "memos",
        "pin": None,
        "pin_status": "unverified",
        "adapter_status": "blocked_unverified",
        "adapter_verified": False,
        "blocked_detail": (
            "no verified MemOS adapter/API in this repository; PyPI distribution "
            "MemoryOS is the MemTensor project, but its exact version, import "
            "contract and provider requirements have not been verified locally "
            "(the unrelated PyPI 'memos' package must not be used)"
        ),
        "deployment": (
            "OSS memory OS framework (MemTensor); extraction/scheduler stack, "
            "not a drop-in store and not a hosted service"
        ),
        "infrastructure": (
            "Install PyPI distribution MemoryOS (not unrelated PyPI memos); "
            "exact version and provider/service requirements unverified; likely "
            "requires LLM/embedding provider configuration."
        ),
        "required_env": ["OPENAI_API_KEY"],
        "env_alternatives": {},
        "install_command": (
            "pip install MemoryOS  # exact version unverified; do not install "
            "unrelated PyPI 'memos'; pin package==version before matched run"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "memos_unverified",
        "expected_index_delay_s": None,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "BLOCKED-UNVERIFIED: no real adapter exists; build_engine raises "
            "EngineUnavailableError. Not a drop-in store with the same ingestion "
            "contract; adapter and equal hardware required before comparison."
        ),
        "reproduction": (
            "Create an isolated environment, install MemoryOS (never unrelated "
            "memos), record exact package==version/import name/provider config, "
            "implement and verify a real harness adapter, add it to the comparison "
            "workflow, then run gh workflow run 'memory-comparison.yml' -f "
            "profile=smoke. Check readiness with: python -m bench.eval.engines status"
        ),
        "source_url": "https://github.com/MemTensor/MemOS",
    },
    "cognee": {
        "label": "Cognee",
        "package": "cognee",
        "import_name": "cognee",
        "pin": None,
        "pin_status": "unverified",
        "adapter_status": "blocked_unverified",
        "adapter_verified": False,
        "blocked_detail": (
            "no verified Cognee adapter/API in this repository; official PyPI "
            "package name cognee is recorded from PyPI metadata but no exact "
            "version or call contract has been verified locally"
        ),
        "deployment": (
            "OSS knowledge-graph/GraphRAG pipeline; requires configured LLM/"
            "embedding providers and graph/vector backends"
        ),
        "infrastructure": (
            "Official PyPI package cognee (name verified on PyPI; exact version "
            "unverified); backend services/providers depend on configuration "
            "(e.g., Neo4j/FalkorDB or local defaults) and must be isolated per run."
        ),
        "required_env": ["OPENAI_API_KEY"],
        "env_alternatives": {},
        "install_command": (
            "pip install cognee  # exact version unverified; record package==version "
            "pin before any matched run"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "cognee_graphrag_unverified",
        "expected_index_delay_s": None,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "BLOCKED-UNVERIFIED: no real adapter exists; build_engine raises "
            "EngineUnavailableError. Provider keys and graph/vector services vary "
            "by configuration and must be recorded for reproducibility."
        ),
        "reproduction": (
            "Create an isolated environment, install cognee, record exact "
            "package==version and provider/graph backend configuration, implement "
            "and verify a real harness adapter, add it to the comparison workflow, "
            "then run gh workflow run 'memory-comparison.yml' -f profile=smoke. "
            "Check readiness with: python -m bench.eval.engines status"
        ),
        "source_url": "https://github.com/topoteretes/cognee",
    },
    "supermemory": {
        "label": "Supermemory (official Python SDK)",
        "package": "supermemory",
        "import_name": "supermemory",
        "pin": None,
        "pin_status": "unverified",
        "adapter_status": "blocked_unverified",
        "adapter_verified": False,
        "blocked_detail": (
            "no verified Supermemory adapter/API in this repository; official "
            "PyPI package supermemory is the hosted API client, but its exact "
            "version and endpoint contract have not been verified locally"
        ),
        "deployment": (
            "Hosted Supermemory API via official Python SDK; if self-hosted/OSS "
            "evidence is needed it is a separate label and unverified here"
        ),
        "infrastructure": (
            "Official PyPI package supermemory (API client; name verified on "
            "PyPI; exact version unverified); requires SUPERMEMORY_API_KEY and "
            "network access; hosted namespaces/containers must be isolated per run. "
            "Distinguish hosted SaaS from any OSS deployment."
        ),
        "required_env": ["SUPERMEMORY_API_KEY"],
        "env_alternatives": {},
        "install_command": (
            "pip install supermemory  # exact version unverified; record "
            "package==version pin before any matched run"
        ),
        "fairness_track": TRACK_B_NATIVE,
        "native_engine": True,
        "controlled_records": False,
        "config_variant": "supermemory_hosted_unverified",
        "expected_index_delay_s": None,
        "index_delay_env": None,
        "requires_credentials": True,
        "notes": (
            "BLOCKED-UNVERIFIED: no real adapter exists; build_engine raises "
            "EngineUnavailableError. Hosted SaaS and OSS deployments must be "
            "labelled separately and never implied to be the same deployment."
        ),
        "reproduction": (
            "Create an isolated environment, install supermemory, record exact "
            "package==version and endpoint/hosting label, implement and verify a "
            "real harness adapter, add it to the comparison workflow, then run "
            "gh workflow run 'memory-comparison.yml' -f profile=smoke. Check "
            "readiness with: python -m bench.eval.engines status"
        ),
        "source_url": "https://github.com/supermemoryai/python-sdk",
    },
    "dense_qdrant": {
        "label": "Qdrant dense-only controlled baseline",
        "package": "qdrant-client",
        "import_name": "qdrant_client",
        "pin": None,
        "pin_status": "local",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "in-memory Qdrant collection, cosine, per-user payload filter",
        "infrastructure": (
            "Local in-memory Qdrant + shared local sentence-transformers encoder "
            "via HippocampAI Embedder; no persistence cleanup needed."
        ),
        "required_env": [],
        "env_alternatives": {},
        "install_command": (
            "pip install qdrant-client==1.21.0 sentence-transformers==5.7.0 "
            "(plus local hippocampai embedder)"
        ),
        "fairness_track": TRACK_A_CONTROLLED,
        "native_engine": False,
        "controlled_records": True,
        "config_variant": "dense_only_qdrant_in_memory",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Raw records only; same embedding model; no extraction/graph/reranking."
        ),
        "reproduction": (
            "python -m bench.eval.run_beir --path <beir-dir> --engine dense_qdrant "
            "--output reports/beir_dense_qdrant"
        ),
        "source_url": "https://github.com/qdrant/qdrant-client",
    },
    "bm25_sparse": {
        "label": "BM25 sparse-only controlled baseline",
        "package": None,
        "import_name": None,
        "pin": None,
        "pin_status": "builtin",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "built-in pure Python Okapi BM25",
        "infrastructure": "No external dependency/service; process-local.",
        "required_env": [],
        "env_alternatives": {},
        "install_command": None,
        "fairness_track": TRACK_A_CONTROLLED,
        "native_engine": False,
        "controlled_records": True,
        "config_variant": "bm25_okapi_k1_1.5_b_0.75",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Raw records only; lexical BM25 k1=1.5 b=0.75; no embeddings."
        ),
        "reproduction": (
            "python -m bench.eval.run_beir --path <beir-dir> --engine bm25_sparse "
            "--output reports/beir_bm25"
        ),
        "source_url": None,
    },
    "dense_sparse_hybrid": {
        "label": "Dense+BM25 hybrid controlled baseline",
        "package": None,
        "import_name": None,
        "pin": None,
        "pin_status": "builtin",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "built-in normalized weighted score fusion (default 0.5/0.5)",
        "infrastructure": (
            "No external service; uses shared local sentence-transformers encoder "
            "and built-in BM25 index."
        ),
        "required_env": [],
        "env_alternatives": {},
        "install_command": None,
        "fairness_track": TRACK_A_CONTROLLED,
        "native_engine": False,
        "controlled_records": True,
        "config_variant": "dense_sparse_hybrid_0.5_0.5",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": (
            "Same embedding vectors and BM25 index; no extraction/graph/reranking."
        ),
        "reproduction": (
            "python -m bench.eval.run_beir --path <beir-dir> "
            "--engine dense_sparse_hybrid --output reports/beir_hybrid"
        ),
        "source_url": None,
    },
    "raw_history": {
        "label": "Raw conversation-history recency baseline",
        "package": None,
        "import_name": None,
        "pin": None,
        "pin_status": "builtin",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "built-in recency-ordered raw turn list",
        "infrastructure": "No external dependency/service; process-local.",
        "required_env": [],
        "env_alternatives": {},
        "install_command": None,
        "fairness_track": TRACK_A_CONTROLLED,
        "native_engine": False,
        "controlled_records": True,
        "config_variant": "raw_last_k_recency",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": "Query-independent last-k history; tests retrieval vs context stuffing.",
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic --engine raw_history "
            "--no-qa --output reports/raw_history"
        ),
        "source_url": None,
    },
    "no_memory": {
        "label": "No-memory lower bound",
        "package": None,
        "import_name": None,
        "pin": None,
        "pin_status": "builtin",
        "adapter_status": "implemented",
        "adapter_verified": True,
        "deployment": "built-in no-op store",
        "infrastructure": "No external dependency/service; process-local.",
        "required_env": [],
        "env_alternatives": {},
        "install_command": None,
        "fairness_track": TRACK_A_CONTROLLED,
        "native_engine": False,
        "controlled_records": True,
        "config_variant": "no_memory_lower_bound",
        "expected_index_delay_s": 0.0,
        "index_delay_env": None,
        "requires_credentials": False,
        "notes": "Returns no records; sanity lower bound for metrics.",
        "reproduction": (
            "python -m bench.eval.run_eval --dataset synthetic --engine no_memory "
            "--no-qa --output reports/no_memory"
        ),
        "source_url": None,
    },
}

TRACK_A_ENGINES: tuple[str, ...] = tuple(
    name for name, spec in ENGINE_SPECS.items() if spec["fairness_track"] == TRACK_A_CONTROLLED
)
TRACK_B_ENGINES: tuple[str, ...] = tuple(
    name for name, spec in ENGINE_SPECS.items() if spec["fairness_track"] == TRACK_B_NATIVE
)

FAIRNESS_TRACKS: dict[str, dict[str, Any]] = {
    TRACK_A_CONTROLLED: {
        "label": "Track A — controlled records",
        "engines": list(TRACK_A_ENGINES),
        "records_policy": (
            "Identical raw records: one memory record per ingested turn with no "
            "extraction, consolidation, graph, or reranking beyond the isolated "
            "retrieval strategy under test."
        ),
        "comparability": (
            "Compare only within Track A and only when dataset, embedding model/"
            "revision, top-k, seed, hardware and isolation match. Never merge "
            "Track A rows into the Track B native-engine leaderboard."
        ),
        "matched_factors": [
            "same dataset rows and queries",
            "same embedding model/revision (BAAI/bge-small-en-v1.5)",
            "same k=5 scoring code and seed 24012",
            "same machine, CPU device and CPU threads",
        ],
    },
    TRACK_B_NATIVE: {
        "label": "Track B — native engines",
        "engines": list(TRACK_B_ENGINES),
        "records_policy": (
            "Native ingestion/extraction per engine on the same dataset turns; "
            "engine-specific extraction/graph/consolidation is part of the "
            "engine being evaluated. Turns skipped by extraction are tracked as "
            "synthetic source IDs so misses score honestly."
        ),
        "configurations": {
            "hippocampai": (
                "default local no-LLM retrieval config (extraction disabled, "
                "balanced defaults, SQLite+Qdrant local stack)"
            ),
            "hippocampai_optimized": (
                "production-preset retrieval config (hnsw_m=64, "
                "ef_construction=512, ef_search=256, top_k_qdrant=500, "
                "top_k_final=50, weights 0.50/0.30/0.10/0.10) with "
                "LLM_PROVIDER=none and ALLOW_CLOUD=false"
            ),
            "langgraph": "InMemoryStore semantic search, local embedding model",
            "mem0": "Mem0 OSS extraction with pinned mem0ai==2.2.1 and recorded provider config",
            "zep": "Zep Cloud hosted service, separate SaaS label, ZEP_INDEX_DELAY_S=1.0 in workflow",
            "graphiti": "Graphiti OSS on Neo4j (blocked-unverified adapter locally; separate from Zep Cloud)",
            "letta": "Letta agent runtime (blocked-unverified; no adapter/runtime locally)",
            "memos": "MemOS / MemoryOS (blocked-unverified; no adapter/package locally)",
            "cognee": "Cognee GraphRAG (blocked-unverified; no adapter/package locally)",
            "supermemory": "Supermemory official API SDK (blocked-unverified; hosted vs OSS labels separate)",
        },
        "comparability": (
            "Use the same dataset, embedding model/revision, top-k, hardware and "
            "isolation policy where technically possible; record engine-specific "
            "extraction/provider/deployment differences and never claim blocked "
            "engines were run. Do not compare across deployment classes (SaaS vs "
            "self-hosted) without separate labels."
        ),
        "known_non_equivalences": [
            "Zep Cloud hosted SaaS != Graphiti/Zep OSS on Neo4j",
            "LangGraph InMemoryStore is volatile, not its production Postgres store",
            "Letta is an agent runtime platform, not a drop-in memory store",
            "Mem0/MemOS/Cognee/Supermemory extraction depends on LLM/provider configuration",
            "Supermemory hosted API vs self-hosted/OSS must be labelled separately",
        ],
    },
}

WORKLOAD_PROTOCOL: dict[str, Any] = {
    "schema_version": 1,
    "embedding": {
        "model": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        "revision_lock": "bench/comparison-lock.json#embedding",
    },
    "profiles": {
        "smoke": "24 synthetic people (3 records each) and 48 queries",
        "research": "96 synthetic people (3 records each) and 96 queries; optional LongMemEval-S 6-question subset",
        "research-locomo": "research profile plus 2 LoCoMo conversations (20 eligible QA questions each)",
    },
    "common": {
        "top_k": 5,
        "seed": 24012,
        "same_machine_hardware": True,
        "same_embedding_model_and_revision": True,
        "ingest": (
            "Track A receives identical raw records (one record per turn); "
            "Track B receives the same dataset turns through each engine's "
            "native remember/ingest API."
        ),
        "scoring": "Track A and Track B metrics computed by the same scoring code (hit@5, recall@5, MRR@5).",
    },
    "isolation": {
        "namespace": (
            "Fresh UUID per run/sample/group/user/session (prefix cmp- or bench-); "
            "fresh per-run Qdrant collection, Mem0 history SQLite path, Neo4j "
            "group_id, or SaaS user/session/container. No namespace reuse across "
            "engines or samples."
        ),
        "cleanup": (
            "Delete disposable Qdrant collections, SQLite/state paths and "
            "graph/SaaS namespaces after each backend/run; never point benchmark "
            "runs at production data or credentials."
        ),
        "warmup": "One explicit warmup query excluded from timing; failure raises (never treated as success).",
        "controls": (
            "Positive/negative cross-user isolation controls must pass before "
            "scoring; failures abort the run."
        ),
    },
    "index_delays": {
        name: {
            "expected_index_delay_s": spec.get("expected_index_delay_s"),
            "env": spec.get("index_delay_env"),
            "status": "unknown_unverified" if spec.get("expected_index_delay_s") is None else "configured",
        }
        for name, spec in ENGINE_SPECS.items()
    },
    "blocked_status_policy": (
        "If an engine's package, credentials, services, license or verified API "
        "are unavailable, record status BLOCKED with exact install/credential/"
        "reproduction steps. Never substitute a mock or a controlled baseline "
        "for a blocked competitor and never emit competitor scores."
    ),
    "local_claims": {
        "real_competitor_scores_claimed_locally": False,
        "reason": (
            "mem0ai, zep-cloud, langgraph-checkpoint, graphiti-core, letta, "
            "MemoryOS, cognee and supermemory packages plus credentials/services "
            "are unavailable in the local evaluation environment."
        ),
    },
}


def _distribution_version(package: str | None) -> str | None:
    if not package:
        return None
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_available(import_name: str | None) -> bool:
    if not import_name:
        return True
    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        return False


def _missing_env(spec: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    alternatives = spec.get("env_alternatives") or {}
    for env_name in spec.get("required_env") or []:
        if os.getenv(env_name):
            continue
        alts = alternatives.get(env_name) or []
        if any(os.getenv(alt) for alt in alts):
            continue
        missing.append(env_name)
    return missing


def _availability_for(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    package = spec.get("package")
    import_name = spec.get("import_name")
    package_installed = _module_available(import_name)
    package_version = _distribution_version(package)
    missing_env = _missing_env(spec)
    pin_status = str(spec.get("pin_status") or "unverified")
    adapter_status = str(spec.get("adapter_status") or "blocked_unverified")
    adapter_verified = bool(spec.get("adapter_verified")) and adapter_status == "implemented"
    pin_verified = pin_status in {"verified", "local", "builtin"}
    verified = bool(pin_verified and adapter_verified)

    reasons: list[str] = []
    if adapter_status != "implemented":
        detail = spec.get("blocked_detail") or spec.get("notes") or "adapter not verified"
        reasons.append(
            f"adapter_unverified: engine '{name}' has no verified local adapter/API ({detail})"
        )
    if pin_status == "unverified":
        reasons.append(
            f"pin_unverified: exact package version is not pinned/verified for '{name}'; "
            "record package==version in registry.py before a matched run"
        )
    if not package_installed:
        probe = f"import '{import_name}'" if import_name else "builtin probe"
        reasons.append(
            f"package_not_installed: {probe} failed for package "
            f"{package or 'built-in'} (not installed in this environment)"
        )
    if missing_env:
        reasons.append(
            "missing_env: required environment variables not set: " + ", ".join(missing_env)
        )

    available = bool(
        package_installed
        and not missing_env
        and adapter_status == "implemented"
        and pin_status != "unverified"
    )
    blocked_reason = None if available else "; ".join(reasons)
    return {
        "label": spec.get("label"),
        "package": package,
        "package_version": package_version,
        "package_installed": bool(package_installed),
        "import_probe": import_name,
        "pin": spec.get("pin"),
        "pin_status": pin_status,
        "pin_verified": bool(pin_verified),
        "adapter_status": adapter_status,
        "adapter_verified": bool(adapter_verified),
        "verified": verified,
        "available": available,
        "status": STATUS_AVAILABLE if available else STATUS_BLOCKED,
        "blocked_reason": blocked_reason,
        "install_command": spec.get("install_command"),
        "required_env": list(spec.get("required_env") or []),
        "env_alternatives": dict(spec.get("env_alternatives") or {}),
        "deployment": spec.get("deployment"),
        "infrastructure": spec.get("infrastructure"),
        "fairness_track": spec.get("fairness_track"),
        "native_engine": bool(spec.get("native_engine")),
        "controlled_records": bool(spec.get("controlled_records")),
        "config_variant": spec.get("config_variant"),
        "expected_index_delay_s": spec.get("expected_index_delay_s"),
        "expected_index_delay": spec.get("expected_index_delay_s"),
        "index_delay_env": spec.get("index_delay_env"),
        "requires_credentials": bool(spec.get("requires_credentials")),
        "notes": spec.get("notes"),
    }


def engine_availability() -> dict[str, dict[str, Any]]:
    """Return honest, machine-readable availability for every registered engine.

    Availability requires the import probe and required environment variables
    to be present and an implemented, verified adapter/pin. Blocked entries
    include an exact reason, install command, required env, pin status and
    reproduction instructions; no optional SDK is imported.
    """
    return {name: _availability_for(name, spec) for name, spec in ENGINE_SPECS.items()}


def comparison_protocol() -> dict[str, Any]:
    """Return fairness tracks, workload protocol, pins and honest statuses."""
    return {
        "schema_version": 1,
        "claims": {
            "real_competitor_scores_claimed_locally": False,
            "blocked_engines_never_substituted": True,
        },
        "engine_pins": dict(ENGINE_PINS),
        "package_pins": dict(PACKAGE_PINS),
        "tracks": FAIRNESS_TRACKS,
        "workload": WORKLOAD_PROTOCOL,
        "availability": engine_availability(),
    }


def unavailable_error(engine: str, *, reason: str | None = None) -> EngineUnavailableError:
    """Build an explicit error with pin/install/env/reproduction instructions."""
    if engine not in ENGINE_SPECS:
        raise KeyError(f"Unknown engine '{engine}' in registry")
    spec = ENGINE_SPECS[engine]
    availability = _availability_for(engine, spec)
    reason_text = reason or availability.get("blocked_reason") or "engine unavailable"
    pin = spec.get("pin")
    if pin:
        pin_text = str(pin)
    else:
        pin_text = (
            f"unverified/unpinned (pin_status={spec.get('pin_status')}; exact "
            "package==version must be recorded before a matched run; no version guessed)"
        )
    install = spec.get("install_command") or "no install required (built-in local baseline)"
    required_env = list(spec.get("required_env") or [])
    env_text = ", ".join(required_env) if required_env else "none"
    reproduction = str(
        spec.get("reproduction") or "python -m bench.eval.engines status"
    )
    message = (
        f"Engine '{engine}' is BLOCKED and cannot be executed: {reason_text}\n"
        f"Package: {spec.get('package') or 'built-in'} | Pin: {pin_text}\n"
        f"Install: {install}\n"
        f"Required env: {env_text}\n"
        f"Deployment/infrastructure: {spec.get('deployment')} | {spec.get('infrastructure')}\n"
        "Reproduce readiness: python -m bench.eval.engines status\n"
        f"Reproduction instructions: {reproduction}\n"
        "No mock memories, synthetic scores, or substituted competitor results are returned."
    )
    return EngineUnavailableError(
        engine,
        message,
        reason=reason_text,
        pin=pin,
        install_command=spec.get("install_command"),
        required_env=required_env,
        reproduction=reproduction,
    )


def assert_pinned_version(engine: str) -> str | None:
    """Reject a locally installed package version that violates an exact pin.

    Missing distribution metadata is allowed for mocked imports/editable local
    checkouts; a *present but mismatched* version raises an explicit error with
    the pinned install command.
    """
    spec = ENGINE_SPECS[engine]
    pin = spec.get("pin")
    if not pin or "==" not in str(pin):
        return _distribution_version(spec.get("package"))
    package, expected = str(pin).split("==", 1)
    installed = _distribution_version(package)
    if installed is not None and installed != expected:
        raise unavailable_error(
            engine,
            reason=(
                f"installed version {package}=={installed} does not match pinned "
                f"version {pin}; recreate the isolated environment with the pinned install"
            ),
        )
    return installed

"""Provenance and reproducibility metadata for benchmark/evaluation artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a dataset/artifact without loading it all in RAM."""
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _git_info(root: Optional[Path] = None) -> dict[str, Any]:
    repo = root or Path(__file__).resolve().parents[2]
    commit = os.environ.get("GITHUB_SHA")
    branch = os.environ.get("GITHUB_REF_NAME")
    dirty: Optional[bool] = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            commit = commit or proc.stdout.strip()
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip() and proc.stdout.strip() != "HEAD":
            branch = branch or proc.stdout.strip()
        proc = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            dirty = bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": commit, "branch": branch, "dirty": dirty}


def _comparison_lock() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    lock = root / "bench" / "comparison-lock.json"
    if not lock.is_file():
        return {}
    try:
        parsed = json.loads(lock.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def _dependency_versions() -> dict[str, Optional[str]]:
    packages = (
        "hippocampai",
        "sentence-transformers",
        "transformers",
        "torch",
        "numpy",
        "qdrant-client",
        "rank-bm25",
        "regex",
        "nltk",
        "pyarrow",
        "mteb",
        "beir",
        "openai",
        "anthropic",
        "groq",
        "zstandard",
        "uv",
    )
    versions: dict[str, Optional[str]] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _memory_bytes() -> Optional[int]:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def _cpu_model() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


_ENV_KEYS = (
    "TORCH_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "EMBED_MODEL",
    "BENCH_MODEL_PATH",
    "BENCH_MODEL_REV",
    "RERANKER_MODEL",
    "LLM_PROVIDER",
    "RETRIEVAL_PROFILE",
    "ENABLE_RERANKING",
    "BM25_BACKEND",
    "CACHE_BACKEND",
    "COLLECTION_FACTS",
    "COLLECTION_PREFS",
    "ANSWER_TOKENIZER_MODEL",
    "RETRIEVAL_EXCERPT_MAX_CHARS",
    "RETRIEVAL_FACTS_WEIGHT",
    "RETRIEVAL_PREFS_WEIGHT",
    "SPAN_INDEX_SYNC_MODE",
    "SPAN_INDEX_SYNC_QUEUE_SIZE",
    "SPAN_INDEX_SYNC_MAX_BATCHES",
    "SPAN_INDEX_SYNC_STEP_BUDGET_MS",
    "SPAN_INDEX_SYNC_WAIT_TIMEOUT_MS",
    "SPAN_INDEX_REBUILD_PAGE_SIZE",
    "SPAN_INDEX_EMBED_BATCH_SPANS",
    "SPAN_INDEX_EMBED_BATCH_CHARS",
    "SPAN_INDEX_COORDINATION_BACKEND",
    "EMBED_MAX_SEQ_LENGTH",
    "EMBED_BATCH_SIZE",
    "RETRIEVAL_SEARCH_WORKERS",
    "TOP_K_QDRANT",
    "TOP_K_FINAL",
    "RERANK_MAX_CANDIDATES",
    "RERANK_BALANCED_MAX_CANDIDATES",
    "RERANK_DEVICE",
    "RERANK_DEADLINE_MS",
    "RERANK_MAX_PAIR_TOKENS",
    "RERANK_MAX_QUERY_CHARS",
    "RERANK_BATCH_SIZE",
    "RERANK_CONCURRENCY",
    "RERANK_GATING",
    "RERANK_PRE_CONFIDENCE_THRESHOLD",
    "RETRIEVAL_MAX_PER_SESSION",
    "RETRIEVAL_MAX_PER_TYPE",
    "WEIGHT_SIM",
    "WEIGHT_RERANK",
    "WEIGHT_RECENCY",
    "WEIGHT_IMPORTANCE",
    "ENABLE_TELEMETRY",
    "ENABLE_SPAN_VECTORS",
    "SPAN_VECTOR_BACKEND",
    "SPAN_VECTOR_COLLECTION",
    "SPAN_VECTOR_MODEL_ID",
    "SPAN_VECTOR_MIN_SPAN_CHARS",
    "QUERY_MAX_CHARS",
    "QUERY_MAX_TOKENS",
    "MULTI_HOP_MAX_SUBQUERIES",
    "MULTI_HOP_ENTITY_HOP",
    "EVIDENCE_DIVERSITY_THRESHOLD",
    "MAX_MEMORY_TEXT_CHARS",
)


def environment_info() -> dict[str, Optional[str]]:
    """Capture non-secret execution environment knobs that affect benchmark results."""
    return {key: os.environ.get(key) for key in _ENV_KEYS}


def engine_settings(engine: Any) -> dict[str, Any]:
    """Capture allowlisted engine config values (never credentials) for fair comparisons."""
    if engine is None:
        return {}
    config = getattr(engine, "config", None)
    if config is None:
        return {}
    keys = (
        "embed_model",
        "embed_batch_size",
        "embed_quantized",
        "reranker_model",
        "enable_reranking",
        "retrieval_profile",
        "top_k_qdrant",
        "top_k_final",
        "rerank_max_candidates",
        "rerank_balanced_max_candidates",
        "rerank_device",
        "rerank_deadline_ms",
        "rerank_gating",
        "rerank_pre_confidence_threshold",
        "rerank_exact_bypass",
        "rerank_max_pair_tokens",
        "rerank_max_query_chars",
        "rerank_batch_size",
        "rerank_concurrency",
        "retrieval_search_workers",
        "retrieval_excerpt_max_chars",
        "retrieval_facts_weight",
        "retrieval_prefs_weight",
        "span_index_sync_mode",
        "span_index_sync_queue_size",
        "span_index_sync_max_batches",
        "span_index_sync_step_budget_ms",
        "span_index_sync_wait_timeout_ms",
        "span_index_rebuild_page_size",
        "span_index_embed_batch_spans",
        "span_index_embed_batch_chars",
        "span_index_coordination_backend",
        "enable_span_vectors",
        "span_vector_backend",
        "span_vector_model_id",
        "span_vector_collection",
        "span_vector_min_span_chars",
        "query_max_chars",
        "query_max_tokens",
        "multi_hop_max_subqueries",
        "multi_hop_entity_hop",
        "evidence_diversity_threshold",
        "max_memory_text_chars",
        "weight_sim",
        "weight_rerank",
        "weight_recency",
        "weight_importance",
        "qdrant_url",
        "collection_facts",
        "collection_prefs",
        "collection_sessions",
        "bm25_backend",
        "enable_graph_retrieval",
        "enable_mutation_coordination",
        "cache_backend",
        "db_type",
        "llm_provider",
        "enable_telemetry",
    )
    output: dict[str, Any] = {}
    for key in keys:
        value = getattr(config, key, None)
        if value is not None:
            output[key] = value
    return _json_safe(output)


def hardware_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": _memory_bytes(),
    }


def ranking_protocol_details(
    *,
    requested_k: int,
    cutoffs: Sequence[int],
    configured_k: Optional[int] = None,
    protocol: str = "shared_depth",
) -> dict[str, Any]:
    """Describe how retrieval depth relates to reported metric cutoffs.

    The current harness issues one retrieval request at ``requested_k`` (the
    largest required cutoff) and computes lower-cutoff metrics by slicing that
    same ranking. This is a *shared-depth* ranking protocol: lower-cutoff
    metrics are prefixes of one ranked list, not independent lower-k retrieval
    requests. Labelling it explicitly prevents k-specific metrics from being
    mistaken for actual retrieval at each requested k.
    """
    normalized_cutoffs = [int(cut) for cut in cutoffs]
    details: dict[str, Any] = {
        "protocol": protocol,
        "requested_k": int(requested_k),
        "cutoffs": normalized_cutoffs,
        "independent_k_requests": False,
    }
    if configured_k is not None:
        details["configured_k"] = int(configured_k)
    if protocol == "shared_depth":
        details["note"] = (
            "Single retrieval request at requested_k="
            f"{int(requested_k)}; metrics at cutoffs {normalized_cutoffs} are "
            "prefix slices of that shared ranking, not independent k-specific "
            "retrieval requests."
        )
    return details


def apply_ranking_protocol(
    provenance: dict[str, Any],
    *,
    requested_k: int,
    cutoffs: Sequence[int],
    configured_k: Optional[int] = None,
    protocol: str = "shared_depth",
) -> dict[str, Any]:
    """Attach explicit ranking-protocol labels to a provenance mapping."""
    details = ranking_protocol_details(
        requested_k=requested_k,
        cutoffs=cutoffs,
        configured_k=configured_k,
        protocol=protocol,
    )
    provenance["ranking_protocol"] = protocol
    provenance["ranking_protocol_details"] = details
    provenance["requested_k"] = details["requested_k"]
    provenance["cutoffs"] = list(details["cutoffs"])
    return provenance


def collect_provenance(
    *,
    dataset: Any,
    config: Any,
    engine: Any,
    seed: int = 0,
    warmup_policy: Optional[str] = None,
    timeout_policy: Optional[str] = None,
    engine_name: Optional[str] = None,
    sample_size: int = 0,
    failed_query_count: int = 0,
    failed_sample_count: int = 0,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Collect machine-readable provenance required for every benchmark result."""
    dataset_path: Optional[Path] = None
    if dataset is not None and getattr(dataset, "path", None):
        candidate = Path(str(dataset.path)).expanduser()
        if candidate.exists() and candidate.is_file():
            dataset_path = candidate
    dataset_meta: dict[str, Any] = {
        "name": getattr(dataset, "name", type(dataset).__name__ if dataset else None),
        "class": type(dataset).__name__ if dataset is not None else None,
        "path": str(dataset_path) if dataset_path else None,
        "sha256": None,
        "size_bytes": None,
        "source": getattr(dataset, "source", None),
        "source_url": getattr(dataset, "source_url", None),
        "source_filter": getattr(dataset, "source_filter", None),
        "license": getattr(dataset, "license", None),
        "license_url": getattr(dataset, "license_url", None),
        "official_protocol": getattr(dataset, "official_protocol", None),
    }
    if dataset_path is not None:
        dataset_meta["sha256"] = sha256_file(dataset_path)
        dataset_meta["size_bytes"] = dataset_path.stat().st_size

    config_dict = {}
    if config is not None:
        if hasattr(config, "__dataclass_fields__"):
            from dataclasses import asdict

            config_dict = asdict(config)
        elif hasattr(config, "model_dump"):
            config_dict = config.model_dump(mode="json")
        elif isinstance(config, dict):
            config_dict = dict(config)
        else:
            config_dict = {"value": config}

    engine_info: dict[str, Any] = {
        "name": engine_name
        or getattr(engine, "engine_name", None)
        or config_dict.get("engine")
        or (type(engine).__name__ if engine is not None else None),
        "class": type(engine).__name__ if engine is not None else None,
        "module": type(engine).__module__ if engine is not None else None,
        "package": getattr(engine, "package_name", None)
        or getattr(type(engine), "package_name", None)
        if engine is not None
        else None,
        "package_version": getattr(engine, "package_version", None) if engine is not None else None,
        "metadata": getattr(engine, "engine_metadata", None) if engine is not None else None,
    }

    payload = {
        "schema_version": 2,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "hardware": hardware_info(),
        "environment": environment_info(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "command": " ".join(sys.argv),
        "dependencies": _dependency_versions(),
        "models": {
            "embedding": os.environ.get("EMBED_MODEL")
            or os.environ.get("BENCH_MODEL_PATH")
            or "BAAI/bge-small-en-v1.5",
            "embedding_revision": os.environ.get("BENCH_MODEL_REV"),
            "reranker": os.environ.get("RERANKER_MODEL"),
            "llm_provider": os.environ.get("LLM_PROVIDER"),
        },
        "dataset": dataset_meta,
        "seed": int(seed),
        "config": _json_safe(config_dict),
        "warmup_policy": warmup_policy or "explicit warmup queries excluded where supported",
        "timeout_policy": timeout_policy
        or "per-query timeout enforced by client/provider configuration",
        "failed_query_count": int(failed_query_count),
        "failed_sample_count": int(failed_sample_count),
        "sample_size": int(sample_size),
        "comparison_lock": _comparison_lock(),
        "engine": engine_info,
        "engine_settings": engine_settings(engine),
    }
    if extra:
        payload.update(_json_safe(extra))
    return _json_safe(payload)

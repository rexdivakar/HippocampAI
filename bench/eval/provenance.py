"""Provenance and reproducibility metadata for benchmark/evaluation artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

EVALUATION_CLASSES = (
    "synthetic_smoke_test",
    "smoke_test",
    "diagnostic_ablation",
    "full_certification",
)
DEFAULT_TOKEN_BUDGETS = (512, 1024, 2048, 4096, 8192)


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


def _normalized_hash_value(value: Any) -> Any:
    """Canonicalize JSON-like values for a deterministic config hash."""
    if isinstance(value, Mapping):
        return {
            str(key): _normalized_hash_value(child)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalized_hash_value(child) for child in value]
    if isinstance(value, set):
        normalized = [_normalized_hash_value(child) for child in value]
        return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        # Normalize integral floats so 5 and 5.0 hash identically.
        if value.is_integer():
            return int(value)
        return value
    return str(value)


def compute_config_sha256(
    config: Any,
    engine_settings: Any = None,
    environment: Any = None,
) -> str:
    """Return a stable SHA-256 over config + engine settings + relevant env.

    The payload is canonicalized (sorted keys, tuples/sets normalized, paths
    stringified) before hashing so equivalent configs hash identically across
    processes and platforms.
    """
    payload = {
        "config": _normalized_hash_value(config or {}),
        "engine_settings": _normalized_hash_value(engine_settings or {}),
        "environment": _normalized_hash_value(environment or {}),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_token_budgets(value: Any) -> Optional[tuple[int, ...]]:
    if value is None:
        return DEFAULT_TOKEN_BUDGETS
    if not isinstance(value, (list, tuple, set)):
        return None
    budgets: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        if isinstance(item, float) and (not math.isfinite(item) or not item.is_integer()):
            return None
        count = int(item)
        if count <= 0:
            return None
        budgets.append(count)
    return tuple(sorted(set(budgets)))


def derive_evaluation_class(
    dataset_name: Optional[str],
    config: Any,
    *,
    explicit: Optional[str] = None,
) -> str:
    """Resolve the evaluation class, rejecting unknown explicit values.

    Rules (explicit CLI/config value always wins when valid):
    - synthetic dataset or ``synthetic`` label -> ``synthetic_smoke_test``
    - diagnostic/ablation label, configured query timeout, or non-default
      token budgets -> ``diagnostic_ablation``
    - subset limits (max samples/questions/queries), preliminary/unspecified
      labels, or non-certification labels -> ``smoke_test``
    - otherwise -> ``full_certification``
    """
    if hasattr(config, "__dataclass_fields__"):
        from dataclasses import asdict

        config_dict: dict[str, Any] = asdict(config)
    elif hasattr(config, "model_dump"):
        config_dict = dict(config.model_dump(mode="json"))
    elif isinstance(config, Mapping):
        config_dict = dict(config)
    else:
        config_dict = {}

    supplied = explicit
    if supplied is None:
        supplied = config_dict.get("evaluation_class")
    if supplied is not None:
        value = str(supplied).strip()
        if value not in EVALUATION_CLASSES:
            raise ValueError(
                f"Invalid evaluation_class '{supplied}'. "
                f"Allowed values: {', '.join(EVALUATION_CLASSES)}"
            )
        return value

    dataset_value = str(dataset_name or "").strip().lower()
    label = str(config_dict.get("result_label") or "unspecified").strip().lower()
    if dataset_value == "synthetic" or label == "synthetic":
        return "synthetic_smoke_test"

    if "diagnostic" in label or "ablation" in label:
        return "diagnostic_ablation"
    query_timeout = config_dict.get("query_timeout_sec")
    if query_timeout is None:
        query_timeout = config_dict.get("query_timeout")
    if query_timeout is not None:
        return "diagnostic_ablation"
    budgets = _normalize_token_budgets(config_dict.get("token_budgets"))
    if budgets is None or budgets != tuple(sorted(set(DEFAULT_TOKEN_BUDGETS))):
        return "diagnostic_ablation"

    subset = any(
        config_dict.get(key) is not None
        for key in (
            "max_samples",
            "max_questions_per_sample",
            "max_questions",
            "max_queries",
        )
    )
    if subset or label in {"preliminary", "unspecified"}:
        return "smoke_test"
    if label in {"official", "adapted"}:
        return "full_certification"
    return "smoke_test"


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
    "EMBED_MODEL_REV",
    "EMBED_DEVICE",
    "BENCH_MODEL_PATH",
    "BENCH_MODEL_REV",
    "RERANKER_MODEL",
    "RERANKER_MODEL_REV",
    "RERANKER_REV",
    "LLM_PROVIDER",
    "ANSWER_MODEL",
    "ANSWER_TOKENIZER_MODEL",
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
    "ADAPTIVE_RERANK_ESCALATION",
    "RERANK_ESCALATION_CANDIDATES",
    "RERANK_ESCALATION_MAX_CANDIDATES",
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
        "embed_device",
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
    evaluation_class: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Collect machine-readable provenance required for every benchmark result."""
    lock = _comparison_lock()
    dataset_name = getattr(dataset, "name", type(dataset).__name__ if dataset else None)
    dataset_metadata = getattr(dataset, "metadata", None)
    if not isinstance(dataset_metadata, dict):
        dataset_metadata = {}
    dataset_path: Optional[Path] = None
    if dataset is not None and getattr(dataset, "path", None):
        candidate = Path(str(dataset.path)).expanduser()
        if candidate.exists() and candidate.is_file():
            dataset_path = candidate
    raw_version = (
        getattr(dataset, "version", None)
        or dataset_metadata.get("version")
        or dataset_metadata.get("dataset_version")
    )
    raw_revision = (
        getattr(dataset, "revision", None)
        or dataset_metadata.get("revision")
        or dataset_metadata.get("dataset_revision")
    )
    version_source = "dataset_metadata" if raw_version else None
    revision_source = "dataset_metadata" if raw_revision else None
    lock_key = str(dataset_name).strip().lower() if dataset_name else None
    if raw_revision is None and lock_key:
        for candidate_key in (lock_key, f"dataset_{lock_key}"):
            lock_value = lock.get(candidate_key)
            if isinstance(lock_value, str) and lock_value.strip():
                raw_revision = lock_value.strip()
                revision_source = "comparison_lock"
                break
    dataset_meta: dict[str, Any] = {
        "name": dataset_name,
        "class": type(dataset).__name__ if dataset is not None else None,
        "path": str(dataset_path) if dataset_path else None,
        "sha256": None,
        "size_bytes": None,
        "version": _json_safe(raw_version),
        "revision": _json_safe(raw_revision),
        "version_source": version_source,
        "revision_source": revision_source,
        "metadata": _json_safe(dataset_metadata),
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

    config_dict: dict[str, Any] = {}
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
    resolved_evaluation_class = derive_evaluation_class(
        str(dataset_name) if dataset_name is not None else None,
        config_dict,
        explicit=evaluation_class,
    )
    # Record the resolved class in the config so downstream gates can recompute
    # config_sha256 from the provenance alone.
    config_dict["evaluation_class"] = resolved_evaluation_class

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

    env_values = environment_info()
    settings_values = engine_settings(engine)
    config_sha256 = compute_config_sha256(config_dict, settings_values, env_values)
    embedding_revision = os.environ.get("BENCH_MODEL_REV") or os.environ.get("EMBED_MODEL_REV")
    embedding_revision_source = "environment" if embedding_revision else None
    if not embedding_revision:
        lock_embedding = lock.get("embedding")
        if isinstance(lock_embedding, str) and lock_embedding.strip():
            embedding_revision = lock_embedding.strip()
            embedding_revision_source = "comparison_lock"

    payload = {
        "schema_version": 2,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "hardware": hardware_info(),
        "environment": env_values,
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
            "embedding_revision": embedding_revision,
            "embedding_revision_source": embedding_revision_source,
            "reranker": os.environ.get("RERANKER_MODEL"),
            "reranker_revision": os.environ.get("RERANKER_MODEL_REV")
            or os.environ.get("RERANKER_REV"),
            "llm_provider": os.environ.get("LLM_PROVIDER"),
        },
        "dataset": dataset_meta,
        "seed": int(seed),
        "config": _json_safe(config_dict),
        "config_sha256": config_sha256,
        "evaluation_class": resolved_evaluation_class,
        "warmup_policy": warmup_policy or "explicit warmup queries excluded where supported",
        "timeout_policy": timeout_policy
        or "per-query timeout enforced by client/provider configuration",
        "failed_query_count": int(failed_query_count),
        "failed_sample_count": int(failed_sample_count),
        "sample_size": int(sample_size),
        "comparison_lock": lock,
        "engine": engine_info,
        "engine_settings": settings_values,
    }
    if extra:
        payload.update(_json_safe(extra))
    return _json_safe(payload)

"""Reproducible public SDK/REST retrieval benchmark (Phase F).

Measures public ``MemoryClient`` and REST endpoints (not private retriever
shortcuts) with stable evidence identifiers mapped from returned memory IDs,
cold/warm runs, reranker/embedding/Qdrant instrumentation, stage timings and
resource metrics. Outputs JSON + Markdown artifacts for before/after runs.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import resource
import sys
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

K = 5


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def summarize(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    return {
        "count": len(latencies_ms),
        "min_ms": min(latencies_ms),
        "p50_ms": percentile(latencies_ms, 0.5),
        "p95_ms": percentile(latencies_ms, 0.95),
        "p99_ms": percentile(latencies_ms, 0.99),
        "mean_ms": sum(latencies_ms) / len(latencies_ms),
        "max_ms": max(latencies_ms),
    }


def rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def evidence_score(gold: set[str], ranked: list[Optional[str]]) -> dict[str, float]:
    ranked = ranked[:K]
    matched = [item for item in ranked if item is not None]
    relevant = [item for item in matched if item in gold]
    hit = float(bool(relevant))
    recall = len(set(relevant)) / max(1, len(gold))
    rank = next((index for index, item in enumerate(ranked, 1) if item in gold), 0)
    mrr = 1.0 / rank if rank else 0.0
    dcg = 0.0
    seen_gold: set[str] = set()
    for index, item in enumerate(ranked, 1):
        if item in gold and item not in seen_gold:
            seen_gold.add(item)
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, min(len(gold), K) + 1))
    ndcg = dcg / ideal if ideal else 0.0
    return {"hit_at_5": hit, "recall_at_5": recall, "mrr_at_5": mrr, "ndcg_at_5": ndcg}


class Counters:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.embedding_calls = 0
        self.embedding_texts = 0
        self.embedding_ms = 0.0
        self.reranker_calls = 0
        self.reranker_pairs = 0
        self.reranker_ms = 0.0
        self.llm_calls = 0
        self.qdrant_requests: dict[str, int] = defaultdict(int)
        self.qdrant_ms: dict[str, float] = defaultdict(float)
        self.stage_ms: dict[str, list[float]] = defaultdict(list)

    def snapshot(self) -> dict[str, Any]:
        return {
            "embedding_calls": self.embedding_calls,
            "embedding_texts": self.embedding_texts,
            "embedding_ms": round(self.embedding_ms, 3),
            "reranker_calls": self.reranker_calls,
            "reranker_pairs": self.reranker_pairs,
            "reranker_ms": round(self.reranker_ms, 3),
            "llm_calls": self.llm_calls,
            "qdrant_requests": dict(self.qdrant_requests),
            "qdrant_total_requests": sum(self.qdrant_requests.values()),
            "qdrant_request_ms": round(sum(self.qdrant_ms.values()), 3),
        }


class InstrumentedEmbedder:
    def __init__(self, inner: Any, counters: Counters) -> None:
        self._inner = inner
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def encode_single(self, text: str) -> Any:
        self._counters.embedding_calls += 1
        self._counters.embedding_texts += 1
        started = time.perf_counter()
        try:
            return self._inner.encode_single(text)
        finally:
            self._counters.embedding_ms += (time.perf_counter() - started) * 1000

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        self._counters.embedding_calls += 1
        self._counters.embedding_texts += len(texts)
        started = time.perf_counter()
        try:
            return self._inner.encode(texts, **kwargs)
        finally:
            self._counters.embedding_ms += (time.perf_counter() - started) * 1000


class InstrumentedReranker:
    def __init__(self, inner: Any, counters: Counters) -> None:
        self._inner = inner
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _call(
        self,
        method: Callable[..., Any],
        query: str,
        candidates: list[Any],
        top_k: int,
        **kwargs: Any,
    ) -> Any:
        self._counters.reranker_calls += 1
        self._counters.reranker_pairs += len(candidates)
        started = time.perf_counter()
        try:
            return method(query, candidates, top_k=top_k, **kwargs)
        finally:
            self._counters.reranker_ms += (time.perf_counter() - started) * 1000

    def rerank(self, query: str, candidates: list[Any], top_k: int = 20, **kwargs: Any) -> Any:
        inner_method = self._inner.rerank
        accepted = _accepts_kwargs(inner_method)
        return self._call(inner_method, query, candidates, top_k, **(kwargs if accepted else {}))

    def rerank_with_budget(
        self, query: str, candidates: list[Any], top_k: int = 20, **kwargs: Any
    ) -> Any:
        inner_method = getattr(self._inner, "rerank_with_budget", None)
        if callable(inner_method):
            return self._call(inner_method, query, candidates, top_k, **kwargs)
        return self._call(
            self._inner.rerank,
            query,
            candidates,
            top_k,
            **(kwargs if _accepts_kwargs(self._inner.rerank) else {}),
        )


def _accepts_kwargs(method: Any) -> bool:
    import inspect

    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


class InstrumentedQdrant:
    def __init__(self, inner: Any, counters: Counters) -> None:
        self._inner = inner
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __getattribute__(self, name: str) -> Any:
        if name in {"_inner", "_counters", "__class__", "__dict__"}:
            return object.__getattribute__(self, name)
        try:
            attr = getattr(object.__getattribute__(self, "_inner"), name)
        except AttributeError:
            return object.__getattribute__(self, name)
        if callable(attr) and name in {
            "search",
            "get_many",
            "scroll",
            "scroll_all",
            "get",
            "upsert",
            "bulk_upsert",
            "update",
            "delete",
            "search_batch",
        }:
            counters = object.__getattribute__(self, "_counters")

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                counters.qdrant_requests[name] += 1
                started = time.perf_counter()
                try:
                    return attr(*args, **kwargs)
                finally:
                    counters.qdrant_ms[name] += (time.perf_counter() - started) * 1000

            return wrapped
        return attr


class StageCollector:
    def __init__(self, counters: Counters) -> None:
        self.counters = counters
        self._original: Any = None

    def __enter__(self) -> "StageCollector":
        import hippocampai.retrieval.retriever as retriever_module

        self._original = retriever_module._observe_retrieval_stage

        def observe(stage: str, started_at: float) -> None:
            self.counters.stage_ms[stage].append(max(0.0, time.perf_counter() - started_at) * 1000)

        retriever_module._observe_retrieval_stage = observe
        return self

    def __exit__(self, *args: Any) -> None:
        import hippocampai.retrieval.retriever as retriever_module

        retriever_module._observe_retrieval_stage = self._original


def _set_config_field(config: Any, name: str, value: Any) -> None:
    fields = getattr(type(config), "model_fields", None)
    if isinstance(fields, dict) and name not in fields:
        return
    try:
        setattr(config, name, value)
    except Exception:  # noqa: BLE001
        pass


def _instrument_sdk(client: Any, counters: Counters) -> None:
    embedder = InstrumentedEmbedder(client.embedder, counters)
    reranker = InstrumentedReranker(client.reranker, counters)
    qdrant = InstrumentedQdrant(client.qdrant, counters)
    client.embedder = embedder
    client.retriever.embedder = embedder
    client.reranker = reranker
    client.retriever.reranker = reranker
    client.qdrant = qdrant
    client.retriever.qdrant = qdrant
    if getattr(client, "deduplicator", None) is not None:
        client.deduplicator.embedder = embedder
        client.deduplicator.qdrant = qdrant
        client.deduplicator.reranker = reranker


def build_sdk_client(
    *,
    output_dir: Path,
    token: str,
    qdrant_url: str,
    qdrant_api_key: str,
    embed_model: str,
    reranker_model: str,
    profile: str = "balanced",
) -> tuple[Any, Counters, dict[str, Any]]:
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    config = Config()
    config.qdrant_url = qdrant_url
    config.qdrant_api_key = qdrant_api_key
    config.collection_facts = f"perf_{token}_facts"
    config.collection_prefs = f"perf_{token}_prefs"
    _set_config_field(config, "collection_sessions", f"perf_{token}_sessions")
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_model = embed_model
    config.reranker_model = reranker_model
    config.sqlite_path = str(output_dir / "state" / f"perf_{token}.sqlite")
    _set_config_field(config, "lexical_db_path", str(output_dir / "state" / f"lex_{token}.db"))
    _set_config_field(
        config, "graph_persistence_path", str(output_dir / "state" / f"graph_{token}.json")
    )
    _set_config_field(config, "enable_scheduler", False)
    _set_config_field(config, "enable_background_tasks", False)
    _set_config_field(config, "retrieval_profile", profile)
    _set_config_field(config, "enable_graph_retrieval", True)
    _set_config_field(config, "rerank_preload", True)
    started = time.perf_counter()
    client = MemoryClient(config=config)
    init_ms = (time.perf_counter() - started) * 1000
    if getattr(client, "llm", None) is not None:
        raise RuntimeError("Benchmark requires LLM_PROVIDER=none")
    counters = Counters()
    _instrument_sdk(client, counters)
    setattr(client, "_bench_counters", counters)
    return (
        client,
        counters,
        {
            "config": config,
            "client_init_ms": init_ms,
            "lexical_persistent": getattr(client.retriever, "_lexical_store", None) is not None,
        },
    )


def cleanup_sdk_client(client: Any, config: Any) -> None:
    try:
        close_lexical = getattr(client.retriever, "close_lexical_store", None)
        if callable(close_lexical):
            close_lexical()
    except Exception:  # noqa: BLE001
        pass
    names = {
        config.collection_facts,
        config.collection_prefs,
        getattr(config, "collection_sessions", ""),
        getattr(client.qdrant, "collection_locks", ""),
    }
    for name in names:
        if not name:
            continue
        try:
            client.qdrant.delete_collection(name)
        except Exception:  # noqa: BLE001
            pass


def _ingest_sdk(
    client: Any, counters: Counters, rows: list[tuple[str, str]], user_id: str
) -> tuple[dict[str, Any], dict[str, str]]:
    counters.reset()
    id_map: dict[str, str] = {}
    latencies: list[float] = []
    cpu_start = time.process_time()
    rss_before = rss_mb()
    failed = 0
    for doc_id, text in rows:
        started = time.perf_counter()
        try:
            memory = client.remember(text, user_id=user_id, session_id=doc_id)
            id_map[str(memory.id)] = doc_id
        except Exception:  # noqa: BLE001
            failed += 1
        latencies.append((time.perf_counter() - started) * 1000)
    total = sum(latencies) / 1000.0
    return (
        {
            "records": len(rows),
            "failed": failed,
            "ops_per_sec": len(rows) / total if total else 0.0,
            "latency": summarize(latencies),
            "cpu_ms": round((time.process_time() - cpu_start) * 1000, 3),
            "rss_peak_mb": round(rss_mb(), 2),
            "rss_growth_mb": round(max(0.0, rss_mb() - rss_before), 2),
            "counters": counters.snapshot(),
        },
        id_map,
    )


def _ingest_sdk_batched(
    client: Any,
    rows: list[tuple[str, str]],
    user_id: str,
    *,
    batch_size: int = 512,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Measure the public SDK batch API (MemoryClient.add_memories)."""
    counters = getattr(client, "_bench_counters", None)
    # Recover the instrumented counters through the wrapped embedder if needed.
    if counters is None:
        inner = getattr(client.embedder, "_inner", None)
        counters = getattr(inner, "_bench_counters", None)
    if counters is None:
        from bench.perf_benchmark import Counters  # type: ignore[no-redef]

        counters = Counters()
    counters.reset()
    id_map: dict[str, str] = {}
    batch_latencies: list[float] = []
    failed = 0
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    rss_before = rss_mb()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        payload = [
            {
                "text": text,
                "user_id": user_id,
                "session_id": doc_id,
                "type": "fact",
            }
            for doc_id, text in chunk
        ]
        batch_started = time.perf_counter()
        try:
            created = client.add_memories(payload, user_id=user_id)
            for (doc_id, _text), memory in zip(chunk, created):
                id_map[str(memory.id)] = doc_id
        except Exception:  # noqa: BLE001
            failed += len(chunk)
        batch_latencies.append((time.perf_counter() - batch_started) * 1000)
    wall = time.perf_counter() - wall_start
    total = sum(batch_latencies) / 1000.0
    return (
        {
            "records": len(rows),
            "failed": failed,
            "mode": "sdk_add_memories_batch",
            "batch_size": batch_size,
            "batches": len(batch_latencies),
            "ops_per_sec": len(rows) / wall if wall else 0.0,
            "batch_ops_per_sec": len(rows) / total if total else 0.0,
            "latency": summarize(batch_latencies),
            "cpu_ms": round((time.process_time() - cpu_start) * 1000, 3),
            "rss_peak_mb": round(rss_mb(), 2),
            "rss_growth_mb": round(max(0.0, rss_mb() - rss_before), 2),
            "counters": counters.snapshot(),
        },
        id_map,
    )


def _sdk_query(client: Any, query: str, user_id: str) -> list[Any]:
    return client.recall(query, user_id=user_id, k=K)


def _row_evidence(item: Any, id_map: dict[str, str]) -> Optional[str]:
    memory = getattr(item, "memory", item)
    memory_id = str(getattr(memory, "id", memory.get("id") if isinstance(memory, dict) else ""))
    session = getattr(memory, "session_id", None)
    if session is None and isinstance(memory, dict):
        session = memory.get("session_id")
    return str(session) if session is not None else id_map.get(memory_id)


def run_query_phase(
    *,
    label: str,
    queries: list[tuple[str, set[str], str]],
    id_map: dict[str, str],
    query_fn: Callable[[str], list[Any]],
    evidence_fn: Callable[[Any], Optional[str]],
    counters: Counters,
    repeats: int = 1,
    clear_cache_fn: Optional[Callable[[], None]] = None,
    clear_cache_between_repeats: bool = False,
    concurrency: int = 1,
) -> dict[str, Any]:
    measurements: list[dict[str, Any]] = []
    for repeat in range(repeats):
        if clear_cache_between_repeats and callable(clear_cache_fn):
            clear_cache_fn()
        counters.reset()
        latencies: list[float] = []
        scores: list[dict[str, float]] = []
        categories: dict[str, list[dict[str, float]]] = defaultdict(list)
        errors = 0

        def _run_one(item: tuple[str, set[str], str]) -> tuple[float, dict[str, float], str]:
            query, gold, category = item
            started = time.perf_counter()
            try:
                results = query_fn(query)
                ranked = [evidence_fn(memory) for memory in results][:K]
                score = evidence_score(set(gold), ranked)
            except Exception:  # noqa: BLE001
                score = evidence_score(set(gold), [])
                return (time.perf_counter() - started) * 1000, score, category, True
            return (time.perf_counter() - started) * 1000, score, category, False

        wall_start = time.perf_counter()
        with StageCollector(counters):
            if concurrency > 1:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    outcomes = list(pool.map(_run_one, queries))
            else:
                outcomes = [_run_one(item) for item in queries]
        wall_seconds = time.perf_counter() - wall_start
        for latency_ms, score, category, errored in outcomes:
            latencies.append(latency_ms)
            scores.append(score)
            categories[category].append(score)
            if errored:
                errors += 1
        snapshot = counters.snapshot()
        stage_summary = {
            stage: {
                "calls": len(values),
                "p50_ms": percentile(values, 0.5),
                "p95_ms": percentile(values, 0.95),
                "mean_ms": sum(values) / len(values),
            }
            for stage, values in counters.stage_ms.items()
        }
        total_seconds = wall_seconds if concurrency > 1 else sum(latencies) / 1000.0
        avg_qdrant = snapshot["qdrant_total_requests"] / max(1, len(queries))
        avg_scroll_all = snapshot["qdrant_requests"].get("scroll_all", 0) / max(1, len(queries))
        measurements.append(
            {
                "repeat": repeat,
                "queries": len(queries),
                "concurrency": concurrency,
                "errors": errors,
                "hit_at_5": sum(item["hit_at_5"] for item in scores) / max(1, len(scores)),
                "recall_at_5": sum(item["recall_at_5"] for item in scores) / max(1, len(scores)),
                "mrr_at_5": sum(item["mrr_at_5"] for item in scores) / max(1, len(scores)),
                "ndcg_at_5": sum(item["ndcg_at_5"] for item in scores) / max(1, len(scores)),
                "by_category": {
                    category: {
                        "queries": len(values),
                        "hit_at_5": sum(item["hit_at_5"] for item in values) / max(1, len(values)),
                        "recall_at_5": sum(item["recall_at_5"] for item in values)
                        / max(1, len(values)),
                        "mrr_at_5": sum(item["mrr_at_5"] for item in values) / max(1, len(values)),
                        "ndcg_at_5": sum(item["ndcg_at_5"] for item in values)
                        / max(1, len(values)),
                    }
                    for category, values in categories.items()
                },
                "latency": summarize(latencies),
                "queries_per_sec": len(queries) / total_seconds if total_seconds else 0.0,
                "counters": snapshot,
                "reranker_calls_per_query": snapshot["reranker_calls"] / max(1, len(queries)),
                "reranker_pairs_per_query": snapshot["reranker_pairs"] / max(1, len(queries)),
                "embedding_calls_per_query": snapshot["embedding_calls"] / max(1, len(queries)),
                "qdrant_calls_per_query": avg_qdrant,
                "full_corpus_scrolls_per_query": avg_scroll_all,
                "stage_latency": stage_summary,
            }
        )
    return {"label": label, "repeats": measurements}


def run_sdk_benchmark(
    args: argparse.Namespace,
    rows: list[tuple[str, str]],
    queries: list[tuple[str, set[str], str]],
    dataset_name: str,
) -> dict[str, Any]:
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    qdrant_url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY", "local-test-key")
    embed_model = _resolve_model(args.embed_model, use_bench_path=True)
    reranker_model = _resolve_model(
        args.reranker_model
        if args.reranker_model != "cross-encoder/ms-marco-MiniLM-L-6-v2"
        else os.environ.get("RERANKER_MODEL", args.reranker_model),
        use_bench_path=False,
    )
    client, counters, meta = build_sdk_client(
        output_dir=output_dir,
        token=token,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        embed_model=embed_model,
        reranker_model=reranker_model,
        profile=args.profile,
    )
    config = meta["config"]
    user_id = f"perf-{token}"
    try:
        if getattr(args, "batch_ingestion", False):
            ingest, id_map = _ingest_sdk_batched(client, rows, user_id)
        else:
            ingest, id_map = _ingest_sdk(client, counters, rows, user_id)
        # Cold first recall (includes initial lexical/BM25 index/model work).
        counters.reset()
        cold_started = time.perf_counter()
        cold_results = _sdk_query(client, queries[0][0], user_id)
        cold_ms = (time.perf_counter() - cold_started) * 1000
        cold_snapshot = counters.snapshot()
        cold_evidence = [_row_evidence(item, id_map) for item in cold_results]
        cold_score = evidence_score(set(queries[0][1]), cold_evidence)
        # Warmup query not part of the measured suite to initialize service/index.
        try:
            _sdk_query(client, "__benchmark_warmup_query__", user_id)
        except Exception:  # noqa: BLE001
            pass
        try:
            inner_reranker = getattr(client.retriever.reranker, "_inner", client.retriever.reranker)
            reset_stats = getattr(inner_reranker, "reset_stats", None)
            if callable(reset_stats):
                reset_stats()
        except Exception:  # noqa: BLE001
            pass

        def _clear_query_caches() -> None:
            try:
                cache = getattr(inner_reranker, "cache", None)
                clear = getattr(cache, "clear", None)
                if callable(clear):
                    clear()
            except Exception:  # noqa: BLE001
                pass

        # Warm unique measurements must never be presented as cache hits:
        # clear cross-query rerank scores produced by cold/warmup and every
        # prior repeat. The separate repeated_queries pass intentionally keeps
        # caches warm to quantify cache-hit latency.
        _clear_query_caches()
        warm = run_query_phase(
            label="warm_unique",
            queries=queries,
            id_map=id_map,
            query_fn=lambda q: _sdk_query(client, q, user_id),
            evidence_fn=lambda item: _row_evidence(item, id_map),
            counters=counters,
            repeats=args.repeats,
            clear_cache_fn=_clear_query_caches,
            clear_cache_between_repeats=True,
            concurrency=getattr(args, "concurrency", 1),
        )
        repeated = None
        if args.cache_hit_pass:
            repeated = run_query_phase(
                label="repeated_queries",
                queries=queries,
                id_map=id_map,
                query_fn=lambda q: _sdk_query(client, q, user_id),
                evidence_fn=lambda item: _row_evidence(item, id_map),
                counters=counters,
                repeats=1,
                concurrency=getattr(args, "concurrency", 1),
            )
        reranker_status = None
        try:
            reranker = client.retriever.reranker
            inner = getattr(reranker, "_inner", reranker)
            stats_fn = getattr(inner, "stats", None)
            if callable(stats_fn):
                reranker_status = stats_fn()
        except Exception:  # noqa: BLE001
            pass
        report = {
            "track": args.track,
            "label": getattr(args, "label", ""),
            "path": "sdk_public_recall",
            "dataset": dataset_name,
            "profile": args.profile,
            "cold": {
                "client_init_ms": meta["client_init_ms"],
                "first_query_ms": cold_ms,
                "first_query_score": cold_score,
                "counters": cold_snapshot,
            },
            "ingestion": ingest,
            "warm_unique": warm,
            "repeated_queries": repeated,
            "reranker_status": reranker_status,
            "lexical_persistent": meta["lexical_persistent"],
            "environment": _environment(embed_model, reranker_model, qdrant_url),
            "dataset_sha256": _dataset_hash(rows, queries),
        }
        return report
    finally:
        cleanup_sdk_client(client, config)


def _resolve_model(value: str, *, use_bench_path: bool) -> str:
    if value and Path(value).expanduser().exists():
        return str(Path(value).expanduser())
    if use_bench_path:
        env_path = os.environ.get("BENCH_MODEL_PATH")
        if env_path and Path(env_path).exists():
            return env_path
    return value or "BAAI/bge-small-en-v1.5"


def _environment(embed_model: str, reranker_model: str, qdrant_url: str) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "embed_model": embed_model,
        "reranker_model": reranker_model,
        "qdrant_url": qdrant_url,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "torch_num_threads": os.environ.get("TORCH_NUM_THREADS", "1(default)"),
    }


def _dataset_hash(rows: list[tuple[str, str]], queries: list[tuple[str, set[str], str]]) -> str:
    payload = json.dumps(
        {
            "rows": rows,
            "queries": [(q, sorted(g), c) for q, g, c in queries],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _configure_rest_env(args: argparse.Namespace, output_dir: Path, token: str) -> dict[str, Any]:
    qdrant_url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY", "local-test-key")
    embed_model = _resolve_model(args.embed_model, use_bench_path=True)
    reranker_model = _resolve_model(
        args.reranker_model
        if args.reranker_model != "cross-encoder/ms-marco-MiniLM-L-6-v2"
        else os.environ.get("RERANKER_MODEL", args.reranker_model),
        use_bench_path=False,
    )
    state_dir = output_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "QDRANT_URL": qdrant_url,
        "QDRANT_API_KEY": qdrant_api_key,
        "REDIS_URL": os.environ.get("REDIS_URL", "redis://127.0.0.1:6399/15"),
        "CACHE_BACKEND": "local",
        "AUTH_ENABLED": "false",
        "USER_AUTH_ENABLED": "false",
        "AUTH_REQUIRED": "false",
        "LLM_PROVIDER": "none",
        "ALLOW_CLOUD": "false",
        "DEPLOYMENT_PROFILE": "standalone",
        "DB_TYPE": "sqlite",
        "SQLITE_PATH": str(state_dir / f"rest_{token}.sqlite"),
        "LEXICAL_DB_PATH": str(state_dir / f"rest_lex_{token}.db"),
        "COLLECTION_FACTS": f"perf_rest_{token}_facts",
        "COLLECTION_PREFS": f"perf_rest_{token}_prefs",
        "COLLECTION_SESSIONS": f"perf_rest_{token}_sessions",
        "EMBED_MODEL": embed_model,
        "RERANKER_MODEL": reranker_model,
        "RETRIEVAL_PROFILE": args.profile,
        "ENABLE_BACKGROUND_TASKS": "false",
        "ENABLE_SCHEDULER": "false",
        "ENABLE_TRIGGERS": "false",
        "ENABLE_PROSPECTIVE_MEMORY": "false",
        "ENABLE_GRAPH_RETRIEVAL": "true",
        "RERANK_PRELOAD": "true",
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "1"),
    }
    for key, value in env.items():
        os.environ[key] = value
    return {
        "embed_model": embed_model,
        "reranker_model": reranker_model,
        "qdrant_url": qdrant_url,
        "collection_facts": env["COLLECTION_FACTS"],
        "collection_prefs": env["COLLECTION_PREFS"],
        "collection_sessions": env["COLLECTION_SESSIONS"],
    }


def run_rest_benchmark(
    args: argparse.Namespace,
    rows: list[tuple[str, str]],
    queries: list[tuple[str, set[str], str]],
    dataset_name: str,
) -> dict[str, Any]:
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    meta = _configure_rest_env(args, output_dir, token)
    # Clear cached Config singleton if this process already imported it.
    try:
        import hippocampai.config as config_module

        cache_clear = getattr(getattr(config_module, "get_config", None), "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    except Exception:  # noqa: BLE001
        pass
    from fastapi.testclient import TestClient

    import hippocampai.api.async_app as async_app

    user_id = f"perf-rest-{token}"
    client = TestClient(async_app.app)
    try:
        with client:
            service = getattr(async_app, "_service", None)
            init_started = time.perf_counter()
            id_map: dict[str, str] = {}
            failed = 0
            if getattr(args, "batch_ingestion", False):
                # Public REST batch route: chunked requests exercise the durable
                # batch service (one embedding batch + bulk upsert per chunk).
                batch_size = 512
                batch_latencies: list[float] = []
                with StageCollector(Counters()):
                    for start in range(0, len(rows), batch_size):
                        chunk = rows[start : start + batch_size]
                        payload = {
                            "memories": [
                                {
                                    "text": text,
                                    "user_id": user_id,
                                    "session_id": doc_id,
                                    "type": "fact",
                                }
                                for doc_id, text in chunk
                            ],
                            "check_duplicates": True,
                            "continue_on_error": False,
                            "batch_id": f"perf-batch-{token}-{start}",
                        }
                        started = time.perf_counter()
                        response = client.post("/v1/memories/batch", json=payload)
                        batch_latencies.append((time.perf_counter() - started) * 1000)
                        if response.status_code >= 400:
                            failed += len(chunk)
                            continue
                        for body in response.json():
                            session_id = body.get("session_id")
                            if session_id is not None:
                                id_map[str(body["id"])] = str(session_id)
                init_ms = (time.perf_counter() - init_started) * 1000
                total_ingest = sum(batch_latencies) / 1000.0
                ingest = {
                    "records": len(rows),
                    "failed": failed,
                    "mode": "rest_batch",
                    "batch_size": batch_size,
                    "batches": len(batch_latencies),
                    "ops_per_sec": len(rows) / total_ingest if total_ingest else 0.0,
                    "latency": summarize(batch_latencies),
                    "rss_peak_mb": round(rss_mb(), 2),
                }
                batch_summary = {
                    "status_code": 201 if failed == 0 else 500,
                    "records": len(rows),
                    "created": len(rows) - failed,
                    "seconds": total_ingest,
                    "ops_per_sec": len(rows) / total_ingest if total_ingest else 0.0,
                    "detail": None,
                }
            else:
                # Ingest sequentially through public REST route for cold/warm baseline.
                ingest_latencies: list[float] = []
                with StageCollector(Counters()):
                    for doc_id, text in rows:
                        started = time.perf_counter()
                        response = client.post(
                            "/v1/memories",
                            json={
                                "text": text,
                                "user_id": user_id,
                                "session_id": doc_id,
                                "type": "fact",
                            },
                        )
                        ingest_latencies.append((time.perf_counter() - started) * 1000)
                        if response.status_code >= 400:
                            failed += 1
                            continue
                        body = response.json()
                        id_map[str(body["id"])] = doc_id
                init_ms = (time.perf_counter() - init_started) * 1000
                total_ingest = sum(ingest_latencies) / 1000.0
                ingest = {
                    "records": len(rows),
                    "failed": failed,
                    "ops_per_sec": len(rows) / total_ingest if total_ingest else 0.0,
                    "latency": summarize(ingest_latencies),
                    "rss_peak_mb": round(rss_mb(), 2),
                }
                batch_summary = None
            # Cold first recall through REST.
            cold_started = time.perf_counter()
            cold_response = client.post(
                "/v1/memories/recall",
                json={"query": queries[0][0], "user_id": user_id, "k": K},
            )
            cold_ms = (time.perf_counter() - cold_started) * 1000
            if cold_response.status_code >= 400:
                raise RuntimeError(
                    f"REST recall failed: {cold_response.status_code} {cold_response.text[:500]}"
                )
            cold_items = cold_response.json()
            cold_ranked = [
                (
                    str(item.get("memory", {}).get("session_id"))
                    if item.get("memory", {}).get("session_id") is not None
                    else id_map.get(str(item.get("memory", {}).get("id", "")))
                )
                for item in cold_items
            ][:K]
            cold_score = evidence_score(set(queries[0][1]), cold_ranked)
            # Warmup query not in suite.
            client.post(
                "/v1/memories/recall",
                json={"query": "__benchmark_warmup_query__", "user_id": user_id, "k": K},
            )
            if service is not None:
                try:
                    asyncio.run(service._invalidate_user_query_cache(user_id))
                except Exception:  # noqa: BLE001
                    pass
            counters = Counters()
            # Instrument the REST service's retriever/qdrant/reranker/embedder.
            if service is not None:
                service.embedder = InstrumentedEmbedder(service.embedder, counters)
                service.retriever.embedder = service.embedder
                service.retriever.qdrant = InstrumentedQdrant(service.retriever.qdrant, counters)
                service.retriever.reranker = InstrumentedReranker(
                    service.retriever.reranker, counters
                )
                service.qdrant = service.retriever.qdrant
                service.reranker = service.retriever.reranker

            def rest_query(query: str) -> list[Any]:
                response = client.post(
                    "/v1/memories/recall",
                    json={"query": query, "user_id": user_id, "k": K},
                )
                if response.status_code >= 400:
                    raise RuntimeError(response.text[:300])
                return response.json()

            def rest_evidence(item: Any) -> Optional[str]:
                memory = item.get("memory", {})
                session = memory.get("session_id")
                if session is not None:
                    return str(session)
                return id_map.get(str(memory.get("id", "")))

            rst_inner = None
            if service is not None:
                rst_inner = getattr(service.reranker, "_inner", service.reranker)

            def _clear_rest_query_caches() -> None:
                try:
                    if service is not None:
                        asyncio.run(service._invalidate_user_query_cache(user_id))
                except Exception:  # noqa: BLE001
                    pass
                try:
                    cache = getattr(rst_inner, "cache", None)
                    clear = getattr(cache, "clear", None)
                    if callable(clear):
                        clear()
                except Exception:  # noqa: BLE001
                    pass

            _clear_rest_query_caches()
            warm = run_query_phase(
                label="warm_unique",
                queries=queries,
                id_map=id_map,
                query_fn=rest_query,
                evidence_fn=rest_evidence,
                counters=counters,
                repeats=args.repeats,
                clear_cache_fn=_clear_rest_query_caches,
                clear_cache_between_repeats=True,
            )
            cache_hit = None
            if args.cache_hit_pass:
                cache_hit = run_query_phase(
                    label="cache_hit_repeat",
                    queries=queries,
                    id_map=id_map,
                    query_fn=rest_query,
                    evidence_fn=rest_evidence,
                    counters=counters,
                    repeats=1,
                )
            report = {
                "track": args.track,
                "label": getattr(args, "label", ""),
                "path": "rest_public_api",
                "dataset": dataset_name,
                "profile": args.profile,
                "cold": {
                    "startup_and_ingest_ms": init_ms,
                    "first_query_ms": cold_ms,
                    "first_query_score": cold_score,
                },
                "ingestion": ingest,
                "warm_unique": warm,
                "cache_hit_repeat": cache_hit,
                "batch_ingestion": batch_summary,
                "environment": _environment(
                    meta["embed_model"], meta["reranker_model"], meta["qdrant_url"]
                ),
                "dataset_sha256": _dataset_hash(rows, queries),
            }
            return report
    finally:
        try:
            qdrant_url = meta["qdrant_url"]
            from qdrant_client import QdrantClient as QC

            qc = QC(url=qdrant_url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=5)
            for name in (
                meta["collection_facts"],
                meta["collection_prefs"],
                meta["collection_sessions"],
                meta["collection_facts"] + "_locks",
            ):
                try:
                    qc.delete_collection(name)
                except Exception:  # noqa: BLE001
                    pass
            try:
                qc.close()
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass


def _run_rest_batch_if_requested(
    args: argparse.Namespace,
    test_client: Any,
    rows: list[tuple[str, str]],
    user_id: str,
    meta: dict[str, Any],
    token: str,
) -> Optional[dict[str, Any]]:
    if not getattr(args, "batch_ingestion", False):
        return None
    batch_user = f"perf-rest-batch-{token}"
    payload = {
        "memories": [{"text": text, "user_id": batch_user, "type": "fact"} for _, text in rows],
        "check_duplicates": True,
        "continue_on_error": False,
        "batch_id": f"perf-batch-{token}",
    }
    started = time.perf_counter()
    response = test_client.post("/v1/memories/batch", json=payload)
    elapsed = time.perf_counter() - started
    status = response.status_code
    created = len(response.json()) if status < 400 and isinstance(response.json(), list) else 0
    return {
        "status_code": status,
        "records": len(rows),
        "created": created,
        "seconds": elapsed,
        "ops_per_sec": created / elapsed if elapsed else 0.0,
        "detail": None if status < 400 else response.text[:500],
    }


def synthetic_scale(
    records: int,
    *,
    query_limit: int = 100,
    seed: int = 24012,
) -> tuple[list[tuple[str, str]], list[tuple[str, set[str], str]]]:
    """Deterministic scale-tier corpus with exactly *records* rows."""
    rng = random.Random(seed)
    towns = ["Raleigh", "Tokyo", "Lisbon", "Oslo", "Chennai", "Nairobi", "Dublin", "Austin"]
    editors = ["Neovim", "VS Code", "Emacs", "Kate", "Sublime Text", "Zed", "Vim", "Helix"]
    people = max(1, (records + 2) // 3)
    rows: list[tuple[str, str]] = []
    queries: list[tuple[str, set[str], str]] = []
    query_people = min(people, max(query_limit, 50))
    for i in range(people):
        person = f"Scale-{i:06d}"
        location = rng.choice(towns)
        editor = rng.choice(editors)
        candidate_rows = [
            (f"loc-{i}", f"{person} works in {location}."),
            (f"pref-{i}", f"{person} prefers using {editor} for programming."),
            (f"hobby-{i}", f"{person} enjoys hiking during weekends."),
        ]
        for doc_id, text in candidate_rows:
            if len(rows) >= records:
                break
            rows.append((doc_id, text))
        if i < query_people:
            queries.append((f"Where is {person}'s job located?", {f"loc-{i}"}, "fact"))
            queries.append(
                (f"Which code editor does {person} like best?", {f"pref-{i}"}, "preference")
            )
        if len(rows) >= records:
            break
    rng.shuffle(rows)
    rng.shuffle(queries)
    if query_limit > 0:
        queries = queries[: min(query_limit, len(queries))]
    return rows, queries


def synthetic_mixed(
    *,
    preference_share: float,
    seed: int = 24012,
) -> tuple[list[tuple[str, str]], list[tuple[str, set[str], str]]]:
    """Fixed 100-question workload with an explicit preference-query share."""
    rng = random.Random(seed)
    towns = ["Raleigh", "Tokyo", "Lisbon", "Oslo", "Chennai", "Nairobi", "Dublin", "Austin"]
    editors = ["Neovim", "VS Code", "Emacs", "Kate", "Sublime Text", "Zed", "Vim", "Helix"]
    rows: list[tuple[str, str]] = []
    fact_queries: list[tuple[str, set[str], str]] = []
    pref_queries: list[tuple[str, set[str], str]] = []
    for i in range(96):
        person = f"Person-{i:03d}"
        location = rng.choice(towns)
        editor = rng.choice(editors)
        rows.extend(
            [
                (f"loc-{i}", f"{person} works in {location}."),
                (f"pref-{i}", f"{person} prefers using {editor} for programming."),
                (f"hobby-{i}", f"{person} enjoys hiking during weekends."),
            ]
        )
        fact_queries.append((f"Where is {person}'s job located?", {f"loc-{i}"}, "fact"))
        pref_queries.append(
            (f"Which code editor does {person} like best?", {f"pref-{i}"}, "preference")
        )
    rng.shuffle(rows)
    rng.shuffle(fact_queries)
    rng.shuffle(pref_queries)
    pref_count = round(100 * max(0.0, min(1.0, preference_share)))
    fact_count = 100 - pref_count
    queries = fact_queries[:fact_count] + pref_queries[:pref_count]
    rng.shuffle(queries)
    return rows, queries


def load_dataset(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, str]], list[tuple[str, set[str], str]], str]:
    if args.track.startswith("scale"):
        rows, queries = synthetic_scale(int(args.scale))
        return rows, queries, f"synthetic scale tier ({len(rows)} records / {len(queries)} queries)"
    if args.track.startswith("mixed-95-5"):
        rows, queries = synthetic_mixed(preference_share=0.05)
        return rows, queries, "synthetic mixed workload (95% fact / 5% preference queries)"
    if args.track.startswith("mixed-80-20"):
        rows, queries = synthetic_mixed(preference_share=0.20)
        return rows, queries, "synthetic mixed workload (80% fact / 20% preference queries)"
    if args.track.startswith("longmemeval"):
        if not args.data:
            raise SystemExit("--data DIR required for longmemeval track")
        data_file = Path(args.data) / "longmemeval.json"
        from bench.compare_memory import longmemeval

        groups = longmemeval(json.loads(data_file.read_text()))
        rows: list[tuple[str, str]] = []
        queries: list[tuple[str, set[str], str]] = []
        for _group_id, group_rows, group_queries in groups:
            rows.extend(group_rows)
            queries.extend(group_queries)
        return rows, queries, "LongMemEval-S fixed 6-question retrieval subset"
    if args.track.startswith("holdout"):
        from bench.quality_eval import heldout_synthetic

        rows, queries = heldout_synthetic(people=40)
        return rows, queries, "Phase 30 held-out synthetic (disjoint names/seed)"
    from bench.compare_memory import synthetic

    profile = "smoke" if "smoke" in args.track else "research"
    _name, rows, queries = synthetic(profile)[0]
    return (
        rows,
        queries,
        f"original synthetic workload ({len(rows)} records / {len(queries)} questions)",
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track",
        choices=(
            "smoke-sdk",
            "smoke-rest",
            "synthetic-research-sdk",
            "synthetic-research-rest",
            "scale-sdk",
            "mixed-95-5-sdk",
            "mixed-80-20-sdk",
            "longmemeval-sdk",
            "longmemeval-rest",
            "holdout-sdk",
            "holdout-rest",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="balanced")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument(
        "--embed-model", default=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    )
    parser.add_argument(
        "--reranker-model",
        default=os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cache-hit-pass", action="store_true")
    parser.add_argument("--batch-ingestion", action="store_true")
    parser.add_argument("--scale", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, queries, dataset_name = load_dataset(args)
    if args.track.endswith("-rest"):
        report = run_rest_benchmark(args, rows, queries, dataset_name)
    else:
        report = run_sdk_benchmark(args, rows, queries, dataset_name)
    report["track"] = args.track
    (args.output / "perf.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output / "perf.md").write_text(_render_markdown(report))
    print(json.dumps(_summary_line(report), sort_keys=True))
    return 0


def _summary_line(report: dict[str, Any]) -> dict[str, Any]:
    warm = report.get("warm_unique", {}).get("repeats", [])
    if not warm:
        return {"track": report.get("track")}
    first = warm[0]
    return {
        "track": report.get("track"),
        "path": report.get("path"),
        "queries": first.get("queries"),
        "recall_at_5": first.get("recall_at_5"),
        "mrr_at_5": first.get("mrr_at_5"),
        "p50_ms": first.get("latency", {}).get("p50_ms"),
        "p95_ms": first.get("latency", {}).get("p95_ms"),
        "p99_ms": first.get("latency", {}).get("p99_ms"),
        "cold_first_ms": report.get("cold", {}).get("first_query_ms"),
        "ingest_ops_per_sec": report.get("ingestion", {}).get("ops_per_sec"),
        "reranker_calls_per_query": first.get("reranker_calls_per_query"),
        "reranker_pairs_per_query": first.get("reranker_pairs_per_query"),
        "qdrant_calls_per_query": first.get("qdrant_calls_per_query"),
        "full_corpus_scrolls_per_query": first.get("full_corpus_scrolls_per_query"),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Performance benchmark: {report.get('track')}",
        "",
        f"- Path: `{report.get('path')}`",
        f"- Dataset: {report.get('dataset')}",
        f"- Recorded: {report.get('environment', {}).get('generated_at')}",
        f"- Platform: {report.get('environment', {}).get('platform')} "
        f"({report.get('environment', {}).get('cpu_count')} CPUs)",
        f"- Embedding: `{report.get('environment', {}).get('embed_model')}`",
        f"- Reranker: `{report.get('environment', {}).get('reranker_model')}`",
        "",
    ]
    cold = report.get("cold", {})
    lines += [
        "## Cold start",
        "",
        f"- Client/service init/ingest overhead timing: {cold.get('client_init_ms', cold.get('startup_and_ingest_ms', 0)):.2f} ms",
        f"- First recall latency: {cold.get('first_query_ms', 0):.2f} ms",
    ]
    ingest = report.get("ingestion", {})
    if ingest:
        lines += [
            "",
            "## Ingestion",
            "",
            f"- Records: {ingest.get('records')}, failed: {ingest.get('failed')}",
            f"- Ops/sec: {ingest.get('ops_per_sec', 0):.2f}",
            f"- P50/P95 ms: {ingest.get('latency', {}).get('p50_ms', 0):.2f} / "
            f"{ingest.get('latency', {}).get('p95_ms', 0):.2f}",
            f"- RSS peak MB: {ingest.get('rss_peak_mb', 0):.2f}",
        ]
    for key in ("warm_unique", "repeated_queries", "cache_hit_repeat"):
        section = report.get(key)
        if not section:
            continue
        lines += [
            "",
            f"## {key}",
            "",
            "| Repeat | Queries | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | P99 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q | Full scrolls/q |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in section.get("repeats", []):
            lat = row.get("latency", {})
            lines.append(
                f"| {row.get('repeat')} | {row.get('queries')} | {row.get('recall_at_5', 0):.1%} | "
                f"{row.get('hit_at_5', 0):.1%} | {row.get('mrr_at_5', 0):.3f} | "
                f"{row.get('ndcg_at_5', 0):.3f} | {lat.get('p50_ms', 0):.2f} | "
                f"{lat.get('p95_ms', 0):.2f} | {lat.get('p99_ms', 0):.2f} | "
                f"{row.get('queries_per_sec', 0):.1f} | {row.get('reranker_pairs_per_query', 0):.1f} | "
                f"{row.get('embedding_calls_per_query', 0):.2f} | {row.get('qdrant_calls_per_query', 0):.1f} | "
                f"{row.get('full_corpus_scrolls_per_query', 0):.2f} |"
            )
        by_cat = section.get("repeats", [{}])[0].get("by_category", {})
        if by_cat:
            lines += [
                "",
                "### Per category",
                "",
                "| Category | Queries | Recall@5 | MRR@5 | nDCG@5 |",
                "|---|---:|---:|---:|---:|",
            ]
            for category, metrics in sorted(by_cat.items()):
                lines.append(
                    f"| {category} | {metrics['queries']} | {metrics['recall_at_5']:.1%} | "
                    f"{metrics['mrr_at_5']:.3f} | {metrics['ndcg_at_5']:.3f} |"
                )
    if report.get("batch_ingestion"):
        batch = report["batch_ingestion"]
        lines += [
            "",
            "## REST batch ingestion",
            "",
            f"- Status: {batch.get('status_code')}, created {batch.get('created')}/{batch.get('records')}",
            f"- Ops/sec: {batch.get('ops_per_sec', 0):.2f}",
        ]
    reranker = report.get("reranker_status")
    if reranker:
        lines += [
            "",
            "## Reranker runtime",
            "",
            f"- Calls/pairs/predict_pairs: {reranker.get('calls')}/{reranker.get('candidate_pairs')}/{reranker.get('predict_pairs')}",
            f"- Load ms/predict ms/timeouts: {reranker.get('load_ms')}/{reranker.get('predict_ms')}/{reranker.get('timeouts')}",
            f"- Backend/INT8/ready: {reranker.get('backend')}/{reranker.get('int8')}/{reranker.get('ready')}",
        ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())

"""Matched ablation and profiling harness for the HippocampAI memory engine.

This complements ``bench/compare_memory.py`` (cross-framework evidence retrieval)
and ``bench/ci_benchmarks.py`` (throughput microbenchmarks). It measures the
native engine under controlled ablations so optimizations are chosen from
measured bottlenecks rather than guesses.

Run locally (disposable loopback Qdrant/Redis) or in CI:

    python -m bench.ablation --profile smoke --output /tmp/ablation-out

Safety: the harness refuses non-loopback Qdrant/PostgreSQL endpoints and uses
unique collection names, unique SQLite files and a dedicated Redis DB/prefix for
cache measurements. It never clears a shared Redis database.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import json
import os
import platform
import pstats
import random
import resource
import statistics
import sys
import time
import tracemalloc
import uuid
from collections import defaultdict
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from bench.compare_memory import K, normalize, percentile, score
from hippocampai.models.search import SearchMode

MODEL = "BAAI/bge-small-en-v1.5"


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Alice",
    "Bob",
    "Carol",
    "David",
    "Elena",
    "Frank",
    "Grace",
    "Henry",
    "Iris",
    "Jack",
    "Kate",
    "Liam",
    "Mona",
    "Noah",
    "Olivia",
    "Paul",
    "Quinn",
    "Rose",
    "Sam",
    "Tina",
    "Uma",
    "Victor",
    "Wendy",
    "Xavier",
]
LAST_NAMES = [
    "Smith",
    "Jones",
    "Brown",
    "Miller",
    "Davis",
    "Wilson",
    "Moore",
    "Taylor",
    "Anderson",
    "Thomas",
    "Jackson",
    "White",
    "Harris",
    "Martin",
    "Thompson",
    "Garcia",
    "Martinez",
    "Robinson",
    "Clark",
    "Lewis",
    "Walker",
    "Hall",
    "Young",
    "King",
]
TOWNS = ["Austin", "Denver", "Seattle", "Boston", "Portland", "Miami", "Chicago"]
EDITORS = ["Python", "SQL", "Rust", "Java", "Swift", "Go", "Ruby"]
FILLER_WORDS = (
    "garden river mountain window coffee paper library evening market travel "
    "music painting forest bridge kitchen morning bicycle camera notebook "
    "weekend project meeting journal recipe lantern meadow harbor"
).split()


def ablation_synthetic(profile: str, chunk_words: int = 0) -> dict[str, list[Any]]:
    """Entity-rich synthetic corpus for matched engine ablations.

    The published comparison workload names people ``Person-000`` which the
    pattern entity recognizer intentionally does not tag; this ablations corpus
    uses recognizable names/locations so the graph arm has real nodes. Evidence
    ids and question intents match the published synthetic design.
    """
    rng = random.Random(24012)
    people = 12 if profile == "smoke" else 96
    rows: list[tuple[str, str]] = []
    queries: list[tuple[str, set[str], str]] = []
    for i in range(people):
        person = f"{FIRST_NAMES[i % len(FIRST_NAMES)]} {LAST_NAMES[(i // len(FIRST_NAMES)) % len(LAST_NAMES)]}"
        if people > len(FIRST_NAMES):
            person = f"{person} {i:03d}"
            # Three-part names still match the First-Last substring pattern.
        # Ensure unique names for the small profile by rotating surnames.
        if profile == "smoke":
            person = f"{FIRST_NAMES[i]} {LAST_NAMES[i]}"
        location = rng.choice(TOWNS)
        editor = rng.choice(EDITORS)
        prefix = ""
        if chunk_words:
            filler = " ".join(rng.choice(FILLER_WORDS) for _ in range(chunk_words))
            prefix = f" Background notes: {filler}."
        facts = [
            (
                f"loc-{i}",
                f"{person} works in {location}.{prefix}",
            ),
            (
                f"pref-{i}",
                f"{person} prefers using {editor} for programming.{prefix}",
            ),
            (
                f"hobby-{i}",
                f"{person} enjoys hiking during weekends.{prefix}",
            ),
        ]
        rows.extend(facts)
        queries.extend(
            [
                (f"Where is {person}'s job located?", {f"loc-{i}"}, "fact"),
                (f"Which code editor does {person} like best?", {f"pref-{i}"}, "preference"),
            ]
        )
    rng.shuffle(rows)
    rng.shuffle(queries)
    return {"synthetic": [(f"ablation-{profile}", rows, queries)]}


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------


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
        qdrant_total = sum(self.qdrant_requests.values())
        return {
            "embedding_calls": self.embedding_calls,
            "embedding_texts": self.embedding_texts,
            "embedding_ms": self.embedding_ms,
            "reranker_calls": self.reranker_calls,
            "reranker_pairs": self.reranker_pairs,
            "reranker_ms": self.reranker_ms,
            "llm_calls": self.llm_calls,
            "qdrant_requests": dict(self.qdrant_requests),
            "qdrant_total_requests": qdrant_total,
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
        start = time.perf_counter()
        result = self._inner.encode_single(text)
        self._counters.embedding_ms += (time.perf_counter() - start) * 1000
        return result

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        self._counters.embedding_calls += 1
        self._counters.embedding_texts += len(texts)
        start = time.perf_counter()
        result = self._inner.encode(texts, **kwargs)
        self._counters.embedding_ms += (time.perf_counter() - start) * 1000
        return result


class InstrumentedReranker:
    def __init__(self, inner: Any, counters: Counters) -> None:
        self._inner = inner
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def rerank(self, query: str, candidates: list[Any], top_k: int = 20) -> list[Any]:
        self._counters.reranker_calls += 1
        self._counters.reranker_pairs += len(candidates)
        start = time.perf_counter()
        result = self._inner.rerank(query, candidates, top_k=top_k)
        self._counters.reranker_ms += (time.perf_counter() - start) * 1000
        return result


_QDRANT_METHODS = (
    "search",
    "get_many",
    "scroll",
    "scroll_all",
    "get",
    "upsert",
    "bulk_upsert",
    "update",
    "delete",
)


class InstrumentedQdrant:
    def __init__(self, inner: Any, counters: Counters) -> None:
        self._inner = inner
        self._counters = counters

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _wrap(self, name: str) -> Any:
        method = getattr(self._inner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self._counters.qdrant_requests[name] += 1
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                self._counters.qdrant_ms[name] += (time.perf_counter() - start) * 1000

        return wrapped


for _method_name in _QDRANT_METHODS:

    def _make(_name: str) -> Any:
        def call(self: InstrumentedQdrant, *args: Any, **kwargs: Any) -> Any:
            self._counters.qdrant_requests[_name] += 1
            start = time.perf_counter()
            try:
                return getattr(self._inner, _name)(*args, **kwargs)
            finally:
                self._counters.qdrant_ms[_name] += (time.perf_counter() - start) * 1000

        return call

    setattr(InstrumentedQdrant, _method_name, _make(_method_name))


def _rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports kilobytes.
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def _summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    ordered = sorted(latencies_ms)
    return {
        "p50_ms": percentile(latencies_ms, 0.50),
        "p95_ms": percentile(latencies_ms, 0.95),
        "p99_ms": percentile(latencies_ms, 0.99),
        "mean_ms": statistics.mean(ordered),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


class StageCollector:
    """Capture stage timings by replacing the retriever metric hook."""

    def __init__(self, counters: Counters) -> None:
        self.counters = counters
        self._original: Any = None

    def __enter__(self) -> "StageCollector":
        import hippocampai.retrieval.retriever as retriever_module

        self._original = retriever_module._observe_retrieval_stage

        def observe(stage: str, started_at: float) -> None:
            duration_ms = max(0.0, time.perf_counter() - started_at) * 1000
            self.counters.stage_ms[stage].append(duration_ms)

        retriever_module._observe_retrieval_stage = observe
        return self

    def __exit__(self, *args: Any) -> None:
        import hippocampai.retrieval.retriever as retriever_module

        retriever_module._observe_retrieval_stage = self._original


def build_instrumented_client(
    *,
    qdrant_url: str,
    qdrant_api_key: str,
    embed_model: str,
    reranker_model: str,
    sqlite_path: Path,
    token: str,
    enable_telemetry: bool = True,
    config_overrides: Optional[dict[str, Any]] = None,
) -> tuple[Any, Counters]:
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    config = Config()
    config.qdrant_url = qdrant_url
    config.qdrant_api_key = qdrant_api_key
    config.collection_facts = f"ablation_{token}_facts"
    config.collection_prefs = f"ablation_{token}_prefs"
    config.collection_sessions = f"ablation_{token}_sessions"
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_model = embed_model
    config.reranker_model = reranker_model
    config.sqlite_path = str(sqlite_path)
    config.graph_persistence_path = str(sqlite_path.parent / f"graph_{token}.json")
    config.enable_scheduler = False
    config.enable_background_tasks = False
    for key, value in (config_overrides or {}).items():
        setattr(config, key, value)

    client = MemoryClient(config=config, enable_telemetry=enable_telemetry)
    if client.llm is not None:
        raise RuntimeError("Ablation harness requires LLM_PROVIDER=none")

    counters = Counters()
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
        client.deduplicator.qdrant = qdrant
        client.deduplicator.embedder = embedder
        client.deduplicator.reranker = reranker
    return client, counters


def _text_to_evidence(rows: list[tuple[str, str]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for doc_id, content in rows:
        mapping[normalize(content)].add(doc_id)
    return mapping


def _ranked_evidence(
    texts: list[str], mapping: dict[str, set[str]]
) -> tuple[list[Optional[str]], int]:
    ranked: list[Optional[str]] = []
    unmapped = 0
    for content in texts[:K]:
        candidates = mapping.get(normalize(content), set())
        if len(candidates) == 1:
            ranked.append(next(iter(candidates)))
        else:
            ranked.append(None)
            unmapped += 1
    return ranked, unmapped


def _reset_bm25(client: Any) -> None:
    retriever = client.retriever
    retriever._bm25_cache.clear()
    retriever._bm25_last_rebuild.clear()
    retriever._bm25_owner = None
    retriever.corpus_facts = []
    retriever.corpus_prefs = []
    retriever.bm25_facts = None
    retriever.bm25_prefs = None
    retriever._bm25_dirty = False
    retriever._bm25_cache_bytes = 0
    retriever._bm25_cache_docs = 0


def _query_texts(
    client: Any,
    query: str,
    user_id: str,
    *,
    search_mode: SearchMode = SearchMode.HYBRID,
    enable_reranking: bool = True,
    use_client_recall: bool = False,
) -> list[str]:
    if use_client_recall:
        results = client.recall(query, user_id=user_id, k=K)
    else:
        results = client.retriever.retrieve(
            query=query,
            user_id=user_id,
            k=K,
            search_mode=search_mode,
            enable_reranking=enable_reranking,
            enable_score_breakdown=False,
        )
    texts: list[str] = []
    for item in results:
        memory = getattr(item, "memory", item)
        text = memory["text"] if isinstance(memory, dict) else memory.text
        texts.append(text)
    return texts


def run_query_experiment(
    client: Any,
    counters: Counters,
    group_rows: list[tuple[str, str]],
    queries: list[tuple[str, set[str], str]],
    user_id: str,
    *,
    name: str,
    search_mode: SearchMode = SearchMode.HYBRID,
    enable_reranking: bool = True,
    use_client_recall: bool = False,
    reset_bm25: bool = False,
) -> dict[str, Any]:
    mapping = _text_to_evidence(group_rows)
    counters.reset()
    timers = Counters()
    # StageCollector writes into the provided counters; swap stage list to fresh.
    saved = counters.stage_ms
    counters.stage_ms = timers.stage_ms
    latencies: list[float] = []
    quality: list[dict[str, float]] = []
    unmapped = 0
    returned = 0
    cold_first_ms: Optional[float] = None
    cpu_start = time.process_time()
    rss_before = _rss_mb()
    from hippocampai.utils.cache import get_cache

    get_cache().clear()
    with StageCollector(counters):
        if reset_bm25:
            _reset_bm25(client)
        for idx, (query, gold, _category) in enumerate(queries):
            started = time.perf_counter()
            texts = _query_texts(
                client,
                query,
                user_id,
                search_mode=search_mode,
                enable_reranking=enable_reranking,
                use_client_recall=use_client_recall,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            latencies.append(elapsed_ms)
            if idx == 0:
                cold_first_ms = elapsed_ms
            ranked, missed = _ranked_evidence(texts, mapping)
            unmapped += missed
            returned += len(ranked)
            quality.append(score(gold, ranked))
    cpu_ms = (time.process_time() - cpu_start) * 1000
    rss_after = _rss_mb()
    total_seconds = sum(latencies) / 1000
    counters.stage_ms = saved
    snapshot = counters.snapshot()
    stage_summary = {
        stage: {
            "calls": len(values),
            "p50_ms": percentile(values, 0.5),
            "p95_ms": percentile(values, 0.95),
            "mean_ms": statistics.mean(values),
        }
        for stage, values in timers.stage_ms.items()
    }
    result: dict[str, Any] = {
        "name": name,
        "method": "client.recall" if use_client_recall else "retriever.retrieve",
        "search_mode": search_mode.value,
        "reranking_enabled": enable_reranking,
        "top_k_qdrant": client.retriever.top_k_qdrant,
        "rerank_max_candidates": client.retriever.rerank_max_candidates,
        "queries": len(queries),
        "records": len(group_rows),
        "hit_at_5": statistics.mean(q["hit_at_5"] for q in quality),
        "recall_at_5": statistics.mean(q["recall_at_5"] for q in quality),
        "mrr_at_5": statistics.mean(q["mrr_at_5"] for q in quality),
        "unmapped_hits": unmapped,
        "returned_hits": returned,
        "latency": _summarize_latencies(latencies),
        "queries_per_sec": len(latencies) / total_seconds if total_seconds else 0.0,
        "cpu_ms": round(cpu_ms, 3),
        "cpu_ratio": round(cpu_ms / (total_seconds * 1000), 4) if total_seconds else 0.0,
        "rss_before_mb": round(rss_before, 2),
        "rss_peak_mb": round(rss_after, 2),
        "rss_growth_mb": round(max(0.0, rss_after - rss_before), 2),
        "stage_latency": stage_summary,
        "counters": snapshot,
    }
    if cold_first_ms is not None and reset_bm25:
        result["cold_first_query_ms"] = cold_first_ms
        warm = [v for i, v in enumerate(latencies) if i > 0]
        if warm:
            result["warm_latency"] = _summarize_latencies(warm)
    return result


# ---------------------------------------------------------------------------
# Engine ablations
# ---------------------------------------------------------------------------


def _ingest_group(
    client: Any,
    counters: Counters,
    rows: list[tuple[str, str]],
    user_id: str,
) -> dict[str, Any]:
    counters.reset()
    latencies: list[float] = []
    cpu_start = time.process_time()
    rss_before = _rss_mb()
    for _doc_id, content in rows:
        started = time.perf_counter()
        memory = client.remember(content, user_id=user_id)
        elapsed = (time.perf_counter() - started) * 1000
        if not getattr(memory, "id", None) or memory.user_id != user_id:
            raise RuntimeError("Ingestion did not return an owned memory")
        latencies.append(elapsed)
    cpu_ms = (time.process_time() - cpu_start) * 1000
    rss_after = _rss_mb()
    total_seconds = sum(latencies) / 1000
    return {
        "records": len(rows),
        "ops_per_sec": len(rows) / total_seconds if total_seconds else 0.0,
        "latency": _summarize_latencies(latencies),
        "cpu_ms": round(cpu_ms, 3),
        "rss_peak_mb": round(rss_after, 2),
        "rss_growth_mb": round(max(0.0, rss_after - rss_before), 2),
        "counters": counters.snapshot(),
    }


def benchmark_allocation(client: Any, query: str, user_id: str) -> dict[str, Any]:
    tracemalloc.start()
    try:
        for _ in range(3):
            _query_texts(client, query, user_id)
        tracemalloc.reset_peak()
        before, _peak_before = tracemalloc.get_traced_memory()
        runs = 5
        for _ in range(runs):
            _query_texts(client, query, user_id)
        after, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "queries": runs,
        "current_growth_bytes_per_query": (after - before) / runs,
        "peak_bytes_per_query": peak / runs,
    }


def run_engine_ablations(
    args: argparse.Namespace, output_dir: Path, suites: dict[str, Any]
) -> dict[str, Any]:
    embed_model = _resolve_model(args.embed_model)
    reranker_model = _resolve_model(
        args.reranker_model
        if args.reranker_model != "cross-encoder/ms-marco-MiniLM-L-6-v2"
        else os.environ.get("RERANKER_MODEL", args.reranker_model),
        allow_bench_model_path=False,
    )
    qdrant_url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY", "local-test-key")
    _require_loopback_url(qdrant_url, "Qdrant")
    token = uuid.uuid4().hex[:12]

    all_results: dict[str, Any] = {
        "echo_configuration": {
            "embedding_model": embed_model,
            "reranker_model": reranker_model,
            "qdrant_url": qdrant_url,
            "states": "no LLM (LLM_PROVIDER=none)",
        },
        "ingestion": [],
        "experiments": [],
        "cold_warm": [],
        "chunk_lengths": [],
        "provenance": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "commit": os.environ.get("GITHUB_SHA"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
    }

    def run_suite(
        suite_name: str, groups: list[Any], prefix: str, chunk_words: int = 0
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        ingested_metrics: list[dict[str, Any]] = []
        for group_id, rows, queries in groups:
            user_id = f"ablation-{token}-{prefix}-{group_id}-{uuid.uuid4().hex[:8]}"
            client, counters = build_instrumented_client(
                qdrant_url=qdrant_url,
                qdrant_api_key=qdrant_api_key,
                embed_model=embed_model,
                reranker_model=reranker_model,
                sqlite_path=output_dir / "state" / f"ablation_{token}_{prefix}.sqlite",
                token=f"{token}_{prefix}_{uuid.uuid4().hex[:6]}",
                enable_telemetry=True,
            )
            # The realtime graph is populated during ingestion.
            if not client.config.enable_graph_retrieval or client.graph_retriever is None:
                client.config.enable_graph_retrieval = True
                from hippocampai.retrieval.graph_retriever import GraphRetriever

                client.graph_retriever = GraphRetriever(
                    graph=client.graph,
                    entity_recognizer=client.entity_recognizer,
                    max_depth=client.config.graph_retrieval_max_depth,
                )
                client.retriever.graph_retriever = client.graph_retriever

            ingest = _ingest_group(client, counters, rows, user_id)
            ingest.update({"suite": suite_name, "group": str(group_id), "chunk_words": chunk_words})
            ingested_metrics.append(ingest)

            # Warm the index once and verify retrieval returns owned records.
            warm = client.recall(queries[0][0], user_id=user_id, k=K)
            if not warm or any(r.memory.user_id != user_id for r in warm):
                raise RuntimeError("Ablation warmup/isolation check failed")
            if len(warm) != min(K, len(rows)):
                raise RuntimeError("Ablation warmup returned unexpected count")

            # 1-6: retrieval-arm / mode ablations at default budgets.
            experiments_specs = [
                ("vector_only__no_rerank", SearchMode.VECTOR_ONLY, False, False),
                ("keyword_only__no_rerank", SearchMode.KEYWORD_ONLY, False, False),
                ("hybrid__no_rerank", SearchMode.HYBRID, False, False),
                ("hybrid__with_rerank", SearchMode.HYBRID, True, False),
                (
                    "graph_off__hybrid_with_rerank",
                    SearchMode.HYBRID,
                    True,
                    False,
                ),
                (
                    "graph_on__graph_hybrid_with_rerank",
                    SearchMode.GRAPH_HYBRID,
                    True,
                    False,
                ),
                (
                    "graph_on__graph_hybrid_no_rerank",
                    SearchMode.GRAPH_HYBRID,
                    False,
                    False,
                ),
            ]
            for label, mode, rerank, use_recall in experiments_specs:
                client.retriever.top_k_qdrant = 200
                client.retriever.rerank_max_candidates = 100
                experiment = run_query_experiment(
                    client,
                    counters,
                    rows,
                    queries,
                    user_id,
                    name=f"{suite_name}/{label}/chunk={chunk_words}",
                    search_mode=mode,
                    enable_reranking=rerank,
                    use_client_recall=use_recall,
                )
                experiment.update(
                    {
                        "suite": suite_name,
                        "group": str(group_id),
                        "chunk_words": chunk_words,
                        "ablation": label,
                    }
                )
                records.append(experiment)

            # 7: telemetry disabled/enabled via the public client.recall path.
            client.config.enable_graph_retrieval = False
            for enabled in (False, True):
                client.telemetry.enabled = enabled
                client.telemetry.traces.clear()
                experiment = run_query_experiment(
                    client,
                    counters,
                    rows,
                    queries,
                    user_id,
                    name=f"{suite_name}/telemetry_{'on' if enabled else 'off'}/chunk={chunk_words}",
                    search_mode=SearchMode.HYBRID,
                    enable_reranking=True,
                    use_client_recall=True,
                )
                experiment.update(
                    {
                        "suite": suite_name,
                        "group": str(group_id),
                        "chunk_words": chunk_words,
                        "telemetry_enabled": enabled,
                        "ablation": "telemetry_on" if enabled else "telemetry_off",
                    }
                )
                records.append(experiment)
            client.telemetry.enabled = True
            client.config.enable_graph_retrieval = True

            # 8: candidate-count sweep with hybrid fusion and no reranker.
            for candidate_count in (10, 20, 40, 100, 200):
                client.retriever.top_k_qdrant = candidate_count
                client.retriever.rerank_max_candidates = 100
                experiment = run_query_experiment(
                    client,
                    counters,
                    rows,
                    queries,
                    user_id,
                    name=f"{suite_name}/candidates_{candidate_count}",
                    search_mode=SearchMode.HYBRID,
                    enable_reranking=False,
                )
                experiment.update(
                    {
                        "suite": suite_name,
                        "group": str(group_id),
                        "chunk_words": chunk_words,
                        "candidate_count": candidate_count,
                        "ablation": "candidate_count",
                    }
                )
                records.append(experiment)

            # 9: cross-encoder candidate sweep.
            for rerank_count in (5, 10, 20, 40, 100):
                client.retriever.top_k_qdrant = 200
                client.retriever.rerank_max_candidates = rerank_count
                experiment = run_query_experiment(
                    client,
                    counters,
                    rows,
                    queries,
                    user_id,
                    name=f"{suite_name}/rerank_candidates_{rerank_count}",
                    search_mode=SearchMode.HYBRID,
                    enable_reranking=True,
                )
                experiment.update(
                    {
                        "suite": suite_name,
                        "group": str(group_id),
                        "chunk_words": chunk_words,
                        "rerank_candidate_count": rerank_count,
                        "ablation": "rerank_candidates",
                    }
                )
                records.append(experiment)

            # 9b: Phase 29 lexical backend evaluation (rank-bm25 vs SQLite FTS5).
            for backend in ("rank-bm25", "fts5"):
                client.retriever.bm25_backend = backend
                for mode_label, mode, rerank in (
                    ("keyword", SearchMode.KEYWORD_ONLY, False),
                    ("hybrid_rerank", SearchMode.HYBRID, True),
                ):
                    client.retriever.top_k_qdrant = 200
                    client.retriever.rerank_max_candidates = 100
                    experiment = run_query_experiment(
                        client,
                        counters,
                        rows,
                        queries,
                        user_id,
                        name=f"{suite_name}/lexical_{backend}_{mode_label}",
                        search_mode=mode,
                        enable_reranking=rerank,
                        reset_bm25=(mode_label == "keyword"),
                    )
                    experiment.update(
                        {
                            "suite": suite_name,
                            "group": str(group_id),
                            "chunk_words": chunk_words,
                            "lexical_backend": backend,
                            "ablation": f"lexical_{backend}_{mode_label}",
                        }
                    )
                    records.append(experiment)

            # 9c: Phase 29 retrieval profiles (adaptive candidate/rerank budgets).
            for profile_name in ("fast", "balanced", "deep"):
                client.retriever.bm25_backend = "fts5"
                client.retriever.profile = profile_name
                client.retriever.top_k_qdrant = 200
                client.retriever.rerank_max_candidates = 100
                experiment = run_query_experiment(
                    client,
                    counters,
                    rows,
                    queries,
                    user_id,
                    name=f"{suite_name}/profile_{profile_name}",
                    search_mode=SearchMode.HYBRID,
                    enable_reranking=True,
                )
                experiment.update(
                    {
                        "suite": suite_name,
                        "group": str(group_id),
                        "chunk_words": chunk_words,
                        "retrieval_profile": profile_name,
                        "ablation": f"profile_{profile_name}",
                    }
                )
                records.append(experiment)
            client.retriever.profile = "balanced"

            # 11: cold vs warm lexical index.
            client.retriever.top_k_qdrant = 200
            client.retriever.rerank_max_candidates = 100
            cold = run_query_experiment(
                client,
                counters,
                rows,
                queries,
                user_id,
                name=f"{suite_name}/cold_index",
                search_mode=SearchMode.HYBRID,
                enable_reranking=False,
                reset_bm25=True,
            )
            cold_warm = {
                "suite": suite_name,
                "group": str(group_id),
                "chunk_words": chunk_words,
                "ablation": "cold_index",
                **cold,
            }
            all_results["cold_warm"].append(cold_warm)

            # Allocation growth measurement on the warm default path.
            alloc = benchmark_allocation(client, queries[0][0], user_id)
            records[-1]["allocation"] = alloc

            _cleanup_client_collections(client)

        all_results["ingestion"].extend(ingested_metrics)
        return records

    for suite_name, groups in suites.items():
        records = run_suite(suite_name, groups, suite_name)
        all_results["experiments"].extend(records)

    # 12: short vs long memory chunks on the same workload/intents.
    if args.chunk_comparison:
        for label, chunk_words in (("short", 0), ("long", args.long_chunk_words)):
            groups = (
                suites["synthetic"]
                if label == "short"
                else ablation_synthetic(args.profile, chunk_words=chunk_words)["synthetic"]
            )
            group_id, rows, queries = groups[0]
            user_id = f"ablation-{token}-chunk-{label}-{uuid.uuid4().hex[:8]}"
            client, counters = build_instrumented_client(
                qdrant_url=qdrant_url,
                qdrant_api_key=qdrant_api_key,
                embed_model=embed_model,
                reranker_model=reranker_model,
                sqlite_path=output_dir / "state" / f"ablation_{token}_chunk_{label}.sqlite",
                token=f"{token}_chunk_{label}_{uuid.uuid4().hex[:6]}",
                enable_telemetry=False,
            )
            ingest = _ingest_group(client, counters, rows, user_id)
            warm = client.retriever.retrieve(
                queries[0][0], user_id, k=K, search_mode=SearchMode.HYBRID, enable_reranking=True
            )
            if not warm:
                raise RuntimeError("Chunk comparison warmup failed")
            hybrid = run_query_experiment(
                client,
                counters,
                rows,
                queries,
                user_id,
                name=f"synthetic-chunk-{label}",
                search_mode=SearchMode.HYBRID,
                enable_reranking=True,
            )
            hybrid.update(
                {
                    "suite": "synthetic-chunk-lengths",
                    "group": str(group_id),
                    "ablation": "hybrid__with_rerank",
                    "chunk_words": chunk_words,
                    "ingestion_metrics": ingest,
                }
            )
            all_results["chunk_lengths"].append(hybrid)
            _cleanup_client_collections(client)

    # cProfile artifacts for ingest and recall using the first suite workload.
    if args.profiles:
        _write_cprofile_artifacts(
            args, output_dir, suites, embed_model, reranker_model, qdrant_url, qdrant_api_key
        )
    return all_results


def _write_cprofile_artifacts(
    args: argparse.Namespace,
    output_dir: Path,
    suites: dict[str, Any],
    embed_model: str,
    reranker_model: str,
    qdrant_url: str,
    qdrant_api_key: str,
) -> None:
    profiles_dir = output_dir / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    suite_name, groups = next(iter(suites.items()))
    _group_id, rows, queries = groups[0]
    user_id = f"profile-{uuid.uuid4().hex}"
    client, _counters = build_instrumented_client(
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        embed_model=embed_model,
        reranker_model=reranker_model,
        sqlite_path=output_dir / "state" / f"profile_{uuid.uuid4().hex[:8]}.sqlite",
        token=f"profile_{uuid.uuid4().hex[:8]}",
        enable_telemetry=False,
    )
    ingest_profile = cProfile.Profile()
    recall_profile = cProfile.Profile()
    try:
        ingest_profile.enable()
        for _doc_id, content in rows:
            client.remember(content, user_id=user_id)
        ingest_profile.disable()
        recall_profile.enable()
        for query, _gold, _category in queries:
            client.recall(query, user_id=user_id, k=K)
        recall_profile.disable()
    finally:
        _cleanup_client_collections(client)
    for label, profile in (("ingest", ingest_profile), ("recall", recall_profile)):
        profile.dump_stats(str(profiles_dir / f"{label}.prof"))
        report = io.StringIO()
        stats = pstats.Stats(profile, stream=report).strip_dirs()
        stats.sort_stats("cumulative").print_stats(40)
        stats.sort_stats("tottime").print_stats(40)
        (profiles_dir / f"{label}.txt").write_text(report.getvalue())
    (profiles_dir / "README.md").write_text(
        "# Phase 25 cProfile artifacts\n\n"
        "Generated by `python -m bench.ablation --profiles` on the ablation synthetic workload.\n"
        "Use `python -c \"import pstats; pstats.Stats('recall.prof').strip_dirs().sort_stats('cumulative').print_stats(40)\"` to inspect.\n"
    )


# ---------------------------------------------------------------------------
# Qdrant sparse lexical evaluation
# ---------------------------------------------------------------------------


def benchmark_sparse_lexical(
    groups: list[Any], qdrant_url: str, qdrant_api_key: str, output_dir: Path
) -> dict[str, Any]:
    """Evaluate Qdrant sparse lexical vectors on the same corpus/queries.

    Disposable collection only: a BM25-weighted sparse representation of each
    document is indexed in Qdrant and queried with the same tokenizer/IDF. This
    measures server-side sparse retrieval latency/quality against in-process
    rank-BM25/FTS5 without touching existing collections.
    """
    import math
    import re

    import numpy as np  # noqa: F401
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        PointStruct,
        SparseIndexParams,
        SparseVector,
        SparseVectorParams,
    )

    _require_loopback_url(qdrant_url, "Qdrant")
    group_id, rows, queries = groups[0]
    tokenizer = re.compile(r"[a-z0-9]+")
    docs = [(doc_id, text, tokenizer.findall(text.lower())) for doc_id, text in rows]
    n_docs = len(docs)
    df: dict[str, int] = defaultdict(int)
    for _doc_id, _text, tokens in docs:
        for term in set(tokens):
            df[term] += 1
    avgdl = sum(len(tokens) for _, _, tokens in docs) / max(1, n_docs)
    k1, b = 1.5, 0.75

    def idf(term: str) -> float:
        return math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))

    def index_of(term: str) -> int:
        import zlib

        return zlib.crc32(term.encode()) & 0x7FFFFFFF

    mapping: dict[str, set[str]] = defaultdict(set)
    for doc_id, text, _tokens in docs:
        mapping[normalize(text)].add(doc_id)

    collection = f"ablation_sparse_{uuid.uuid4().hex[:12]}"
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=5)
    ingest_ms: list[float] = []
    try:
        client.create_collection(
            collection_name=collection,
            vectors_config={},
            sparse_vectors_config={"lexical": SparseVectorParams(index=SparseIndexParams())},
        )
        points: list[PointStruct] = []
        for idx, (doc_id, text, tokens) in enumerate(docs):
            tf: dict[str, int] = defaultdict(int)
            for term in tokens:
                tf[term] += 1
            dl = len(tokens) or 1
            norm = k1 * (1 - b + b * dl / max(avgdl, 1e-9))
            terms = list(tf)
            values = [(count * (k1 + 1) / (count + norm)) * idf(term) for term, count in tf.items()]
            start = time.perf_counter()
            points.append(
                PointStruct(
                    id=idx + 1,
                    vector={
                        "lexical": SparseVector(indices=[index_of(t) for t in terms], values=values)
                    },
                    payload={"doc_id": doc_id, "user_id": "sparse-eval", "text": text},
                )
            )
            ingest_ms.append((time.perf_counter() - start) * 1000)
        client.upsert(collection_name=collection, points=points, wait=True)

        latencies: list[float] = []
        quality: list[dict[str, float]] = []
        for query, gold, _category in queries:
            query_terms = tokenizer.findall(query.lower())
            q_values = [idf(term) for term in query_terms]
            q_vector = SparseVector(indices=[index_of(t) for t in query_terms], values=q_values)
            start = time.perf_counter()
            response = client.query_points(
                collection_name=collection,
                query=q_vector,
                using="lexical",
                limit=K,
            )
            latencies.append((time.perf_counter() - start) * 1000)
            texts = [point.payload.get("text", "") for point in response.points]
            ranked: list[Optional[str]] = []
            for content in texts[:K]:
                candidates = mapping.get(normalize(content), set())
                ranked.append(next(iter(candidates)) if len(candidates) == 1 else None)
            quality.append(score(gold, ranked))
        return {
            "backend": "qdrant-sparse-bm25",
            "records": len(rows),
            "queries": len(queries),
            "ingest_total_ms": round(sum(ingest_ms), 2),
            "hit_at_5": statistics.mean(q["hit_at_5"] for q in quality),
            "recall_at_5": statistics.mean(q["recall_at_5"] for q in quality),
            "mrr_at_5": statistics.mean(q["mrr_at_5"] for q in quality),
            "latency": _summarize_latencies(latencies),
            "collection": collection,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "qdrant-sparse-bm25",
            "blocked": type(exc).__name__,
            "reason": str(exc)[:300],
        }
    finally:
        with suppress(Exception):
            client.delete_collection(collection_name=collection)
        with suppress(Exception):
            client.close()


# ---------------------------------------------------------------------------
# Metadata store ablation (SQLite vs PostgreSQL)
# ---------------------------------------------------------------------------


def _require_loopback_url(url: str, label: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if (
        host not in {"127.0.0.1", "localhost", "::1"}
        and os.environ.get("ABLATION_ALLOW_REMOTE") != "true"
    ):
        raise RuntimeError(f"{label} endpoint must be loopback for ablations; refusing {url}")
    return url


def _metadata_store_workload(store: Any, user_prefix: str, count: int = 50) -> dict[str, Any]:
    latencies: list[float] = []
    completed = 0
    cpu_start = time.process_time()
    for i in range(count):
        memory_id = f"{user_prefix}-m-{i}"
        started = time.perf_counter()
        record, created = store.begin_operation(
            user_id=user_prefix,
            memory_id=memory_id,
            operation="create",
            payload={"memory": {"id": memory_id, "text": "x"}, "collection": "facts"},
            idempotency_key=f"create-{i}",
        )
        if not created:
            raise RuntimeError("Duplicate idempotency key in fresh metadata workload")
        store.complete_operation(
            record.operation_id,
            result={"id": memory_id},
            mark_version={"memory_id": memory_id, "user_id": user_prefix, "create": True},
        )
        update, _ = store.begin_operation(
            user_id=user_prefix,
            memory_id=memory_id,
            operation="update",
            payload={"memory": {"id": memory_id, "text": "y"}, "collection": "facts"},
        )
        store.complete_operation(
            update.operation_id,
            result={"id": memory_id},
            mark_version={"memory_id": memory_id, "user_id": user_prefix, "create": False},
        )
        delete, _ = store.begin_operation(
            user_id=user_prefix,
            memory_id=memory_id,
            operation="delete",
            payload={"memory": {"id": memory_id}, "collection": "facts", "reason": "deleted"},
            tombstone_reason="deleted",
        )
        store.complete_operation(
            delete.operation_id,
            result={"deleted": True},
            mark_version={
                "memory_id": memory_id,
                "user_id": user_prefix,
                "create": False,
                "deleted": True,
            },
        )
        if store.get_current_version(memory_id) != 3:
            raise RuntimeError("Unexpected entity version after create/update/delete")
        completed += 3
        latencies.append((time.perf_counter() - started) * 1000)
    tombstones = store.get_tombstone_ids(user_prefix)
    if len(tombstones) != count:
        raise RuntimeError("Tombstone count mismatch")
    cpu_ms = (time.process_time() - cpu_start) * 1000
    total_seconds = sum(latencies) / 1000
    stats = store.stats()
    return {
        "backend": stats.get("backend"),
        "groups": count,
        "mutations": completed,
        "ops_per_sec": completed / total_seconds if total_seconds else 0.0,
        "group_latency": _summarize_latencies(latencies),
        "cpu_ms": round(cpu_ms, 3),
        "stats": stats,
    }


def _cleanup_postgres_rows(config: Any, user_prefix: str) -> None:
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=str(getattr(config, "postgres_host", "localhost")),
            port=int(getattr(config, "postgres_port", 5432)),
            dbname=str(getattr(config, "postgres_db", "hippocampai")),
            user=str(getattr(config, "postgres_user", "hippocampai")),
            password=str(getattr(config, "postgres_password", "")),
            connect_timeout=5,
        )
        try:
            with conn.cursor() as cur:
                for table in ("memory_mutations", "memory_tombstones", "memory_entity_versions"):
                    cur.execute(f"DELETE FROM {table} WHERE user_id LIKE %s", (user_prefix + "%",))
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def benchmark_metadata_store(output_dir: Path) -> dict[str, Any]:
    from hippocampai.config import Config
    from hippocampai.consistency.store import MutationStore

    results: list[dict[str, Any]] = []
    token = uuid.uuid4().hex[:10]
    sqlite_path = output_dir / "state" / f"metadata_{token}.sqlite"
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite_store = MutationStore(str(sqlite_path))
    results.append(
        {
            "backend": "sqlite",
            **{
                k: v
                for k, v in _metadata_store_workload(
                    sqlite_store, f"ablation-sqlite-{token}"
                ).items()
                if k != "backend"
            },
        }
    )
    postgres_host = os.environ.get("POSTGRES_HOST", "")
    postgres_available = bool(postgres_host) and postgres_host in {"127.0.0.1", "localhost"}
    if postgres_available:
        try:
            import psycopg2  # noqa: F401

            config = Config()
            _require_loopback_url(f"http://{postgres_host}", "PostgreSQL")
            if not config.postgres_password:
                raise RuntimeError(
                    "POSTGRES_PASSWORD is not configured for disposable metadata store"
                )
            from hippocampai.consistency.postgres_store import PostgresMutationStore

            postgres_store = PostgresMutationStore(config)
            user_prefix = f"ablation-pg-{token}"
            try:
                workload = _metadata_store_workload(postgres_store, user_prefix)
                results.append(
                    {"backend": "postgres", **{k: v for k, v in workload.items() if k != "backend"}}
                )
            finally:
                _cleanup_postgres_rows(config, user_prefix)
                postgres_store.close()
        except Exception as exc:  # noqa: BLE001
            results.append(
                {"backend": "postgres", "blocked": type(exc).__name__, "reason": str(exc)[:300]}
            )
    else:
        results.append(
            {
                "backend": "postgres",
                "blocked": "not_configured",
                "reason": "Set loopback POSTGRES_HOST/POSTGRES_PASSWORD/POSTGRES_DB for disposable PostgreSQL",
            }
        )
    return {
        "workload": "100 durable outbox create/update/delete + version + tombstone operations",
        "results": results,
    }


# ---------------------------------------------------------------------------
# Cache ablation (local vs Redis)
# ---------------------------------------------------------------------------


def benchmark_cache_backends() -> dict[str, Any]:
    from hippocampai.storage.local_store import create_memory_kv_store

    redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6399/15")
    parsed = urlparse(redis_url)
    if (parsed.hostname or "") not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError("Cache ablation requires loopback Redis")

    async def workload(backend: str) -> dict[str, Any]:
        token = uuid.uuid4().hex[:10]
        store = await create_memory_kv_store(
            redis_url=redis_url,
            cache_ttl=300,
            backend=backend,
        )
        if backend == "redis" and store.backend_name != "redis":
            await store.close()
            return {"backend": backend, "blocked": "redis_unavailable"}
        user = f"ablation-cache-{token}"
        payload = {
            "id": f"{token}-1",
            "user_id": user,
            "text": "cached memory",
            "tags": ["a"],
        }
        latencies: list[float] = []
        try:
            for i in range(200):
                mid = f"{token}-{i}"
                data = {**payload, "id": mid, "user_id": user}
                start = time.perf_counter()
                await store.set_memory(mid, data)
                await store.get_memory(mid)
                await store.store.set(f"query:{token}:{i}", {"results": [mid]}, ttl_seconds=60)
                await store.store.get(f"query:{token}:{i}")
                latencies.append((time.perf_counter() - start) * 1000)
            await store.clear_user_cache(user)
            for i in range(200):
                await store.store.delete(f"query:{token}:{i}")
        finally:
            with suppress(Exception):
                await store.close()
        total_seconds = sum(latencies) / 1000
        return {
            "backend": store.backend_name,
            "workload": "set_memory + get_memory + query_cache_set + query_cache_get",
            "iterations": len(latencies),
            "cache_cycles_per_sec": len(latencies) / total_seconds if total_seconds else 0.0,
            "latency": _summarize_latencies(latencies),
        }

    async def run_all() -> list[dict[str, Any]]:
        local_result = await workload("local")
        redis_result = await workload("redis")
        return [local_result, redis_result]

    return {"results": asyncio.run(run_all())}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_model(value: str, *, allow_bench_model_path: bool = True) -> str:
    if value and Path(value).expanduser().exists():
        return str(Path(value).expanduser())
    if allow_bench_model_path:
        env_path = os.environ.get("BENCH_MODEL_PATH")
        if env_path and Path(env_path).exists():
            return env_path
    return value or MODEL


def _cleanup_client_collections(client: Any) -> None:
    """Delete collections created for one disposable ablation group."""
    names = {
        client.qdrant.collection_facts,
        client.qdrant.collection_prefs,
        getattr(client.qdrant, "collection_locks", ""),
        getattr(client.config, "collection_sessions", ""),
    }
    for name in names:
        if not name:
            continue
        try:
            client.qdrant.delete_collection(name)
        except Exception:
            pass


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="HippocampAI matched ablation and profiling harness"
    )
    parser.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=("ablation", "longmemeval"), default="ablation")
    parser.add_argument("--data", type=Path, default=None, help="Dataset directory for longmemeval")
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", MODEL))
    parser.add_argument(
        "--reranker-model",
        default=os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )
    parser.add_argument("--long-chunk-words", type=int, default=160)
    parser.add_argument("--skip-engine", action="store_true")
    parser.add_argument("--skip-chunk-comparison", dest="chunk_comparison", action="store_false")
    parser.add_argument("--skip-profiles", dest="profiles", action="store_false")
    parser.add_argument("--keep-state", action="store_true")
    parser.add_argument("--skip-metadata", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-sparse", dest="sparse", action="store_false")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.dataset == "longmemeval":
        if not args.data or not (args.data / "longmemeval.json").exists():
            raise SystemExit(
                "--dataset longmemeval requires --data DIR containing longmemeval.json"
            )
        from bench.compare_memory import longmemeval

        suites = {
            "longmemeval": longmemeval(json.loads((args.data / "longmemeval.json").read_text()))
        }
    else:
        suites = ablation_synthetic(args.profile)

    report: dict[str, Any] = {"profile": args.profile, "dataset": args.dataset}
    if not args.skip_engine:
        report["engine"] = run_engine_ablations(args, args.output, suites)
    if not args.skip_metadata:
        report["metadata_store"] = benchmark_metadata_store(args.output)
    if not args.skip_cache:
        report["cache_backend"] = benchmark_cache_backends()
    if args.sparse and not args.skip_engine:
        qdrant_url = _require_loopback_url(
            os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"), "Qdrant"
        )
        report["sparse_lexical"] = benchmark_sparse_lexical(
            suites["synthetic"] if "synthetic" in suites else next(iter(suites.values())),
            qdrant_url,
            os.environ.get("QDRANT_API_KEY", "local-test-key"),
            args.output,
        )

    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    (args.output / "ablation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.output / "ablation.md").write_text(_render_markdown(report))
    if not args.keep_state:
        import shutil

        shutil.rmtree(args.output / "state", ignore_errors=True)
    print(f"Wrote {args.output / 'ablation.json'} and ablation.md")
    return 0


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# HippocampAI Phase 25 matched ablation report",
        "",
        f"- Profile: `{report.get('profile')}`",
        f"- Dataset: `{report.get('dataset')}`",
        f"- Generated: {report.get('generated_at')}",
        "",
    ]
    engine = report.get("engine")
    if engine:
        prov = engine["provenance"]
        lines += [
            f"- Platform: {prov['platform']} ({prov['processor']}, {prov['cpu_count']} CPUs)",
            f"- Python: {prov['python']}",
            f"- Embedding: `{engine['echo_configuration']['embedding_model']}`",
            f"- Reranker: `{engine['echo_configuration']['reranker_model']}`",
            f"- Commit: `{prov.get('commit')}` run `{prov.get('run_id')}`",
            "",
            "> Synthetic matched ablation workload; no answer-generation LLM. Timings are local/CI",
            "> single-run API timings after warmup, not production-capacity guarantees.",
            "",
        ]
        if engine.get("ingestion"):
            lines += [
                "## Ingestion",
                "",
                "| Suite | Records | Ops/s | P50 ms | P95 ms | RSS growth MB | Embedding texts | Qdrant requests |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for item in engine["ingestion"]:
                c = item["counters"]
                lines.append(
                    f"| {item['suite']} (chunk={item['chunk_words']}) | {item['records']} | {item['ops_per_sec']:.2f} | "
                    f"{item['latency']['p50_ms']:.2f} | {item['latency']['p95_ms']:.2f} | {item['rss_growth_mb']:.2f} | "
                    f"{c['embedding_texts']} | {c['qdrant_total_requests']} |"
                )
            lines.append("")
        lines += [
            "## Retrieval ablations (default budgets)",
            "",
            "| Ablation | Queries | Hit@5 | Recall@5 | MRR@5 | P50 ms | P95 ms | QPS | Rerank pairs/q | Embed calls/q | Qdrant calls/q |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        default_rows = [
            e
            for e in engine["experiments"]
            if e.get("ablation")
            in {
                "vector_only__no_rerank",
                "keyword_only__no_rerank",
                "hybrid__no_rerank",
                "hybrid__with_rerank",
                "graph_off__hybrid_with_rerank",
                "graph_on__graph_hybrid_with_rerank",
                "graph_on__graph_hybrid_no_rerank",
                "telemetry_off",
                "telemetry_on",
            }
        ]
        # Aggregate multi-group suites by mean weighted on query count for readability.
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in default_rows:
            grouped[(row["suite"], row["ablation"])].append(row)
        for (suite, label), rows in sorted(grouped.items()):
            q = sum(r["queries"] for r in rows)

            def wavg(key: str) -> float:
                return sum(r[key] * r["queries"] for r in rows) / q

            p50 = statistics.mean(r["latency"]["p50_ms"] for r in rows)
            p95 = statistics.mean(r["latency"]["p95_ms"] for r in rows)
            qps = sum(r["queries"] for r in rows) / sum(
                r["queries"] / r["queries_per_sec"] for r in rows
            )
            rerank = sum(r["counters"]["reranker_pairs"] for r in rows) / q
            embeds = sum(r["counters"]["embedding_calls"] for r in rows) / q
            qdrant = sum(r["counters"]["qdrant_total_requests"] for r in rows) / q
            lines.append(
                f"| {suite} / {label} | {q} | {wavg('hit_at_5'):.1%} | {wavg('recall_at_5'):.1%} | "
                f"{wavg('mrr_at_5'):.3f} | {p50:.2f} | {p95:.2f} | {qps:.1f} | {rerank:.1f} | {embeds:.2f} | {qdrant:.1f} |"
            )
        lines += [
            "",
            "### Stage latency (mean ms per query, single-group experiments included above)",
            "",
            "| Suite | Ablation | Stages |",
            "|---|---|---|",
        ]
        for (suite, label), rows in sorted(grouped.items()):
            stages: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                for stage, vals in r["stage_latency"].items():
                    stages[stage].append(vals["mean_ms"])
            stage_text = ", ".join(
                f"{stage}={statistics.mean(vals):.2f}" for stage, vals in sorted(stages.items())
            )
            lines.append(f"| {suite} | {label} | {stage_text} |")
        lines += [
            "",
            "## Candidate-count sweep (hybrid, rerank off)",
            "",
            "| Suite | Budget | Recall@5 | P50 ms | P95 ms | Qdrant calls/q |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in sorted(
            [e for e in engine["experiments"] if e.get("ablation") == "candidate_count"],
            key=lambda r: (r["suite"], r["candidate_count"]),
        ):
            lines.append(
                f"| {row['suite']} | {row['candidate_count']} | {row['recall_at_5']:.1%} | "
                f"{row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} | "
                f"{row['counters']['qdrant_total_requests'] / row['queries']:.1f} |"
            )
        lines += [
            "",
            "## Cross-encoder candidate sweep (hybrid, rerank on, top_k_qdrant=200)",
            "",
            "| Suite | Rerank cap | Recall@5 | MRR@5 | P50 ms | P95 ms | Rerank pairs/q | Rerank ms/q |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in sorted(
            [e for e in engine["experiments"] if e.get("ablation") == "rerank_candidates"],
            key=lambda r: (r["suite"], r["rerank_candidate_count"]),
        ):
            lines.append(
                f"| {row['suite']} | {row['rerank_candidate_count']} | {row['recall_at_5']:.1%} | "
                f"{row['mrr_at_5']:.3f} | {row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} | "
                f"{row['counters']['reranker_pairs'] / row['queries']:.1f} | "
                f"{row['counters']['reranker_ms'] / row['queries']:.2f} |"
            )
        lexical_rows = [
            e for e in engine["experiments"] if str(e.get("ablation", "")).startswith("lexical_")
        ]
        if lexical_rows:
            lines += [
                "",
                "## Lexical backend evaluation (rank-BM25 vs SQLite FTS5)",
                "",
                "| Suite | Backend | Mode | Recall@5 | MRR@5 | P50 ms | P95 ms |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
            for row in sorted(lexical_rows, key=lambda r: (r["suite"], r["ablation"])):
                lines.append(
                    f"| {row['suite']} | {row.get('lexical_backend')} | {row['search_mode']} | "
                    f"{row['recall_at_5']:.1%} | {row['mrr_at_5']:.3f} | "
                    f"{row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} |"
                )
        profile_rows = [
            e for e in engine["experiments"] if str(e.get("ablation", "")).startswith("profile_")
        ]
        if profile_rows:
            lines += [
                "",
                "## Retrieval profile evaluation (hybrid + rerank)",
                "",
                "| Suite | Profile | Recall@5 | MRR@5 | P50 ms | P95 ms | Rerank pairs/q |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for row in sorted(profile_rows, key=lambda r: (r["suite"], r["ablation"])):
                lines.append(
                    f"| {row['suite']} | {row.get('retrieval_profile')} | "
                    f"{row['recall_at_5']:.1%} | {row['mrr_at_5']:.3f} | "
                    f"{row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} | "
                    f"{row['counters']['reranker_pairs'] / row['queries']:.1f} |"
                )
        lines += [
            "",
            "## Cold vs warm index (hybrid, rerank off)",
            "",
            "| Suite | Chunk | Cold first query ms | Warm P50 ms | Warm P95 ms |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in engine["cold_warm"]:
            warm = row.get("warm_latency", {})
            lines.append(
                f"| {row['suite']} | {row['chunk_words']} | {row.get('cold_first_query_ms', 0):.2f} | "
                f"{warm.get('p50_ms', 0):.2f} | {warm.get('p95_ms', 0):.2f} |"
            )
        if engine.get("chunk_lengths"):
            lines += [
                "",
                "## Short vs long memory chunks (hybrid + rerank)",
                "",
                "| Chunk variant | Chunk words | Records | Recall@5 | P50 ms | P95 ms | RSS growth MB |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for row in engine["chunk_lengths"]:
                lines.append(
                    f"| {row['ablation']} | {row['chunk_words']} | {row['records']} | {row['recall_at_5']:.1%} | "
                    f"{row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} | {row['rss_growth_mb']:.2f} |"
                )
        if engine.get("experiments"):
            alloc = next(
                (e.get("allocation") for e in engine["experiments"] if e.get("allocation")), None
            )
            if alloc:
                lines += [
                    "",
                    "## Allocation growth (tracemalloc, warm query)",
                    "",
                    f"- Queries measured: {alloc['queries']}",
                    f"- Net growth bytes/query: {alloc['current_growth_bytes_per_query']:.0f}",
                    f"- Peak bytes/query: {alloc['peak_bytes_per_query']:.0f}",
                ]
    sparse = report.get("sparse_lexical")
    if sparse:
        lines += ["", "## Qdrant sparse lexical evaluation", ""]
        if "blocked" in sparse:
            lines.append(f"- BLOCKED: {sparse['blocked']}: {sparse['reason']}")
        else:
            lines += [
                f"- Records/queries: {sparse['records']} / {sparse['queries']}",
                f"- Recall@5: {sparse['recall_at_5']:.1%}, MRR@5: {sparse['mrr_at_5']:.3f}",
                f"- Query P50/P95 ms: {sparse['latency']['p50_ms']:.2f} / {sparse['latency']['p95_ms']:.2f}",
                f"- Ingestion total ms: {sparse['ingest_total_ms']:.2f} (disposable collection `{sparse['collection']}` removed)",
            ]
    metadata = report.get("metadata_store")
    if metadata:
        lines += [
            "",
            "## Metadata store: SQLite vs PostgreSQL",
            "",
            f"Workload: {metadata['workload']}",
            "",
            "| Backend | Mutations | Ops/s | Group P50 ms | Group P95 ms | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in metadata["results"]:
            if "blocked" in row:
                lines.append(f"| {row['backend']} | - | - | - | - | BLOCKED: {row['blocked']} |")
            else:
                lines.append(
                    f"| {row['backend']} | {row['mutations']} | {row['ops_per_sec']:.1f} | "
                    f"{row['group_latency']['p50_ms']:.2f} | {row['group_latency']['p95_ms']:.2f} | ok |"
                )
    cache = report.get("cache_backend")
    if cache:
        lines += [
            "",
            "## Cache backend: local vs Redis",
            "",
            "| Backend | Iterations | Cycles/s | P50 ms | P95 ms | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in cache["results"]:
            if "blocked" in row:
                lines.append(f"| {row['backend']} | - | - | - | - | BLOCKED: {row['blocked']} |")
            else:
                lines.append(
                    f"| {row['backend']} | {row['iterations']} | {row['cache_cycles_per_sec']:.1f} | "
                    f"{row['latency']['p50_ms']:.2f} | {row['latency']['p95_ms']:.2f} | ok |"
                )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

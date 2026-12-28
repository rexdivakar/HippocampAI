"""Controlled retrieval latency breakdown for P95 causality analysis.

Runs a fixed actual-dataset LongMemEval-S subset in isolated disposable
collections while separating:
  * cold initialization (model/collection/index warm-up) from steady state,
  * host load (optional synthetic CPU burner) and process CPU utilization,
  * reranker device/backend and queue-vs-inference time from stats/stages,
  * retriever stage durations (embedding, vector search, BM25, sync, rerank, etc.).

This is a diagnostic engineering benchmark, not a replacement for the full
clean-commit certification runs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

MAP_FIELDS = ("p50", "p90", "p95", "p99", "max", "mean")


def _burn_cpu(stop: Any) -> None:
    value = 1
    while not stop.is_set():
        value = (value * 1664525 + 1013904223) & 0xFFFFFFFF


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {field: 0.0 for field in MAP_FIELDS}
    return {
        "count": float(len(values)),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        ).stdout
        return {"commit": commit or None, "dirty": bool(status.strip())}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def build_units(dataset: str, sample: Any, ingest_mode: str) -> list[tuple[list[str], str, str]]:
    units: list[tuple[list[str], str, str]] = []
    if ingest_mode == "session":
        for session in sample.sessions:
            formatted: list[str] = []
            for message in session.messages:
                text = f"{message.speaker}: {message.text}" if message.speaker else message.text
                if message.timestamp:
                    text = f"[{message.timestamp}] {text}"
                formatted.append(text)
            if formatted:
                units.append(
                    (
                        [m.msg_id for m in session.messages],
                        session.session_id,
                        "\n".join(formatted),
                    )
                )
        return units
    for session in sample.sessions:
        for message in session.messages:
            text = f"{message.speaker}: {message.text}" if message.speaker else message.text
            if message.timestamp:
                text = f"[{message.timestamp}] {text}"
            units.append(([message.msg_id], session.session_id, text))
    return units


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("longmemeval", "locomo"), default="longmemeval")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(
            "/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/"
            "phase25-comparison-data/longmemeval.json"
        ),
    )
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default=None, help="Reranker device override (cpu/mps)")
    parser.add_argument("--load", type=int, default=0, help="Number of synthetic CPU burner processes")
    parser.add_argument("--rerank-gating", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from bench.eval.datasets import load_dataset
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config
    from hippocampai.retrieval import retriever as retriever_module

    token = uuid.uuid4().hex[:8]
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    state_dir = output.parent / f"latency_state_{token}"
    state_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        args.dataset, path=str(args.path), source=None
    )
    samples = []
    for sample in dataset.load():
        samples.append(sample)
        if len(samples) >= max(1, int(args.max_samples)):
            break
    ingest_mode = "session" if args.dataset == "longmemeval" else "turn"

    stage_events: dict[str, list[float]] = defaultdict(list)
    original_observe = retriever_module._observe_retrieval_stage

    def _observe(stage: str, started_at: float) -> None:
        stage_events[stage].append(max(0.0, time.perf_counter() - started_at) * 1000.0)
        original_observe(stage, started_at)

    retriever_module._observe_retrieval_stage = _observe
    config = Config(_env_file=None)
    config.qdrant_url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    config.qdrant_api_key = os.environ.get("QDRANT_API_KEY") or None
    config.collection_facts = f"latency38_{token}_facts"
    config.collection_prefs = f"latency38_{token}_prefs"
    config.collection_sessions = f"latency38_{token}_sessions"
    config.sqlite_path = str(state_dir / "auth.db")
    config.jobs_sqlite_path = str(state_dir / "jobs.db")
    config.lexical_db_path = str(state_dir / "lex.db")
    config.graph_persistence_path = str(state_dir / "graph.json")
    config.embed_model = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    config.reranker_model = os.environ.get(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    config.llm_provider = "none"
    config.allow_cloud = False
    config.enable_telemetry = False
    config.enable_scheduler = False
    config.enable_background_tasks = False
    config.cache_backend = "local"
    config.enable_span_vectors = os.environ.get("ENABLE_SPAN_VECTORS", "false").lower() == "true"
    config.rerank_gating = bool(args.rerank_gating)
    config.rerank_pre_confidence_threshold = None
    if args.device:
        config.rerank_device = args.device
    config.rerank_preload = True

    load_procs: list[Any] = []
    load_stop = None
    if int(args.load) > 0:
        ctx = mp.get_context("spawn")
        load_stop = ctx.Event()
        for _ in range(int(args.load)):
            proc = ctx.Process(target=_burn_cpu, args=(load_stop,))
            proc.daemon = True
            proc.start()
            load_procs.append(proc)

    client = MemoryClient(config=config, enable_telemetry=False)
    report: dict[str, Any] = {
        "diagnostic": "controlled latency breakdown (not a certification benchmark)",
        "dataset": args.dataset,
        "dataset_path": str(args.path),
        "ingest_mode": ingest_mode,
        "max_samples": len(samples),
        "device_requested": args.device,
        "synthetic_load_processes": int(args.load),
        "rerank_gating": bool(args.rerank_gating),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git": _git_state(),
        "load_avg_before": list(os.getloadavg()),
        "process_affinity_cpus": os.cpu_count(),
    }
    try:
        load_avg_during = list(os.getloadavg())
        reranker = client.retriever.reranker
        preload_fn = getattr(reranker, "preload", None)
        if callable(preload_fn):
            preload_fn()
        # Ingest each sample under its own disposable user (same as harness).
        ingest_start = time.perf_counter()
        records = 0
        sample_users: list[tuple[str, Any]] = []
        for index, sample in enumerate(samples):
            user_id = f"latency_{token}_{index}"
            sample_users.append((user_id, sample))
            units = build_units(args.dataset, sample, ingest_mode)
            for start in range(0, len(units), 128):
                chunk = units[start : start + 128]
                payload = [
                    {
                        "text": text,
                        "session_id": session_id,
                        "type": "fact",
                        "user_id": user_id,
                    }
                    for _ids, session_id, text in chunk
                ]
                client.add_memories(payload, user_id)
            records += len(units)
        ingest_duration = time.perf_counter() - ingest_start
        report["ingestion"] = {
            "records": records,
            "duration_sec": ingest_duration,
            "records_per_sec": records / max(1e-9, ingest_duration),
        }
        # Build deterministic query set.
        queries: list[tuple[str, str]] = []
        for user_id, sample in sample_users:
            for question in sample.questions[:1]:
                queries.append((user_id, question.question))
            if len(queries) >= int(args.max_queries):
                break
        if not queries:
            raise RuntimeError("No questions available for latency breakdown")

        stage_events.clear()
        cold_start = time.perf_counter()
        first_user, first_query = queries[0]
        cold_results = client.recall(first_query, user_id=first_user, k=10)
        cold_ms = (time.perf_counter() - cold_start) * 1000.0
        report["cold_first_query"] = {
            "latency_ms": cold_ms,
            "results": len(cold_results),
            "was_empty_collection": False,
        }
        report["cold_stages_ms"] = {
            stage: _summary(values) for stage, values in stage_events.items()
        }

        warm_latencies: list[float] = []
        warm_stages: dict[str, list[float]] = defaultdict(list)
        cpu_before = time.process_time()
        wall_before = time.perf_counter()
        for round_index in range(max(1, int(args.repeats))):
            for user_id, query in queries:
                cache = getattr(reranker, "cache", None)
                if cache is not None and hasattr(cache, "clear"):
                    cache.clear()
                stage_events.clear()
                started = time.perf_counter()
                client.recall(query, user_id=user_id, k=10)
                warm_latencies.append((time.perf_counter() - started) * 1000.0)
                for stage, values in stage_events.items():
                    warm_stages[stage].extend(values)
        wall = time.perf_counter() - wall_before
        cpu = time.process_time() - cpu_before
        reranker_stats_fn = getattr(reranker, "stats", None)
        reranker_stats = reranker_stats_fn() if callable(reranker_stats_fn) else {}
        load_avg_after = list(os.getloadavg())
        report.update(
            {
                "load_avg_during": load_avg_during,
                "load_avg_after": load_avg_after,
                "queries": len(queries),
                "repeats": max(1, int(args.repeats)),
                "warm_query_latency_ms": _summary(warm_latencies),
                "warm_stages_ms": {
                    stage: _summary(values) for stage, values in sorted(warm_stages.items())
                },
                "cpu_time_sec": cpu,
                "wall_time_sec": wall,
                "process_cpu_percent": (cpu / wall * 100.0) if wall > 0 else 0.0,
                "process_max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "reranker_stats": {
                    key: reranker_stats.get(key)
                    for key in (
                        "calls",
                        "candidate_pairs",
                        "predict_pairs",
                        "cache_hits",
                        "timeouts",
                        "abandoned",
                        "inflight",
                        "predict_ms",
                        "load_ms",
                        "max_observed_pairs",
                        "device",
                        "backend",
                        "ready",
                        "warming_up",
                    )
                    if key in reranker_stats
                },
                "retrieval_profile": getattr(client.retriever, "profile", None),
                "engine_settings": {
                    key: getattr(config, key, None)
                    for key in (
                        "rerank_device",
                        "rerank_gating",
                        "rerank_pre_confidence_threshold",
                        "rerank_max_candidates",
                        "rerank_balanced_max_candidates",
                        "rerank_deadline_ms",
                        "rerank_max_pair_tokens",
                        "top_k_qdrant",
                        "top_k_final",
                        "enable_span_vectors",
                    )
                },
            }
        )
        output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0
    finally:
        retriever_module._observe_retrieval_stage = original_observe
        if load_stop is not None:
            load_stop.set()
        for proc in load_procs:
            try:
                proc.terminate()
                proc.join(timeout=2)
            except Exception:  # noqa: BLE001
                pass
        try:
            for collection in (
                config.collection_facts,
                config.collection_prefs,
                getattr(client.qdrant, "collection_locks", ""),
                config.collection_sessions,
            ):
                if collection:
                    client.qdrant.delete_collection(collection)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())

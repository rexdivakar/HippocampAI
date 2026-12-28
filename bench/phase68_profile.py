"""Phase 68 scale and concurrency profiling harness.

Profiles the synthetic tenant-isolated keyword retrieval path at multiple
corpus sizes and request concurrency levels. Results are local microbenchmark
evidence, never production-capacity certification. Tiers that cannot run on the
current host (e.g. 1M-10M documents) are recorded as BLOCKED with reasons rather
than estimated/fabricated.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from bench.scalable_retrieval import (
    _NoopEmbedder,
    _NoopReranker,
    _SyntheticQdrant,
    run_scalable_benchmark,
)
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever

SCALE_TIERS = (1_000, 10_000, 100_000, 1_000_000, 10_000_000)
CONCURRENCY_LEVELS = (1, 10, 50, 100)


def _percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered))))
    return float(ordered[index])


def _rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss or 0.0)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 3)


def _build_retriever(tenants: int, memories_per_tenant: int):
    qdrant = _SyntheticQdrant()
    for tenant in range(tenants):
        qdrant.add_tenant(f"tenant-{tenant}", memories_per_tenant)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_NoopEmbedder(),
        reranker=_NoopReranker(),
        top_k_qdrant=100,
        top_k_final=20,
        bm25_max_tenants=max(1, tenants),
    )
    return qdrant, retriever


def run_concurrency_benchmark(
    memories_per_tenant: int,
    *,
    tenants: int = 8,
    concurrency: int = 10,
    queries_per_worker: int = 20,
    verify_isolation: bool = True,
) -> dict[str, Any]:
    """Run concurrent cached keyword retrieval across tenants."""
    if memories_per_tenant <= 0 or tenants <= 0 or concurrency <= 0:
        raise ValueError("memories_per_tenant, tenants and concurrency must be > 0")
    started_build = time.perf_counter()
    _qdrant, retriever = _build_retriever(tenants, memories_per_tenant)
    # Warm every tenant cache before measuring concurrency.
    for tenant in range(tenants):
        user_id = f"tenant-{tenant}"
        retriever.retrieve(
            f"keyword{tenant % 17} unique{user_id}",
            user_id,
            k=5,
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
    warm_duration = time.perf_counter() - started_build

    latencies: list[float] = []
    errors: list[str] = []
    isolation_failures = 0
    completed = 0

    def worker(worker_index: int) -> list[tuple[float, bool]]:
        rows: list[tuple[float, bool]] = []
        for query_index in range(max(1, queries_per_worker)):
            tenant = (worker_index + query_index) % tenants
            user_id = f"tenant-{tenant}"
            query = f"keyword{tenant % 17} unique{user_id}"
            started = time.perf_counter()
            try:
                hits = retriever.retrieve(
                    query,
                    user_id,
                    k=5,
                    search_mode=SearchMode.KEYWORD_ONLY,
                    enable_reranking=False,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
                rows.append(((time.perf_counter() - started) * 1000.0, False))
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            isolated = bool(hits) and all(hit.memory.user_id == user_id for hit in hits)
            rows.append((elapsed_ms, isolated))
        return rows

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker, index) for index in range(concurrency)]
        for future in futures:
            for elapsed_ms, isolated in future.result():
                latencies.append(elapsed_ms)
                completed += 1
                if verify_isolation and not isolated:
                    isolation_failures += 1
    wall_sec = max(0.001, time.perf_counter() - wall_start)
    return {
        "memories_per_tenant": memories_per_tenant,
        "tenants": tenants,
        "documents": memories_per_tenant * tenants,
        "concurrency": concurrency,
        "queries": completed,
        "errors": errors[:20],
        "error_count": len(errors),
        "isolation_failures": isolation_failures,
        "wall_sec": round(wall_sec, 4),
        "warm_build_sec": round(warm_duration, 4),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 4) if latencies else None,
            "p50": round(_percentile(latencies, 0.50) or 0.0, 4) if latencies else None,
            "p95": round(_percentile(latencies, 0.95) or 0.0, 4) if latencies else None,
        },
        "queries_per_second": round(completed / wall_sec, 2),
    }


def run_scale_profile(
    *,
    scale_tiers: Sequence[int] = (1_000, 10_000, 100_000),
    tenants: int = 8,
    queries_per_tenant: int = 5,
    concurrency_levels: Sequence[int] = CONCURRENCY_LEVELS,
    concurrency_documents: int = 10_000,
) -> dict[str, Any]:
    """Run feasible local scale and concurrency tiers with honest blocked tiers."""
    if tenants <= 0:
        raise ValueError("tenants must be > 0")
    scale_rows: list[dict[str, Any]] = []
    executed_tiers: list[int] = []
    blocked_tiers: list[dict[str, Any]] = []
    for documents in scale_tiers:
        if documents < tenants or documents % tenants != 0:
            blocked_tiers.append(
                {
                    "tier": int(documents),
                    "status": "BLOCKED",
                    "reason": (
                        f"tier {documents} is not divisible by tenants={tenants}; "
                        "choose a divisible document count for the synthetic tenant harness"
                    ),
                }
            )
            continue
        memories_per_tenant = max(1, int(documents // tenants))
        started = time.perf_counter()
        result = run_scalable_benchmark(
            tenants, memories_per_tenant, queries_per_tenant
        )
        result["duration_sec"] = round(time.perf_counter() - started, 4)
        result["peak_rss_mb_after"] = _rss_mb()
        result["tier"] = int(memories_per_tenant * tenants)
        result["status"] = "MEASURED"
        scale_rows.append(result)
        executed_tiers.append(result["tier"])

    concurrency_rows: list[dict[str, Any]] = []
    if concurrency_levels:
        if concurrency_documents % tenants != 0:
            raise ValueError(
                "concurrency_documents must be divisible by tenants for uniform docs"
            )
        memories_per_tenant = max(1, concurrency_documents // tenants)
        for level in concurrency_levels:
            if int(level) <= 0:
                blocked_tiers.append(
                    {
                        "tier": f"concurrency-{level}",
                        "status": "BLOCKED",
                        "reason": "concurrency must be a positive integer",
                    }
                )
                continue
            concurrency_rows.append(
                run_concurrency_benchmark(
                    memories_per_tenant,
                    tenants=tenants,
                    concurrency=int(level),
                    queries_per_worker=20,
                )
            )

    for tier in SCALE_TIERS:
        if tier in executed_tiers:
            continue
        if any(row.get("tier") == tier for row in blocked_tiers):
            continue
        blocked_tiers.append(
            {
                "tier": tier,
                "status": "BLOCKED",
                "reason": (
                    "not executed in this local profile; million-to-ten-million "
                    "document tiers require dedicated/cluster memory and time "
                    "budgets. Re-run this harness with explicit scale tiers on "
                    "an isolated host; no estimated score is reported here."
                ),
            }
        )
    return {
        "schema": "hippocampai-phase68-scale-concurrency-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": os.getenv("GITHUB_SHA"),
        "command": "python -m bench.phase68_profile",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hardware": {
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "workload": (
            "synthetic tenant-isolated per-tenant BM25 cache / keyword retrieval "
            "microbenchmark (in-memory Qdrant stub, no embedding/reranker)"
        ),
        "disclaimer": (
            "Synthetic microbenchmark only; not an end-to-end Qdrant vector/reranker "
            "capacity certification. Blocked tiers are explicit and not estimated."
        ),
        "planned_scale_tiers": list(SCALE_TIERS),
        "measured_scale_tiers": executed_tiers,
        "blocked_tiers": blocked_tiers,
        "scale": scale_rows,
        "concurrency": concurrency_rows,
        "peak_rss_mb": _rss_mb(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers", default="1000,10000,100000")
    parser.add_argument("--tenants", type=int, default=8)
    parser.add_argument("--queries-per-tenant", type=int, default=5)
    parser.add_argument("--concurrency", default="1,10,50,100")
    parser.add_argument("--concurrency-documents", type=int, default=10_000)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    tiers = [int(part.strip()) for part in args.tiers.split(",") if part.strip()]
    levels = [int(part.strip()) for part in args.concurrency.split(",") if part.strip()]
    payload = run_scale_profile(
        scale_tiers=tiers,
        tenants=args.tenants,
        queries_per_tenant=args.queries_per_tenant,
        concurrency_levels=levels,
        concurrency_documents=args.concurrency_documents,
    )
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

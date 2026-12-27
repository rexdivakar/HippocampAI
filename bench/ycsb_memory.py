"""YCSB-inspired mixed memory-operation workload against the public SDK.

Adapts classic YCSB core workloads (read/update/insert/scan ratios) to memory
operations so insert/read/update paths can be profiled under a stable mix:

- read   -> ``recall(query, user_id, k=5)``
- insert -> ``remember(text, user_id, session_id, type='fact')``
- update -> ``update_memory(memory_id, text=...)``
- scan   -> ``recall`` with a non-selective query and larger k (documented adaptation)

This is YCSB-*inspired*, not the official Java YCSB harness; workloads and
operation latencies are labelled accordingly. Preload is excluded from timing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from bench.batch_ingestion_sweep import _build_client, _git_commit, _git_dirty
from bench.eval.provenance import environment_info, hardware_info
from bench.perf_benchmark import cleanup_sdk_client, summarize

WORKLOADS: dict[str, list[tuple[str, float]]] = {
    "A": [("read", 0.5), ("update", 0.5)],
    "B": [("read", 0.95), ("update", 0.05)],
    "C": [("read", 1.0)],
    "D": [("read", 0.95), ("insert", 0.05)],
    "E": [("read", 0.05), ("scan", 0.95)],
    "F": [("read", 0.5), ("update", 0.5)],
}


def choose_operation(rng: random.Random, workload: str) -> str:
    mix = WORKLOADS[workload.upper()]
    draw = rng.random()
    cumulative = 0.0
    for name, weight in mix:
        cumulative += weight
        if draw <= cumulative:
            return name
    return mix[-1][0]


def _preload(client: Any, user: str, recordcount: int, token: str) -> list[tuple[str, str]]:
    rows = [
        {
            "text": (
                f"YCSB memory user {user} record {index} token-{token}-{index}: "
                f"profile setting value {index % 97} category cat{index % 11}."
            ),
            "user_id": user,
            "session_id": f"ycsb-{index // 50}",
            "type": "fact",
        }
        for index in range(recordcount)
    ]
    memories: list[Any] = []
    batch_add = getattr(client, "add_memories", None)
    if callable(batch_add):
        for start in range(0, len(rows), 64):
            chunk = rows[start : start + 64]
            memories.extend(batch_add(chunk, user_id=user))
    else:  # pragma: no cover - fallback adapter contract
        for row in rows:
            memories.append(client.remember(row["text"], user_id=user, session_id=row["session_id"]))
    return [(str(memory.id), str(memory.text)) for memory in memories if memory is not None]


def run_ycsb(
    *,
    output_dir: Path,
    workload: str = "A",
    recordcount: int = 100,
    operationcount: int = 200,
    concurrency: int = 1,
    seed: int = 0,
    embed_model: str = "BAAI/bge-small-en-v1.5",
) -> dict[str, Any]:
    workload = workload.upper()
    if workload not in WORKLOADS:
        raise ValueError(f"Unknown workload '{workload}'; choose from {sorted(WORKLOADS)}")
    if recordcount <= 0 or operationcount <= 0 or concurrency <= 0:
        raise ValueError("recordcount, operationcount and concurrency must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    client, config = _build_client(
        output_dir, token, embed_model, collection_prefix="ycsb"
    )
    try:
        user = f"ycsb-{token}"
        preload_started = time.perf_counter()
        records = _preload(client, user, recordcount, token)
        preload_duration = time.perf_counter() - preload_started
        if not records:
            raise RuntimeError("YCSB preload created no memory records")
        rng = random.Random(seed)
        operations: list[tuple[str, str, int]] = []
        original_ids = [memory_id for memory_id, _ in records]
        for op_index in range(operationcount):
            operation = choose_operation(rng, workload)
            if operation in {"read", "scan"}:
                record_index = rng.randrange(len(records))
                query = records[record_index][1]
                operations.append((operation, query, record_index))
            elif operation == "update":
                record = rng.choice(original_ids)
                operations.append((operation, record, op_index))
            else:
                operations.append((operation, f"new ycsb record {token}-{op_index}", op_index))

        def execute(item: tuple[str, str, int]) -> dict[str, Any]:
            operation, value, aux = item
            started = time.perf_counter()
            error: Optional[str] = None
            try:
                if operation == "read":
                    client.recall(query=value, user_id=user, k=5)
                elif operation == "scan":
                    client.recall(query=value, user_id=user, k=20)
                elif operation == "insert":
                    client.remember(
                        value,
                        user_id=user,
                        session_id=f"ycsb-new-{aux}",
                        type="fact",
                    )
                elif operation == "update":
                    updated = client.update_memory(
                        memory_id=value,
                        text=f"updated ycsb record {token} op {aux} value {aux % 31}",
                    )
                    if updated is None:
                        raise RuntimeError("update_memory returned None")
                else:  # pragma: no cover - validated above
                    raise RuntimeError(f"Unsupported operation {operation}")
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            return {
                "operation": operation,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
                "error": error,
            }

        started = time.perf_counter()
        if concurrency == 1:
            outcomes = [execute(item) for item in operations]
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                outcomes = list(pool.map(execute, operations))
        wall_seconds = time.perf_counter() - started
    finally:
        try:
            cleanup_sdk_client(client, config)
        except Exception:  # noqa: BLE001
            pass

    by_operation: dict[str, dict[str, Any]] = {}
    for operation in ("read", "update", "insert", "scan"):
        latencies = [item["latency_ms"] for item in outcomes if item["operation"] == operation]
        errors = sum(1 for item in outcomes if item["operation"] == operation and item["error"])
        if latencies:
            by_operation[operation] = {
                "count": len(latencies),
                "errors": errors,
                "latency_ms": summarize(latencies),
            }
    error_samples = [item["error"] for item in outcomes if item["error"]][:10]
    total_errors = sum(1 for item in outcomes if item["error"])
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suite": "ycsb_inspired_memory_workload",
        "label": "adapted_local_preliminary",
        "commit": os.environ.get("GITHUB_SHA") or _git_commit(),
        "dirty": _git_dirty(),
        "hardware": hardware_info(),
        "environment": environment_info(),
        "config": {
            "workload": workload,
            "operation_mix": [
                {"operation": name, "weight": weight} for name, weight in WORKLOADS[workload]
            ],
            "recordcount": recordcount,
            "operationcount": operationcount,
            "concurrency": concurrency,
            "seed": seed,
            "embed_model": embed_model,
            "llm_provider": "none",
            "enable_reranking": False,
            "scan_adaptation": "recall with non-selective query, k=20",
        },
        "preload": {
            "records": len(records),
            "duration_sec": preload_duration,
            "records_per_sec": len(records) / preload_duration if preload_duration > 0 else 0.0,
        },
        "operations": {
            "total": len(outcomes),
            "errors": total_errors,
            "error_samples": error_samples,
            "wall_seconds": wall_seconds,
            "throughput_ops_per_sec": len(outcomes) / wall_seconds if wall_seconds > 0 else 0.0,
            "latency_ms": summarize([item["latency_ms"] for item in outcomes]),
            "by_operation": by_operation,
        },
    }
    (output_dir / "ycsb.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(report, output_dir / "ycsb.csv")
    (output_dir / "ycsb.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _write_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "operation",
        "count",
        "errors",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for operation, values in sorted(report["operations"]["by_operation"].items()):
            latency = values.get("latency_ms") or {}
            writer.writerow(
                {
                    "operation": operation,
                    "count": values.get("count"),
                    "errors": values.get("errors"),
                    "p50_ms": latency.get("p50_ms"),
                    "p95_ms": latency.get("p95_ms"),
                    "p99_ms": latency.get("p99_ms"),
                    "mean_ms": latency.get("mean_ms"),
                }
            )


def _render_markdown(report: dict[str, Any]) -> str:
    ops = report["operations"]
    lines = [
        "# YCSB-inspired memory workload",
        "",
        f"- Label: `{report['label']}` (YCSB-inspired adaptation, not official Java YCSB)",
        f"- Workload: `{report['config']['workload']}` mix "
        f"{report['config']['operation_mix']}",
        f"- Commit: `{report['commit']}` (dirty={report['dirty']})",
        f"- Records preloaded: {report['preload']['records']} "
        f"({report['preload']['records_per_sec']:.1f} records/s)",
        f"- Operations: {ops['total']} at concurrency {report['config']['concurrency']}, "
        f"errors {ops['errors']}, throughput {ops['throughput_ops_per_sec']:.1f} ops/s",
        f"- Overall P50/P95/P99 ms: {fmt(ops['latency_ms'].get('p50_ms'))} / "
        f"{fmt(ops['latency_ms'].get('p95_ms'))} / {fmt(ops['latency_ms'].get('p99_ms'))}",
        "",
        "| Operation | Count | Errors | P50 ms | P95 ms | P99 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for operation, values in sorted(ops["by_operation"].items()):
        latency = values.get("latency_ms") or {}
        lines.append(
            f"| {operation} | {values['count']} | {values['errors']} | "
            f"{fmt(latency.get('p50_ms'))} | {fmt(latency.get('p95_ms'))} | "
            f"{fmt(latency.get('p99_ms'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.2f}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="YCSB-inspired memory workload")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="A")
    parser.add_argument("--recordcount", type=int, default=100)
    parser.add_argument("--operationcount", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--embed-model", default=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    )
    args = parser.parse_args(argv)
    report = run_ycsb(
        output_dir=args.output,
        workload=args.workload,
        recordcount=args.recordcount,
        operationcount=args.operationcount,
        concurrency=args.concurrency,
        seed=args.seed,
        embed_model=args.embed_model,
    )
    print(
        json.dumps(
            {
                "workload": report["config"]["workload"],
                "operations": report["operations"]["total"],
                "errors": report["operations"]["errors"],
                "throughput_ops_per_sec": report["operations"]["throughput_ops_per_sec"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

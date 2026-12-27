"""Batch ingestion sweep for the public HippocampAI SDK.

Runs the same deterministic workload through single-record ``remember`` and
``MemoryClient.add_memories`` chunks of 1/10/32/64/128/256/1024 records. Records
stage timings (embedding, Qdrant, remaining consistency/state work), batch
latency distribution, post-batch time-to-searchable probe, throughput, failures
and full reproducibility provenance. The engine runs with ``LLM_PROVIDER=none``
so no extraction LLM calls are included.

Example:
    QDRANT_URL=http://127.0.0.1:6333 \\
    python -m bench.batch_ingestion_sweep --output /tmp/batch-sweep \\
        --records 1024 --batch-sizes 1,10,32,64,128,256,1024
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from bench.eval.provenance import environment_info, hardware_info
from bench.perf_benchmark import _set_config_field, cleanup_sdk_client, percentile, summarize


def _build_client(
    output_dir: Path,
    token: str,
    embed_model: str,
    collection_prefix: str = "batch_sweep",
) -> tuple[Any, Any]:
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    config = Config()
    config.qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    config.qdrant_api_key = os.environ.get("QDRANT_API_KEY") or None
    config.collection_facts = f"{collection_prefix}_{token}_facts"
    config.collection_prefs = f"{collection_prefix}_{token}_prefs"
    _set_config_field(config, "collection_sessions", f"{collection_prefix}_{token}_sessions")
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_model = embed_model
    config.sqlite_path = str(output_dir / "state" / f"batch_{token}.sqlite")
    _set_config_field(config, "lexical_db_path", str(output_dir / "state" / f"lexical_{token}.db"))
    _set_config_field(
        config, "graph_persistence_path", str(output_dir / "state" / f"graph_{token}.json")
    )
    _set_config_field(config, "enable_scheduler", False)
    _set_config_field(config, "enable_background_tasks", False)
    _set_config_field(config, "enable_reranking", False)
    config.retrieval_profile = "balanced"
    Path(config.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    client = MemoryClient(config=config)
    return client, config


def _make_rows(user: str, count: int, token: str) -> list[dict[str, Any]]:
    topics = ["tea", "hiking", "pasta", "jazz", "gardening", "cycling", "photography", "chess"]
    return [
        {
            "text": (
                f"Batch sweep user {user} record {index} unique-{token}-{index}: "
                f"likes {topics[index % len(topics)]} and prefers option {index % 13}."
            ),
            "user_id": user,
            "session_id": f"sweep-{index // 32}",
            "type": "fact",
        }
        for index in range(count)
    ]


def _probe_searchable(client: Any, user: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    target = rows[-1]["text"]
    marker = f"unique-{target.split('unique-', 1)[1].split(':', 1)[0]}"
    started = time.perf_counter()
    try:
        results = client.recall(query=target, user_id=user, k=5)
        latency_ms = (time.perf_counter() - started) * 1000.0
        texts = [str(item.memory.text) for item in results]
        return {
            "found": any(marker in text for text in texts),
            "latency_ms": latency_ms,
            "returned": len(texts),
        }
    except Exception as exc:  # noqa: BLE001 - explicit failure accounting
        return {
            "found": False,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "returned": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _single_remember_run(
    client: Any, *, records: int, tokens: list[str], token: str
) -> dict[str, Any]:
    user = f"sweep-single-{token}"
    rows = _make_rows(user, records, tokens[0])
    latencies: list[float] = []
    failures = 0
    started = time.perf_counter()
    for row in rows:
        item_started = time.perf_counter()
        try:
            client.remember(
                row["text"],
                user_id=user,
                session_id=row["session_id"],
                type=row["type"],
            )
        except Exception:  # noqa: BLE001
            failures += 1
        latencies.append((time.perf_counter() - item_started) * 1000.0)
    duration = time.perf_counter() - started
    probe = _probe_searchable(client, user, rows)
    return {
        "mode": "single_remember",
        "batch_size": 1,
        "records": records,
        "failures": failures,
        "duration_sec": duration,
        "records_per_sec": records / duration if duration > 0 else 0.0,
        "batch_latency_ms": summarize(latencies),
        "time_to_searchable_ms": probe.get("latency_ms"),
        "searchable_probe": probe,
        "stage_timing_ms": {"embedding_ms": None, "qdrant_ms": None, "other_ms": None},
    }


def _batch_run(client: Any, *, records: int, batch_size: int, token: str) -> dict[str, Any]:
    user = f"sweep-batch-{batch_size}-{token}"
    rows = _make_rows(user, records, f"{token}-{batch_size}")
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    latencies: list[float] = []
    probe_latencies: list[float] = []
    embedding_ms = 0.0
    qdrant_ms = 0.0
    failures = 0
    counters = getattr(client, "_batch_sweep_counters", None)
    started = time.perf_counter()
    for batch in batches:
        before_embed = 0.0
        before_qdrant = 0.0
        if counters is not None:
            before_embed = counters.embedding_ms
            before_qdrant = sum(counters.qdrant_ms.values())
        batch_started = time.perf_counter()
        try:
            client.add_memories(batch, user_id=user)
        except Exception:  # noqa: BLE001
            failures += len(batch)
        latencies.append((time.perf_counter() - batch_started) * 1000.0)
        if counters is not None:
            embedding_ms += counters.embedding_ms - before_embed
            qdrant_ms += sum(counters.qdrant_ms.values()) - before_qdrant
        probe = _probe_searchable(client, user, batch)
        if probe.get("latency_ms") is not None:
            probe_latencies.append(float(probe["latency_ms"]))
    wall_duration = time.perf_counter() - started
    ingest_duration = sum(latencies) / 1000.0
    final_probe = _probe_searchable(client, user, rows)
    other_ms = max(0.0, ingest_duration * 1000.0 - embedding_ms - qdrant_ms)
    return {
        "mode": "batch_add_memories",
        "batch_size": batch_size,
        "records": records,
        "batches": len(batches),
        "failures": failures,
        "duration_sec": ingest_duration,
        "wall_duration_with_probes_sec": wall_duration,
        "records_per_sec": records / ingest_duration if ingest_duration > 0 else 0.0,
        "batch_latency_ms": summarize(latencies),
        "time_to_searchable_ms": final_probe.get("latency_ms"),
        "batch_probe_p50_ms": percentile(probe_latencies, 0.50) if probe_latencies else None,
        "batch_probe_p95_ms": percentile(probe_latencies, 0.95) if probe_latencies else None,
        "searchable_probe": final_probe,
        "stage_timing_ms": {
            "embedding_ms": embedding_ms if counters is not None else None,
            "qdrant_ms": qdrant_ms if counters is not None else None,
            "other_ms": other_ms if counters is not None else None,
        },
    }


def _instrument_client(client: Any) -> Any:
    """Attach lightweight timing counters around embedder/Qdrant calls."""
    from bench.perf_benchmark import Counters, InstrumentedEmbedder, InstrumentedQdrant

    counters = Counters()
    if getattr(client, "embedder", None) is not None:
        client.embedder = InstrumentedEmbedder(client.embedder, counters)
        client.retriever.embedder = client.embedder
    if getattr(client, "qdrant", None) is not None:
        client.qdrant = InstrumentedQdrant(client.qdrant, counters)
        client.retriever.qdrant = client.qdrant
    setattr(client, "_batch_sweep_counters", counters)
    return counters


def run_sweep(
    *,
    output_dir: Path,
    records: int = 1024,
    batch_sizes: tuple[int, ...] = (1, 10, 32, 64, 128, 256, 1024),
    embed_model: str = "BAAI/bge-small-en-v1.5",
) -> dict[str, Any]:
    if records <= 0:
        raise ValueError("records must be positive")
    if any(size <= 0 for size in batch_sizes):
        raise ValueError("batch sizes must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:12]
    client, config = _build_client(output_dir, token, embed_model)
    try:
        _instrument_client(client)
        baseline = _single_remember_run(
            client, records=records, tokens=[uuid.uuid4().hex[:8]], token=token
        )
        sweep: list[dict[str, Any]] = []
        for batch_size in batch_sizes:
            sweep.append(
                _batch_run(
                    client, records=records, batch_size=batch_size, token=token
                )
            )
    finally:
        try:
            cleanup_sdk_client(client, config)
        except Exception:  # noqa: BLE001
            pass

    best_throughput = max(
        [baseline["records_per_sec"]] + [item["records_per_sec"] for item in sweep]
    )
    speedup = (
        best_throughput / baseline["records_per_sec"]
        if baseline["records_per_sec"] > 0
        else None
    )
    target_status = (
        "PASS"
        if speedup is not None and speedup >= 5.0 and best_throughput >= 100.0
        else "FAIL"
    )
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": os.environ.get("GITHUB_SHA")
        or _git_commit(),
        "dirty": _git_dirty(),
        "platform": platform.platform(),
        "hardware": hardware_info(),
        "environment": environment_info(),
        "config": {
            "embed_model": embed_model,
            "llm_provider": "none",
            "enable_reranking": False,
            "retrieval_profile": "balanced",
            "mutation_coordination": getattr(config, "enable_mutation_coordination", None),
            "enable_graph_retrieval": getattr(config, "enable_graph_retrieval", None),
            "records": records,
            "batch_sizes": list(batch_sizes),
        },
        "baseline": baseline,
        "sweep": sweep,
        "summary": {
            "best_records_per_sec": best_throughput,
            "speedup_vs_single_remember": speedup,
            "target_min_speedup": 5.0,
            "target_min_records_per_sec": 100.0,
            "target_status": target_status,
            "failures": baseline["failures"] + sum(item["failures"] for item in sweep),
        },
    }
    (output_dir / "batch_sweep.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(report, output_dir / "batch_sweep.csv")
    (output_dir / "batch_sweep.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _git_commit() -> Optional[str]:
    try:
        import subprocess

        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
        return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> Optional[bool]:
    try:
        import subprocess

        proc = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=False
        )
        return bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _write_csv(report: dict[str, Any], path: Path) -> None:
    fields = [
        "mode",
        "batch_size",
        "records",
        "failures",
        "duration_sec",
        "records_per_sec",
        "p50_batch_ms",
        "p95_batch_ms",
        "time_to_searchable_ms",
        "embedding_ms",
        "qdrant_ms",
        "other_ms",
        "probe_found",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in [report["baseline"], *report["sweep"]]:
            latency = item.get("batch_latency_ms") or {}
            stage = item.get("stage_timing_ms") or {}
            writer.writerow(
                {
                    "mode": item["mode"],
                    "batch_size": item["batch_size"],
                    "records": item["records"],
                    "failures": item["failures"],
                    "duration_sec": item["duration_sec"],
                    "records_per_sec": item["records_per_sec"],
                    "p50_batch_ms": latency.get("p50_ms"),
                    "p95_batch_ms": latency.get("p95_ms"),
                    "time_to_searchable_ms": item.get("time_to_searchable_ms"),
                    "embedding_ms": stage.get("embedding_ms"),
                    "qdrant_ms": stage.get("qdrant_ms"),
                    "other_ms": stage.get("other_ms"),
                    "probe_found": (item.get("searchable_probe") or {}).get("found"),
                }
            )


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Batch ingestion sweep",
        "",
        f"- Commit: `{report['commit']}` (dirty={report['dirty']})",
        f"- Generated: {report['generated_at']}",
        f"- Records per run: {report['config']['records']}",
        f"- Embedding model: `{report['config']['embed_model']}`",
        f"- LLM provider: `{report['config']['llm_provider']}` (extraction disabled)",
        f"- Reranking: `{report['config']['enable_reranking']}`",
        f"- Target status: **{report['summary']['target_status']}** "
        f"(speedup {fmt(report['summary']['speedup_vs_single_remember'], 2)}x vs single "
        f"remember, best {fmt(report['summary']['best_records_per_sec'], 1)} records/s)",
        "",
        "| Mode | Batch size | Records | records/s | P50/P95 batch ms | Time-to-searchable ms | Embedding / Qdrant / Other ms | Failures | Probe found |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |",
    ]
    for item in [report["baseline"], *report["sweep"]]:
        latency = item.get("batch_latency_ms") or {}
        stage = item.get("stage_timing_ms") or {}
        lines.append(
            f"| {item['mode']} | {item['batch_size']} | {item['records']} | "
            f"{fmt(item['records_per_sec'], 1)} | "
            f"{fmt(latency.get('p50_ms'), 1)} / {fmt(latency.get('p95_ms'), 1)} | "
            f"{fmt(item.get('time_to_searchable_ms'), 1)} | "
            f"{fmt(stage.get('embedding_ms'), 1)} / {fmt(stage.get('qdrant_ms'), 1)} / "
            f"{fmt(stage.get('other_ms'), 1)} | {item['failures']} | "
            f"{(item.get('searchable_probe') or {}).get('found')} |"
        )
    lines += [
        "",
        "Time-to-searchable probes issue a public recall immediately after the final batch; "
        "the per-stage split is instrumented around embedding and Qdrant calls. Enrichment "
        "LLM extraction is disabled (LLM_PROVIDER=none) and consistency/graph hooks remain on.",
        "",
    ]
    return "\n".join(lines)


def fmt(value: Any, decimals: int = 1) -> str:
    return "-" if value is None else f"{float(value):.{decimals}f}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Batch ingestion sweep for HippocampAI SDK")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--batch-sizes", default="1,10,32,64,128,256,1024")
    parser.add_argument(
        "--embed-model", default=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    )
    args = parser.parse_args(argv)
    sizes = tuple(int(part.strip()) for part in args.batch_sizes.split(",") if part.strip())
    report = run_sweep(
        output_dir=args.output,
        records=args.records,
        batch_sizes=sizes,
        embed_model=args.embed_model,
    )
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

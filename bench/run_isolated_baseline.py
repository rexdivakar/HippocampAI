"""Run the deterministic memory-comparison smoke workload on isolated services.

This reuses the retrieval/scoring protocol from :mod:`bench.compare_memory`
without weakening the published CI comparison's localhost-only guard. It is for
baseline/profiling runs against an explicitly provided Qdrant + Redis instance.

Safety:
- Reads QDRANT_URL, QDRANT_API_KEY, REDIS_URL (API key may be empty for a local unauthenticated server).
- Non-loopback services require ``BASELINE_ALLOW_REMOTE=1``.
- Uses a unique collection namespace and removes only collections created by
  this run (never pre-existing collections).
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from bench import compare_memory


def _host(url: str) -> str:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower()


def _is_local_host(host: str) -> bool:
    return host in {"localhost", "127.0.0.1", "::1"}


def validate_service_config() -> tuple[str, str, str]:
    """Return (qdrant_url, qdrant_api_key, redis_url) after isolation checks."""
    qdrant_url = os.environ.get("QDRANT_URL", "").rstrip("/")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY", "")
    redis_url = os.environ.get("REDIS_URL", "")
    if not qdrant_url or not redis_url:
        raise SystemExit("QDRANT_URL and REDIS_URL are required")
    remote = not _is_local_host(_host(qdrant_url)) or not _is_local_host(_host(redis_url))
    if remote and os.environ.get("BASELINE_ALLOW_REMOTE") != "1":
        raise SystemExit(
            "Refusing non-loopback services without explicit BASELINE_ALLOW_REMOTE=1 "
            "(use a disposable/test instance only)"
        )
    return qdrant_url, qdrant_api_key, redis_url


def cleanup_created_collections(client: Any, before: set[str], namespace: str) -> list[str]:
    """Delete only collections created by this run.

    Never deletes pre-existing collections or collections outside the run's
    namespace/allowed app fixed names.
    """
    after = {c.name for c in client.get_collections().collections}
    fixed = {"hippocampai_sessions", "hippocampai_bitemporal_facts"}
    removable = [
        name for name in sorted(after - before) if name.startswith(f"{namespace}_") or name in fixed
    ]
    for name in removable:
        client.delete_collection(collection_name=name)
    return removable


class IsolatedHippocamp(compare_memory.Hippocamp):
    """HippocampAI adapter configured for an isolated collection namespace."""

    def __init__(self, qdrant_url: str, qdrant_api_key: str, namespace: str) -> None:
        from hippocampai import MemoryClient

        self.client = MemoryClient(
            qdrant_url=qdrant_url,
            qdrant_api_key=qdrant_api_key or None,
            collection_facts=f"{namespace}_facts",
            collection_prefs=f"{namespace}_prefs",
            llm_provider="none",
            allow_cloud=False,
            user_auth=False,
            enable_telemetry=False,
        )


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _category_summary(evidence: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in evidence:
        grouped.setdefault(str(item["category"]), []).append(item)
    output: dict[str, dict[str, float]] = {}
    for category, items in sorted(grouped.items()):
        count = len(items)
        output[category] = {
            "queries": count,
            "hit_at_5": sum(i["hit_at_5"] for i in items) / count,
            "recall_at_5": sum(i["recall_at_5"] for i in items) / count,
            "mrr_at_5": sum(i["mrr_at_5"] for i in items) / count,
        }
    return output


def _render_markdown(report: dict[str, Any]) -> str:
    suite = report["suites"]["synthetic"]
    lines = [
        "# Isolated baseline smoke report",
        "",
        f"- **Timestamp:** {report['timestamp']}",
        f"- **Commit:** `{report['commit']}`",
        f"- **Profile:** {report['profile']} (seed {report['seed']}, K={report['k']})",
        f"- **Embedding:** {report['embedding']}",
        f"- **Python/platform:** {report['python']} / {report['platform']}",
        f"- **Qdrant:** {report['qdrant_scope']} (version {report['qdrant_version']})",
        f"- **Redis:** {report['redis_scope']} DB {report['redis_db']}",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Records | {suite['records']} |",
        f"| Queries | {suite['queries']} |",
        f"| Evidence Recall@5 | {suite['recall_at_5']:.4f} |",
        f"| Hit@5 | {suite['hit_at_5']:.4f} |",
        f"| MRR@5 | {suite['mrr_at_5']:.4f} |",
        f"| Retrieval P50 (ms) | {suite['latency_p50_ms']:.2f} |",
        f"| Retrieval P95 (ms) | {suite['latency_p95_ms']:.2f} |",
        f"| Ingestion (ops/sec) | {suite['ingest_ops_sec']:.2f} |",
        f"| Unmapped/returned hits | {suite['unmapped_hits']} / {suite['returned_hits']} |",
        f"| Isolation passed | {report['isolation_passed']} |",
        "",
        "## By category",
        "",
        "| Category | Queries | Recall@5 | Hit@5 | MRR@5 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for category, values in suite["by_category"].items():
        lines.append(
            f"| {category} | {values['queries']} | {values['recall_at_5']:.4f} | "
            f"{values['hit_at_5']:.4f} | {values['mrr_at_5']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Storage audit",
            "",
            "```json",
            json.dumps(suite["storage_audits"], indent=2, sort_keys=True),
            "```",
            "",
            "This is a synthetic smoke workload, not a production-capacity claim.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/phase2-baseline-smoke"),
        help="Output path prefix for .json and .md reports",
    )
    parser.add_argument("--namespace", default=None, help="Unique collection namespace")
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Optional directory for ingest/recall cProfile outputs",
    )
    args = parser.parse_args(argv)

    qdrant_url, qdrant_api_key, redis_url = validate_service_config()
    namespace = args.namespace or f"phase2bench_{uuid.uuid4().hex[:12]}"
    if not namespace.startswith("phase2bench_"):
        raise SystemExit("Namespace must start with 'phase2bench_' for safe cleanup")

    ingest_profile = recall_profile = None
    if args.profile_dir is not None:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
        for label in ("ingest", "recall"):
            for extension in ("prof", "txt"):
                (args.profile_dir / f"{label}.{extension}").unlink(missing_ok=True)
        ingest_profile = cProfile.Profile()
        recall_profile = cProfile.Profile()

    from qdrant_client import QdrantClient

    qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None, timeout=30)
    before = {c.name for c in qdrant.get_collections().collections}
    try:
        backend = IsolatedHippocamp(qdrant_url, qdrant_api_key, namespace)
        if ingest_profile is not None and recall_profile is not None:
            original_add = backend.add
            original_search = backend.search

            def profiled_add(user: Any, text: Any) -> Any:
                return ingest_profile.runcall(original_add, user, text)

            def profiled_search(user: Any, query: Any, k: int) -> Any:
                return recall_profile.runcall(original_search, user, query, k)

            backend.add = profiled_add  # type: ignore[method-assign]
            backend.search = profiled_search  # type: ignore[method-assign]
        suites = {"synthetic": compare_memory.synthetic(args.profile)}
        results = compare_memory.evaluate(backend, suites)
        if args.profile_dir is not None and ingest_profile and recall_profile:
            for label, profile in (("ingest", ingest_profile), ("recall", recall_profile)):
                profile.dump_stats(str(args.profile_dir / f"{label}.prof"))
                stream = io.StringIO()
                stats = pstats.Stats(profile, stream=stream).strip_dirs()
                stats.sort_stats("cumulative").print_stats(40)
                stats.sort_stats("tottime").print_stats(40)
                (args.profile_dir / f"{label}.txt").write_text(stream.getvalue(), encoding="utf-8")
            print(f"Profiles saved in {args.profile_dir}", flush=True)
        qdrant_version = "unknown"
        try:
            headers = {"api-key": qdrant_api_key} if qdrant_api_key else {}
            response = httpx.get(qdrant_url + "/", headers=headers, timeout=10)
            response.raise_for_status()
            qdrant_version = str(response.json().get("version", "unknown"))
        except Exception:  # noqa: BLE001
            pass
        redis_parsed = urlparse(redis_url)
        redis_db = redis_parsed.path.lstrip("/") or "0"
        report: dict[str, Any] = {
            "backend": "hippocampai",
            "profile": args.profile,
            "seed": compare_memory.SEED,
            "k": compare_memory.K,
            "embedding": getattr(backend.client.config, "embed_model", compare_memory.MODEL),
            "embedding_revision": os.getenv("BENCH_MODEL_REV"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "commit": _git("rev-parse", "HEAD"),
            "commit_dirty": bool(_git("status", "--porcelain")),
            "qdrant_scope": "loopback" if _is_local_host(_host(qdrant_url)) else "non-loopback",
            "qdrant_version": qdrant_version,
            "redis_scope": "loopback"
            if _is_local_host(redis_parsed.hostname or "")
            else "non-loopback",
            "redis_db": redis_db,
            "namespace": namespace,
            "isolation_passed": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "suites": results,
        }
        for suite in report["suites"].values():
            suite["by_category"] = _category_summary(suite.get("evidence", []))
        prefix = args.output
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        prefix.with_suffix(".md").write_text(_render_markdown(report), encoding="utf-8")
        print(_render_markdown(report))
        print(f"\nWrote {prefix.with_suffix('.json')} and {prefix.with_suffix('.md')}")
        return 0
    finally:
        removed = cleanup_created_collections(qdrant, before, namespace)
        if removed:
            print(f"Removed run collections: {', '.join(removed)}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())

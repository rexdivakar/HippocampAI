"""Run the Phase 20 scalable per-tenant keyword-retrieval benchmark in CI.

Measures the bounded per-tenant BM25 cache across tenant counts and corpus
sizes. Output is published by the benchmark workflow to the benchmark-results
branch together with rendered SVG graphs.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.scalable_retrieval import run_scalable_benchmark
from hippocampai.utils.time import now_utc


def run_suite() -> dict[str, Any]:
    """Run a compact, reproducible benchmark matrix."""
    cache_by_tenants: list[dict[str, Any]] = []
    for tenants in (4, 8, 16):
        result = run_scalable_benchmark(tenants, 500, 5)
        legacy_scroll_passes = tenants * 2 * (1 + 5)
        result["legacy_scroll_passes"] = legacy_scroll_passes
        result["rebuild_reduction_pct"] = round(
            100 * (1 - result["scroll_passes"] / legacy_scroll_passes), 1
        )
        cache_by_tenants.append(result)

    scale_by_corpus: list[dict[str, Any]] = []
    for memories in (250, 500, 1000, 2000):
        scale_by_corpus.append(run_scalable_benchmark(8, memories, 5))

    return {
        "workload": "synthetic in-memory keyword retrieval with bounded per-tenant BM25 cache",
        "timestamp": now_utc().isoformat(),
        "commit": os.getenv("GITHUB_SHA"),
        "run_url": (
            f"https://github.com/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}"
            if os.getenv("GITHUB_REPOSITORY") and os.getenv("GITHUB_RUN_ID")
            else None
        ),
        "command": "python -m bench.ci_scalable_benchmark",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "disclaimer": (
            "Synthetic BM25-cache microbenchmark; not an end-to-end Qdrant/vector/reranker "
            "result or production-capacity claim."
        ),
        "cache_by_tenants": cache_by_tenants,
        "scale_by_corpus": scale_by_corpus,
    }


def main() -> int:
    if os.getenv("GITHUB_ACTIONS") != "true":
        print("Warning: running outside GitHub Actions; results are local only.", file=sys.stderr)

    report = run_suite()
    Path("phase20-scalable-retrieval.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(f"Generated phase20-scalable-retrieval.json at {datetime.now(timezone.utc).isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

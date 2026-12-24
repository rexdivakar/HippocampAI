"""Isolated performance benchmarks for GitHub Actions."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from uuid import uuid4

from bench.runner import BenchmarkSuite, run_benchmark
from hippocampai.client import MemoryClient
from hippocampai.retrieval.rrf import reciprocal_rank_fusion
from hippocampai.utils.time import now_utc


def main() -> int:
    """Measure memory operations using disposable CI services."""

    # Refuse to operate against production or external databases.
    if (
        os.getenv("GITHUB_ACTIONS") != "true"
        or os.getenv("QDRANT_URL") != "http://127.0.0.1:6333"
        or os.getenv("REDIS_URL") != "redis://127.0.0.1:6379"
    ):
        raise RuntimeError("Benchmarks require isolated GitHub Actions services.")

    token = uuid4().hex[:12]

    suite = BenchmarkSuite(
        name="HippocampAI CI Performance",
        timestamp=now_utc().isoformat(),
        system_info={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "environment": "GitHub Actions isolated containers",
            "qdrant": "1.20.4",
        },
    )

    try:
        # Measure real HippocampAI rank fusion.
        for size in (1000, 10000):
            rank1 = [(f"doc-{i}", 1.0 / (i + 1)) for i in range(size)]
            rank2 = [rank1[0], *reversed(rank1[1:])]

            def fuse():
                result = reciprocal_rank_fusion([rank1, rank2], k=60, c=60)
                if not result or result[0][0] != "doc-0":
                    raise RuntimeError("Incorrect rank fusion result")
                return result

            suite.results.append(
                run_benchmark(
                    name=f"Rank fusion ({size} candidates)",
                    operation=fuse,
                    iterations=100,
                    warmup=5,
                )
            )

        # Initialize the actual HippocampAI memory engine.
        client = MemoryClient(
            qdrant_url="http://127.0.0.1:6333",
            qdrant_api_key=os.environ["QDRANT_API_KEY"],
            collection_facts=f"ci_benchmark_facts_{token}",
            collection_prefs=f"ci_benchmark_prefs_{token}",
            enable_telemetry=False,
        )

        cases = [
            (
                f"benchmark_{token}_{i}",
                f"Benchmark record {i}: preferred editor is VS Code.",
            )
            for i in range(20)
        ]

        pending = iter(cases)
        stored = []

        def ingest():
            user, text = next(pending)

            memory = client.remember(
                text,
                user_id=user,
                type="fact",
                importance=5.0,
            )

            if not memory.id or memory.user_id != user:
                raise RuntimeError("Invalid stored memory")

            stored.append((user, text, memory.id))

        suite.results.append(
            run_benchmark(
                name="Memory ingestion",
                operation=ingest,
                iterations=len(cases),
                warmup=0,
            )
        )

        if len(stored) != len(cases):
            raise RuntimeError("Memory ingestion failed")

        recalls = iter(stored)

        def recall():
            user, text, expected_id = next(recalls)

            results = client.recall(
                text,
                user_id=user,
                k=5,
            )

            if not any(
                result.memory.id == expected_id and result.memory.user_id == user
                for result in results
            ):
                raise RuntimeError("Recall failed to retrieve the expected memory")

        suite.results.append(
            run_benchmark(
                name="Memory recall",
                operation=recall,
                iterations=len(stored),
                warmup=0,
            )
        )

    finally:
        # Preserve partial reports even if a benchmark fails.
        Path("benchmark.json").write_text(json.dumps(suite.to_dict(), indent=2) + "\n")
        Path("benchmark.md").write_text(suite.to_markdown() + "\n")

        print(suite.to_markdown())

    if len(suite.results) != 4:
        return 1

    if any(
        result.errors > 0 or result.operations <= 0 or result.ops_per_second <= 0
        for result in suite.results
    ):
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

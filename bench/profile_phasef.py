"""Generate cProfile hot-spot artifacts for the Phase A-F ingestion/recall paths."""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import time
import uuid
from pathlib import Path

from bench.compare_memory import synthetic
from bench.perf_benchmark import build_sdk_client, cleanup_sdk_client


def _dump_profile(profile: cProfile.Profile, prefix: Path, sort_by: str = "cumulative") -> None:
    profile.dump_stats(str(prefix.with_suffix(".prof")))
    buffer = io.StringIO()
    pstats.Stats(profile, stream=buffer).sort_stats(sort_by).print_stats(40)
    prefix.with_suffix(".txt").write_text(buffer.getvalue())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    embed = os.environ.get("BENCH_MODEL_PATH", "BAAI/bge-small-en-v1.5")
    rerank = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    token = uuid.uuid4().hex[:10]
    client, _counters, meta = build_sdk_client(
        output_dir=args.output,
        token=token,
        qdrant_url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
        qdrant_api_key=os.environ.get("QDRANT_API_KEY", "local-test-key"),
        embed_model=embed,
        reranker_model=rerank,
        profile="balanced",
    )
    config = meta["config"]
    user_id = f"prof-{token}"
    _, rows, queries = synthetic("research")[0]
    try:
        ingest_profile = cProfile.Profile()
        started = time.perf_counter()
        ingest_profile.enable()
        items = [
            {"text": text, "user_id": user_id, "session_id": doc_id, "type": "fact"}
            for doc_id, text in rows
        ]
        client.add_memories(items, user_id=user_id)
        ingest_profile.disable()
        wall_ms = (time.perf_counter() - started) * 1000.0
        _dump_profile(ingest_profile, args.output / "ingest")
        (args.output / "ingest_wall_ms.txt").write_text(f"{wall_ms:.2f}\n")

        client.recall("__warmup__", user_id=user_id, k=5)
        recall_profile = cProfile.Profile()
        started = time.perf_counter()
        recall_profile.enable()
        for query, _gold, _category in queries[:24]:
            client.recall(query, user_id=user_id, k=5)
        recall_profile.disable()
        recall_wall_ms = (time.perf_counter() - started) * 1000.0
        _dump_profile(recall_profile, args.output / "recall")
        (args.output / "recall_wall_ms.txt").write_text(f"{recall_wall_ms:.2f}\n")
        print(f"profiles written to {args.output} (ingest {wall_ms:.1f} ms, recall {recall_wall_ms:.1f} ms)")
    finally:
        cleanup_sdk_client(client, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

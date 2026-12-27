"""Held-out synthetic memory-quality evaluation (Phase 30).

This evaluates entity-fact binding and preference recall on a held-out synthetic
split with names/towns/editors/identifiers disjoint from the Phase 25 ablation
workload, reporting per-category Hit@5/Recall@5/MRR and failure samples. It uses
a disposable collection namespace and never touches existing collections.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from bench.ablation import (
    _cleanup_client_collections,
    build_instrumented_client,
    percentile,
)
from bench.compare_memory import K, normalize, score


def heldout_synthetic(seed: int = 99173, people: int = 40) -> list[tuple[str, str]]:
    """Held-out names, tools, places and order ids (disjoint from smoke/research)."""
    import random

    rng = random.Random(seed)
    names = [
        "Amara Okafor",
        "Benoit Laurent",
        "Chiara Ricci",
        "Daisuke Tanaka",
        "Elif Yilmaz",
        "Farhana Rahman",
        "Gideon Mensah",
        "Hana Novakova",
        "Ibrahim Alves",
        "Jocelyn Park",
        "Kwame Asante",
        "Linh Nguyen",
        "Mateo Silva",
        "Nadia Petrova",
        "Omar Haddad",
        "Priya Deshmukh",
        "Quentin Dubois",
        "Rina Sato",
        "Soren Lindqvist",
        "Tariq Aziz",
        "Uma Krishnan",
        "Viktor Horvat",
        "Wanjiru Mwangi",
        "Xiomara Cruz",
        "Yusuf Demir",
        "Zara Malik",
        "Aarat Patel",
        "Bianca Moretti",
        "Cyrus Rahimi",
        "Delphine Roy",
        "Emeka Nwosu",
        "Freya Berg",
        "Gabriel Santos",
        "Helena Kovač",
        "Idris Bello",
        "Jiwon Han",
        "Katarina Braun",
        "Leonardo Costa",
        "Miriam Cohen",
        "Nicolas Meyer",
    ]
    towns = [
        "Uppsala",
        "Valparaiso",
        "Windhoek",
        "Xalapa",
        "Yerevan",
        "Zagreb",
        "Oaxaca",
        "Puebla",
        "Surat",
        "Kochi",
    ]
    editors = [
        "Lapce",
        "Micro",
        "Nano",
        "Pico",
        "AcmeEdit",
        "Bluefish",
        "Geany",
        "Fresh",
    ]
    rows: list[tuple[str, str]] = []
    queries: list[tuple[str, set[str], str]] = []
    for i in range(min(people, len(names))):
        person = names[i]
        order_id = f"ORD-{88000 + i}-{rng.choice(['ALPHA', 'BETA', 'GAMMA'])}"
        location = rng.choice(towns)
        editor = rng.choice(editors)
        rows.extend(
            [
                (f"held-loc-{i}", f"{person} works in {location}."),
                (f"held-pref-{i}", f"{person} prefers using {editor} for programming."),
                (f"held-order-{i}", f"{person}'s order reference is {order_id}."),
                (
                    f"held-noise-{i}",
                    f"{person} wrote a status note about {rng.choice(['ledger', 'canvas', 'kernel', 'bridge', 'garden'])}.",
                ),
            ]
        )
        queries.extend(
            [
                (f"Where is {person}'s job located?", {f"held-loc-{i}"}, "fact"),
                (f"Which code editor does {person} like best?", {f"held-pref-{i}"}, "preference"),
                (f"What is {person}'s order reference?", {f"held-order-{i}"}, "identifier"),
            ]
        )
    rng.shuffle(rows)
    rng.shuffle(queries)
    return rows, queries


def run_heldout(profile: str, output: Path) -> dict[str, Any]:
    token = uuid.uuid4().hex[:10]
    output.mkdir(parents=True, exist_ok=True)
    people = 12 if profile == "smoke" else 40
    rows, queries = heldout_synthetic(people=people)
    client, counters = build_instrumented_client(
        qdrant_url="http://127.0.0.1:6333",
        qdrant_api_key="local-test-key",
        embed_model="BAAI/bge-small-en-v1.5",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        sqlite_path=output / f"state_{token}.sqlite",
        token=token,
        enable_telemetry=False,
    )
    user_id = f"heldout-{token}"
    text_to_id = {normalize(text): doc_id for doc_id, text in rows}
    try:
        for _doc_id, text in rows:
            client.remember(text, user_id=user_id)
        per_category: dict[str, list[dict[str, float]]] = defaultdict(list)
        misses: list[dict[str, Any]] = []
        latencies: list[float] = []
        for query, gold, category in queries:
            import time

            started = time.perf_counter()
            results = client.recall(query, user_id=user_id, k=K)
            latencies.append((time.perf_counter() - started) * 1000)
            texts = [result.memory.text for result in results]
            ranked = [text_to_id.get(normalize(text)) for text in texts[:K]]
            result_score = score(gold, ranked)
            per_category[category].append(result_score)
            if not result_score["hit_at_5"]:
                misses.append(
                    {
                        "query": query,
                        "category": category,
                        "gold": sorted(gold),
                        "ranked": ranked,
                        "returned": texts[:K],
                    }
                )
    finally:
        _cleanup_client_collections(client)

    def aggregate(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {}
        return {
            "questions": len(items),
            "hit_at_5": statistics.mean(item["hit_at_5"] for item in items),
            "recall_at_5": statistics.mean(item["recall_at_5"] for item in items),
            "mrr_at_5": statistics.mean(item["mrr_at_5"] for item in items),
        }

    overall = aggregate([score_value for values in per_category.values() for score_value in values])
    report: dict[str, Any] = {
        "profile": profile,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "records": len(rows),
        "queries": len(queries),
        "overall": overall,
        "by_category": {category: aggregate(values) for category, values in per_category.items()},
        "preference_misses": len([m for m in misses if m["category"] == "preference"]),
        "misses": misses,
        "latency": {
            "p50_ms": percentile(latencies, 0.50),
            "p95_ms": percentile(latencies, 0.95),
        },
        "config": {
            "profile": client.retriever.profile,
            "bm25_backend": client.retriever.bm25_backend,
        },
    }
    (output / "quality_eval.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Phase 30 held-out synthetic quality evaluation",
        "",
        f"- Profile: `{profile}`; held-out seed `99173`; records: {len(rows)}; queries: {len(queries)}",
        f"- Overall: Hit@5 {overall['hit_at_5']:.1%}, Recall@5 {overall['recall_at_5']:.1%}, "
        f"MRR@5 {overall['mrr_at_5']:.3f}",
        f"- P50/P95 ms: {report['latency']['p50_ms']:.2f} / {report['latency']['p95_ms']:.2f}",
        f"- Preference misses: {report['preference_misses']}",
        "",
        "| Category | Questions | Hit@5 | Recall@5 | MRR@5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, metrics in sorted(report["by_category"].items()):
        lines.append(
            f"| {category} | {metrics['questions']} | {metrics['hit_at_5']:.1%} | "
            f"{metrics['recall_at_5']:.1%} | {metrics['mrr_at_5']:.3f} |"
        )
    if misses:
        lines += ["", "## Missed queries", ""]
        for miss in misses[:10]:
            lines.append(
                f"- `{miss['category']}` query `{miss['query']}`: gold {miss['gold']}, ranked {miss['ranked']}"
            )
    (output / "quality_eval.md").write_text("\n".join(lines) + "\n")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 30 held-out quality evaluation")
    parser.add_argument("--profile", choices=("smoke", "research"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_heldout(args.profile, args.output)
    print(
        json.dumps({"overall": report["overall"], "preference_misses": report["preference_misses"]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

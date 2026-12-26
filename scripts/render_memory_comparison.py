"""Render independently measured comparison results to Markdown, JSON and SVG."""

import argparse
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path

NAMES = {
    "hippocampai": "HippocampAI",
    "mem0": "Mem0 OSS",
    "langgraph": "LangGraph InMemoryStore",
    "graphiti": "Zep/Graphiti OSS (Neo4j)",
    "zep": "Zep Cloud",
}
COLORS = {
    "hippocampai": "#38bdf8",
    "mem0": "#a78bfa",
    "langgraph": "#34d399",
    "graphiti": "#fb923c",
    "zep": "#f472b6",
}
OPTIONAL_BACKENDS = {"zep"}
MARKER = "<!-- HIPPOCAMPAI_COMPARISON_PUBLISHER -->"


def load(input_dir, profile, commit, run_id):
    report = []
    suites = {"synthetic": 48 if profile == "smoke" else 96}
    if profile != "smoke":
        suites["longmemeval"] = 6
    if profile == "research-locomo":
        suites["locomo"] = 40
    for backend in NAMES:
        path = input_dir / f"{backend}.json"
        if not path.exists() and backend in OPTIONAL_BACKENDS:
            continue
        item = json.loads(path.read_text())
        if (
            item["backend"] != backend
            or item["profile"] != profile
            or item["commit"] != commit
            or item["run_id"] != run_id
            or item["isolation_passed"] is not True
            or set(item["suites"]) != set(suites)
        ):
            raise ValueError(f"Invalid run provenance or missing suite: {backend}")
        for suite, count in suites.items():
            row = item["suites"][suite]
            if row["queries"] != count or row["records"] <= 0 or len(row["evidence"]) != count:
                raise ValueError(f"Incomplete workload: {backend}/{suite}")
            for name in ("hit_at_5", "recall_at_5", "mrr_at_5"):
                if not math.isfinite(row[name]) or not 0 <= row[name] <= 1:
                    raise ValueError(f"Invalid score {name}")
            for name in ("latency_p50_ms", "latency_p95_ms", "ingest_ops_sec"):
                if not math.isfinite(row[name]) or row[name] <= 0:
                    raise ValueError(f"Invalid measurement {name}")
        report.append(item)
    if not report:
        raise ValueError("No comparison backend results found")
    first = report[0]
    for other in report[1:]:
        for key in ("embedding", "embedding_revision", "dataset_sha256"):
            if first[key] != other[key]:
                raise ValueError(f"Incomparable {key}")
        for suite in suites:
            left, right = first["suites"][suite], other["suites"][suite]
            if left["records"] != right["records"]:
                raise ValueError(f"Different record counts: {suite}")
            for a, b in zip(left["evidence"], right["evidence"]):
                if any(a[k] != b[k] for k in ("group", "category", "gold", "query_sha256")):
                    raise ValueError(f"Different question set: {suite}")
    return report, suites


def svg(report, suites, profile, commit, date):
    row_step = 40
    suite_height = 95 + row_step * len(report) + 35
    height = 145 + suite_height * len(suites) + 20
    width = 1050
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        "<title>Memory retrieval comparison: measured Recall@5 and P95 latency</title>",
        f'<rect width="{width}" height="{height}" rx="14" fill="#101827"/>',
    ]

    def text(x, y, value, size=16, color="#e2e8f0"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
            f'fill="{color}">{html.escape(str(value))}</text>'
        )

    text(25, 33, "HippocampAI | Memory retrieval benchmark", 25)
    text(
        25,
        60,
        f"{profile.upper()} \u2022 {date[:10]} UTC \u2022 commit {commit[:10]} \u2022 top 5 \u2022 no-LLM mode",
        15,
    )
    text(
        25,
        85,
        "Separate hosted runners; HippocampAI/Mem0 use Qdrant, LangGraph volatile memory, Zep/Graphiti Neo4j.",
        14,
    )
    text(250, 117, "Evidence recall@5  \u2191", 16)
    text(670, 117, "Recall latency P95 (ms)  \u2193", 16)
    for index, suite in enumerate(suites):
        y = 145 + index * suite_height
        text(25, y, f"{suite} ({report[0]['suites'][suite]['queries']} questions)", 19)
        max_latency = max(item["suites"][suite]["latency_p95_ms"] for item in report)
        for n, item in enumerate(report):
            yy = y + 22 + row_step * n
            name = item["backend"]
            m = item["suites"][suite]
            color = COLORS[name]
            text(25, yy + 18, NAMES[name], 14, color)
            for xx, length, value in [
                (250, 280 * m["recall_at_5"], f"{m['recall_at_5']:.1%}"),
                (670, 260 * m["latency_p95_ms"] / max_latency, f"{m['latency_p95_ms']:.1f} ms"),
            ]:
                parts.append(
                    f'<rect x="{xx}" y="{yy}" width="{length:.2f}" height="22" rx="3" fill="{color}"/>'
                )
                text(xx + length + 8, yy + 17, value, 14)
        text(
            25,
            y + suite_height - 22,
            "Recall = fraction of labeled supporting evidence; not answer accuracy.",
            13,
        )
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile", required=True, choices=("smoke", "research", "research-locomo")
    )
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    report, suites = load(args.input, args.profile, args.commit, args.run_id)
    now = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=True)
    lines = [
        MARKER,
        "# HippocampAI memory retrieval comparison",
        "",
        f"Profile: **{args.profile}** | Generated: {now} | Commit: `{args.commit}`",
        f"[GitHub Actions run {args.run_id}](https://github.com/rexdivakar/HippocampAI/actions/runs/{args.run_id})",
        "",
        "![Evidence recall and latency comparison](comparison.svg)",
        "",
        "All systems receive identical text and questions, use the same local BGE embedding checkpoint, "
        "and return at most five records. HippocampAI and Mem0 use ephemeral Qdrant servers; "
        "LangGraph uses its nonpersistent InMemoryStore; Zep/Graphiti OSS uses Neo4j in deterministic "
        "no-LLM extraction mode with episode BM25 retrieval. Zep Cloud appears when the repository "
        "`ZEP_API_KEY` secret is configured. No answer-generation LLM is used in the default published "
        "comparison; Mem0 runs with inference disabled and HippocampAI uses its native retrieval pipeline. "
        "Timings are single-run API timings after warmup, on separate GitHub-hosted CPU runners; "
        "CPU differences and implementation-specific indexing/reranking affect latency.",
        "",
        "The LoCoMo and LongMemEval-S rows are fixed **evidence-retrieval subsets**, "
        "not official end-to-end question-answering leaderboard scores. "
        "Unmapped/ambiguous result text consumes a retrieval slot but does not earn credit. "
        "Every measured backend passed identical positive and negative user-isolation controls.",
    ]
    for suite in suites:
        lines.extend(
            [
                "",
                f"## {suite}",
                "",
                "| Backend | Records | Questions | Hit@5 ↑ | Recall@5 ↑ | MRR@5 ↑ | P50 ms ↓ | P95 ms ↓ | Adds/s ↑ | Unmapped hits |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in report:
            m = item["suites"][suite]
            lines.append(
                f"| {NAMES[item['backend']]} | {m['records']} | {m['queries']} | "
                f"{m['hit_at_5']:.1%} | {m['recall_at_5']:.1%} | {m['mrr_at_5']:.3f} | "
                f"{m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} | "
                f"{m['ingest_ops_sec']:.2f} | {m['unmapped_hits']}/{m['returned_hits']} |"
            )
    if "zep" not in {item["backend"] for item in report}:
        lines.extend(
            [
                "",
                "Zep Cloud is not shown in this run because the repository "
                "`ZEP_API_KEY` secret is not configured; Zep/Graphiti OSS is included above.",
            ]
        )
    lines.extend(["", "## Environment", ""])
    for item in report:
        lines.append(
            f"- **{NAMES[item['backend']]} {item['version']}** — {item['cpu']}; "
            f"Python {item['python']}; sentence-transformers {item['sentence_transformers']}."
        )
    lines.extend(
        [
            "",
            f"Embedding: `{report[0]['embedding']}@{report[0]['embedding_revision']}`.",
            "",
            "Dataset SHA-256 hashes:",
            "",
            "Sources: [LongMemEval (Wu et al.)](https://github.com/xiaowu0162/LongMemEval) and "
            "[LoCoMo (Maharana et al.)](https://github.com/snap-research/locomo). "
            "LoCoMo is CC BY-NC 4.0 and is opt-in for non-commercial research only.",
            "",
        ]
    )
    lines.extend(f"- {name}: `{digest}`" for name, digest in report[0]["dataset_sha256"].items())
    lines.extend(["", "[Machine-readable results](comparison.json)", ""])
    (args.output / "README.md").write_text("\n".join(lines))
    (args.output / "comparison.svg").write_text(svg(report, suites, args.profile, args.commit, now))
    (args.output / "comparison.json").write_text(
        json.dumps({"generated_at": now, "backends": report}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

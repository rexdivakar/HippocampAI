"""Render validated benchmark reports for public publication."""

import argparse
import json
import math
import re
from datetime import datetime
from html import escape
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("Invalid source commit")

    if not args.run_id.isdigit():
        raise ValueError("Invalid workflow run ID")

    source = json.loads(args.source.read_text())

    expected = {
        "Rank fusion (1000 candidates)": 100,
        "Rank fusion (10000 candidates)": 100,
        "Memory ingestion": 20,
        "Memory recall": 20,
    }

    results = source["results"]

    if len(results) != len(expected) or {row["name"] for row in results} != set(expected):
        raise ValueError("Incomplete benchmark report")

    fields = (
        "ops_per_second",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
    )

    clean = []

    for row in results:
        if row["operations"] != expected[row["name"]] or row["errors"] != 0:
            raise ValueError("Refusing to publish failed benchmarks")

        item = {
            "name": row["name"],
            "operations": int(row["operations"]),
            "errors": 0,
        }

        for field in fields:
            value = float(row[field])

            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid benchmark metric")

            item[field] = value

        if item["ops_per_second"] <= 0:
            raise ValueError("Invalid benchmark throughput")

        clean.append(item)

    timestamp = datetime.fromisoformat(source["timestamp"])

    run_url = "https://github.com/rexdivakar/HippocampAI/actions/runs/" + args.run_id

    date = timestamp.strftime("%Y-%m-%d %H:%M %Z")
    short_sha = args.commit[:12]

    base = [
        "### Performance benchmarks",
        "",
        f"Measured: **{date}**",
        "",
        f"Source: [`{short_sha}`](https://github.com/"
        f"rexdivakar/HippocampAI/commit/{args.commit})"
        f" | [Workflow run]({run_url})",
        "",
        "| Benchmark | Ops | Ops/sec | P50 ms | P95 ms | P99 ms | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="300" viewBox="0 0 960 300">',
        "<title>HippocampAI performance benchmarks</title>",
        '<rect width="960" height="300" rx="12" fill="#111827"/>',
    ]

    def text(x, y, value, size=14, color="#e5e7eb"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" '
            f'font-family="Arial,sans-serif" font-size="{size}">'
            f"{escape(str(value))}</text>"
        )

    text(24, 32, "HippocampAI | Performance benchmarks", 22)
    text(24, 55, f"{date} | Commit {short_sha}", 12, "#9ca3af")

    for x, label in [
        (24, "Benchmark"),
        (350, "Ops"),
        (430, "Ops/sec"),
        (550, "P50 ms"),
        (660, "P95 ms"),
        (770, "P99 ms"),
        (880, "Errors"),
    ]:
        text(x, 89, label, 13, "#9ca3af")

    for index, row in enumerate(clean):
        y = 117 + index * 34

        if index % 2 == 0:
            svg.append(f'<rect x="12" y="{y - 20}" width="936" height="32" rx="4" fill="#1f2937"/>')

        text(24, y, row["name"])
        text(350, y, row["operations"])
        text(430, y, f"{row['ops_per_second']:,.2f}")
        text(550, y, f"{row['latency_p50_ms']:.2f}")
        text(660, y, f"{row['latency_p95_ms']:.2f}")
        text(770, y, f"{row['latency_p99_ms']:.2f}")
        text(880, y, "0", color="#4ade80")

        base.append(
            f"| {row['name']} | {row['operations']} | "
            f"{row['ops_per_second']:.2f} | "
            f"{row['latency_p50_ms']:.2f} | "
            f"{row['latency_p95_ms']:.2f} | "
            f"{row['latency_p99_ms']:.2f} | 0 |"
        )

    text(
        24,
        266,
        "All benchmarks passed | GitHub-hosted runner | Isolated Qdrant and Redis",
        13,
        "#4ade80",
    )
    text(
        24,
        285,
        "Synthetic workload, no external LLM; not a production capacity test.",
        12,
        "#9ca3af",
    )
    svg.append("</svg>")

    base.extend(
        [
            "",
            "Environment: GitHub-hosted runner, disposable Qdrant and Redis.",
            "",
            "Synthetic workload without external LLM processing.",
            "These results are not production capacity guarantees.",
        ]
    )

    args.output.mkdir(parents=True, exist_ok=True)

    (args.output / "README.md").write_text(
        "<!-- HIPPOCAMPAI_BENCHMARK_PUBLISHER -->\n" + "\n".join(base) + "\n"
    )

    (args.output / "benchmark.svg").write_text("\n".join(svg) + "\n")

    (args.output / "benchmark.json").write_text(
        json.dumps(
            {
                "timestamp": source["timestamp"],
                "commit": args.commit,
                "run_url": run_url,
                "environment": "Isolated GitHub Actions, no external LLM",
                "results": clean,
            },
            indent=2,
        )
        + "\n"
    )

    print("Validated and generated public benchmark report.")


if __name__ == "__main__":
    main()

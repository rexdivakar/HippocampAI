"""Render diagnostics from the already-validated comparative evidence report."""

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

LABELS = {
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


def breakdown(data):
    rows = []
    for backend in data["backends"]:
        for suite, result in backend["suites"].items():
            groups = defaultdict(list)
            for question in result["evidence"]:
                groups[str(question["category"])].append(question["recall_at_5"])
            for category, scores in sorted(groups.items()):
                rows.append(
                    {
                        "backend": backend["backend"],
                        "suite": suite,
                        "category": category,
                        "questions": len(scores),
                        "recall_at_5": mean(scores),
                    }
                )
    return rows


def render(directory):
    data = json.loads((directory / "comparison.json").read_text())
    expected_backends = {backend["backend"] for backend in data["backends"]}
    rows = breakdown(data)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["suite"], row["category"])].append(row)
    if not groups:
        raise ValueError("No comparative evidence categories")
    height = 110 + 140 * len(groups)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}">',
        '<rect width="100%" height="100%" rx="14" fill="#101827"/>',
    ]

    def label(x, y, text, size=14, color="#e2e8f0"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-family="Arial,sans-serif">{html.escape(str(text))}</text>'
        )

    label(25, 35, "Evidence recall@5 by question category", 24)
    label(25, 62, "Higher is better • same questions • descriptive subset scores")
    label(25, 84, "Not answer accuracy. Small categories have limited statistical power.")
    table = [
        "",
        "## Recall by question category",
        "",
        "![Category-level evidence recall](comparison-quality.svg)",
        "",
        "| Dataset | Category | Backend | Questions | Recall@5 |",
        "|---|---|---|---:|---:|",
    ]
    for i, ((suite, category), group) in enumerate(sorted(groups.items())):
        if set(item["backend"] for item in group) != expected_backends or len(group) != len(
            expected_backends
        ):
            raise ValueError(f"Incomplete category: {suite}/{category}")
        if len({item["questions"] for item in group}) != 1:
            raise ValueError("Backend category question counts differ")
        y = 110 + i * 140
        label(25, y, f"{suite} / {category} ({group[0]['questions']} questions)", 16)
        for j, row in enumerate(
            sorted(group, key=lambda item: list(LABELS).index(item["backend"]))
        ):
            backend = row["backend"]
            value = row["recall_at_5"]
            if not 0 <= value <= 1:
                raise ValueError("Invalid category recall")
            yy = y + 15 + j * 32
            label(25, yy + 17, LABELS[backend], 14, COLORS[backend])
            width = value * 530
            svg.append(
                f'<rect x="280" y="{yy}" width="{width:.2f}" height="22" '
                f'rx="3" fill="{COLORS[backend]}"/>'
            )
            label(290 + width, yy + 17, f"{value:.1%}")
            safe = category.replace("|", "\\|").replace("\n", " ")
            table.append(
                f"| {suite} | {safe} | {LABELS[backend]} | {row['questions']} | {value:.1%} |"
            )
    svg.append("</svg>")
    (directory / "comparison-quality.svg").write_text("\n".join(svg) + "\n")
    (directory / "comparison-quality.json").write_text(json.dumps(rows, indent=2) + "\n")
    readme = directory / "README.md"
    base = readme.read_text()
    if "## Recall by question category" in base:
        raise ValueError("Category report already exists")
    readme.write_text(base + "\n".join(table) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)

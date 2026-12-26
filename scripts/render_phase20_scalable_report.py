"""Validate and render Phase 20 scalable benchmark graphs for publication."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

WIDTH = 960
HEIGHT = 360
BG = "#111827"
PANEL = "#1f2937"
GRID = "#374151"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
BLUE = "#60a5fa"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
GREEN = "#34d399"


def _svg_base(title: str, subtitle: str, footnote: str) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="14" fill="{BG}"/>',
    ]

    def text(
        x: float, y: float, value: Any, size: int = 14, color: str = TEXT, weight: str = "normal"
    ) -> None:
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    text(28, 38, title, 22, TEXT, "bold")
    text(28, 61, subtitle, 12, MUTED)
    lines.append(
        f'<line x1="28" y1="{HEIGHT - 34}" x2="{WIDTH - 28}" y2="{HEIGHT - 34}" stroke="{GRID}"/>'
    )
    text(28, HEIGHT - 14, footnote, 11, MUTED)
    return lines


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {label}: {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid {label}: {value!r}")
    return number


def validate_report(report: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache = report.get("cache_by_tenants")
    scale = report.get("scale_by_corpus")
    if not isinstance(cache, list) or not isinstance(scale, list):
        raise ValueError("Missing benchmark matrices")
    if [row.get("tenants") for row in cache] != [4, 8, 16]:
        raise ValueError("Unexpected tenant matrix")
    if [row.get("memories_per_tenant") for row in scale] != [250, 500, 1000, 2000]:
        raise ValueError("Unexpected corpus matrix")

    for row in cache:
        if row.get("cached_tenant_cache_size") != row.get("tenants"):
            raise ValueError("Cache size/isolation mismatch")
        for field in ("scroll_passes", "legacy_scroll_passes", "queries_per_second"):
            _finite_nonnegative(row.get(field), field)
        if row["scroll_passes"] != row["tenants"] * 2:
            raise ValueError("Unexpected scroll pass count")
        if row["scroll_passes"] >= row["legacy_scroll_passes"]:
            raise ValueError("Cache did not reduce rebuilds")
        for metric, keys in (
            ("cached_query_ms", ("mean", "p50", "p95")),
            ("first_build_ms", ("mean", "p95")),
        ):
            values = row.get(metric)
            if not isinstance(values, dict):
                raise ValueError(f"Missing {metric}")
            for key in keys:
                _finite_nonnegative(values.get(key), f"{metric}.{key}")

    for row in scale:
        if row.get("tenants") != 8 or row.get("cached_tenant_cache_size") != 8:
            raise ValueError("Unexpected scale tenant configuration")
        if row.get("queries") != 40 or row.get("documents") != 8 * row["memories_per_tenant"]:
            raise ValueError("Unexpected scale workload")
        for field in ("scroll_passes", "queries_per_second"):
            _finite_nonnegative(row.get(field), field)
        for metric, keys in (
            ("cached_query_ms", ("mean", "p50", "p95")),
            ("first_build_ms", ("mean", "p95")),
        ):
            values = row.get(metric)
            if not isinstance(values, dict):
                raise ValueError(f"Missing {metric}")
            for key in keys:
                _finite_nonnegative(values.get(key), f"{metric}.{key}")
    return cache, scale


def _meta_lines(report: dict[str, Any]) -> tuple[str, str, str]:
    timestamp = report.get("timestamp")
    try:
        shown = datetime.fromisoformat(str(timestamp)).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        shown = str(timestamp or "unknown time")
    commit = str(report.get("commit") or "local")
    short_sha = commit[:12]
    footnote = (
        "Synthetic in-memory BM25 microbenchmark; not an end-to-end "
        "Qdrant/vector/reranker or production-capacity claim."
    )
    return shown, short_sha, footnote


def render_cache_rebuilds(report: dict[str, Any], cache: list[dict[str, Any]]) -> str:
    shown, short_sha, footnote = _meta_lines(report)
    lines = _svg_base(
        "BM25 index rebuild passes: cached vs legacy per-switch rebuild",
        f"5 repeated query rounds per tenant | 500 memories/tenant | {shown} | commit {short_sha}",
        footnote,
    )

    def text(
        x: float, y: float, value: Any, size: int = 13, color: str = TEXT, weight: str = "normal"
    ) -> None:
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    plot_left, plot_right, plot_top, plot_bottom = 76, WIDTH - 34, 88, HEIGHT - 82
    max_value = max(row["legacy_scroll_passes"] for row in cache) * 1.12
    text(28, plot_top - 8, "Qdrant collection scroll passes", 12, MUTED)
    for tick_index in range(5):
        value = max_value * tick_index / 4
        y = plot_bottom - (plot_bottom - plot_top) * tick_index / 4
        lines.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        text(plot_left - 8, y + 4, f"{int(round(value)):d}", 11, MUTED)
        lines[-1] = lines[-1].replace('x="68"', 'x="68" text-anchor="end"')

    group_width = (plot_right - plot_left) / len(cache)
    bar_width = min(58, group_width * 0.28)
    for index, row in enumerate(cache):
        center = plot_left + group_width * (index + 0.5)
        for offset, key, color, label in (
            (-bar_width * 0.58, "legacy_scroll_passes", ORANGE, "Legacy rebuild on switch"),
            (bar_width * 0.58, "scroll_passes", TEAL, "Phase 20 per-tenant cache"),
        ):
            value = row[key]
            height = (plot_bottom - plot_top) * value / max_value
            x = center + offset - bar_width / 2
            y = plot_bottom - height
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{height:.1f}" '
                f'rx="4" fill="{color}"/>'
            )
            text(x + bar_width / 2, y - 7, f"{int(value)}", 11, color, "bold")
        text(center, plot_bottom + 20, f"{row['tenants']} tenants", 12, TEXT)
        text(
            center,
            plot_bottom + 37,
            f"{row['documents']:,} docs | -{row['rebuild_reduction_pct']:.1f}% rebuilds",
            11,
            MUTED,
        )

    legend_x = WIDTH - 360
    lines.append(f'<rect x="{legend_x}" y="40" width="14" height="14" rx="3" fill="{ORANGE}"/>')
    text(legend_x + 20, 51, "Legacy: rebuild every tenant switch", 11, MUTED)
    lines.append(f'<rect x="{legend_x}" y="60" width="14" height="14" rx="3" fill="{TEAL}"/>')
    text(legend_x + 20, 71, "Phase 20: bounded per-tenant cache", 11, MUTED)
    lines.append("</svg>")
    return "\n".join(lines)


def render_query_latency(report: dict[str, Any], scale: list[dict[str, Any]]) -> str:
    shown, short_sha, footnote = _meta_lines(report)
    lines = _svg_base(
        "Cached tenant query latency by per-tenant corpus size",
        f"8 tenants | 40 queries | P50 vs P95 | {shown} | commit {short_sha}",
        footnote,
    )

    def text(
        x: float, y: float, value: Any, size: int = 13, color: str = TEXT, weight: str = "normal"
    ) -> None:
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    plot_left, plot_right, plot_top, plot_bottom = 76, WIDTH - 34, 88, HEIGHT - 82
    max_value = max(row["cached_query_ms"]["p95"] for row in scale) * 1.18
    text(28, plot_top - 8, "Latency (ms)", 12, MUTED)
    for tick_index in range(5):
        value = max_value * tick_index / 4
        y = plot_bottom - (plot_bottom - plot_top) * tick_index / 4
        lines.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{plot_left - 8}" y="{y + 4:.1f}" fill="{MUTED}" font-family="Arial,sans-serif" '
            f'font-size="11" text-anchor="end">{value:.1f}</text>'
        )

    group_width = (plot_right - plot_left) / len(scale)
    bar_width = min(46, group_width * 0.25)
    for index, row in enumerate(scale):
        center = plot_left + group_width * (index + 0.5)
        for offset, metric, color, label in (
            (-bar_width * 0.56, "p50", BLUE, "P50"),
            (bar_width * 0.56, "p95", TEAL, "P95"),
        ):
            value = row["cached_query_ms"][metric]
            height = (plot_bottom - plot_top) * value / max_value
            x = center + offset - bar_width / 2
            y = plot_bottom - height
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{height:.1f}" '
                f'rx="4" fill="{color}"/>'
            )
            text(x + bar_width / 2, y - 7, f"{value:.2f}", 10, color, "bold")
        text(center, plot_bottom + 20, f"{row['memories_per_tenant']} memories/tenant", 12, TEXT)
        text(
            center,
            plot_bottom + 37,
            f"{row['documents']:,} total docs",
            11,
            MUTED,
        )

    legend_x = WIDTH - 240
    lines.append(f'<rect x="{legend_x}" y="40" width="14" height="14" rx="3" fill="{BLUE}"/>')
    text(legend_x + 20, 51, "P50 cached query", 11, MUTED)
    lines.append(f'<rect x="{legend_x}" y="60" width="14" height="14" rx="3" fill="{TEAL}"/>')
    text(legend_x + 20, 71, "P95 cached query", 11, MUTED)
    lines.append("</svg>")
    return "\n".join(lines)


def render_throughput(report: dict[str, Any], scale: list[dict[str, Any]]) -> str:
    shown, short_sha, footnote = _meta_lines(report)
    lines = _svg_base(
        "Cached tenant query throughput by per-tenant corpus size",
        f"8 tenants | 40 queries | queries/sec | {shown} | commit {short_sha}",
        footnote,
    )

    def text(
        x: float, y: float, value: Any, size: int = 13, color: str = TEXT, weight: str = "normal"
    ) -> None:
        lines.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    plot_left, plot_right, plot_top, plot_bottom = 76, WIDTH - 34, 88, HEIGHT - 82
    max_value = max(row["queries_per_second"] for row in scale) * 1.2
    text(28, plot_top - 8, "Queries / second", 12, MUTED)
    for tick_index in range(5):
        value = max_value * tick_index / 4
        y = plot_bottom - (plot_bottom - plot_top) * tick_index / 4
        lines.append(
            f'<line x1="{plot_left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{plot_left - 8}" y="{y + 4:.1f}" fill="{MUTED}" font-family="Arial,sans-serif" '
            f'font-size="11" text-anchor="end">{value:.0f}</text>'
        )

    points: list[tuple[float, float, dict[str, Any]]] = []
    group_width = (plot_right - plot_left) / len(scale)
    for index, row in enumerate(scale):
        center = plot_left + group_width * (index + 0.5)
        value = row["queries_per_second"]
        height = (plot_bottom - plot_top) * value / max_value
        x = center
        y = plot_bottom - height
        points.append((x, y, row))

    path = " ".join(
        f"{'M' if index == 0 else 'L'} {x:.1f} {y:.1f}" for index, (x, y, _) in enumerate(points)
    )
    area = (
        f"M {points[0][0]:.1f} {plot_bottom} "
        + " ".join(f"L {x:.1f} {y:.1f}" for x, y, _ in points)
        + f" L {points[-1][0]:.1f} {plot_bottom} Z"
    )
    lines.append(f'<path d="{area}" fill="{GREEN}" fill-opacity="0.12"/>')
    lines.append(f'<path d="{path}" fill="none" stroke="{GREEN}" stroke-width="3"/>')

    for x, y, row in points:
        lines.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{BG}" stroke="{GREEN}" stroke-width="3"/>'
        )
        text(x, y - 14, f"{row['queries_per_second']:.0f}", 11, GREEN, "bold")
        text(x, plot_bottom + 20, f"{row['memories_per_tenant']} memories/tenant", 12, TEXT)
        text(x, plot_bottom + 37, f"{row['documents']:,} total docs", 11, MUTED)

    lines.append("</svg>")
    return "\n".join(lines)


def render_report(report: dict[str, Any], output_dir: Path, commit: str, run_id: str) -> None:
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise ValueError("Invalid commit")
    if not run_id.isdigit():
        raise ValueError("Invalid run id")
    cache, scale = validate_report(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "phase20-cache-rebuilds.svg": render_cache_rebuilds(report, cache),
        "phase20-query-latency.svg": render_query_latency(report, scale),
        "phase20-throughput.svg": render_throughput(report, scale),
    }
    for name, content in outputs.items():
        (output_dir / name).write_text(content + "\n")

    clean = {
        "timestamp": report.get("timestamp"),
        "commit": commit,
        "run_url": f"https://github.com/rexdivakar/HippocampAI/actions/runs/{run_id}",
        "workload": report.get("workload"),
        "environment": "Isolated GitHub Actions, no external LLM",
        "disclaimer": report.get("disclaimer"),
        "cache_by_tenants": cache,
        "scale_by_corpus": scale,
    }
    (output_dir / "phase20-scalable-retrieval.json").write_text(
        json.dumps(clean, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    render_report(json.loads(args.source.read_text()), args.output, args.commit, args.run_id)
    print("Validated and rendered Phase 20 scalable benchmark graphs.")


if __name__ == "__main__":
    main()

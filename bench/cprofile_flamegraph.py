"""Create honest cProfile hotspot bars / approximate flamegraph SVGs.

py-spy requires root on macOS; this converter turns deterministic cProfile
`.prof` files into folded stacks and an SVG icicle chart of cumulative time
along the most expensive caller chain. It is a profiling visualization aid, not
a sampling profiler.
"""

from __future__ import annotations

import argparse
import html
import pstats
from pathlib import Path
from typing import Any


def _label(func: tuple[str, int, str]) -> str:
    filename, lineno, name = func
    short = Path(filename).name
    return f"{short}:{lineno}:{name}"


def _parent_map(stats: pstats.Stats) -> dict[tuple[str, int, str], tuple[str, int, str]]:
    parents: dict[tuple[str, int, str], tuple[tuple[float, tuple[str, int, str]]]] = {}
    for func, values in stats.stats.items():
        callers = values[4] if len(values) > 4 else {}
        candidates = [
            (float(caller_stats[3]), caller)
            for caller, caller_stats in callers.items()
            if caller != func and len(caller_stats) > 3
        ]
        if candidates:
            parents[func] = max(candidates, key=lambda item: item[0])
    return {func: candidate[1] for func, candidate in parents.items()}


def build_folded(profile_path: Path) -> tuple[list[tuple[str, int, float]], dict[str, Any]]:
    stats = pstats.Stats(str(profile_path))
    parents = _parent_map(stats)
    folded: list[tuple[str, int, float]] = []
    for func, values in stats.stats.items():
        ct = float(values[3])
        tt = float(values[2])
        if ct <= 0 and tt <= 0:
            continue
        chain: list[str] = []
        seen: set[tuple[str, int, str]] = set()
        current: tuple[str, int, str] | None = func
        while current is not None and current not in seen and len(chain) < 40:
            seen.add(current)
            chain.append(_label(current))
            current = parents.get(current)
        chain.reverse()
        weight = max(1, int(round(ct * 1_000_000)))
        folded.append((";".join(chain), weight, ct))
    return folded, {"total_cumulative_us": sum(item[1] for item in folded)}


def render_svg(folded: list[tuple[str, int, float]], title: str, output: Path) -> None:
    # Keep top cumulative chains for readability; widths reflect the full total.
    folded = sorted(folded, key=lambda item: item[1], reverse=True)[:120]
    total = sum(item[1] for item in folded) or 1
    width = 1280
    row_height = 22
    x = 0.0
    rows: list[tuple[float, int, str, int]] = []
    for stack, weight, _ct in folded:
        depth = stack.count(";")
        rows.append((x, depth, stack, weight))
        x += weight
    max_depth = max((row[1] for row in rows), default=0)
    height = 60 + (max_depth + 1) * row_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#111827"/>',
        f'<text x="16" y="28" fill="#f9fafb" font-family="monospace" font-size="16">{html.escape(title)}</text>',
        '<text x="16" y="48" fill="#9ca3af" font-family="monospace" font-size="11">'
        "cProfile cumulative-time approximation (not a sampling flamegraph)</text>",
    ]
    scale = (width - 32) / total
    for xpos, depth, stack, weight in rows:
        rect_x = 16 + xpos * scale
        rect_w = max(2.0, weight * scale)
        rect_y = 60 + depth * row_height
        shade = (int(stack[:6], 16) if False else (abs(hash(stack)) % 120) + 70)
        color = f"hsl({(abs(hash(stack)) % 360)}, 55%, {35 + (shade % 25)}%)"
        label = stack.split(";")[-1]
        parts.append(
            f'<rect x="{rect_x:.2f}" y="{rect_y}" width="{rect_w:.2f}" height="{row_height - 2}" '
            f'fill="{color}" stroke="#111827" stroke-width="0.5"><title>{html.escape(stack)} '
            f'({weight} us)</title></rect>'
        )
        if rect_w > 70:
            parts.append(
                f'<text x="{rect_x + 4:.2f}" y="{rect_y + 15}" fill="#f9fafb" '
                f'font-family="monospace" font-size="10">{html.escape(label[:28])}</text>'
            )
    parts.append("</svg>")
    output.write_text("\n".join(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--title", default="cProfile")
    args = parser.parse_args(argv)
    folded, meta = build_folded(args.input)
    args.output_prefix.with_suffix(".folded.txt").write_text(
        "\n".join(f"{stack} {weight}" for stack, weight, _ct in folded) + "\n"
    )
    render_svg(folded, args.title, args.output_prefix.with_suffix(".flamegraph.svg"))
    print(f"{args.input}: {len(folded)} chains, total {meta['total_cumulative_us']} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

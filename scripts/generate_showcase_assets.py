#!/usr/bin/env python3
"""Generate deterministic brand banner and architecture overview SVGs."""
from __future__ import annotations

import argparse
from pathlib import Path
from sys import path as sys_path

ROOT = Path(__file__).resolve().parents[1]
sys_path.insert(0, str(ROOT / "bench"))
from chart_system import FONT_FAMILY, THEMES, esc  # noqa: E402

BRAND = {
    "primary": "#1E3A8A",
    "primary_bright": "#1D4ED8",
    "secondary": "#0F766E",
    "secondary_bright": "#2DD4BF",
    "slate": "#334155",
    "green": "#15803D",
    "amber": "#B45309",
}


def banner() -> str:
    bg = "#172554"
    bg_panel = "#1E3A8A"
    white = "#FFFFFF"
    soft = "#E2E8F0"
    muted = "#CBD5E1"
    blue = "#60A5FA"
    teal = "#2DD4BF"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="300" viewBox="0 0 1280 300" role="img" aria-labelledby="banner-title banner-desc">',
        '<title id="banner-title">HippocampAI — Persistent Memory for Intelligent AI Agents</title>',
        '<desc id="banner-desc">HippocampAI banner: self-hosted persistent memory engine for AI agents and applications with hybrid retrieval, typed memory, temporal truth maintenance and durable storage.</desc>',
        f'<rect width="1280" height="300" fill="{bg}"/>',
        f'<rect x="0" y="296" width="1280" height="4" fill="{BRAND["secondary"]}"/>',
        # brand mark: simple memory network, flat colors
        f'<rect x="58" y="66" width="168" height="168" rx="28" fill="{bg_panel}" stroke="{blue}" stroke-width="2"/>',
        f'<line x1="98" y1="104" x2="186" y2="104" stroke="{teal}" stroke-width="3"/>',
        f'<line x1="98" y1="150" x2="186" y2="150" stroke="{blue}" stroke-width="3"/>',
        f'<line x1="98" y1="196" x2="186" y2="196" stroke="{teal}" stroke-width="3"/>',
        f'<line x1="142" y1="104" x2="98" y2="150" stroke="{muted}" stroke-width="2"/>',
        f'<line x1="142" y1="104" x2="186" y2="150" stroke="{muted}" stroke-width="2"/>',
        f'<line x1="142" y1="150" x2="98" y2="196" stroke="{muted}" stroke-width="2"/>',
        f'<line x1="142" y1="150" x2="186" y2="196" stroke="{muted}" stroke-width="2"/>',
        f'<circle cx="98" cy="104" r="12" fill="{teal}"/>',
        f'<circle cx="142" cy="104" r="9" fill="{white}"/>',
        f'<circle cx="186" cy="104" r="12" fill="{blue}"/>',
        f'<circle cx="98" cy="150" r="12" fill="{blue}"/>',
        f'<circle cx="142" cy="150" r="16" fill="{white}"/>',
        f'<circle cx="186" cy="150" r="12" fill="{teal}"/>',
        f'<circle cx="98" cy="196" r="12" fill="{teal}"/>',
        f'<circle cx="142" cy="196" r="9" fill="{white}"/>',
        f'<circle cx="186" cy="196" r="12" fill="{blue}"/>',
        f'<text x="262" y="86" font-family="{FONT_FAMILY}" font-size="16" font-weight="700" fill="{teal}" letter-spacing="2">OPEN-SOURCE MEMORY ENGINE</text>',
        f'<text x="262" y="152" font-family="{FONT_FAMILY}" font-size="64" font-weight="700" fill="{white}">HippocampAI —</text>',
        f'<text x="262" y="204" font-family="{FONT_FAMILY}" font-size="36" font-weight="600" fill="{soft}">Persistent Memory for Intelligent AI Agents</text>',
        f'<text x="262" y="248" font-family="{FONT_FAMILY}" font-size="20" font-weight="400" fill="{muted}">Self-hosted · hybrid retrieval · typed memory · temporal truth maintenance</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def architecture(theme: str) -> str:
    c = THEMES[theme]
    width, height = 460, 580
    bg = c["bg"]
    panel = c["panel"]
    panel_alt = c["panel_alt"]
    border = c["border"]
    text = c["text"]
    muted = c["muted"]
    primary = c["primary"]
    primary_light = c["primary_light"]
    secondary = c["secondary"]
    elements: list[str] = []
    elements.append(f'<rect width="{width}" height="{height}" fill="{bg}"/>')

    def box(x: float, y: float, w: float, h: float, *, fill: str, stroke: str = border, rx: float = 10, dashed: bool = False) -> None:
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        elements.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>'
        )

    def text_block(x: float, y: float, lines: list[str], *, size: float = 14, color: str = text, weight: int = 500, anchor: str = "middle") -> None:
        for index, line in enumerate(lines):
            elements.append(
                f'<text x="{x}" y="{y + index * (size + 4)}" text-anchor="{anchor}" '
                f'font-family="{FONT_FAMILY}" font-size="{size:g}" font-weight="{weight}" fill="{color}">{esc(line)}</text>'
            )

    def arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = muted, dashed: bool = False) -> None:
        dash = ' stroke-dasharray="4,4"' if dashed else ""
        elements.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.8"{dash} marker-end="url(#arrow-{theme})"/>'
        )

    elements.append(
        f'<defs><marker id="arrow-{theme}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 9 5 L 0 9 z" fill="{muted}"/></marker></defs>'
    )
    text_block(24, 30, ["HippocampAI architecture — concise overview"], size=15, weight=700, anchor="start")

    # Clients and interfaces
    box(24, 48, 412, 48, fill=panel)
    text_block(230, 77, ["Apps · agents · MCP hosts"], size=14, weight=600)
    arrow(230, 96, 230, 112)
    box(24, 114, 412, 54, fill=primary_light, stroke=primary)
    text_block(230, 137, ["Interfaces — Python SDK · REST API · MCP server"], size=14, weight=600)
    text_block(230, 156, ["sync / async / remote clients · FastAPI · stdio or remote MCP"], size=12.5, color=muted, weight=400)
    arrow(230, 168, 230, 184)

    # Engine
    box(24, 186, 412, 48, fill=primary_light, stroke=primary)
    text_block(230, 208, ["HippocampAI memory engine"], size=15, weight=700)
    text_block(230, 225, ["routing · fusion · context assembly · consistency"], size=12.5, color=muted, weight=400)

    # Four subsystems
    sub_y = 258
    sub_w = 97
    nows = [
        (24, "Hybrid retrieval", "dense + BM25/FTS5", "RRF · rerank"),
        (24 + 105, "Lifecycle & TMS", "dedup · TTL · decay", "truth maintenance"),
        (24 + 210, "Temporal", "bi-temporal facts", "freshness · history"),
        (24 + 315, "Sessions/graph", "session summaries", "graph + context"),
    ]
    for x, title, sub1, sub2 in nows:
        box(x, sub_y, sub_w, 66, fill=panel_alt)
        text_block(x + sub_w / 2, sub_y + 17, [title], size=12.5, weight=700)
        text_block(x + sub_w / 2, sub_y + 36, [sub1], size=11, color=muted, weight=400)
        text_block(x + sub_w / 2, sub_y + 52, [sub2], size=11, color=muted, weight=400)
    for x in (24 + 48, 24 + 105 + 48, 24 + 210 + 48, 24 + 315 + 48):
        arrow(x, 234, x, sub_y - 2, color=muted)
    elements.append(
        f'<line x1="230" y1="324" x2="230" y2="339" stroke="{muted}" stroke-width="1.8"/>'
    )
    elements.append(
        f'<line x1="124" y1="339" x2="336" y2="339" stroke="{muted}" stroke-width="1.8"/>'
    )
    arrow(124, 339, 124, 344)
    arrow(336, 339, 336, 344)

    # Storage row
    store_y = 346
    box(24, store_y, 200, 80, fill=panel, stroke=primary)
    text_block(124, store_y + 20, ["Qdrant"], size=14, weight=700)
    text_block(124, store_y + 40, ["vectors · payload filters"], size=12, color=muted)
    text_block(124, store_y + 57, ["lexical span indexes"], size=12, color=muted)
    box(236, store_y, 200, 80, fill=panel, stroke=secondary)
    text_block(336, store_y + 20, ["SQLite / PostgreSQL"], size=14, weight=700)
    text_block(336, store_y + 40, ["metadata · lexical FTS5/BM25"], size=11.5, color=muted)
    text_block(336, store_y + 57, ["jobs · outbox · control store"], size=11.5, color=muted)

    # Optional side services secondary
    opt_y = 456
    box(24, opt_y, 412, 82, fill=panel_alt, stroke=border, dashed=True)
    text_block(36, opt_y + 20, ["Optional side services (not required for local SDK use)"], size=13, weight=700, anchor="start")
    text_block(36, opt_y + 42, ["LLM provider — Ollama / hosted (LLM_PROVIDER=none disables)"], size=12, color=muted, anchor="start")
    text_block(36, opt_y + 59, ["Redis — shared cache/coordination (local cache default)"], size=12, color=muted, anchor="start")
    text_block(36, opt_y + 76, ["Observability — Prometheus / OTLP / structured logs"], size=12, color=muted, anchor="start")
    elements.append(
        f'<path d="M 436 290 L 448 290 L 448 444 L 436 444 L 436 454" stroke="{muted}" stroke-width="1.4" stroke-dasharray="4,4" fill="none" marker-end="url(#arrow-{theme})"/>'
    )
    elements.append(
        f'<text x="24" y="{height - 28}" font-family="{FONT_FAMILY}" font-size="11.5" fill="{muted}">SQLite is the default local/dedicated metadata store.</text>'
    )
    elements.append(
        f'<text x="24" y="{height - 12}" font-family="{FONT_FAMILY}" font-size="11.5" fill="{muted}">PostgreSQL + Redis are optional distributed profile services.</text>'
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="arch-title-{theme} arch-desc-{theme}" data-theme="{theme}" style="max-width:100%;height:auto">',
            f'<title id="arch-title-{theme}">HippocampAI architecture overview</title>',
            f'<desc id="arch-desc-{theme}">Concise architecture flow: apps and agents to SDK, REST or MCP interfaces, to the HippocampAI memory engine, to retrieval, lifecycle, temporal and graph subsystems, backed by Qdrant and SQLite or PostgreSQL; optional LLM, Redis and observability services are secondary.</desc>',
            *elements,
            "</svg>",
        ]
    ) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if committed assets are stale")
    args = parser.parse_args(argv)
    out = ROOT / "docs" / "assets"
    targets = {
        out / "brand" / "banner.svg": banner(),
        out / "architecture" / "overview-light.svg": architecture("light"),
        out / "architecture" / "overview-dark.svg": architecture("dark"),
    }
    if args.check:
        stale = [
            path.relative_to(ROOT).as_posix()
            for path, expected in targets.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != expected
        ]
        if stale:
            for rel in stale:
                print(f"STALE: {rel}")
            return 1
        print("Brand banner and architecture SVGs are up to date.")
        return 0
    (out / "brand").mkdir(parents=True, exist_ok=True)
    (out / "architecture").mkdir(parents=True, exist_ok=True)
    for path, content in targets.items():
        path.write_text(content, encoding="utf-8")
    print("Wrote banner and architecture overview SVGs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

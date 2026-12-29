#!/usr/bin/env python3
"""Validate the public showcase, documentation and benchmark publication.

Runs deterministic, offline checks for CI and local verification:
- README layout/words/badges/tables/benchmark visuals and quickstart contract
- canonical documentation index, engineering-history archive and compatibility links
- README/public docs absence of numbered phase terminology and local paths
- SVG XML well-formedness, accessibility metadata, light/dark variants, flat
  styling, mobile-readable typography and palette contrast
- manifest-driven chart/CSV/table determinism, provenance, finite metrics,
  dataset/source existence and honest blocked/FAIL/unavailable representation
- real dashboard screenshot presence/provenance
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import math
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))

import check_docs  # noqa: E402
import generate_readme_charts as charts  # noqa: E402
import generate_showcase_assets  # noqa: E402
from chart_system import CHART_WIDTH, THEMES, contrast_ratio  # noqa: E402

FORBIDDEN_PUBLIC_TERMS = re.compile(
    r"\bPhase\s*\d+|\bPhases\s*\d+|\bphase[-_ ]?\d+\b|\bovernight\b|"
    r"\btemporary branch\b|\binternal task\b|\bPR\s*#\d+|"
    r"full[\s_-]+certification",
    re.IGNORECASE,
)
ABSOLUTE_PATH = re.compile(r"(?<![\w$])/(?:Users|private/var|var/folders|home)/|file:///")
UNSUPPORTED_CLAIM = re.compile(
    r"\b(?:best[- ]in[- ]class|fastest|unmatched|world'?s\s+best|number\s+one|#1)\b",
    re.IGNORECASE,
)
EXPECTED_README_HEADINGS = [
    "Benchmark highlights",
    "Quickstart",
    "Core capabilities",
    "Architecture overview",
    "Benchmark comparison",
    "Deployment",
    "Documentation & integrations",
    "Community, contributing & license",
]
EXPECTED_DOC_INDEX_HEADINGS = [
    "Getting Started",
    "Memory Concepts",
    "Python SDK",
    "REST API",
    "MCP",
    "Framework Integrations",
    "Architecture",
    "Configuration",
    "Deployment",
    "Security",
    "Observability",
    "Benchmarks",
    "Contributing",
    "Engineering history",
]
EXPECTED_CHART_IDS = [
    "retrieval-quality",
    "latency-percentiles",
    "ingestion-throughput",
    "evidence-quality",
    "recall-latency-pareto",
    "scalability-tiers",
    "release-evolution",
]
EXPECTED_SCREENSHOTS = [
    "dashboard-memories.png",
    "dashboard-graph.png",
    "dashboard-analytics.png",
    "dashboard-observability.png",
]
EXPECTED_COMPETITORS = {"Mem0", "Zep", "Graphiti", "Letta", "MemOS", "Cognee", "Supermemory"}
COMPATIBILITY_STUBS = [
    "docs/PHASE92_BENCHMARK_EVALUATION.md",
    "docs/PHASE93_FINAL_CERTIFICATION.md",
    "docs/PHASE96_RETRIEVAL_PERFORMANCE.md",
    "docs/GAP_REGISTER.md",
    "docs/ENGINEERING_PROGRESS.md",
    "docs/benchmarks/phase92-benchmarks/README.md",
    "docs/benchmarks/phase96/README.md",
    "docs/benchmarks/phase97-load/README.md",
]
SVG_FORBIDDEN_TAGS = {
    "linearGradient",
    "radialGradient",
    "filter",
    "feDropShadow",
    "feGaussianBlur",
}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _all_text(root: ET.Element) -> str:
    return " ".join((el.text or "").strip() for el in root.iter() if (el.text or "").strip())


def _parse_svg(path: Path, errors: list[str]) -> ET.Element | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"{path.relative_to(ROOT)}: unreadable SVG: {exc}")
        return None
    if ABSOLUTE_PATH.search(raw):
        errors.append(f"{path.relative_to(ROOT)}: contains absolute local path")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        errors.append(f"{path.relative_to(ROOT)}: invalid SVG XML: {exc}")
        return None
    if _local(root.tag) != "svg":
        errors.append(f"{path.relative_to(ROOT)}: root element is not svg")
    if root.attrib.get("role") != "img":
        errors.append(f"{path.relative_to(ROOT)}: missing role=img")
    aria = root.attrib.get("aria-labelledby", "")
    title_el = next((el for el in root if _local(el.tag) == "title"), None)
    desc_el = next((el for el in root if _local(el.tag) == "desc"), None)
    if title_el is None or not (title_el.text or "").strip():
        errors.append(f"{path.relative_to(ROOT)}: missing non-empty <title>")
    if desc_el is None or not (desc_el.text or "").strip():
        errors.append(f"{path.relative_to(ROOT)}: missing non-empty <desc>")
    for element_id in ("title", "desc"):
        actual = title_el.attrib.get("id") if element_id == "title" and title_el is not None else (
            desc_el.attrib.get("id") if desc_el is not None else None
        )
        if actual and actual not in aria:
            errors.append(f"{path.relative_to(ROOT)}: aria-labelledby does not reference {actual}")
    view_box = root.attrib.get("viewBox", "")
    parts = [p for p in view_box.split() if p]
    if len(parts) != 4:
        errors.append(f"{path.relative_to(ROOT)}: missing/invalid viewBox")
    else:
        try:
            if float(parts[2]) <= 0 or float(parts[3]) <= 0:
                errors.append(f"{path.relative_to(ROOT)}: non-positive viewBox")
        except ValueError:
            errors.append(f"{path.relative_to(ROOT)}: non-numeric viewBox")
    for el in root.iter():
        local = _local(el.tag)
        if local in SVG_FORBIDDEN_TAGS:
            errors.append(f"{path.relative_to(ROOT)}: forbidden gradient/filter/shadow element <{local}>")
        style = el.attrib.get("style", "") + " " + el.attrib.get("filter", "")
        if re.search(r"drop-shadow|box-shadow|linear-gradient|radial-gradient|url\(#.*(?:gradient|shadow)", style, re.I):
            errors.append(f"{path.relative_to(ROOT)}: forbidden CSS shadow/gradient")
        if local == "image" and re.search(r"^https?://", el.attrib.get("href", el.attrib.get("{http://www.w3.org/1999/xlink}href", ""))):
            errors.append(f"{path.relative_to(ROOT)}: external image href not allowed")
    text = _all_text(root)
    if FORBIDDEN_PUBLIC_TERMS.search(text):
        errors.append(f"{path.relative_to(ROOT)}: contains forbidden phase/certification wording")
    return root


def _check_banner(errors: list[str]) -> None:
    banner = ROOT / "docs/assets/brand/banner.svg"
    if not banner.is_file():
        errors.append("missing brand banner docs/assets/brand/banner.svg")
        return
    if banner.read_text(encoding="utf-8") != generate_showcase_assets.banner():
        errors.append("brand banner is stale relative to scripts/generate_showcase_assets.py")
    root = _parse_svg(banner, errors)
    if root is None:
        return
    title = next((el.text or "" for el in root if _local(el.tag) == "title"), "")
    exact = "HippocampAI — Persistent Memory for Intelligent AI Agents"
    if exact not in title:
        errors.append("brand banner <title> must contain exact positioning phrase")
    text = _all_text(root)
    for token in ("HippocampAI", "Persistent Memory for Intelligent AI Agents"):
        if token not in text:
            errors.append(f"brand banner missing visible positioning text: {token}")
    if UNSUPPORTED_CLAIM.search(text + " " + title):
        errors.append("brand banner contains unsupported superiority claim")
    if "#172554" not in banner.read_text(encoding="utf-8"):
        errors.append("brand banner should use deep indigo background #172554")


def _check_architecture_svgs(errors: list[str]) -> None:
    paths = {
        "light": ROOT / "docs/assets/architecture/overview-light.svg",
        "dark": ROOT / "docs/assets/architecture/overview-dark.svg",
    }
    texts: dict[str, str] = {}
    for theme, path in paths.items():
        if not path.is_file():
            errors.append(f"missing architecture SVG: {path.relative_to(ROOT)}")
            continue
        root = _parse_svg(path, errors)
        if root is None:
            continue
        if root.attrib.get("data-theme") != theme:
            errors.append(f"{path.relative_to(ROOT)}: data-theme should be {theme}")
        if path.read_text(encoding="utf-8") != generate_showcase_assets.architecture(theme):
            errors.append(
                f"{path.relative_to(ROOT)}: architecture SVG is stale relative to scripts/generate_showcase_assets.py"
            )
        content = _all_text(root).lower()
        texts[theme] = content
    if len(texts) != 2:
        return
    if paths["light"].read_text(encoding="utf-8") == paths["dark"].read_text(encoding="utf-8"):
        errors.append("architecture light/dark SVG files unexpectedly identical")
    required_tokens = [
        "apps",
        "agents",
        "sdk",
        "rest",
        "mcp",
        "engine",
        "retrieval",
        "lifecycle",
        "temporal",
        "qdrant",
        "sqlite",
        "postgresql",
        "optional",
        "redis",
        "observability",
    ]
    for theme, content in texts.items():
        for token in required_tokens:
            if token not in content:
                errors.append(f"architecture {theme} SVG missing concise layer token: {token}")


def _readme_checks(errors: list[str]) -> None:
    readme_path = ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    words = text.split()
    if not text.startswith("# HippocampAI\n"):
        errors.append("README must start with '# HippocampAI'")
    if not (120 <= len(lines) <= 180):
        errors.append(f"README line count {len(lines)} outside target 120-180")
    if len(words) > 1000:
        errors.append(f"README word count {len(words)} exceeds 1000")
    if len(words) < 500:
        errors.append(f"README word count {len(words)} unexpectedly low")
    if FORBIDDEN_PUBLIC_TERMS.search(text):
        errors.append("README contains numbered phase/certification/internal history terminology")
    if ABSOLUTE_PATH.search(text):
        errors.append("README contains absolute local path")
    if UNSUPPORTED_CLAIM.search(text):
        errors.append("README contains unsupported superiority claim")
    headings = re.findall(r"^## (.+)$", text, re.M)
    if headings != EXPECTED_README_HEADINGS:
        errors.append(f"README section order mismatch: {headings}")
    badges = re.findall(r"\[!\[", text)
    if not (1 <= len(badges) <= 6):
        errors.append(f"README badge count {len(badges)} outside 1-6")
    table_header_count = len(re.findall(r"^\|\s*---", text, re.M))
    if table_header_count > 2:
        errors.append(f"README contains {table_header_count} data tables (>2)")
    # Banner / product description precedes badges; badges precede first H2.
    banner_pos = text.find("docs/assets/brand/banner.svg")
    badge_pos = text.find("[![")
    first_h2 = text.find("\n## ")
    if not (0 <= banner_pos < badge_pos < first_h2):
        errors.append("README banner/product description/badges must precede task sections")
    banner_img = re.search(r"!\[([^\]]+)\]\((docs/assets/brand/banner\.svg)\)", text)
    if not banner_img or not banner_img.group(1).strip():
        errors.append("README must embed accessible banner image with alt text")
    # Benchmark visuals are picture blocks or Markdown images under docs/assets/charts.
    chart_visuals = []
    for block in re.findall(r"<picture>.*?</picture>", text, re.S):
        if "docs/assets/charts/" in block:
            chart_visuals.append(block)
    outside_pictures = re.sub(r"<picture>.*?</picture>", "", text, flags=re.S)
    chart_visuals.extend(
        re.findall(r"!\[[^\]]*\]\([^)]*docs/assets/charts/[^)]*\)", outside_pictures)
    )
    chart_visuals.extend(
        re.findall(r"<img[^>]+src=[\"'][^\"']*docs/assets/charts/[^\"']+[\"'][^>]*>", outside_pictures)
    )
    if len(chart_visuals) > 3:
        errors.append(f"README contains {len(chart_visuals)} benchmark visuals (>3)")
    if len(chart_visuals) < 1:
        errors.append("README must include at least one benchmark visual")
    for block in re.findall(r"<picture>.*?</picture>", text, re.S):
        if "docs/assets/charts/" in block or "docs/assets/architecture/" in block:
            alt = re.search(r'<img[^>]+alt="([^"]+)"', block)
            if not alt or len(alt.group(1).strip()) < 20:
                errors.append("README <picture> missing descriptive alt text")
            if "prefers-color-scheme: dark" not in block or "srcset=" not in block:
                errors.append("README <picture> must provide a dark-theme source")
    if len(re.findall(r"dashboard-memories\.png", text)) != 1:
        errors.append("README must include exactly one real dashboard screenshot")
    screenshot_tag = re.search(
        r"<img[^>]+src=[\"']docs/assets/screenshots/dashboard-memories\.png[\"'][^>]*>",
        text,
    )
    screenshot_alt = re.search(r'alt="([^"]+)"', screenshot_tag.group(0)) if screenshot_tag else None
    markdown_screenshots = re.findall(r"!\[([^\]]+)\]\((docs/assets/screenshots/[^)]+)\)", text)
    if not (
        (screenshot_tag and screenshot_alt and len(screenshot_alt.group(1).strip()) >= 20)
        or (len(markdown_screenshots) == 1 and markdown_screenshots[0][0].strip())
    ):
        errors.append("README screenshot must be embedded with descriptive alt text")
    # Quickstart contract
    quick = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    bash_match = re.search(r"```bash\n(.*?)```", quick, re.S)
    py_match = re.search(r"```python\n(.*?)```", quick, re.S)
    if not bash_match or not py_match:
        errors.append("README Quickstart must contain bash and python fenced blocks")
    else:
        bash = bash_match.group(1)
        python = py_match.group(1)
        if not re.search(r"qdrant/qdrant:v1\.20\.4@sha256:[0-9a-f]{64}", bash):
            errors.append("README Quickstart must pin qdrant/qdrant:v1.20.4 with digest")
        if "127.0.0.1:6333:6333" not in bash:
            errors.append("README Quickstart Qdrant port must bind localhost")
        if "pip install hippocampai" not in bash or "LLM_PROVIDER=none" not in bash:
            errors.append("README Quickstart must install package and document LLM-free env")
        try:
            ast.parse(python)
        except SyntaxError as exc:
            errors.append(f"README Quickstart python snippet syntax error: {exc}")
        for required in ("MemoryClient", "client.remember", "client.recall", "if results:", ".memory.text"):
            if required not in python:
                errors.append(f"README Quickstart python snippet missing: {required}")
        if not re.search(r"if results:.*?else:", python, re.S):
            errors.append("README Quickstart must handle empty and non-empty recall results")
    lowered = text.lower()
    for required_phrase in (
        "first-run downloads",
        "hugging face",
        "unless cached",
        "enable_reranking=false",
        "llm_provider=none",
        "compose.core.yml",
        "postgresql + redis",
        "not sqlite standalone",
        "retrieval-only adapted protocol",
        "17 pass / 13 fail",
        "full-dataset retrieval evaluation",
        "docs/README.md",
        "engineering history index",
    ):
        if required_phrase.lower() not in lowered:
            errors.append(f"README missing required phrase: {required_phrase}")
    if "sqlite metadata, local cache" in lowered and "compose.core.yml" in lowered:
        errors.append("README appears to describe compose.core.yml as SQLite standalone")


def _docs_index_checks(errors: list[str]) -> None:
    index_path = ROOT / "docs/README.md"
    text = index_path.read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", text, re.M)
    if headings != EXPECTED_DOC_INDEX_HEADINGS:
        errors.append(f"docs/README.md heading hierarchy mismatch: {headings}")
    if FORBIDDEN_PUBLIC_TERMS.search(text):
        errors.append("docs/README.md contains numbered phase/certification terminology")
    if ABSOLUTE_PATH.search(text):
        errors.append("docs/README.md contains absolute local path")
    if re.search(r"\(archive/engineering/PHASE|\(PHASE|\(benchmarks/phase", text):
        errors.append("canonical docs index links to historical phase-named reports")
    # Canonical docs links should point to existing active pages via check_docs.
    if text.count("ENGINEERING_HISTORY.md") < 1:
        errors.append("canonical docs index must link the engineering history index")
    for required in (
        "docs/QUICKSTART.md",
        "docs/ARCHITECTURE.md",
        "docs/ARCHITECTURE_DETAILED.md",
        "docs/benchmarks.md",
        "docs/benchmarks/METHODOLOGY.md",
    ):
        if not (ROOT / required).is_file():
            errors.append(f"canonical documentation page missing: {required}")
    # Active public Markdown must not carry numbered phase terminology or abs paths.
    compatibility = {ROOT / rel for rel in COMPATIBILITY_STUBS}
    for md in sorted((ROOT / "docs").rglob("*.md")):
        rel = md.relative_to(ROOT).as_posix()
        if rel.startswith("docs/archive/") or rel == "docs/ENGINEERING_HISTORY.md" or md in compatibility:
            continue
        if md.parent == ROOT / "docs" and md.name.startswith("PHASE"):
            continue  # lightweight compatibility redirects for external links
        if md.parent == ROOT / "docs" and md.name in {
            "GAP_REGISTER.md",
            "ENGINEERING_PROGRESS.md",
            "MASTER_PLAN_IMPLEMENTATION_CHECKLIST.md",
            "BENCHMARK_REVIEW.md",
            "RELEASE_CHECKLIST.md",
            "COMPETITIVE_ADVANTAGES.md",
            "PROJECT_OVERVIEW.md",
            "WHY_WE_BUILT_HIPPOCAMPAI.md",
        }:
            continue
        if rel.startswith("docs/benchmarks/full-dataset-eval/") or rel.startswith(
            "docs/benchmarks/standalone-performance/"
        ) or rel.startswith("docs/benchmarks/load-scale/"):
            if md.name.startswith("PHASE") or rel in {
                "docs/benchmarks/full-dataset-eval/README.md",
                "docs/benchmarks/standalone-performance/README.md",
                "docs/benchmarks/load-scale/README.md",
            }:
                pass
        content = md.read_text(encoding="utf-8", errors="ignore")
        # Raw measurement report copies were historically generated with an
        # evaluation-class label that has been replaced; only active narrative
        # pages are scanned here (report copies are scanned for paths below).
        if rel.startswith("docs/benchmarks/") and md.parent != ROOT / "docs/benchmarks" and md.name != "METHODOLOGY.md":
            continue
        if FORBIDDEN_PUBLIC_TERMS.search(content):
            errors.append(f"{rel}: contains numbered phase/certification terminology")
        if ABSOLUTE_PATH.search(content):
            errors.append(f"{rel}: contains absolute local path")


def _screenshots_checks(errors: list[str]) -> None:
    shots_dir = ROOT / "docs/assets/screenshots"
    for name in EXPECTED_SCREENSHOTS:
        path = shots_dir / name
        if not path.is_file():
            errors.append(f"missing dashboard screenshot: {path.relative_to(ROOT)}")
            continue
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            errors.append(f"{path.relative_to(ROOT)}: not a valid PNG")
            continue
        width, height = struct.unpack(">II", data[16:24])
        if width < 1200 or height < 800:
            errors.append(f"{path.relative_to(ROOT)}: screenshot too small ({width}x{height})")
        if len(data) < 50_000:
            errors.append(f"{path.relative_to(ROOT)}: screenshot suspiciously small")
    provenance = shots_dir / "README.md"
    if not provenance.is_file():
        errors.append("missing docs/assets/screenshots/README.md provenance note")
    else:
        text = provenance.read_text(encoding="utf-8")
        for phrase in ("disposable", "No production", "demo", "unmodified"):
            if phrase.lower() not in text.lower():
                errors.append(f"screenshot provenance missing phrase: {phrase}")
    ui_guide = (ROOT / "docs/UI_GUIDE.md").read_text(encoding="utf-8")
    for name in EXPECTED_SCREENSHOTS:
        if f"assets/screenshots/{name}" not in ui_guide:
            errors.append(f"docs/UI_GUIDE.md does not embed {name}")


def _validate_assets_and_charts(errors: list[str]) -> dict[str, Any]:
    chart_dir = ROOT / "docs/assets/charts"
    manifest_path = ROOT / "bench/benchmark_manifest.json"
    try:
        problems = charts._check_generated(ROOT, manifest_path, chart_dir)
    except ValueError as exc:
        errors.append(f"benchmark publication validation failed: {exc}")
        return {}
    for problem in problems:
        errors.append(f"benchmark charts/tables: {problem}")
    manifest = json.loads((chart_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2:
        errors.append("chart manifest schema_version must be 2")
    if manifest.get("primary_commit") != "08cf29576955bcaeda42c1be8e1deeffcbe1c60a":
        errors.append("chart manifest primary_commit mismatch")
    categories = [c.get("id") for c in manifest.get("categories", [])]
    if categories != ["A", "B", "C", "D", "E"]:
        errors.append("chart manifest categories must be A-E")
    chart_entries = manifest.get("charts", [])
    if [c.get("id") for c in chart_entries] != EXPECTED_CHART_IDS:
        errors.append("chart manifest chart family list mismatch")
    sha_map = manifest.get("sha256", {})
    for entry in chart_entries:
        cid = entry["id"]
        for field in ("title", "alt", "description", "csv", "table_key", "markdown_table_marker"):
            if not entry.get(field):
                errors.append(f"chart {cid}: missing manifest field {field}")
        for theme in ("light", "dark"):
            name = entry.get("theme_variants", {}).get(theme)
            if not name or not (chart_dir / name).is_file():
                errors.append(f"chart {cid}: missing {theme} variant")
                continue
            expected_hash = sha_map.get(name)
            actual_hash = hashlib.sha256((chart_dir / name).read_bytes()).hexdigest()
            if expected_hash != actual_hash:
                errors.append(f"chart {cid}: manifest sha256 mismatch for {name}")
        csv_rel = entry.get("csv")
        csv_path = chart_dir / str(csv_rel)
        if not csv_path.is_file():
            errors.append(f"chart {cid}: missing CSV {csv_rel}")
        else:
            if sha_map.get(csv_rel) != hashlib.sha256(csv_path.read_bytes()).hexdigest():
                errors.append(f"chart {cid}: manifest CSV sha256 mismatch")
            rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
            if not rows:
                errors.append(f"chart {cid}: CSV has no data rows")
            for key in ("alt", "description"):
                if entry.get(key) and cid == "retrieval-quality" and False:
                    pass
    if not manifest.get("charts"):
        errors.append("chart manifest has no charts")
    if manifest.get("competitor_chart_emitted") is not False:
        errors.append("competitor chart must not be emitted while all competitor rows are blocked")
    competitor_names = {row.get("name") for row in manifest.get("competitor_status", [])}
    if not EXPECTED_COMPETITORS <= competitor_names:
        errors.append("manifest competitor status missing supported competitors")
    for row in manifest.get("competitor_status", []):
        if row.get("status") != "BLOCKED" or row.get("available") is not False:
            errors.append(f"competitor {row.get('name')} must remain blocked/unavailable")
    blocked_text = json.dumps(manifest.get("blocked_comparisons", [])).lower()
    for token in ("official qa", "longmemeval-m", "competitor", "memoryagentbench", "1m and 10m", "sparse", "leaderboard"):
        if token not in blocked_text:
            errors.append(f"blocked comparisons missing disclosure: {token}")
    return manifest


def _source_paths_exist(root: Path, value: Any, errors: list[str], context: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "dataset_pins":
                continue
            _source_paths_exist(root, child, errors, f"{context}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _source_paths_exist(root, child, errors, f"{context}[{index}]")
    elif isinstance(value, str) and (value.startswith("docs/") or value.startswith("bench/")):
        raw = value.split("#", 1)[0]
        if not (root / raw).is_file():
            errors.append(f"{context}: referenced source file missing: {value}")


def _svg_asset_checks(errors: list[str], manifest: dict[str, Any]) -> None:
    chart_dir = ROOT / "docs/assets/charts"
    # Palette contrast
    for theme_name, colors in THEMES.items():
        for bg_key in ("bg", "panel", "panel_alt"):
            for fg_key in ("text", "muted"):
                ratio = contrast_ratio(colors[fg_key], colors[bg_key])
                if ratio < 4.5:
                    errors.append(f"{theme_name} {fg_key} on {bg_key} contrast {ratio:.2f} < 4.5")
            for fg_key in ("primary", "secondary", "positive", "warning", "negative", "unavailable"):
                ratio = contrast_ratio(colors[fg_key], colors[bg_key])
                if ratio < 3.0:
                    errors.append(f"{theme_name} {fg_key} on {bg_key} contrast {ratio:.2f} < 3.0")
    expected_svg_names = set()
    for entry in manifest.get("charts", []):
        expected_svg_names.update(entry.get("theme_variants", {}).values())
    actual_chart_svgs = {p.name for p in chart_dir.glob("*.svg")}
    if actual_chart_svgs != expected_svg_names:
        errors.append(f"chart SVG file set mismatch: {sorted(actual_chart_svgs)}")
    chart_tokens = {
        "retrieval-quality": ["recall@5", "recall@10", "recall@20", "%", "longmemeval", "locomo", "beir"],
        "latency-percentiles": ["p50", "p95", "p99", "ms", "lower is better"],
        "ingestion-throughput": ["records/sec", "memory ingestion", "bm25", "separate"],
        "evidence-quality": ["complete evidence", "returned evidence", "session", "multi-hop"],
        "recall-latency-pareto": ["recall@5", "p95 latency", "log scale", "%"],
        "scalability-tiers": ["1k", "10k", "100k", "1m", "10m", "unavailable", "synthetic", "ms", "req/s"],
        "release-evolution": ["p95 latency", "ingestion", "recall@5", "08cf295", "equivalent"],
    }
    for svg_path in sorted(chart_dir.glob("*.svg")):
        root = _parse_svg(svg_path, errors)
        if root is None:
            continue
        if root.attrib.get("width") != str(CHART_WIDTH):
            errors.append(f"{svg_path.name}: expected mobile-first chart width {CHART_WIDTH}")
        if root.attrib.get("data-theme") not in {"light", "dark"}:
            errors.append(f"{svg_path.name}: missing data-theme")
        if FORBIDDEN_PUBLIC_TERMS.search(svg_path.read_text(encoding="utf-8")):
            errors.append(f"{svg_path.name}: forbidden phase/certification terminology")
        fonts: list[float] = []
        for el in root.iter():
            font_size = el.attrib.get("font-size")
            if font_size:
                try:
                    fonts.append(float(font_size))
                except ValueError:
                    errors.append(f"{svg_path.name}: invalid font-size {font_size!r}")
        if not fonts:
            errors.append(f"{svg_path.name}: no font-size attributes found")
        else:
            min_font = min(fonts)
            if min_font < 12:
                errors.append(f"{svg_path.name}: font size {min_font} below 12px minimum")
            effective = min_font * 375.0 / CHART_WIDTH
            if effective < 9.5:
                errors.append(f"{svg_path.name}: effective mobile font {effective:.2f}px too small")
        content = _all_text(root).lower()
        chart_id = svg_path.name.rsplit("-", 1)[0]
        for token in chart_tokens.get(chart_id, []):
            if token not in content:
                errors.append(f"{svg_path.name}: missing chart label/token: {token}")
        # Never mix percentage and time on one axis: title/subtitle must not use both as same panel label.
        if re.search(r"title[^>]*>[^<]*(?:%[^<]*ms|ms[^<]*%)", svg_path.read_text(encoding="utf-8")):
            errors.append(f"{svg_path.name}: percentage and time appear mixed in title")
    # All public SVG assets render-check metadata (banner/architecture/charts)
    for svg in sorted((ROOT / "docs/assets").rglob("*.svg")):
        _parse_svg(svg, errors) if svg.name not in {p.name for p in chart_dir.glob("*.svg")} else None
    _check_banner(errors)
    _check_architecture_svgs(errors)


def _csv_rows(path: Path, errors: list[str]) -> list[dict[str, str]]:
    try:
        return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    except OSError as exc:
        errors.append(f"cannot read CSV {path.relative_to(ROOT)}: {exc}")
        return []


def _publication_data_checks(errors: list[str], manifest: dict[str, Any]) -> None:
    data_dir = ROOT / "docs/assets/charts/data"
    # Absolute local paths and phase terminology must be absent from public assets text.
    for path in sorted((ROOT / "docs/assets").rglob("*")):
        if not path.is_file() or path.suffix == ".png":
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        if ABSOLUTE_PATH.search(content):
            errors.append(f"{path.relative_to(ROOT)}: contains absolute local path")
        if FORBIDDEN_PUBLIC_TERMS.search(content):
            errors.append(f"{path.relative_to(ROOT)}: contains phase/certification wording")
    for folder in (
        ROOT / "docs/benchmarks/full-dataset-eval",
        ROOT / "docs/benchmarks/standalone-performance",
        ROOT / "docs/benchmarks/load-scale",
    ):
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix == ".gz":
                try:
                    content = gzip.decompress(path.read_bytes()).decode("utf-8", errors="ignore")
                except OSError:
                    content = ""
            elif path.suffix in {".json", ".md", ".csv", ".txt"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
            else:
                continue
            if ABSOLUTE_PATH.search(content):
                errors.append(f"{path.relative_to(ROOT)}: contains absolute local path")
            if "phase96-retrieval-performance" in content:
                errors.append(f"{path.relative_to(ROOT)}: contains temporary branch name")
    # Manifest provenance and sources
    for key in ("primary_commit", "primary_commit_short", "measurement_timestamps", "charts", "sources", "provenance", "reproducibility", "sha256", "tables"):
        if key not in manifest:
            errors.append(f"chart manifest missing key: {key}")
    provenance = manifest.get("provenance", {})
    for group, fields in (
        ("primary", ("expected_commit", "expected_engine_version", "database_versions", "token_budgets", "protocol", "repeats")),
        ("standalone", ("label", "notes")),
        ("load_scale", ("measurement_date", "published_from_commit", "git_commit_embedded", "notes")),
    ):
        section = provenance.get(group, {})
        for field in fields:
            if not section.get(field) and section.get(field) is not False:
                errors.append(f"manifest provenance.{group} missing {field}")
    if provenance.get("primary", {}).get("expected_commit") != "08cf29576955bcaeda42c1be8e1deeffcbe1c60a":
        errors.append("primary provenance expected commit mismatch")
    if provenance.get("load_scale", {}).get("git_commit_embedded") is not False:
        errors.append("load-scale provenance must disclose missing embedded git commit")
    _source_paths_exist(ROOT, manifest.get("sources", {}), errors, "manifest.sources")
    sources = manifest.get("sources", {})
    for source_path in re.findall(r'"(docs/[^"]+)"', json.dumps(sources)):
        if not (ROOT / source_path).is_file():
            errors.append(f"manifest source missing: {source_path}")
    # Check no telemetry/forbidden text in manifest/CSV/SVG
    manifest_text = (ROOT / "docs/assets/charts/manifest.json").read_text(encoding="utf-8")
    if FORBIDDEN_PUBLIC_TERMS.search(manifest_text):
        errors.append("chart manifest contains phase/certification wording")
    if ABSOLUTE_PATH.search(manifest_text):
        errors.append("chart manifest contains absolute local path")

    # Provenance CSV completeness
    prov_rows = _csv_rows(data_dir / "provenance.csv", errors)
    required_prov_fields = {
        "group", "category", "engine_version", "commit", "dirty", "timestamp", "hardware",
        "os", "embedding", "reranker", "db_type", "vector_server", "sqlite_version",
        "token_budgets", "protocol", "requested_k", "cutoffs", "ingest_mode",
        "samples", "questions", "qa_evaluated", "failed_samples", "failed_queries",
        "confidence_level", "repeats", "source",
    }
    if prov_rows:
        missing_fields = required_prov_fields - set(prov_rows[0].keys())
        if missing_fields:
            errors.append(f"provenance.csv missing fields: {sorted(missing_fields)}")
        primary_rows = [r for r in prov_rows if r["group"] == "primary_full_dataset"]
        if not primary_rows:
            errors.append("provenance.csv has no primary dataset rows")
        for row in primary_rows:
            if row["commit"] != "08cf29576955bcaeda42c1be8e1deeffcbe1c60a" or row["dirty"].lower() != "false":
                errors.append(f"provenance.csv primary row not clean expected commit: {row.get('source')}")
            if not row["hardware"] or not row["embedding"] or not row["reranker"]:
                errors.append("provenance.csv primary row missing hardware/model fields")
            if row["category"] == "B" and row["engine_version"] != "0.6.1":
                errors.append("native provenance engine_version should be 0.6.1")
        standalone_rows = [r for r in prov_rows if r["group"] == "standalone_performance"]
        standalone_commits = {r["commit"] for r in standalone_rows}
        expected_standalone = {
            "db2cfe0cdebd56454905123683bc17c13758590b",
            "76e4c1cb97f4c5244acfc7a8285af960a5450ce6",
            "533b8ac2f70e5e61e67452bcb698781c335404fc",
        }
        if standalone_commits != expected_standalone:
            errors.append(f"standalone provenance commits mismatch: {sorted(standalone_commits)}")
        for row in standalone_rows:
            if row["commit"] == "08cf29576955bcaeda42c1be8e1deeffcbe1c60a":
                errors.append("standalone row must not reuse primary commit")
        if not any(r["group"] == "load_scale" for r in prov_rows):
            errors.append("provenance.csv missing load-scale rows")

    # Gate failure representation
    gate_rows = _csv_rows(data_dir / "gates.csv", errors)
    statuses = [r["status"] for r in gate_rows]
    if statuses.count("PASS") != 17 or statuses.count("FAIL") != 13:
        errors.append(
            f"gate outcomes changed unexpectedly: PASS={statuses.count('PASS')} FAIL={statuses.count('FAIL')}"
        )
    if any(s not in {"PASS", "FAIL"} for s in statuses):
        errors.append("gate rows contain unexpected status")
    failing_gate_pairs = {(r["gate"], r["metric"]) for r in gate_rows if r["status"] == "FAIL"}
    for expected_fail in (
        ("longmemeval-full-targets", "complete_session_coverage_at_5"),
        ("locomo-full-targets", "recall_at_5"),
        ("locomo-full-targets", "by_category.multi_hop.recall_at_5"),
        ("longmemeval-engineering-targets", "latency_p95_ms"),
        ("longmemeval-engineering-targets", "ingestion.records_per_sec"),
        ("locomo-regression-complete-evidence", "complete_evidence_coverage_at_5"),
        ("longmemeval performance target", "records_per_sec"),
    ):
        if expected_fail not in failing_gate_pairs:
            errors.append(f"expected FAIL gate row missing: {expected_fail}")
    # Blocked comparisons
    blocked_rows = _csv_rows(data_dir / "blocked-comparisons.csv", errors)
    blocked_text = json.dumps(blocked_rows).lower()
    for required in ("official qa", "longmemeval-m", "competitor", "memoryagentbench", "1m and 10m", "official beir"):
        if required not in blocked_text:
            errors.append(f"blocked-comparisons.csv missing disclosure: {required}")
    if not any(r["status"] in {"BLOCKED", "PARTIAL/BLOCKED"} for r in blocked_rows):
        errors.append("blocked-comparisons.csv has no blocked rows")
    # Diagnostics unevaluated + QA blocked
    diag_rows = _csv_rows(data_dir / "diagnostics.csv", errors)
    if len(diag_rows) < 2:
        errors.append("diagnostics.csv incomplete")
    for row in diag_rows:
        if row.get("recall_at_5") not in {"unevaluated", ""} or row.get("complete_evidence_coverage_at_5") not in {"unevaluated", ""}:
            errors.append("MemoryAgentBench retrieval evidence must stay unevaluated")
        if row.get("qa_evaluated") not in {"0", ""}:
            errors.append("MemoryAgentBench QA evaluated must remain zero/blocked")
        if "qa blocked" not in row.get("status", "").lower():
            errors.append("MemoryAgentBench diagnostic status must disclose QA blocked")
    # Competitor table: unavailable items listed here with no score
    comp_rows = _csv_rows(data_dir / "competitor-status.csv", errors)
    if {r["competitor"] for r in comp_rows} != EXPECTED_COMPETITORS:
        errors.append("competitor-status.csv names mismatch")
    for row in comp_rows:
        if row["status"] != "BLOCKED" or row["available"] != "no":
            errors.append(f"competitor {row['competitor']} status must be blocked/unavailable")
        if row.get("score", "") != "":
            errors.append(f"competitor {row['competitor']} must have no fabricated score")
    competitor_svgs = [p for p in (ROOT / "docs/assets/charts").glob("*.svg") if "competitor" in p.name]
    if competitor_svgs:
        errors.append("competitor chart SVG must not be emitted without measured runs")
    # Load-scale unavailable rows must have empty metric cells, not zero
    scale_rows = _csv_rows(data_dir / "scalability-tiers.csv", errors)
    unavailable = [r for r in scale_rows if r["tier"] in {"1000000", "10000000"}]
    if len(unavailable) != 2:
        errors.append("scalability CSV must include 1M and 10M unavailable rows")
    for row in unavailable:
        if "unavailable" not in row["status"].lower():
            errors.append(f"tier {row['tier']} status must be UNAVAILABLE")
        for field in ("records", "cold_p50_ms", "cold_p95_ms", "cold_rps", "warm_rps", "locust_rps", "recovery_latency_ms"):
            if row.get(field, "") != "":
                errors.append(f"unavailable tier {row['tier']} must not invent {field}={row.get(field)!r}")
    synthetic_rows = [r for r in scale_rows if r["tier"] == "100000"]
    if len(synthetic_rows) != 1 or "synthetic" not in synthetic_rows[0]["seed_mode"] or "synthetic" not in synthetic_rows[0]["status"].lower():
        errors.append("100K tier must be clearly marked synthetic read-scale")
    if synthetic_rows:
        row = synthetic_rows[0]
        if row.get("cold_failed_checks") != "176" or row.get("cold_exit_code") != "99":
            errors.append("100K cold failed k6 checks/exit code must remain disclosed")
    # Standalone performance CSV separation and rejected ablation
    standalone_csv = _csv_rows(data_dir / "standalone-performance.csv", errors)
    if len(standalone_csv) != 3:
        errors.append("standalone-performance.csv should contain three standalone runs")
    roles = {r.get("role") for r in standalone_csv}
    if "rejected_ablation" not in roles or "optimized_default" not in roles:
        errors.append("standalone-performance.csv missing optimized/rejected roles")
    # Evolution CSV only equivalent default configs (no rejected fast64 in evolution)
    evo_rows = _csv_rows(data_dir / "release-evolution.csv", errors)
    if not evo_rows or any("fast64" in json.dumps(r).lower() for r in evo_rows):
        errors.append("release evolution CSV must contain only equivalent defaults, not rejected ablation")
    # All CSV numeric cells must be finite
    for csv_file in sorted(data_dir.glob("*.csv")):
        content = csv_file.read_text(encoding="utf-8")
        if re.search(r"\b(?:nan|inf|-inf|infinity)\b", content, re.IGNORECASE):
            errors.append(f"{csv_file.name}: contains non-finite token")
        for row in csv.DictReader(content.splitlines()):
            for key, value in row.items():
                if value is None:
                    continue
                if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
                    number = float(value)
                    if not math.isfinite(number):
                        errors.append(f"{csv_file.name}.{key}: non-finite value {value}")
    # Benchmark docs marker/table/blocked narrative
    benchmarks_doc = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    for marker in charts.DOC_MARKERS.values():
        for start in marker:
            if benchmarks_doc.count(start) != 1:
                errors.append(f"docs/benchmarks.md marker count invalid: {start}")
    for required in (
        "17 PASS / 13 FAIL",
        "BLOCKED",
        "UNAVAILABLE",
        "Full-dataset retrieval evaluation",
        "synthetic read-scale",
        "MISSING" if False else "not pooled",
    ):
        if required.lower() not in benchmarks_doc.lower():
            errors.append(f"docs/benchmarks.md missing disclosure phrase: {required}")
    if FORBIDDEN_PUBLIC_TERMS.search(benchmarks_doc):
        errors.append("docs/benchmarks.md contains phase/certification wording")
    for phrase in ("db2cfe0", "76e4c1cb", "533b8ac", "a0fb14e", "3e28666", "2f788b8"):
        if phrase not in benchmarks_doc:
            errors.append(f"docs/benchmarks.md missing provenance reconciliation commit: {phrase}")
    methodology = (ROOT / "docs/benchmarks/METHODOLOGY.md").read_text(encoding="utf-8")
    if FORBIDDEN_PUBLIC_TERMS.search(methodology):
        errors.append("benchmarks/METHODOLOGY.md contains phase/certification wording")
    for phrase in ("adapted", "unevaluated", "BLOCKED", "cc by-nc", "LongMemEval-M"):
        if phrase.lower() not in methodology.lower():
            errors.append(f"benchmarks/METHODOLOGY.md missing methodology disclosure: {phrase}")
    # Competitor names must be in methodology status table
    for name in EXPECTED_COMPETITORS:
        if name not in methodology:
            errors.append(f"benchmarks/METHODOLOGY.md missing competitor status: {name}")


def _compatibility_checks(errors: list[str]) -> None:
    for rel in COMPATIBILITY_STUBS:
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"compatibility redirect missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if "Archived" not in text and "moved" not in text.lower():
            errors.append(f"compatibility redirect does not explain move: {rel}")
        links = re.findall(r"\]\(([^)]+)\)", text)
        if not links:
            errors.append(f"compatibility redirect has no target link: {rel}")
    history = (ROOT / "docs/ENGINEERING_HISTORY.md").read_text(encoding="utf-8")
    for token in ("Historical", "not a", "archive/engineering/", "archive/benchmarks/"):
        if token not in history:
            errors.append(f"engineering history index missing expected text: {token}")


def validate(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    root = root.resolve()
    _readme_checks(errors)
    _docs_index_checks(errors)
    _screenshots_checks(errors)
    manifest = _validate_assets_and_charts(errors)
    _svg_asset_checks(errors, manifest)
    if manifest:
        _publication_data_checks(errors, manifest)
    _compatibility_checks(errors)
    report = check_docs.check_docs(root)
    for item in report["errors"]:
        errors.append(f"broken local link: {item['file']}:{item['line']}: {item['link']} ({item['error']})")
    if report["checked_files"] < 250 or report["checked_links"] < 800:
        errors.append(f"link checker coverage unexpectedly low: {report['checked_files']} files/{report['checked_links']} links")
    return errors


def main() -> int:
    errors = validate(ROOT)
    if errors:
        for error in errors:
            print(f"SHOWCASE VALIDATION ERROR: {error}")
        print(f"{len(errors)} showcase validation error(s).")
        return 1
    report = check_docs.check_docs(ROOT)
    print(
        "Showcase validation passed: README layout/quickstart, canonical docs index, "
        f"archive compatibility, SVG accessibility/theme/contrast, chart/CSV/manifest provenance "
        f"and truthful blocked/FAIL representation ({report['checked_files']} Markdown files, "
        f"{report['checked_links']} local links)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

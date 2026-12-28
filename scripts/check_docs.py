#!/usr/bin/env python3
"""Validate local Markdown links and heading anchors across the repository.

External URLs are skipped (no network check). Relative links are resolved from
the containing file; Markdown heading anchors are generated using the GitHub
slug algorithm. Fenced code blocks and inline code are ignored.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`+[^`]*`+")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_HTML_ANCHOR_RE = re.compile(r"""(?:id|name)=["']([^"']+)["']""")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _markdown_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md"):
        candidate = root / name
        if candidate.is_file():
            files.append(candidate)
    docs = root / "docs"
    if docs.is_dir():
        files.extend(sorted(docs.rglob("*.md")))
    for extra in ("examples/README.md", "frontend/README.md"):
        candidate = root / extra
        if candidate.is_file():
            files.append(candidate)
    return files


def heading_anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    duplicates: dict[str, int] = {}
    in_fence = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in _HTML_ANCHOR_RE.finditer(line):
            anchors.add(match.group(1).strip().lower())
        heading = _HEADING_RE.match(line)
        if not heading:
            continue
        text = heading.group(2)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"`([^`]*)`", r"\1", text)
        text = re.sub(r"<[^>]+>", "", text)
        text = text.strip().lower()
        text = "".join(ch for ch in text if ch.isalnum() or ch in " -_")
        slug = text.replace(" ", "-")
        count = duplicates.get(slug, 0)
        duplicates[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def _iter_links(path: Path) -> list[tuple[int, str]]:
    links: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        cleaned = _INLINE_CODE_RE.sub("", line)
        for match in _LINK_RE.finditer(cleaned):
            raw = match.group(1).strip()
            if raw.startswith("<") and ">" in raw:
                target = raw[1 : raw.index(">")]
            else:
                target = raw.split()[0] if raw.split() else ""
            if target:
                links.append((number, target))
    return links


def _resolve_target(source: Path, raw_target: str) -> tuple[str, str]:
    target = unquote(raw_target.strip())
    path_part, _, anchor = target.partition("#")
    path_part = path_part.split("?", 1)[0]
    return path_part, anchor


def check_docs(root: Path = ROOT) -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    checked_links = 0
    anchor_cache: dict[Path, set[str]] = {}
    files = _markdown_files(root)
    for source in files:
        rel_source = source.relative_to(root).as_posix()
        for line_no, raw_target in _iter_links(source):
            target = raw_target.strip()
            if not target or target.startswith("<") or _SCHEME_RE.match(target):
                continue
            if target.startswith("{#"):  # mkdocs-style anchor definitions
                continue
            path_part, anchor = _resolve_target(source, target)
            checked_links += 1
            if not path_part:
                destination: Path | None = source
            else:
                if path_part.startswith("/"):
                    destination = (root / path_part.lstrip("/")).resolve()
                else:
                    destination = (source.parent / path_part).resolve()
            try:
                destination.relative_to(root.resolve())
                outside_repo = False
            except ValueError:
                outside_repo = True
            if outside_repo or not destination.exists():
                errors.append(
                    {
                        "file": rel_source,
                        "line": line_no,
                        "link": raw_target,
                        "error": "missing target",
                    }
                )
                continue
            if anchor and destination.is_file() and destination.suffix == ".md":
                cached = anchor_cache.get(destination)
                if cached is None:
                    cached = heading_anchors(destination)
                    anchor_cache[destination] = cached
                if anchor.lower() not in cached:
                    errors.append(
                        {
                            "file": rel_source,
                            "line": line_no,
                            "link": raw_target,
                            "error": f"missing anchor #{anchor}",
                        }
                    )
    return {
        "checked_files": len(files),
        "checked_links": checked_links,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = check_docs(args.root.resolve())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"Checked {report['checked_files']} Markdown files and "
            f"{report['checked_links']} local links."
        )
        for item in report["errors"]:
            print(f"{item['file']}:{item['line']}: {item['error']}: {item['link']}")
        if not report["errors"]:
            print("All local documentation links and anchors are valid.")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 71–73 regressions: README constraints, documentation links/config/contracts."""

from __future__ import annotations

import inspect
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_readme_is_concise_landing_page_with_verified_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    words = text.split()
    assert 150 <= len(lines) <= 250
    assert 800 <= len(words) <= 1300
    assert text.startswith("# HippocampAI\n")
    assert len(re.findall(r"\[!\[", text)) <= 6
    for required in (
        "Quickstart (SDK",
        "First-run downloads",
        "Qdrant",
        "```mermaid",
        "Core capabilities",
        "Deployment options",
        "benchmark-summary.svg",
        "docs/QUICKSTART.md",
        "docs/README.md",
    ):
        assert required in text
    for stale in ("⭐ NEW", "**NEW", "102+", "Phases 61–70\n", "5360"):
        assert stale not in text


def test_documentation_has_zero_broken_links_and_anchors():
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_docs

    report = check_docs.check_docs(ROOT)
    assert report["errors"] == []
    assert report["checked_files"] >= 150
    assert report["checked_links"] >= 500


def test_canonical_docs_index_and_required_pages_exist():
    for path in (
        "docs/QUICKSTART.md",
        "docs/SAAS_API_COMPLETE_REFERENCE.md",
        "docs/DEPLOYMENT.md",
        "docs/README.md",
        "docs/archive/README.md",
        "docs/archive/phases/PHASE26_BENCHMARK_CERTIFICATION.md",
        "docs/PHASE62_70_CERTIFICATION.md",
        "docs/PHASE61_70_PRODUCTION_CHECKLIST.md",
    ):
        assert (ROOT / path).is_file(), path
    index = (ROOT / "docs/README.md").read_text(encoding="utf-8")
    for section in (
        "Getting started",
        "Core concepts",
        "SDK and API reference",
        "Integrations",
        "Architecture",
        "Deployment",
        "Security and operations",
        "Benchmarks",
        "Engineering history",
    ):
        assert f"## {section}" in index


def test_generated_config_reference_matches_schemas():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_config_reference.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    from hippocampai.config import Config
    from hippocampai.platform.config import PlatformConfig

    text = (ROOT / "docs/CONFIGURATION.md").read_text(encoding="utf-8")
    assert "QDRANT_URL" in text and "QDRANT_URL" in str(Config.model_fields["qdrant_url"].validation_alias)
    for name, field in PlatformConfig.model_fields.items():
        alias = field.validation_alias if isinstance(field.validation_alias, str) else name.upper()
        assert f"`{alias}`" in text
        assert f"`{name}`" in text


def _top_level_memory_client_calls(text: str):
    for match in re.finditer(r"(?<![A-Za-z])MemoryClient\s*\(", text):
        index = match.end()
        depth = 1
        quote: str | None = None
        escaped = False
        cursor = index
        while cursor < len(text) and depth:
            char = text[cursor]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            else:
                if char in "\"'":
                    quote = char
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
            cursor += 1
        yield match.start(), text[index : cursor - 1]


def _top_level_kwargs(block: str) -> list[tuple[str, str]]:
    # Strip line comments outside strings (sufficient for docs snippets).
    cleaned_lines = []
    for line in block.splitlines():
        if "#" in line:
            quote = None
            for i, char in enumerate(line):
                if quote:
                    if char == quote and (i == 0 or line[i - 1] != "\\"):
                        quote = None
                elif char in "\"'":
                    quote = char
                elif char == "#":
                    line = line[:i]
                    break
        cleaned_lines.append(line)
    block = "\n".join(cleaned_lines)
    parts: list[str] = []
    depth = 0
    quote = None
    escaped = False
    buffer: list[str] = []
    for char in block:
        if quote:
            buffer.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            buffer.append(char)
            continue
        if char in "([{":
            depth += 1
            buffer.append(char)
            continue
        if char in ")]}":
            depth -= 1
            buffer.append(char)
            continue
        if char == "," and depth == 0:
            parts.append("".join(buffer))
            buffer = []
            continue
        buffer.append(char)
    if buffer:
        parts.append("".join(buffer))
    out: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part or part.startswith("*") or "=" not in part:
            continue
        key, value = part.split("=", 1)
        out.append((key.strip(), value.strip()))
    return out


def test_docs_examples_use_valid_memoryclient_arguments_and_providers():
    from hippocampai.client import MemoryClient

    allowed = set(inspect.signature(MemoryClient.__init__).parameters) - {"self"}
    files = (
        [ROOT / "README.md"]
        + sorted((ROOT / "docs").glob("*.md"))
        + sorted((ROOT / "docs/ADR").glob("*.md"))
        + sorted((ROOT / "examples").glob("*.py"))
    )
    violations: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for offset, block in _top_level_memory_client_calls(text):
            line = text[:offset].count("\n") + 1
            for key, value in _top_level_kwargs(block):
                if ":" in key:  # documented signature annotation, not a call kwarg
                    continue
                if key not in allowed:
                    violations.append(f"{path.relative_to(ROOT)}:{line}: invalid kwarg {key}")
                if key == "llm_provider" and not (
                    value.startswith(('"', "'")) or value.strip() == "None"
                ):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{line}: llm_provider must be provider name, got {value[:40]}"
                    )
    assert violations == []
    # Invalid historical examples must be corrected in active docs.
    active_text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in files if path.exists())
    assert "MemoryClient(backend=" not in active_text
    assert 'MemoryClient(\n    llm_provider=OllamaLLM' not in active_text
    assert "102+" not in active_text


def test_historical_phase_reports_are_archived_and_current_docs_are_separate():
    archived = list((ROOT / "docs/archive/phases").glob("PHASE*.md"))
    assert len(archived) >= 30
    assert not (ROOT / "docs/PHASE26_BENCHMARK_CERTIFICATION.md").exists()
    assert not (ROOT / "docs/PHASE46_60_EVIDENCE_AND_CERTIFICATION.md").exists()
    archive_readme = (ROOT / "docs/archive/README.md").read_text(encoding="utf-8")
    assert "current status claims" in archive_readme

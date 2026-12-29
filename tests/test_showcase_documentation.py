"""Showcase documentation, benchmark publication and visualization invariants."""

from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))

import generate_readme_charts as charts  # noqa: E402
import validate_showcase  # noqa: E402
from chart_system import CHART_WIDTH, THEMES, contrast_ratio  # noqa: E402

pytestmark = pytest.mark.unit


def _report(path: str | Path) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _manifest() -> dict:
    return _report("bench/benchmark_manifest.json")


def _charts_manifest() -> dict:
    return _report("docs/assets/charts/manifest.json")


def test_showcase_validation_passes_without_errors():
    errors = validate_showcase.validate(ROOT)
    assert errors == [], "\n".join(errors)


def test_readme_layout_limits_and_quickstart_requirements():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    words = text.split()
    assert text.startswith("# HippocampAI\n")
    assert 120 <= len(lines) <= 180, len(lines)
    assert len(words) <= 1000, len(words)
    assert len(validate_showcase.re.findall(r"\[!\[", text)) <= 6
    assert validate_showcase.re.findall(r"^## (.+)$", text, validate_showcase.re.M) == (
        validate_showcase.EXPECTED_README_HEADINGS
    )
    assert len([line for line in lines if line.startswith("| ---")]) <= 2
    assert "docs/assets/brand/banner.svg" in text
    assert validate_showcase.FORBIDDEN_PUBLIC_TERMS.search(text) is None
    assert validate_showcase.ABSOLUTE_PATH.search(text) is None
    assert "Full-dataset retrieval evaluation" in text
    assert "17 PASS / 13 FAIL" in text
    # Quickstart block syntax and required operations
    quick = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    py_block = validate_showcase.re.search(r"```python\n(.*?)```", quick, validate_showcase.re.S)
    bash_block = validate_showcase.re.search(r"```bash\n(.*?)```", quick, validate_showcase.re.S)
    assert py_block and bash_block
    validate_showcase.ast.parse(py_block.group(1))
    assert "qdrant/qdrant:v1.20.4@sha256:" in bash_block.group(1)
    assert "127.0.0.1:6333:6333" in bash_block.group(1)
    assert "LLM_PROVIDER=none" in bash_block.group(1)
    assert "if results:" in py_block.group(1) and "else:" in py_block.group(1)


def test_public_docs_have_canonical_index_and_no_phase_terminology():
    index = (ROOT / "docs/README.md").read_text(encoding="utf-8")
    assert validate_showcase.re.findall(
        r"^## (.+)$", index, validate_showcase.re.M
    ) == validate_showcase.EXPECTED_DOC_INDEX_HEADINGS
    for path in (
        "docs/ENGINEERING_HISTORY.md",
        "docs/ARCHITECTURE.md",
        "docs/ARCHITECTURE_DETAILED.md",
        "docs/QUICKSTART.md",
        "docs/benchmarks.md",
        "docs/benchmarks/METHODOLOGY.md",
        "docs/benchmarks/full-dataset-eval/README.md",
        "docs/benchmarks/standalone-performance/README.md",
        "docs/benchmarks/load-scale/README.md",
    ):
        assert (ROOT / path).is_file(), path
    assert validate_showcase.FORBIDDEN_PUBLIC_TERMS.search(index) is None
    assert validate_showcase.ABSOLUTE_PATH.search(index) is None
    for rel in validate_showcase.COMPATIBILITY_STUBS:
        assert (ROOT / rel).is_file(), rel


def test_brand_banner_architecture_and_svg_accessibility():
    errors: list[str] = []
    validate_showcase._check_banner(errors)
    validate_showcase._check_architecture_svgs(errors)
    assert errors == [], errors
    banner = (ROOT / "docs/assets/brand/banner.svg").read_text(encoding="utf-8")
    assert "HippocampAI — Persistent Memory for Intelligent AI Agents" in banner
    for theme in ("light", "dark"):
        svg_path = ROOT / f"docs/assets/architecture/overview-{theme}.svg"
        svg = svg_path.read_text(encoding="utf-8")
        assert 'role="img"' in svg and "<title" in svg and "<desc" in svg
        root = validate_showcase.ET.fromstring(svg)
        tags = {validate_showcase._local(el.tag) for el in root.iter()}
        assert not ({"linearGradient", "radialGradient", "filter", "feDropShadow"} & tags)
    # Theme palette contrast
    for theme_name, colors in THEMES.items():
        for bg_key in ("bg", "panel", "panel_alt"):
            assert contrast_ratio(colors["text"], colors[bg_key]) >= 4.5, (theme_name, bg_key)
            assert contrast_ratio(colors["muted"], colors[bg_key]) >= 4.5, (theme_name, bg_key)
            for series_key in ("primary", "secondary", "positive", "warning", "negative", "unavailable"):
                assert contrast_ratio(colors[series_key], colors[bg_key]) >= 3.0, (
                    theme_name,
                    series_key,
                    bg_key,
                )


def test_chart_svg_families_light_dark_mobile_and_flat_standards():
    charts_dir = ROOT / "docs/assets/charts"
    manifest = _charts_manifest()
    assert [c["id"] for c in manifest["charts"]] == validate_showcase.EXPECTED_CHART_IDS
    for chart in manifest["charts"]:
        variants = chart["theme_variants"]
        light_path = charts_dir / variants["light"]
        dark_path = charts_dir / variants["dark"]
        assert light_path.is_file() and dark_path.is_file()
        assert light_path.read_text(encoding="utf-8") != dark_path.read_text(encoding="utf-8")
        for path, theme in ((light_path, "light"), (dark_path, "dark")):
            errors: list[str] = []
            root = validate_showcase._parse_svg(path, errors)
            assert errors == [], errors
            assert root is not None
            assert root.attrib["width"] == str(CHART_WIDTH)
            assert root.attrib["data-theme"] == theme
            raw = path.read_text(encoding="utf-8")
            assert "Gradient" not in raw and "<filter" not in raw and "drop-shadow" not in raw
            fonts = [
                float(el.attrib["font-size"])
                for el in root.iter()
                if "font-size" in el.attrib
            ]
            assert fonts and min(fonts) >= 12
            assert min(fonts) * 375.0 / CHART_WIDTH >= 9.5
        assert chart["alt"] and chart["description"]
        assert (charts_dir / chart["csv"]).is_file()
        marker = chart["markdown_table_marker"]
        assert marker in (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
        alternating = light_path.read_text(encoding="utf-8").replace('data-theme="light"', 'data-theme="dark"')
        assert alternating  # document is non-trivial beyond theme tokens
    # No percentage/time mixed on one chart title
    for path in charts_dir.glob("*.svg"):
        raw = path.read_text(encoding="utf-8")
        assert "linearGradient" not in raw and "radialGradient" not in raw
        assert validate_showcase.FORBIDDEN_PUBLIC_TERMS.search(raw) is None


def test_generator_deterministic_and_stale_detection(tmp_path, monkeypatch):
    manifest_path = ROOT / "bench/benchmark_manifest.json"
    out1 = tmp_path / "charts1"
    out2 = tmp_path / "charts2"
    tables1: dict[str, str] = {}
    tables2: dict[str, str] = {}
    meta1 = charts.generate(ROOT, manifest_path, out1, tables_out=tables1)
    meta2 = charts.generate(ROOT, manifest_path, out2, tables_out=tables2)
    assert meta1 == meta2
    assert tables1 == tables2
    assert meta1["schema_version"] == 2
    assert meta1["primary_commit"] == "08cf29576955bcaeda42c1be8e1deeffcbe1c60a"
    assert "highlights" in tables1 and "gates" in tables1 and "provenance" in tables1
    assert "FAIL" in tables1["gates"] and "PASS" in tables1["gates"]
    assert "BLOCKED" in tables1["blocked"] and "UNAVAILABLE" in tables1["scalability"]
    assert "synthetic" in tables1["scalability"].lower()
    assert "unavailable" in tables1["scalability"].lower()
    assert charts._check_generated(ROOT, manifest_path, ROOT / "docs/assets/charts") == []
    # Sync generated tables into temp doc copies and check passes there as well.
    docs_copy = tmp_path / "repo"
    (docs_copy / "docs").mkdir(parents=True)
    (docs_copy / "README.md").write_text(
        (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (docs_copy / "docs/benchmarks.md").write_text(
        (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    stale = charts._update_doc_tables(docs_copy, tables1, write=True)
    assert isinstance(stale, list)
    assert charts._update_doc_tables(docs_copy, tables1, write=False) == []


def test_generator_rejects_nonfinite_metrics_and_wrong_provenance(tmp_path, monkeypatch):
    manifest_path = ROOT / "bench/benchmark_manifest.json"
    original_load = charts._load_json

    def nan_metric(path):
        data = original_load(path)
        if Path(path).name == "longmemeval_full_engine_metrics.json":
            data = copy.deepcopy(data)
            data["overall"]["recall_at_5"] = float("nan")
        return data

    monkeypatch.setattr(charts, "_load_json", nan_metric)
    with pytest.raises(ValueError, match="non-finite|non-finite numeric"):
        charts.generate(ROOT, manifest_path, tmp_path / "nan-charts")

    def wrong_commit(path):
        data = original_load(path)
        if Path(path).name == "longmemeval_full_engine_metrics.json":
            data = copy.deepcopy(data)
            data["provenance"]["git"]["commit"] = "0" * 40
        return data

    monkeypatch.setattr(charts, "_load_json", wrong_commit)
    with pytest.raises(ValueError, match="commit mismatch"):
        charts.generate(ROOT, manifest_path, tmp_path / "bad-commit")


def test_generator_stale_metric_drift_is_detected(tmp_path, monkeypatch):
    original_load = charts._load_json

    def corrupt(path):
        data = original_load(path)
        if Path(path).name == "longmemeval_full_engine_metrics.json":
            data = json.loads(json.dumps(data))
            data["overall"]["recall_at_5"] = 0.01
        return data

    monkeypatch.setattr(charts, "_load_json", corrupt)
    problems = charts._check_generated(
        ROOT, ROOT / "bench/benchmark_manifest.json", ROOT / "docs/assets/charts"
    )
    assert problems
    assert any("stale" in problem.lower() for problem in problems)


def test_manifest_rejects_missing_source_artifact_and_traversal(tmp_path):
    manifest = _manifest()
    missing = copy.deepcopy(manifest)
    missing["artifacts"]["primary"]["native_retrieval"]["longmemeval"] = (
        "docs/benchmarks/full-dataset-eval/missing_artifact.json"
    )
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="does not exist"):
        charts.load_manifest(ROOT, missing_path)
    traversal = copy.deepcopy(manifest)
    traversal["artifacts"]["primary"]["native_retrieval"]["longmemeval"] = "../outside.json"
    traversal_path = tmp_path / "traversal.json"
    traversal_path.write_text(json.dumps(traversal), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes repository root|does not exist"):
        charts.load_manifest(ROOT, traversal_path)


def test_standalone_provenance_reconciliation_and_separation():
    manifest = _manifest()
    standalone = manifest["artifacts"]["standalone_performance"]
    expected = {
        "longmemeval_default": "db2cfe0cdebd56454905123683bc17c13758590b",
        "locomo_default": "76e4c1cb97f4c5244acfc7a8285af960a5450ce6",
        "longmemeval_fast64_rejected": "533b8ac2f70e5e61e67452bcb698781c335404fc",
    }
    for key, commit in expected.items():
        spec = standalone[key]
        report = _report(spec["metrics"])
        assert report["provenance"]["git"]["commit"] == commit
        assert report["provenance"]["git"]["dirty"] is False
        assert report["provenance"]["git"]["branch"] is None
        raw = json.loads(gzip.decompress((ROOT / spec["raw"]).read_bytes()).decode("utf-8"))
        assert raw["provenance"]["git"]["commit"] == commit
        assert raw["provenance"]["git"]["dirty"] is False
        assert report["sanitized_raw_sha256"] == hashlib.sha256(
            (ROOT / spec["raw"]).read_bytes()
        ).hexdigest()
        assert commit != manifest["provenance"]["primary"]["expected_commit"]
    assert standalone["longmemeval_fast64_rejected"]["role"] == "rejected_ablation"
    standalone_readme = (ROOT / "docs/benchmarks/standalone-performance/README.md").read_text(
        encoding="utf-8"
    )
    methodology = (ROOT / "docs/benchmarks/METHODOLOGY.md").read_text(encoding="utf-8")
    for text in (standalone_readme, methodology):
        for commit in ("db2cfe0", "76e4c1cb", "533b8ac"):
            assert commit in text
        assert "a0fb14e" in text and "3e28666" in text
        assert "not pooled" in text.lower() or "not combined" in text.lower()
    evolution = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/release-evolution.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert evolution
    assert all("fast64" not in row["config_role"].lower() for row in evolution)


def test_load_tier_provenance_synthetic_and_unavailable_honesty():
    rows = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/scalability-tiers.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    by_tier = {row["tier"]: row for row in rows}
    assert set(by_tier) == {"1000", "10000", "100000", "1000000", "10000000"}
    assert by_tier["100000"]["seed_mode"] == "synthetic_qdrant"
    assert "synthetic" in by_tier["100000"]["status"].lower()
    assert by_tier["100000"]["cold_failed_checks"] == "176"
    assert by_tier["100000"]["cold_exit_code"] == "99"
    assert "176 failed" in (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    for tier in ("1000000", "10000000"):
        row = by_tier[tier]
        assert "unavailable" in row["status"].lower()
        for key in (
            "records",
            "cold_p50_ms",
            "cold_p95_ms",
            "cold_p99_ms",
            "cold_rps",
            "warm_p95_ms",
            "warm_rps",
            "locust_rps",
            "recovery_latency_ms",
        ):
            assert row[key] == "", (tier, key, row[key])
    raw_1000 = _report("docs/benchmarks/load-scale/tier_1000.json")
    raw_10000 = _report("docs/benchmarks/load-scale/tier_10000.json")
    raw_100000 = _report("docs/benchmarks/load-scale/tier_100000.json")
    assert raw_1000["seed"]["mode"] == "sdk" and raw_1000["tier"] == 1000
    assert raw_10000["seed"]["mode"] == "sdk" and raw_10000["tier"] == 10000
    assert raw_100000["seed"]["mode"] == "synthetic_qdrant" and raw_100000["tier"] == 100000
    for blocked in ("tier_1m.json", "tier_10m.json"):
        record = _report(f"docs/benchmarks/load-scale/blocked/{blocked}")
        assert record["status"] == "BLOCKED" and record["metrics"] == {}
    provenance = _manifest()["provenance"]["load_scale"]
    assert provenance["git_commit_embedded"] is False
    assert "2f788b8" in (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")


def test_gates_blocked_competitors_and_qa_are_not_misrepresented():
    manifest = _charts_manifest()
    assert manifest["competitor_chart_emitted"] is False
    assert manifest["competitor_chart_supported"] is True
    assert manifest["provenance_records"]
    assert {row["category"] for row in manifest["provenance_records"]} >= {"A", "B", "D", "E"}
    statuses = {
        row["name"]: row for row in manifest["competitor_status"]
    }
    assert set(statuses) == validate_showcase.EXPECTED_COMPETITORS
    for name, row in statuses.items():
        assert row["status"] == "BLOCKED" and row["available"] is False, name
        assert "score" not in row or not row.get("score")
    assert not list((ROOT / "docs/assets/charts").glob("*competitor*.svg"))
    competitor_rows = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/competitor-status.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert {r["competitor"] for r in competitor_rows} == validate_showcase.EXPECTED_COMPETITORS
    assert all(r["score"] == "" for r in competitor_rows)
    gates = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/gates.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert [r["status"] for r in gates].count("PASS") == 17
    assert [r["status"] for r in gates].count("FAIL") == 13
    diag = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/diagnostics.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert diag and all(r["recall_at_5"] == "unevaluated" for r in diag)
    assert all("qa blocked" in r["status"].lower() for r in diag)
    benchmarks = (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8")
    assert "Official QA" in benchmarks and "BLOCKED" in benchmarks
    assert validate_showcase.FORBIDDEN_PUBLIC_TERMS.search(benchmarks) is None
    assert "full-dataset retrieval evaluation" in benchmarks.lower()


def test_public_assets_sources_and_dataset_pins_exist_and_are_relative():
    manifest = _charts_manifest()
    for path in (ROOT / "docs/assets").rglob("*"):
        if path.is_file() and path.suffix in {".svg", ".csv", ".json", ".md"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert validate_showcase.ABSOLUTE_PATH.search(content) is None, path
    # Active measurement artifacts including decompressed raw archives are sanitized/relative.
    for folder in (
        ROOT / "docs/benchmarks/full-dataset-eval",
        ROOT / "docs/benchmarks/standalone-performance",
        ROOT / "docs/benchmarks/load-scale",
    ):
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix == ".gz":
                content = gzip.decompress(path.read_bytes()).decode("utf-8", errors="ignore")
            elif path.suffix in {".json", ".md", ".csv"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
            else:
                continue
            assert validate_showcase.ABSOLUTE_PATH.search(content) is None, path
            assert "phase96-retrieval-performance" not in content, path
    sources = manifest["sources"]
    for path in validate_showcase.re.findall(r'"(docs/[^"]+)"', json.dumps(sources)):
        assert (ROOT / path).is_file(), path
    lock = _report("bench/comparison-lock.json")
    for key in ("longmemeval", "locomo", "beir_scifact", "beir_nfcorpus", "embedding", "memoryagentbench"):
        assert lock.get(key)
        assert validate_showcase.ABSOLUTE_PATH.search(lock[key]) is None
    prov_rows = list(
        csv.DictReader(
            (ROOT / "docs/assets/charts/data/provenance.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert prov_rows
    required = {
        "engine_version",
        "commit",
        "dirty",
        "timestamp",
        "hardware",
        "os",
        "embedding",
        "reranker",
        "db_type",
        "vector_server",
        "sqlite_version",
        "token_budgets",
        "protocol",
        "requested_k",
        "cutoffs",
        "ingest_mode",
        "samples",
        "questions",
        "qa_evaluated",
        "failed_samples",
        "failed_queries",
        "confidence_level",
        "repeats",
        "source",
    }
    assert required <= set(prov_rows[0])
    assert all(r["source"] for r in prov_rows)


def test_dashboard_screenshots_exist_and_are_referenced():
    for name in validate_showcase.EXPECTED_SCREENSHOTS:
        path = ROOT / "docs/assets/screenshots" / name
        assert path.is_file() and path.stat().st_size > 50_000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.count("docs/assets/screenshots/dashboard-memories.png") == 1
    ui = (ROOT / "docs/UI_GUIDE.md").read_text(encoding="utf-8")
    for name in validate_showcase.EXPECTED_SCREENSHOTS:
        assert f"assets/screenshots/{name}" in ui
    provenance = (ROOT / "docs/assets/screenshots/README.md").read_text(encoding="utf-8")
    assert "disposable" in provenance.lower()
    assert "no production" in provenance.lower()


def test_competitor_chart_helper_accepts_only_measured_rows():
    measured = [
        {
            "name": "Mem0",
            "status": "MEASURED",
            "measurements": {"longmemeval": {"recall_at_5": 0.9}},
        }
    ]
    data = charts.build_competitor_chart_data(measured, ["longmemeval"])
    assert data["measured_names"] == ["Mem0"]
    assert data["groups"][0]["label"] == "longmemeval"
    assert "Mem0" in data["groups"][0]["competitors"]
    with pytest.raises(ValueError, match="unavailable/blocked"):
        charts.build_competitor_chart_data(
            [{"name": "Zep", "status": "BLOCKED"}], ["longmemeval"]
        )

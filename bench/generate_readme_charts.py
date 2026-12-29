"""Publish deterministic benchmark charts, CSV data and Markdown tables.

The publication source of truth is ``bench/benchmark_manifest.json`` (schema
v2) and the measured machine-readable artifacts it references. The generator:

- validates clean-commit provenance, dataset pins, finite metrics and separate
  experimental-commit groups;
- builds Categories A-E without pooling incompatible tracks or commits;
- renders reusable, accessible light/dark SVG charts from ``bench.chart_system``;
- writes accompanying CSV data and deterministic Markdown tables;
- records a repo-relative manifest with checksums; and
- supports ``--check`` staleness validation used by CI.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from bench.chart_system import (
    CHART_WIDTH,
    MARGIN_X,
    THEMES,
    SvgCanvas,
    draw_grouped_bar_panel,
    draw_horizontal_bar_panel,
    draw_legend,
    draw_range_panel,
    draw_scatter_panel,
    draw_vertical_bar_panel,
    nice_ticks,
    wrap_text,
)

BENCHMARK_ORDER = ["longmemeval", "locomo", "beir_scifact", "beir_nfcorpus"]
PRIMARY_BENCHMARKS = BENCHMARK_ORDER
NATIVE_KEYS = {name: name for name in BENCHMARK_ORDER}
CONTROL_KEYS = {
    "longmemeval": "longmemeval_bm25",
    "locomo": "locomo_bm25",
    "beir_scifact": "beir_scifact_bm25",
    "beir_nfcorpus": "beir_nfcorpus_bm25",
}
ENGINE_LABELS = {
    "native": "HippocampAI native engine",
    "bm25": "BM25 sparse control",
}
ABSOLUTE_PATH_RE = re.compile(
    r"(?<![\w$])/(?:Users|private|var/folders|home|tmp|opt)/|file://|[A-Za-z]:\\\\"
)

README_MARKERS = {
    "highlights": (
        "<!-- BENCHMARK_HIGHLIGHTS_TABLE_START -->",
        "<!-- BENCHMARK_HIGHLIGHTS_TABLE_END -->",
    )
}
DOC_MARKERS = {
    "retrieval_quality": (
        "<!-- BENCHMARK_RETRIEVAL_QUALITY_TABLE_START -->",
        "<!-- BENCHMARK_RETRIEVAL_QUALITY_TABLE_END -->",
    ),
    "latency": (
        "<!-- BENCHMARK_LATENCY_TABLE_START -->",
        "<!-- BENCHMARK_LATENCY_TABLE_END -->",
    ),
    "ingestion": (
        "<!-- BENCHMARK_INGESTION_TABLE_START -->",
        "<!-- BENCHMARK_INGESTION_TABLE_END -->",
    ),
    "evidence": (
        "<!-- BENCHMARK_EVIDENCE_TABLE_START -->",
        "<!-- BENCHMARK_EVIDENCE_TABLE_END -->",
    ),
    "pareto": (
        "<!-- BENCHMARK_PARETO_TABLE_START -->",
        "<!-- BENCHMARK_PARETO_TABLE_END -->",
    ),
    "scalability": (
        "<!-- BENCHMARK_SCALABILITY_TABLE_START -->",
        "<!-- BENCHMARK_SCALABILITY_TABLE_END -->",
    ),
    "evolution": (
        "<!-- BENCHMARK_EVOLUTION_TABLE_START -->",
        "<!-- BENCHMARK_EVOLUTION_TABLE_END -->",
    ),
    "competitor": (
        "<!-- BENCHMARK_COMPETITOR_TABLE_START -->",
        "<!-- BENCHMARK_COMPETITOR_TABLE_END -->",
    ),
    "diagnostics": (
        "<!-- BENCHMARK_DIAGNOSTICS_TABLE_START -->",
        "<!-- BENCHMARK_DIAGNOSTICS_TABLE_END -->",
    ),
    "standalone": (
        "<!-- BENCHMARK_STANDALONE_TABLE_START -->",
        "<!-- BENCHMARK_STANDALONE_TABLE_END -->",
    ),
    "gates": (
        "<!-- BENCHMARK_GATES_TABLE_START -->",
        "<!-- BENCHMARK_GATES_TABLE_END -->",
    ),
    "variability": (
        "<!-- BENCHMARK_VARIABILITY_TABLE_START -->",
        "<!-- BENCHMARK_VARIABILITY_TABLE_END -->",
    ),
    "blocked": (
        "<!-- BENCHMARK_BLOCKED_TABLE_START -->",
        "<!-- BENCHMARK_BLOCKED_TABLE_END -->",
    ),
    "provenance": (
        "<!-- BENCHMARK_PROVENANCE_TABLE_START -->",
        "<!-- BENCHMARK_PROVENANCE_TABLE_END -->",
    ),
}


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load JSON artifact {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"artifact must be a JSON object: {path}")
    return data


def _safe_repo_path(root: Path, raw: Any, *, optional: bool = False) -> Optional[Path]:
    if raw is None and optional:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"manifest path must be a non-empty string: {raw!r}")
    if raw.startswith(("/", "\\")) or "://" in raw:
        raise ValueError(f"manifest paths must be repository-relative: {raw!r}")
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"manifest path escapes repository root: {raw!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"manifest artifact does not exist: {raw}")
    return candidate


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("report provenance timestamp is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid provenance timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _assert_finite_numbers(value: Any, *, name: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name}: non-finite numeric value {value!r}")
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_numbers(child, name=f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite_numbers(child, name=f"{name}[{index}]")


def load_manifest(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != 2:
        raise ValueError("unsupported benchmark manifest schema_version (expected 2)")
    if not isinstance(manifest.get("benchmark_set"), str) or not manifest["benchmark_set"]:
        raise ValueError("manifest benchmark_set is required")
    categories = manifest.get("categories")
    if not isinstance(categories, list) or [c.get("id") for c in categories] != ["A", "B", "C", "D", "E"]:
        raise ValueError("manifest must define separate categories A-E")
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, dict) or not set(BENCHMARK_ORDER) <= set(benchmarks):
        raise ValueError("manifest benchmarks metadata is required for all primary datasets")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifest artifacts object is required")

    resolved: dict[str, Any] = {"manifest": manifest, "benchmarks": benchmarks, "categories": categories}

    primary = artifacts.get("primary") or {}
    if not isinstance(primary, dict):
        raise ValueError("manifest artifacts.primary must be an object")
    native_raw = primary.get("native_retrieval") or {}
    control_raw = primary.get("controlled_baselines") or {}
    diagnostics_raw = primary.get("diagnostics") or {}
    supporting_raw = primary.get("supporting") or {}
    for name in ("native_retrieval", "controlled_baselines", "diagnostics", "supporting"):
        if not isinstance(primary.get(name), dict) or not primary.get(name):
            raise ValueError(f"manifest artifacts.primary.{name} is required")
    resolved["native"] = {
        bench: _safe_repo_path(root, native_raw.get(bench))
        for bench in PRIMARY_BENCHMARKS
    }
    resolved["controls"] = {
        bench: _safe_repo_path(root, control_raw.get(CONTROL_KEYS[bench]))
        for bench in PRIMARY_BENCHMARKS
    }
    resolved["diagnostics"] = {
        key: _safe_repo_path(root, value) for key, value in diagnostics_raw.items()
    }
    if set(resolved["diagnostics"]) != {
        "memoryagentbench_hippocampai",
        "memoryagentbench_bm25",
    }:
        raise ValueError("manifest diagnostics must define MemoryAgentBench native and BM25 artifacts")
    resolved["supporting"] = {
        key: _safe_repo_path(root, value) for key, value in supporting_raw.items()
    }
    for key in ("p99_latency", "variability", "commands"):
        if key not in resolved["supporting"]:
            raise ValueError(f"manifest supporting artifact missing: {key}")

    standalone_raw = artifacts.get("standalone_performance") or {}
    if not isinstance(standalone_raw, dict) or not standalone_raw:
        raise ValueError("manifest artifacts.standalone_performance is required")
    resolved["standalone"] = {}
    for key, spec in standalone_raw.items():
        if not isinstance(spec, dict):
            raise ValueError(f"standalone artifact spec must be an object: {key}")
        resolved["standalone"][key] = {
            **spec,
            "metrics_path": _safe_repo_path(root, spec.get("metrics")),
            "raw_path": _safe_repo_path(root, spec.get("raw")),
            "report_path": _safe_repo_path(root, spec.get("report")),
        }

    load_raw = artifacts.get("load_scale") or {}
    if not isinstance(load_raw, dict):
        raise ValueError("manifest artifacts.load_scale is required")
    resolved["load_scale"] = {
        key: _safe_repo_path(root, value) for key, value in load_raw.items()
    }
    for key in ("tier_1000", "tier_10000", "tier_100000", "blocked_1m", "blocked_10m"):
        if key not in resolved["load_scale"]:
            raise ValueError(f"manifest load_scale artifact missing: {key}")

    resolved["gates"] = _safe_repo_path(root, manifest.get("gates"))
    resolved["dataset_pins"] = _safe_repo_path(root, manifest.get("dataset_pins"))
    resolved["comparison_lock"] = _safe_repo_path(root, manifest.get("dataset_pins"))
    reproducibility = manifest.get("reproducibility")
    if not isinstance(reproducibility, dict):
        raise ValueError("manifest reproducibility must be an object")
    for key in ("commands", "comparison_lock", "methodology"):
        _safe_repo_path(root, reproducibility.get(key))
    for key, value in (reproducibility.get("dataset_pins") or {}).items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"manifest reproducibility dataset pin is invalid: {key}")
        _safe_repo_path(root, value.split("#", 1)[0])
    resolved["reproducibility"] = reproducibility
    blocked = manifest.get("blocked_comparisons", [])
    if not isinstance(blocked, list):
        raise ValueError("manifest blocked_comparisons must be a list")
    competitors = manifest.get("competitor_status", [])
    if not isinstance(competitors, list):
        raise ValueError("manifest competitor_status must be a list")
    required_competitors = {"Mem0", "Zep", "Graphiti", "Letta", "MemOS", "Cognee", "Supermemory"}
    names = {row.get("name") for row in competitors if isinstance(row, dict)}
    if not required_competitors <= names:
        raise ValueError("manifest competitor_status must list all supported competitors")
    for row in competitors:
        if row.get("status") != "BLOCKED" and row.get("measurements"):
            raise ValueError("competitor scores require a verified measured row")
    return resolved


def _validate_report(
    report: dict[str, Any],
    *,
    name: str,
    allowed_classes: Sequence[str],
    expected_commit: str,
    expected_dirty: bool,
    expected_engine_version: str,
    is_control: bool = False,
) -> dict[str, Any]:
    _assert_finite_numbers(report, name=name)
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{name}: missing provenance")
    timestamp = _parse_timestamp(provenance.get("timestamp"))
    git = provenance.get("git")
    if not isinstance(git, dict):
        raise ValueError(f"{name}: missing provenance git information")
    if git.get("commit") != expected_commit:
        raise ValueError(
            f"{name}: commit mismatch: expected {expected_commit[:12]}, found {str(git.get('commit'))[:12]}"
        )
    if git.get("dirty") is not expected_dirty:
        raise ValueError(f"{name}: dirty state mismatch (expected clean={not expected_dirty})")
    if expected_dirty:
        raise ValueError(f"{name}: dirty benchmark artifacts are not publishable")
    if provenance.get("evaluation_class") not in allowed_classes:
        raise ValueError(
            f"{name}: unexpected raw evaluation class {provenance.get('evaluation_class')!r}"
        )
    engine = provenance.get("engine") or {}
    if engine.get("package_version") != expected_engine_version:
        raise ValueError(
            f"{name}: engine version mismatch: expected {expected_engine_version}, "
            f"found {engine.get('package_version')!r}"
        )
    if not isinstance(engine.get("package_version"), str) or not engine.get("package_version"):
        raise ValueError(f"{name}: engine package version is required")
    config = provenance.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{name}: missing retrieval config")
    if config.get("do_qa") is not False:
        raise ValueError(f"{name}: QA must remain unevaluated/disabled for retrieval-only artifacts")
    if config.get("result_label") != "adapted":
        raise ValueError(f"{name}: expected adapted protocol result_label")
    if provenance.get("ranking_protocol") != "shared_depth":
        raise ValueError(f"{name}: expected shared_depth ranking protocol")
    if provenance.get("requested_k") != 20 or config.get("cutoffs") != [1, 5, 10, 20]:
        raise ValueError(f"{name}: expected requested_k=20 and cutoffs [1, 5, 10, 20]")
    tokens = config.get("token_budgets")
    if tokens != [512, 1024, 2048, 4096, 8192]:
        raise ValueError(f"{name}: token budgets missing or unexpected")
    models = provenance.get("models")
    if not isinstance(models, dict) or not models.get("embedding") or not models.get("embedding_revision"):
        raise ValueError(f"{name}: embedding model/revision provenance is required")
    if models.get("llm_provider") != "none":
        raise ValueError(f"{name}: LLM provider must be none for retrieval-only publication")
    engine_settings = provenance.get("engine_settings")
    if is_control:
        engine_settings = engine_settings if isinstance(engine_settings, dict) else {}
        reranker_value = engine_settings.get("reranker_model") or "not applicable (lexical-only control)"
        db_type_value = engine_settings.get("db_type") or "in-process BM25 (no metadata database)"
    else:
        if not isinstance(engine_settings, dict) or not engine_settings.get("reranker_model"):
            raise ValueError(f"{name}: reranker model configuration is required")
        if not engine_settings.get("db_type"):
            raise ValueError(f"{name}: metadata database type is required")
        reranker_value = engine_settings.get("reranker_model")
        db_type_value = engine_settings.get("db_type")
    hardware = provenance.get("hardware")
    if not isinstance(hardware, dict) or not hardware.get("cpu_model") or not hardware.get("system"):
        raise ValueError(f"{name}: hardware/OS provenance is required")
    dataset = provenance.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError(f"{name}: dataset provenance is required")
    if not (
        dataset.get("sha256")
        or dataset.get("revision")
        or (isinstance(dataset.get("metadata"), dict) and dataset["metadata"].get("file_sha256"))
    ):
        raise ValueError(f"{name}: dataset checksum/revision is required")
    ingestion = report.get("ingestion")
    if not isinstance(ingestion, dict) or not isinstance(ingestion.get("records_per_sec"), (int, float)):
        raise ValueError(f"{name}: ingestion provenance is required")
    if ingestion.get("failed_samples") != 0 or provenance.get("failed_sample_count") != 0:
        raise ValueError(f"{name}: failed samples must be zero for published full runs")
    if provenance.get("failed_query_count") != 0:
        raise ValueError(f"{name}: failed queries must be zero for published full runs")
    confidence = ((report.get("confidence_intervals") or {}).get("overall")) or {}
    if "latency_p95_ms" not in confidence:
        raise ValueError(f"{name}: 95% bootstrap confidence intervals are required")
    if provenance.get("evaluation_class") == "full_certification" and "recall_at_5" not in confidence:
        raise ValueError(f"{name}: retrieval 95% confidence intervals are required")
    for metric, ci in confidence.items():
        if isinstance(ci, dict):
            low, mean, high = ci.get("low"), ci.get("mean"), ci.get("high")
            for value in (low, mean, high):
                if value is None or not math.isfinite(float(value)):
                    raise ValueError(f"{name}: non-finite CI for {metric}")
            if not (float(low) <= float(mean) + 1e-12 and float(mean) <= float(high) + 1e-12):
                raise ValueError(f"{name}: invalid CI ordering for {metric}")
    if not isinstance(report.get("overall"), dict):
        raise ValueError(f"{name}: missing overall metrics")
    return {
        "timestamp": timestamp.isoformat(),
        "commit": git["commit"],
        "dirty": False,
        "engine_version": engine.get("package_version"),
        "hardware": hardware,
        "models": models,
        "reranker": reranker_value,
        "db_type": db_type_value,
        "config": config,
        "provenance": provenance,
        "dataset": dataset,
    }


def _validate_dataset_pins(
    root: Path,
    lock: dict[str, Any],
    reports_by_name: dict[str, dict[str, Any]],
    native_reports: dict[str, dict[str, Any]],
    control_reports: dict[str, dict[str, Any]],
) -> None:
    for key, value in lock.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"comparison lock value must be a non-empty string: {key}")
        if ABSOLUTE_PATH_RE.search(value):
            raise ValueError(f"comparison lock contains an absolute local path: {key}")
    lock_keys = {
        "longmemeval",
        "locomo",
        "beir_scifact",
        "beir_nfcorpus",
        "embedding",
        "memoryagentbench",
    }
    missing = lock_keys - set(lock)
    if missing:
        raise ValueError(f"comparison lock missing dataset pins: {sorted(missing)}")
    if not lock["beir_scifact"].startswith("sha256:") or not lock["beir_nfcorpus"].startswith("sha256:"):
        raise ValueError("BEIR dataset pins must record sha256 checksums")
    for report_name, report in [
        *((f"native:{key}", value) for key, value in native_reports.items()),
        *((f"control:{key}", value) for key, value in control_reports.items()),
    ]:
        provenance = report["provenance"]
        models = provenance.get("models") or {}
        if models.get("embedding_revision") != lock["embedding"]:
            raise ValueError(f"{report_name}: embedding revision does not match comparison lock")
        dataset = provenance.get("dataset") or {}
        if dataset.get("name") == "longmemeval" and dataset.get("revision") != lock["longmemeval"]:
            raise ValueError(f"{report_name}: LongMemEval revision does not match comparison lock")
        if dataset.get("name") == "locomo" and dataset.get("revision") != lock["locomo"]:
            raise ValueError(f"{report_name}: LoCoMo revision does not match comparison lock")
        if dataset.get("name") == "beir":
            hashes = (dataset.get("metadata") or {}).get("file_sha256") or {}
            if not {"corpus.jsonl", "queries.jsonl", "test.tsv"} <= set(hashes):
                raise ValueError(f"{report_name}: BEIR per-file checksums are required")
    for report_name, report in reports_by_name.items():
        if not report["provenance"].get("command"):
            raise ValueError(f"{report_name}: exact command provenance is required")
    commands_path = root / "docs/benchmarks/full-dataset-eval/commands.json"
    commands = _load_json(commands_path)
    if not commands.get("measured_commit"):
        raise ValueError("commands artifact measured commit missing")
    serialized = json.dumps(commands)
    if ABSOLUTE_PATH_RE.search(serialized):
        raise ValueError("commands artifact contains an absolute local path")


def _validate_supporting(
    root: Path,
    resolved: dict[str, Any],
    expected_commit: str,
    reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    p99 = _load_json(resolved["supporting"]["p99_latency"])
    _assert_finite_numbers(p99, name="p99_latency")
    entries = p99.get("reports")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("p99_latency artifact is missing reports")
    for key, entry in entries.items():
        raw_path = _safe_repo_path(root, entry.get("raw_artifact"))
        metrics_path = _safe_repo_path(root, entry.get("metrics_artifact"))
        if entry.get("dirty") is not False:
            raise ValueError(f"p99 latency artifact {key} is not marked clean")
        if entry.get("report_commit") != expected_commit:
            raise ValueError(f"p99 latency provenance mismatch for {key}")
        if hashlib.sha256(raw_path.read_bytes()).hexdigest() != entry.get("raw_sha256"):
            raise ValueError(f"p99 raw artifact checksum mismatch for {key}")
        if hashlib.sha256(metrics_path.read_bytes()).hexdigest() != entry.get("metrics_sha256"):
            raise ValueError(f"p99 metrics artifact checksum mismatch for {key}")
        for metric in ("p50", "p95", "p99"):
            value = (entry.get("latency_ms") or {}).get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"p99 latency {key}.{metric} is missing or non-finite")

    variability = _load_json(resolved["supporting"]["variability"])
    _assert_finite_numbers(variability, name="variability")
    if variability.get("schema_version") != 1:
        raise ValueError("unsupported variability schema")
    if variability.get("commit") != expected_commit:
        raise ValueError("variability artifact commit mismatch")
    repeats = variability.get("repeats")
    if not isinstance(repeats, dict) or set(repeats) != {"longmemeval", "locomo"}:
        raise ValueError("variability artifact must contain LongMemEval and LoCoMo repeats")
    for bench, payload in repeats.items():
        for key in ("run_1_artifact", "run_2_artifact"):
            _safe_repo_path(root, payload.get(key))
        for metric, row in (payload.get("metrics") or {}).items():
            run_1, run_2 = float(row["run_1"]), float(row["run_2"])
            if not math.isfinite(run_1) or not math.isfinite(run_2):
                raise ValueError(f"variability {bench}.{metric} is non-finite")
            if not math.isclose(row["delta"], run_2 - run_1, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"variability delta mismatch for {bench}.{metric}")
            if not math.isclose(row["mean"], (run_1 + run_2) / 2, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"variability mean mismatch for {bench}.{metric}")
            if not math.isclose(row["range"], abs(run_2 - run_1), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"variability range mismatch for {bench}.{metric}")
    commands = _load_json(resolved["supporting"]["commands"])
    if commands.get("measured_commit") != expected_commit:
        raise ValueError("commands measured commit does not match primary provenance")
    if ABSOLUTE_PATH_RE.search(json.dumps(commands)):
        raise ValueError("commands artifact contains an absolute local path")
    return {"p99_latency": p99, "variability": variability, "commands": commands}


def _validate_standalone(
    root: Path,
    resolved: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    expected_version = manifest["provenance"]["primary"]["expected_engine_version"]
    out: dict[str, dict[str, Any]] = {}
    for key, spec in resolved["standalone"].items():
        report = _load_json(spec["metrics_path"])
        info = _validate_report(
            report,
            name=f"standalone:{key}",
            allowed_classes=("full_certification",),
            expected_commit=spec["expected_commit"],
            expected_dirty=spec.get("expected_dirty", False),
            expected_engine_version=expected_version,
        )
        raw_compressed = spec["raw_path"].read_bytes()
        if hashlib.sha256(raw_compressed).hexdigest() != report.get("sanitized_raw_sha256"):
            raise ValueError(f"standalone:{key} sanitized raw artifact checksum mismatch")
        raw_uncompressed = gzip.decompress(raw_compressed)
        if hashlib.sha256(raw_uncompressed).hexdigest() != report.get(
            "sanitized_raw_uncompressed_sha256"
        ):
            raise ValueError(f"standalone:{key} sanitized raw uncompressed checksum mismatch")
        raw_data = json.loads(raw_uncompressed.decode("utf-8"))
        raw_info = _validate_report(
            raw_data,
            name=f"standalone raw:{key}",
            allowed_classes=("full_certification",),
            expected_commit=spec["expected_commit"],
            expected_dirty=spec.get("expected_dirty", False),
            expected_engine_version=expected_version,
        )
        if raw_info["timestamp"] != info["timestamp"]:
            raise ValueError(f"standalone:{key} raw/metrics timestamp mismatch")
        for forbidden in ("/Users/", "/private/", "phase96-retrieval-performance"):
            if forbidden in raw_uncompressed.decode("utf-8") or forbidden in spec["metrics_path"].read_text():
                raise ValueError(f"standalone:{key} contains forbidden local/branch provenance text")
        # Only equivalent default configuration may be compared with the primary commit.
        if spec.get("role") == "optimized_default":
            primary_report = {
                "longmemeval": _load_json(resolved["native"]["longmemeval"]),
                "locomo": _load_json(resolved["native"]["locomo"]),
            }[spec["equivalent_to_primary"]]
            _assert_equivalent_default_config(primary_report, report, key)
        out[key] = {"report": report, "info": info, "spec": spec, "raw_sha256": hashlib.sha256(raw_compressed).hexdigest()}
    return out


def _assert_equivalent_default_config(primary: dict[str, Any], optimized: dict[str, Any], name: str) -> None:
    left_p = primary["provenance"]
    right_p = optimized["provenance"]
    left_config = left_p.get("config") or {}
    right_config = right_p.get("config") or {}
    for key in (
        "cutoffs",
        "do_qa",
        "fairness_track",
        "ingest_batch_size",
        "ingest_mode",
        "ingest_type",
        "k",
        "result_label",
        "seed",
        "token_budgets",
    ):
        if left_config.get(key) != right_config.get(key):
            raise ValueError(f"standalone:{name} config {key} is not equivalent to primary configuration")
    left_engine = left_p.get("engine_settings") or {}
    right_engine = right_p.get("engine_settings") or {}
    for key in (
        "embed_model",
        "enable_reranking",
        "llm_provider",
        "reranker_model",
        "retrieval_profile",
        "top_k_final",
        "top_k_qdrant",
        "weight_sim",
        "weight_rerank",
        "weight_recency",
        "weight_importance",
        "enable_span_vectors",
        "cache_backend",
        "db_type",
    ):
        if left_engine.get(key) != right_engine.get(key):
            raise ValueError(f"standalone:{name} engine setting {key} is not equivalent to primary configuration")
    if left_p.get("models", {}).get("embedding") != right_p.get("models", {}).get("embedding"):
        raise ValueError(f"standalone:{name} embedding model is not equivalent")
    if left_p.get("models", {}).get("embedding_revision") != right_p.get("models", {}).get("embedding_revision"):
        raise ValueError(f"standalone:{name} embedding revision is not equivalent")
    for key in ("cutoffs", "requested_k", "ranking_protocol"):
        if primary["provenance"].get(key) != optimized["provenance"].get(key):
            raise ValueError(f"standalone:{name} protocol field {key} is not equivalent")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _overall(report: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not report:
        return {}
    value = report.get("overall")
    return value if isinstance(value, dict) else {}


def _metric(report: Optional[dict[str, Any]], key: str) -> Optional[float]:
    value = _overall(report).get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"non-finite or invalid metric {key}: {value!r}")
    return float(value)


def _category_metric(report: Optional[dict[str, Any]], category: str, key: str) -> Optional[float]:
    value = (((report or {}).get("by_category") or {}).get(category) or {}).get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"non-finite or invalid category metric {category}.{key}: {value!r}")
    return float(value)


def _ci(report: Optional[dict[str, Any]], metric: str) -> Optional[tuple[float, float]]:
    overall = (report or {}).get("confidence_intervals") or {}
    entry = (overall.get("overall") or {}).get(metric) if isinstance(overall, dict) else None
    if not isinstance(entry, dict):
        return None
    low, high = entry.get("low"), entry.get("high")
    if low is None or high is None:
        return None
    return float(low), float(high)


def _category_ci(
    report: Optional[dict[str, Any]], category: str, metric: str
) -> Optional[tuple[float, float]]:
    overall = (report or {}).get("confidence_intervals") or {}
    entry = ((overall.get("by_category") or {}).get(category) or {}).get(metric)
    if not isinstance(entry, dict):
        return None
    low, high = entry.get("low"), entry.get("high")
    if low is None or high is None:
        return None
    return float(low), float(high)


def _ingestion(report: Optional[dict[str, Any]]) -> Optional[float]:
    value = ((report or {}).get("ingestion") or {}).get("records_per_sec")
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"non-finite ingestion rate: {value!r}")
    return float(value)


def _ingestion_data(report: dict[str, Any]) -> dict[str, Any]:
    ingestion = report.get("ingestion") or {}
    return {
        "mode": ingestion.get("mode"),
        "ingest_mode": ingestion.get("ingest_mode"),
        "records": ingestion.get("records_ingested"),
        "records_per_sec": _ingestion(report),
        "duration_sec": ingestion.get("duration_sec"),
        "failed_samples": ingestion.get("failed_samples"),
        "batch_size": ingestion.get("batch_size"),
    }


def _context_tokens(report: Optional[dict[str, Any]]) -> Optional[float]:
    return _metric(report, "mean_context_tokens")


def _failures(report: Optional[dict[str, Any]]) -> str:
    provenance = (report or {}).get("provenance") or {}
    queries = provenance.get("failed_query_count")
    samples = provenance.get("failed_sample_count")
    if queries is None and samples is None:
        overall = _overall(report)
        queries = overall.get("failed_queries", 0)
        samples = overall.get("failed_samples", 0)
    return f"{int(queries or 0)}/{int(samples or 0)}"


def _counts(report: dict[str, Any], bench: Optional[str] = None) -> dict[str, Any]:
    provenance = report.get("provenance") or {}
    overall = _overall(report)
    dataset = provenance.get("dataset") or {}
    return {
        "samples": report.get("num_samples") if report.get("num_samples") is not None else dataset.get("num_samples"),
        "questions": report.get("num_questions"),
        "questions_planned": report.get("num_questions_planned"),
        "scored_questions": overall.get("retrieval_scored_questions"),
        "documents": provenance.get("corpus_documents"),
        "queries": provenance.get("queries_evaluated"),
        "qa_evaluated": report.get("qa_evaluated"),
        "ingest_mode": (report.get("ingestion") or {}).get("ingest_mode"),
    }


def _fmt_float(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    if not math.isfinite(float(value)):
        raise ValueError(f"non-finite value cannot be published: {value!r}")
    return f"{float(value):.{digits}f}"


def _fmt_ci(ci: Optional[tuple[float, float]], digits: int = 4) -> str:
    if not ci:
        return ""
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _fmt_pct(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "unevaluated"
    return f"{value * 100:.{digits}f}%"


def _fmt_pct_ci(report: Optional[dict[str, Any]], metric: str) -> str:
    value = _metric(report, metric)
    if value is None:
        return "unevaluated"
    ci = _ci(report, metric)
    suffix = f" {_fmt_ci(ci)}" if ci else ""
    return f"{value:.4f}{suffix}"


def _md_cell(value: Any) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(v) for v in row) + " |")
    return "\n".join(lines)


def _csv_text(fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {}
        for key in fieldnames:
            value = row.get(key, "")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"non-finite CSV value for {key}")
            clean[key] = "" if value is None else value
        writer.writerow(clean)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Gates, provenance and auxiliary tables
# ---------------------------------------------------------------------------


def _thresholds(gates: dict[str, Any], gate_name: str) -> dict[str, dict[str, Any]]:
    for gate in gates.get("gates", []):
        if gate.get("name") == gate_name:
            return dict(gate.get("metrics") or {})
    raise ValueError(f"quality gate not found: {gate_name}")


def _threshold(gates: dict[str, Any], gate_name: str, metric: str) -> Optional[dict[str, Any]]:
    return _thresholds(gates, gate_name).get(metric)


def _perf_targets(gates: dict[str, Any], dataset: str) -> dict[str, dict[str, Any]]:
    return dict((gates.get("performance_targets") or {}).get(dataset) or {})


def _metric_at_path(report: Optional[dict[str, Any]], path: str) -> Optional[float]:
    if report is None:
        return None
    if path in {"records_per_sec", "ingestion.records_per_sec"}:
        return _ingestion(report)
    if path.startswith("by_category."):
        parts = path.split(".")[1:]
        node: Any = report.get("by_category") or {}
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        if node is None:
            return None
        if not isinstance(node, (int, float)) or not math.isfinite(float(node)):
            raise ValueError(f"non-finite gate metric at {path}")
        return float(node)
    value = _overall(report).get(path)
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"non-finite gate metric {path}")
    return float(value)


def _target_status(actual: Optional[float], rule: Optional[dict[str, Any]]) -> str:
    if not rule or actual is None:
        return "MEASURED"
    if "min" in rule and actual < float(rule["min"]):
        return "FAIL"
    if "max" in rule and actual > float(rule["max"]):
        return "FAIL"
    return "PASS"


def _target_text(rule: Optional[dict[str, Any]]) -> str:
    if not rule:
        return "—"
    if "min" in rule:
        return f">= {float(rule['min']):g}"
    if "max" in rule:
        return f"<= {float(rule['max']):g}"
    return "—"


def _metric_display(path: str, value: Optional[float]) -> str:
    if value is None:
        return "—"
    if "latency_" in path:
        return f"{value:.1f} ms"
    if path == "mean_context_tokens":
        return f"{value:.1f} tokens"
    if "records_per_sec" in path:
        return f"{value:.2f} rec/s"
    return f"{value:.4f}"


def _gate_report(gate_name: str, reports: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    if gate_name.startswith("longmemeval"):
        return reports.get("longmemeval")
    if gate_name.startswith("locomo"):
        return reports.get("locomo")
    if gate_name == "beir-scifact-bm25":
        return reports.get("beir_scifact_bm25")
    if gate_name == "beir-scifact-hippocampai-full":
        return reports.get("beir_scifact")
    return None


def _gate_rows(gates: dict[str, Any], reports: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for gate in gates.get("gates", []):
        if gate.get("name") in {"synthetic-smoke-quality", "beir-scifact-slice-hippocampai"}:
            continue
        name = str(gate.get("name") or "")
        report = _gate_report(name, reports)
        if report is None:
            raise ValueError(f"gate {name} has no mapped report")
        for metric, rule in (gate.get("metrics") or {}).items():
            value = _metric_at_path(report, metric)
            rows.append(
                {
                    "gate": name,
                    "metric": metric,
                    "target": _target_text(rule),
                    "measured": _metric_display(metric, value),
                    "status": _target_status(value, rule) if value is not None else "UNEVALUATED",
                    "source": "bench/eval/quality_gates.json",
                }
            )
    for dataset, metrics in (gates.get("performance_targets") or {}).items():
        report = reports.get(dataset)
        if report is None:
            raise ValueError(f"performance target dataset has no report: {dataset}")
        for metric, rule in (metrics or {}).items():
            value = _metric_at_path(report, metric)
            rows.append(
                {
                    "gate": f"{dataset} performance target",
                    "metric": metric,
                    "target": _target_text(rule),
                    "measured": _metric_display(metric, value),
                    "status": _target_status(value, rule) if value is not None else "UNEVALUATED",
                    "source": "bench/eval/quality_gates.json",
                }
            )
    return rows


def _provenance_records(
    resolved: dict[str, Any], reports: dict[str, Any], standalone: dict[str, Any]
) -> list[dict[str, Any]]:
    primary_meta = resolved["manifest"]["provenance"]["primary"]
    rows: list[dict[str, Any]] = []
    groups = [
        ("B", "native", reports["native"]),
        ("A", "control", reports["controls"]),
    ]
    for category, engine_kind, mapping in groups:
        for bench, report in mapping.items():
            provenance = report["provenance"]
            counts = _counts(report)
            config = provenance["config"]
            rows.append(
                {
                    "group": "primary_full_dataset",
                    "category": category,
                    "benchmark": bench,
                    "engine": "HippocampAI native engine" if engine_kind == "native" else "BM25 sparse control",
                    "engine_version": provenance["engine"].get("package_version"),
                    "commit": provenance["git"]["commit"],
                    "dirty": provenance["git"]["dirty"],
                    "timestamp": provenance["timestamp"],
                    "hardware": provenance["hardware"].get("cpu_model"),
                    "os": provenance["hardware"].get("platform"),
                    "embedding": provenance["models"].get("embedding"),
                    "embedding_revision": provenance["models"].get("embedding_revision"),
                    "reranker": (provenance.get("engine_settings") or {}).get("reranker_model")
                    if engine_kind == "native"
                    else "not applicable (lexical-only control)",
                    "llm_provider": provenance["models"].get("llm_provider"),
                    "db_type": (provenance.get("engine_settings") or {}).get("db_type")
                    if engine_kind == "native"
                    else "in-process BM25 (no metadata database)",
                    "vector_server": primary_meta["database_versions"]["vector_server"]
                    if engine_kind == "native"
                    else "not used (in-process BM25 control)",
                    "vector_client": provenance.get("dependencies", {}).get("qdrant-client"),
                    "sqlite_version": primary_meta["database_versions"]["metadata_store"]
                    if engine_kind == "native"
                    else "not used by BM25 adapter",
                    "token_budgets": " ".join(str(x) for x in config.get("token_budgets", [])),
                    "protocol": provenance.get("ranking_protocol"),
                    "requested_k": provenance.get("requested_k"),
                    "cutoffs": " ".join(str(x) for x in config.get("cutoffs", [])),
                    "ingest_mode": config.get("ingest_mode"),
                    "ingest_batch_size": config.get("ingest_batch_size"),
                    "samples": counts.get("samples") if counts.get("samples") is not None else counts.get("documents"),
                    "questions": counts.get("questions") if counts.get("questions") is not None else counts.get("queries"),
                    "questions_planned": counts.get("questions_planned"),
                    "qa_evaluated": counts.get("qa_evaluated"),
                    "failed_samples": provenance.get("failed_sample_count"),
                    "failed_queries": provenance.get("failed_query_count"),
                    "confidence_level": config.get("confidence"),
                    "repeats": "2 clean-state runs (variability artifact)" if bench in {"longmemeval", "locomo"} else "single full run",
                    "evaluation_label": "Full-dataset retrieval evaluation",
                    "source": (
                        (resolved["native"][bench] if engine_kind == "native" else resolved["controls"][bench])
                        .relative_to(Path(resolved["root"]))
                        .as_posix()
                    ),
                }
            )
    for key, report in reports["diagnostics"].items():
        provenance = report["provenance"]
        counts = _counts(report, "memoryagentbench")
        rows.append(
            {
                "group": "diagnostic_retrieval_only",
                "category": "E",
                "benchmark": "memoryagentbench",
                "engine": "HippocampAI native engine" if "hippocampai" in key else "BM25 sparse control",
                "engine_version": provenance["engine"].get("package_version"),
                "commit": provenance["git"]["commit"],
                "dirty": provenance["git"]["dirty"],
                "timestamp": provenance["timestamp"],
                "hardware": provenance["hardware"].get("cpu_model"),
                "os": provenance["hardware"].get("platform"),
                "embedding": provenance["models"].get("embedding"),
                "embedding_revision": provenance["models"].get("embedding_revision"),
                "reranker": (provenance.get("engine_settings") or {}).get("reranker_model"),
                "llm_provider": provenance["models"].get("llm_provider"),
                "db_type": (provenance.get("engine_settings") or {}).get("db_type"),
                "vector_server": primary_meta["database_versions"]["vector_server"],
                "vector_client": provenance.get("dependencies", {}).get("qdrant-client"),
                "sqlite_version": primary_meta["database_versions"]["metadata_store"],
                "token_budgets": " ".join(str(x) for x in provenance["config"].get("token_budgets", [])),
                "protocol": provenance.get("ranking_protocol"),
                "requested_k": provenance.get("requested_k"),
                "cutoffs": " ".join(str(x) for x in provenance["config"].get("cutoffs", [])),
                "ingest_mode": provenance["config"].get("ingest_mode"),
                "ingest_batch_size": provenance["config"].get("ingest_batch_size"),
                "samples": counts.get("samples"),
                "questions": counts.get("questions"),
                "questions_planned": counts.get("questions_planned"),
                "qa_evaluated": counts.get("qa_evaluated"),
                "failed_samples": provenance.get("failed_sample_count"),
                "failed_queries": provenance.get("failed_query_count"),
                "confidence_level": provenance["config"].get("confidence"),
                "repeats": "single diagnostic run",
                "evaluation_label": "Retrieval-only diagnostic (QA blocked)",
                "source": resolved["diagnostics"][key].relative_to(Path(resolved["root"])).as_posix(),
            }
        )
    for key, payload in standalone.items():
        report = payload["report"]
        provenance = report["provenance"]
        counts = _counts(report)
        rows.append(
            {
                "group": "standalone_performance",
                "category": "E",
                "benchmark": payload["spec"].get("equivalent_to_primary"),
                "engine": "HippocampAI native engine",
                "engine_version": provenance["engine"].get("package_version"),
                "commit": provenance["git"]["commit"],
                "dirty": provenance["git"]["dirty"],
                "timestamp": provenance["timestamp"],
                "hardware": provenance["hardware"].get("cpu_model"),
                "os": provenance["hardware"].get("platform"),
                "embedding": provenance["models"].get("embedding"),
                "embedding_revision": provenance["models"].get("embedding_revision"),
                "reranker": (provenance.get("engine_settings") or {}).get("reranker_model"),
                "llm_provider": provenance["models"].get("llm_provider"),
                "db_type": (provenance.get("engine_settings") or {}).get("db_type"),
                "vector_server": primary_meta["database_versions"]["vector_server"],
                "vector_client": provenance.get("dependencies", {}).get("qdrant-client"),
                "sqlite_version": primary_meta["database_versions"]["metadata_store"],
                "token_budgets": " ".join(str(x) for x in provenance["config"].get("token_budgets", [])),
                "protocol": provenance.get("ranking_protocol"),
                "requested_k": provenance.get("requested_k"),
                "cutoffs": " ".join(str(x) for x in provenance["config"].get("cutoffs", [])),
                "ingest_mode": provenance["config"].get("ingest_mode"),
                "ingest_batch_size": provenance["config"].get("ingest_batch_size"),
                "samples": counts.get("samples") if counts.get("samples") is not None else counts.get("documents"),
                "questions": counts.get("questions") if counts.get("questions") is not None else counts.get("queries"),
                "questions_planned": counts.get("questions_planned"),
                "qa_evaluated": counts.get("qa_evaluated"),
                "failed_samples": provenance.get("failed_sample_count"),
                "failed_queries": provenance.get("failed_query_count"),
                "confidence_level": provenance["config"].get("confidence"),
                "repeats": "single clean-commit standalone run" if payload["spec"].get("role") == "optimized_default" else "single rejected-ablation run",
                "evaluation_label": "Full-dataset retrieval evaluation" if payload["spec"].get("role") == "optimized_default" else "Rejected ablation diagnostic",
                "source": payload["spec"]["metrics"].split("#")[0],
                "raw_source": payload["spec"]["raw"],
            }
        )
    load_meta = resolved["manifest"]["provenance"]["load_scale"]
    for key in ("tier_1000", "tier_10000", "tier_100000"):
        tier = reports["tiers"][key]
        rows.append(
            {
                "group": "load_scale",
                "category": "D",
                "benchmark": f"tier_{tier['tier']}",
                "engine": "HippocampAI async REST API + local Qdrant/SQLite",
                "engine_version": load_meta.get("engine_version"),
                "commit": load_meta.get("published_from_commit"),
                "dirty": "not embedded in tier artifact",
                "timestamp": f"{tier.get('date_utc', load_meta.get('measurement_date'))} (date only)",
                "hardware": load_meta.get("hardware"),
                "os": tier.get("environment", {}).get("platform"),
                "embedding": "not applicable (100K synthetic vectors; 1K/10K production SDK seed)",
                "embedding_revision": "—",
                "reranker": "disabled or default local (not recorded in tier artifact)",
                "llm_provider": tier.get("environment", {}).get("llm_provider"),
                "db_type": "sqlite",
                "vector_server": load_meta["database_versions"]["vector_server"],
                "vector_client": "not recorded in tier artifact",
                "sqlite_version": load_meta["database_versions"]["metadata_store"],
                "token_budgets": "not applicable to load scenarios",
                "protocol": "k6 cold/warm recall + Locust mixed/read load",
                "requested_k": tier.get("workload", {}).get("query_k"),
                "cutoffs": "—",
                "ingest_mode": tier.get("seed", {}).get("mode"),
                "ingest_batch_size": "—",
                "samples": tier.get("seed", {}).get("records"),
                "questions": "—",
                "questions_planned": "—",
                "qa_evaluated": 0,
                "failed_samples": "see scenario check failures",
                "failed_queries": "see scenario failures",
                "confidence_level": "descriptive single local run",
                "repeats": "single local tier run",
                "evaluation_label": "Local load/scale measurement",
                "source": resolved["load_scale"][key].relative_to(Path(resolved["root"])).as_posix(),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Chart data builders
# ---------------------------------------------------------------------------


@dataclass
class ChartSpec:
    id: str
    title: str
    alt: str
    description: str
    csv_fields: Sequence[str]
    csv_rows: Sequence[dict[str, Any]]
    markdown: str
    render: Callable[[str], str]


@dataclass
class PublicationContext:
    root: Path
    resolved: dict[str, Any]
    manifest: dict[str, Any]
    gates: dict[str, Any]
    native: dict[str, dict[str, Any]]
    controls: dict[str, dict[str, Any]]
    diagnostics: dict[str, dict[str, Any]]
    supporting: dict[str, Any]
    standalone: dict[str, Any]
    tiers: dict[str, dict[str, Any]]
    blocked_tiers: dict[str, dict[str, Any]]
    provenance_records: list[dict[str, Any]]
    primary_commit: str
    commit_short: str


def _subtitle_lines(text: str) -> list[str]:
    return wrap_text(text, CHART_WIDTH - MARGIN_X * 2, 12.5)


def _notes_height(notes: Sequence[str]) -> int:
    lines = sum(len(wrap_text(note, CHART_WIDTH - MARGIN_X * 2, 12.5)) for note in notes)
    return lines * 16 + 14


def _render_chart(
    *,
    theme: str,
    title: str,
    description: str,
    subtitle: str,
    notes: Sequence[str],
    content_height: int,
    painter: Callable[[SvgCanvas, float], float],
) -> str:
    title_lines = wrap_text(title, CHART_WIDTH - MARGIN_X * 2, 17)
    subtitle_lines = _subtitle_lines(subtitle)
    header_height = 18 + 12 + len(title_lines) * 22 + 2 + len(subtitle_lines) * 16 + 4
    height = int(header_height + content_height + _notes_height(notes) + 6)
    canvas = SvgCanvas(title, description, height, theme=theme)
    y = canvas.title_block(title, subtitle, subtitle_lines=subtitle_lines)
    content_bottom = painter(canvas, y)
    if content_bottom > header_height + content_height + 3:
        raise ValueError(
            f"chart layout overflow for {title!r}: content bottom {content_bottom} > {header_height + content_height}"
        )
    canvas.footnotes(notes)
    return canvas.finish()


def _entry(value: Optional[float], report: Optional[dict[str, Any]], ci_metric: Optional[str] = None) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    ci = _ci(report, ci_metric) if ci_metric and report else None
    return {"value": value, "ci": ci}


def _retrieval_quality_spec(ctx: PublicationContext) -> ChartSpec:
    commit_short = ctx.commit_short
    rows: list[dict[str, Any]] = []
    panel_data: list[dict[str, Any]] = []
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        groups = []
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            metrics = {}
            for cutoff in (5, 10, 20):
                metric_name = f"recall_at_{cutoff}"
                value = _metric(report, metric_name)
                ci = _ci(report, metric_name)
                metrics[metric_name] = _entry(value, report, metric_name)
                rows.append(
                    {
                        "category": "B" if engine_kind == "native" else "A",
                        "benchmark": bench,
                        "dataset": meta["dataset"],
                        "engine": ENGINE_LABELS[engine_kind],
                        "metric": metric_name,
                        "value": _fmt_float(value, 4),
                        "ci_low": _fmt_float(ci[0], 4) if ci else "",
                        "ci_high": _fmt_float(ci[1], 4) if ci else "",
                        "protocol": "retrieval-only adapted",
                        "commit": report["provenance"]["git"]["commit"],
                        "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                    }
                )
            group_map = {
                "Recall@5": metrics["recall_at_5"],
                "Recall@10": metrics["recall_at_10"],
                "Recall@20": metrics["recall_at_20"],
            }
            groups.append(group_map)
        panel_data.append(
            {
                "bench": bench,
                "label": meta["label"],
                "groups": [
                    {
                        "label": metric,
                        "values": {
                            "native": groups[0][metric],
                            "bm25": groups[1][metric],
                        },
                    }
                    for metric in ("Recall@5", "Recall@10", "Recall@20")
                ],
            }
        )

    table_rows = []
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            table_rows.append(
                [
                    meta["dataset"],
                    ENGINE_LABELS[engine_kind],
                    _fmt_pct_ci(report, "recall_at_5"),
                    _fmt_float(_metric(report, "recall_at_10"), 4),
                    _fmt_float(_metric(report, "recall_at_20"), 4),
                    _fmt_float(_metric(report, "ndcg_at_k"), 4),
                    meta["protocol_note"],
                ]
            )
    markdown = _md_table(
        ["Dataset", "Engine", "Recall@5 [95% CI]", "Recall@10", "Recall@20", "nDCG@10", "Protocol"],
        table_rows,
    )
    alt = (
        "Grouped bar charts of Recall@5, Recall@10 and Recall@20 (0 to 100 percent) for HippocampAI "
        "native engine and BM25 sparse control across LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus."
    )
    subtitle = (
        f"Full-dataset retrieval evaluation · retrieval-only adapted protocol · commit {commit_short} · "
        "higher is better · zero-based 0–100% axes"
    )
    notes = [
        "Bars are zero-based; whiskers are 95% bootstrap confidence intervals where available.",
        "Tracks A (BM25 sparse control) and B (native engine) are separate and never pooled into one leaderboard.",
        "Gate targets and every PASS/FAIL outcome are listed in the gates table and available in the accompanying CSV.",
    ]
    content_height = 34 + 4 * (176 + 12)
    series = [
        {"key": "native", "label": "HippocampAI native", "color_key": "primary"},
        {"key": "bm25", "label": "BM25 sparse control", "color_key": "secondary"},
    ]

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            y = draw_legend(
                canvas,
                y0,
                [
                    ("HippocampAI native", colors["primary"], "rect"),
                    ("BM25 sparse control", colors["secondary"], "rect"),
                ],
            )
            for panel in panel_data:
                y = draw_grouped_bar_panel(
                    canvas,
                    y,
                    panel["label"],
                    panel["groups"],
                    [
                        {**s, "color": colors[s["color_key"]]}
                        for s in series
                    ],
                    max_value=1.0,
                    y_ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
                    tick_format="{:.0%}",
                    panel_height=176,
                )
            return y

        return _render_chart(
            theme=theme,
            title="Retrieval quality — Recall@5 / Recall@10 / Recall@20",
            description="Full-dataset retrieval evaluation: Recall at 5, 10 and 20, zero to 100 percent, for native engine and BM25 sparse control on four datasets.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="retrieval-quality",
        title="Retrieval quality — Recall@5 / Recall@10 / Recall@20",
        alt=alt,
        description="Grouped zero-based bars of Recall@5, Recall@10 and Recall@20 (0-100%) for native HippocampAI and BM25 sparse control across four full datasets.",
        csv_fields=[
            "category",
            "benchmark",
            "dataset",
            "engine",
            "metric",
            "value",
            "ci_low",
            "ci_high",
            "protocol",
            "commit",
            "source",
        ],
        csv_rows=rows,
        markdown=markdown,
        render=render,
    )


def _latency_spec(ctx: PublicationContext) -> ChartSpec:
    commit_short = ctx.commit_short
    csv_rows: list[dict[str, Any]] = []
    panels: list[dict[str, Any]] = []
    table_rows = []
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        groups = []
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            entries = {}
            p50 = _metric(report, "latency_p50_ms")
            p95 = _metric(report, "latency_p95_ms")
            p99 = _metric(report, "latency_p99_ms")
            ci50 = _ci(report, "latency_p50_ms")
            ci95 = _ci(report, "latency_p95_ms")
            ci99 = _ci(report, "latency_p99_ms")
            for key, metric, value, ci in (
                ("P50", "latency_p50_ms", p50, ci50),
                ("P95", "latency_p95_ms", p95, ci95),
                ("P99", "latency_p99_ms", p99, ci99),
            ):
                entries[key] = {"value": value, "ci": ci}
            groups.append(entries)
            counts = _counts(report)
            csv_rows.append(
                {
                    "category": "B" if engine_kind == "native" else "A",
                    "benchmark": bench,
                    "dataset": meta["dataset"],
                    "engine": ENGINE_LABELS[engine_kind],
                    "p50_ms": _fmt_float(p50, 2),
                    "p50_ci_low": _fmt_float(ci50[0], 2) if ci50 else "",
                    "p50_ci_high": _fmt_float(ci50[1], 2) if ci50 else "",
                    "p95_ms": _fmt_float(p95, 2),
                    "p95_ci_low": _fmt_float(ci95[0], 2) if ci95 else "",
                    "p95_ci_high": _fmt_float(ci95[1], 2) if ci95 else "",
                    "p99_ms": _fmt_float(p99, 2),
                    "p99_ci_low": _fmt_float(ci99[0], 2) if ci99 else "",
                    "p99_ci_high": _fmt_float(ci99[1], 2) if ci99 else "",
                    "questions": counts.get("questions") if counts.get("questions") is not None else counts.get("queries"),
                    "conditions": "local Apple M2 Pro 16 GB, Qdrant 1.20.4, fresh disposable state, retrieval-only adapted",
                    "commit": report["provenance"]["git"]["commit"],
                    "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                }
            )
            table_rows.append(
                [
                    meta["dataset"],
                    ENGINE_LABELS[engine_kind],
                    _fmt_float(p50, 2),
                    f"{_fmt_float(p95, 2)} {_fmt_ci(ci95, 2)}".strip(),
                    _fmt_float(p99, 2),
                    counts.get("questions") if counts.get("questions") is not None else counts.get("queries"),
                ]
            )
        max_value = max(
            (float(entry["value"]) for group in groups for entry in group.values() if entry["value"] is not None)
        )
        scale_max, ticks = nice_ticks(max_value, target=4)
        panels.append(
            {
                "label": meta["label"],
                "groups": [
                    {
                        "label": percentile,
                        "values": {
                            "native": groups[0][percentile],
                            "bm25": groups[1][percentile],
                        },
                    }
                    for percentile in ("P50", "P95", "P99")
                ],
                "max_value": scale_max,
                "ticks": ticks,
            }
        )
    markdown = _md_table(
        ["Dataset", "Engine", "P50 ms", "P95 ms [95% CI]", "P99 ms", "Questions"],
        table_rows,
    )
    alt = (
        "Grouped bar charts of P50, P95 and P99 retrieval latency in milliseconds for HippocampAI native "
        "engine and BM25 sparse control across LongMemEval-S, LoCoMo, BEIR SciFact and BEIR NFCorpus; lower is better."
    )
    subtitle = (
        f"Full-dataset retrieval evaluation · commit {commit_short} · local Apple M2 Pro 16 GB · Qdrant 1.20.4 · "
        "retrieval-only adapted · lower is better"
    )
    notes = [
        "Lower is better. Each dataset panel has its own zero-based millisecond scale; P95 whiskers are 95% bootstrap CIs where available.",
        "Conditions: single local host, fresh disposable Qdrant storage and SQLite state per run, batch 128, LLM disabled; latency is hardware-dependent and not a universal guarantee.",
    ]
    content_height = 34 + 4 * (176 + 12)
    series = [
        {"key": "native", "label": "HippocampAI native", "color_key": "primary"},
        {"key": "bm25", "label": "BM25 sparse control", "color_key": "secondary"},
    ]

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            y = draw_legend(
                canvas,
                y0,
                [
                    ("HippocampAI native", colors["primary"], "rect"),
                    ("BM25 sparse control", colors["secondary"], "rect"),
                ],
            )
            for panel in panels:
                y = draw_grouped_bar_panel(
                    canvas,
                    y,
                    panel["label"],
                    panel["groups"],
                    [{**s, "color": colors[s["color_key"]]} for s in series],
                    max_value=panel["max_value"],
                    y_ticks=panel["ticks"],
                    tick_format="{:.0f}",
                    panel_height=176,
                    unit_label="ms",
                )
            return y

        return _render_chart(
            theme=theme,
            title="Retrieval latency — P50 / P95 / P99 (ms, lower is better)",
            description="Full-dataset retrieval latency at P50, P95 and P99 in milliseconds for native engine and BM25 control on four datasets; lower is better.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="latency-percentiles",
        title="Retrieval latency — P50 / P95 / P99 (ms)",
        alt=alt,
        description="Grouped zero-based bars of retrieval latency percentiles in milliseconds for native HippocampAI and BM25 sparse control; lower is better.",
        csv_fields=[
            "category",
            "benchmark",
            "dataset",
            "engine",
            "p50_ms",
            "p50_ci_low",
            "p50_ci_high",
            "p95_ms",
            "p95_ci_low",
            "p95_ci_high",
            "p99_ms",
            "p99_ci_low",
            "p99_ci_high",
            "questions",
            "conditions",
            "commit",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def _ingestion_spec(ctx: PublicationContext) -> ChartSpec:
    commit_short = ctx.commit_short
    native_rows = []
    sparse_rows = []
    csv_rows = []
    table_rows = []
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        native_report = ctx.native[bench]
        control_report = ctx.controls[bench]
        for engine_kind, report, bucket in (
            ("native", native_report, native_rows),
            ("bm25", control_report, sparse_rows),
        ):
            data = _ingestion_data(report)
            label = meta["short"]
            bucket.append(
                {
                    "label": label,
                    "value": data["records_per_sec"],
                    "value_label": f"{data['records_per_sec']:.1f}",
                }
            )
            csv_rows.append(
                {
                    "category": "B" if engine_kind == "native" else "A",
                    "benchmark": bench,
                    "dataset": meta["dataset"],
                    "engine": ENGINE_LABELS[engine_kind],
                    "ingestion_mode": data["ingest_mode"],
                    "records": data["records"],
                    "records_per_sec": _fmt_float(data["records_per_sec"], 2),
                    "duration_sec": _fmt_float(data["duration_sec"], 2),
                    "failed_samples": data["failed_samples"],
                    "batch_size": data["batch_size"],
                    "note": "actual memory ingestion (embedding + lifecycle + durable writes)" if engine_kind == "native" else "sparse lexical indexing control (no embeddings or lifecycle)",
                    "commit": report["provenance"]["git"]["commit"],
                    "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                }
            )
            table_rows.append(
                [
                    meta["dataset"],
                    ENGINE_LABELS[engine_kind],
                    data["ingest_mode"],
                    data["records"],
                    _fmt_float(data["records_per_sec"], 2),
                    _fmt_float(data["duration_sec"], 2),
                    data["failed_samples"],
                ]
            )
    native_max = max(float(row["value"]) for row in native_rows)
    sparse_max = max(float(row["value"]) for row in sparse_rows)
    native_scale, native_ticks = nice_ticks(native_max, target=4)
    sparse_scale, sparse_ticks = nice_ticks(sparse_max, target=4)
    targets = _perf_targets(ctx.gates, "longmemeval")
    locomo_targets = _perf_targets(ctx.gates, "locomo")
    native_target_values = {
        "LongMemEval-S": float(targets.get("records_per_sec", {}).get("min", 0) or 0),
        "LoCoMo": float(locomo_targets.get("records_per_sec", {}).get("min", 0) or 0),
    }
    native_target_values = {k: v for k, v in native_target_values.items() if v > 0}
    markdown = _md_table(
        ["Dataset", "Engine", "Ingestion mode", "Records", "Records/sec", "Duration s", "Failed samples"],
        table_rows,
    )
    alt = (
        "Two zero-based horizontal bar panels: actual native memory ingestion throughput in records per second for "
        "four datasets, and separate sparse BM25 lexical indexing throughput on its own larger scale."
    )
    subtitle = (
        f"Full-dataset retrieval evaluation · commit {commit_short} · separate panels and scales · higher is better · "
        "actual memory ingestion is not sparse lexical indexing"
    )
    notes = [
        "Zero-based bars; the two panels use different linear scales. Native ingestion includes embedding, memory lifecycle, graph and durable ledger writes; BM25 indexes raw text only.",
        "The 100K synthetic read-scale tier is shown only in the scalability chart and is not memory ingestion evidence.",
        "Performance targets are plotted only where defined for the native engine; unmet targets remain FAIL in the gates table.",
    ]
    content_height = 40 + 2 * (44 + 16 + 4 * 40 + 26 + 12)

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            legend_y = draw_legend(
                canvas,
                y0,
                [
                    ("Native ingestion", colors["primary"], "rect"),
                    ("BM25 lexical control", colors["secondary"], "rect"),
                    ("Target", colors["warning"], "diamond"),
                ],
            )
            y = draw_horizontal_bar_panel(
                canvas,
                legend_y,
                "Native engine — actual memory ingestion (records/sec)",
                native_rows,
                max_value=native_scale,
                ticks=native_ticks,
                tick_format=lambda value: f"{value:.0f}",
                bar_color_key="primary",
                target_values=native_target_values,
                header_note="Embedding + lifecycle + durable writes · scale 0–" + f"{native_scale:.0f}",
                row_height=40,
            )
            y = draw_horizontal_bar_panel(
                canvas,
                y,
                "BM25 sparse control — lexical indexing only (records/sec)",
                sparse_rows,
                max_value=sparse_scale,
                ticks=sparse_ticks,
                tick_format=lambda value: f"{value / 1000:.0f}k" if value >= 1000 else f"{value:.0f}",
                bar_color_key="secondary",
                header_note="Raw lexical indexing only · scale 0–" + f"{sparse_scale / 1000:.0f}k",
                row_height=40,
            )
            return y

        return _render_chart(
            theme=theme,
            title="Ingestion throughput — actual memory ingestion vs sparse lexical control",
            description="Separate zero-based horizontal scales comparing native HippocampAI memory ingestion and sparse BM25 lexical indexing across four datasets.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="ingestion-throughput",
        title="Ingestion throughput — actual memory ingestion vs sparse lexical control",
        alt=alt,
        description="Two separate zero-based horizontal bar panels for native memory ingestion and sparse BM25 indexing throughput; different scales.",
        csv_fields=[
            "category",
            "benchmark",
            "dataset",
            "engine",
            "ingestion_mode",
            "records",
            "records_per_sec",
            "duration_sec",
            "failed_samples",
            "batch_size",
            "note",
            "commit",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def _evidence_spec(ctx: PublicationContext) -> ChartSpec:
    commit_short = ctx.commit_short
    csv_rows = []
    table_rows = []
    panels = []
    for bench in ("longmemeval", "locomo"):
        meta = ctx.manifest["benchmarks"][bench]
        metrics = [
            ("complete_evidence_coverage_at_5", "Complete evidence@5"),
            ("complete_returned_evidence_coverage_at_5", "Returned evidence@5"),
            ("complete_session_coverage_at_5", "Session coverage@5"),
        ]
        if bench == "locomo":
            metrics.append(("multi_hop_recall_at_5", "Multi-hop R@5"))
        group_values: dict[str, dict[str, Any]] = {
            "native": {},
            "bm25": {},
        }
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            for metric_name, label in metrics:
                if metric_name == "multi_hop_recall_at_5":
                    value = _category_metric(report, "multi_hop", "recall_at_5")
                    ci = _category_ci(report, "multi_hop", "recall_at_5")
                else:
                    value = _metric(report, metric_name)
                    ci = _ci(report, metric_name)
                group_values[engine_kind][label] = {"value": value, "ci": ci}
                csv_rows.append(
                    {
                        "category": "B" if engine_kind == "native" else "A",
                        "benchmark": bench,
                        "dataset": meta["dataset"],
                        "engine": ENGINE_LABELS[engine_kind],
                        "metric": label,
                        "value": _fmt_float(value, 4) if value is not None else "unevaluated",
                        "ci_low": _fmt_float(ci[0], 4) if ci else "",
                        "ci_high": _fmt_float(ci[1], 4) if ci else "",
                        "protocol": "retrieval-only adapted",
                        "commit": report["provenance"]["git"]["commit"],
                        "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                    }
                )
        panels.append(
            {
                "label": meta["label"],
                "groups": [
                    {
                        "label": label,
                        "values": {
                            "native": group_values["native"][label],
                            "bm25": group_values["bm25"][label],
                        },
                    }
                    for _, label in metrics
                ],
            }
        )
    # Add BEIR complete evidence rows to data/table even though the chart panel focuses on session/multi-hop metrics.
    for bench in ("beir_scifact", "beir_nfcorpus"):
        meta = ctx.manifest["benchmarks"][bench]
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            value = _metric(report, "complete_evidence_coverage_at_5")
            ci = _ci(report, "complete_evidence_coverage_at_5")
            csv_rows.append(
                {
                    "category": "B" if engine_kind == "native" else "A",
                    "benchmark": bench,
                    "dataset": meta["dataset"],
                    "engine": ENGINE_LABELS[engine_kind],
                    "metric": "Complete evidence @5",
                    "value": _fmt_float(value, 4) if value is not None else "unevaluated",
                    "ci_low": _fmt_float(ci[0], 4) if ci else "",
                    "ci_high": _fmt_float(ci[1], 4) if ci else "",
                    "protocol": "retrieval-only adapted",
                    "commit": report["provenance"]["git"]["commit"],
                    "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                }
            )
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            multi_hop = _category_metric(report, "multi_hop", "recall_at_5")
            table_rows.append(
                [
                    meta["dataset"],
                    ENGINE_LABELS[engine_kind],
                    _fmt_float(_metric(report, "complete_evidence_coverage_at_5"), 4),
                    _fmt_float(_metric(report, "complete_returned_evidence_coverage_at_5"), 4),
                    _fmt_float(_metric(report, "complete_session_coverage_at_5"), 4),
                    _fmt_float(multi_hop, 4) if multi_hop is not None else "—",
                ]
            )
    markdown = _md_table(
        [
            "Dataset",
            "Engine",
            "Complete evidence@5",
            "Complete returned evidence@5",
            "Complete session@5",
            "Multi-hop Recall@5",
        ],
        table_rows,
    )
    alt = (
        "Grouped bar charts of complete evidence coverage, complete returned evidence coverage, complete session "
        "coverage and LoCoMo multi-hop Recall at 5 (0 to 100 percent) for native engine and BM25 control."
    )
    subtitle = (
        f"Full-dataset retrieval evaluation · commit {commit_short} · complete evidence sets @5 · retrieval-only adapted · "
        "higher is better"
    )
    notes = [
        "Bars are zero-based 0–100%; whiskers are 95% bootstrap CIs where available. No evidence metric is available for missing categories (shown as dash/empty, never as zero).",
        "Complete evidence = all gold evidence retrieved; returned = complete evidence within the returned context; session = all gold sessions covered; multi-hop is LoCoMo's multi_hop category Recall@5.",
        "Gate targets and FAIL outcomes remain in the gates table; MemoryAgentBench retrieval evidence is unevaluated because upstream exports lack per-chunk gold labels.",
    ]
    content_height = 34 + 2 * (176 + 12)
    series = [
        {"key": "native", "label": "HippocampAI native", "color_key": "primary"},
        {"key": "bm25", "label": "BM25 sparse control", "color_key": "secondary"},
    ]

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            y = draw_legend(
                canvas,
                y0,
                [
                    ("HippocampAI native", colors["primary"], "rect"),
                    ("BM25 sparse control", colors["secondary"], "rect"),
                ],
            )
            for panel in panels:
                y = draw_grouped_bar_panel(
                    canvas,
                    y,
                    panel["label"],
                    panel["groups"],
                    [{**s, "color": colors[s["color_key"]]} for s in series],
                    max_value=1.0,
                    y_ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
                    tick_format="{:.0%}",
                    panel_height=176,
                )
            return y

        return _render_chart(
            theme=theme,
            title="Evidence quality @5 — complete evidence, returned evidence, sessions, multi-hop",
            description="Grouped bars from zero to one hundred percent for complete evidence, complete returned evidence, complete session coverage and LoCoMo multi-hop recall at 5.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="evidence-quality",
        title="Evidence quality @5 — complete evidence, returned evidence, sessions, multi-hop",
        alt=alt,
        description="Grouped zero-based bars from 0-100% for complete evidence, returned evidence, session coverage and LoCoMo multi-hop Recall@5.",
        csv_fields=[
            "category",
            "benchmark",
            "dataset",
            "engine",
            "metric",
            "value",
            "ci_low",
            "ci_high",
            "protocol",
            "commit",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def _pareto_spec(ctx: PublicationContext) -> ChartSpec:
    commit_short = ctx.commit_short
    points = []
    csv_rows = []
    table_rows = []
    offsets = {
        ("longmemeval", "native"): (-8, -10, "end"),
        ("longmemeval", "bm25"): (8, -8, "start"),
        ("locomo", "native"): (8, 10, "start"),
        ("locomo", "bm25"): (8, 4, "start"),
        ("beir_scifact", "native"): (-8, -10, "end"),
        ("beir_scifact", "bm25"): (-8, 14, "end"),
        ("beir_nfcorpus", "native"): (-8, -8, "end"),
        ("beir_nfcorpus", "bm25"): (8, 14, "start"),
    }
    for bench in PRIMARY_BENCHMARKS:
        meta = ctx.manifest["benchmarks"][bench]
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            recall = _metric(report, "recall_at_5")
            latency = _metric(report, "latency_p95_ms")
            recall_ci = _ci(report, "recall_at_5")
            latency_ci = _ci(report, "latency_p95_ms")
            dx, dy, anchor = offsets[(bench, engine_kind)]
            points.append(
                {
                    "x": latency,
                    "y": recall,
                    "x_ci": latency_ci,
                    "y_ci": recall_ci,
                    "label": f"{meta['short']} {engine_kind if engine_kind == 'native' else 'BM25'}".replace("BEIR ", "").replace("LongMemEval-S", "LME").replace("NFCorpus", "NFC"),
                    "label_dx": dx,
                    "label_dy": dy,
                    "label_anchor": anchor,
                    "color_key": "primary" if engine_kind == "native" else "secondary",
                }
            )
            csv_rows.append(
                {
                    "category": "B" if engine_kind == "native" else "A",
                    "benchmark": bench,
                    "dataset": meta["dataset"],
                    "engine": ENGINE_LABELS[engine_kind],
                    "recall_at_5": _fmt_float(recall, 4),
                    "recall_ci_low": _fmt_float(recall_ci[0], 4) if recall_ci else "",
                    "recall_ci_high": _fmt_float(recall_ci[1], 4) if recall_ci else "",
                    "p95_ms": _fmt_float(latency, 2),
                    "p95_ci_low": _fmt_float(latency_ci[0], 2) if latency_ci else "",
                    "p95_ci_high": _fmt_float(latency_ci[1], 2) if latency_ci else "",
                    "protocol": "retrieval-only adapted, shared depth k=20",
                    "commit": report["provenance"]["git"]["commit"],
                    "source": (ctx.resolved["native"][bench] if engine_kind == "native" else ctx.resolved["controls"][bench]).relative_to(ctx.root).as_posix(),
                }
            )
            table_rows.append(
                [
                    meta["dataset"],
                    ENGINE_LABELS[engine_kind],
                    f"{_fmt_float(recall, 4)} {_fmt_ci(recall_ci)}".strip(),
                    f"{_fmt_float(latency, 2)} ms {_fmt_ci(latency_ci, 2)}".strip(),
                    "retrieval-only adapted · shared depth k=20",
                    commit_short,
                ]
            )
    markdown = _md_table(
        ["Dataset", "Engine", "Recall@5 [95% CI]", "P95 ms [95% CI]", "Protocol", "Commit"],
        table_rows,
    )
    alt = (
        "Scatter plot of Recall@5 percent against P95 retrieval latency in milliseconds on a log x-axis for "
        "HippocampAI native engine and BM25 sparse control on four datasets using matched protocols."
    )
    subtitle = (
        f"Matched same-commit protocol pairs · commit {commit_short} · retrieval-only adapted · higher recall and lower latency is better"
    )
    notes = [
        "Y axis is zero-based 0–100%; x axis is logarithmic due to the wide latency range (4–250 ms). Whiskers are 95% bootstrap CIs where available.",
        "Only same-commit/same-protocol pairs are plotted: native engine and BM25 sparse control for each dataset on commit 08cf295; historical controls and standalone optimization commits are excluded.",
        "BM25 is a lexical-only control, not an equivalent memory lifecycle; native engine trades higher latency for recall and persistent memory features.",
    ]
    content_height = 34 + 310 + 12

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            legend_y = draw_legend(
                canvas,
                y0,
                [
                    ("HippocampAI native", colors["primary"], "circle"),
                    ("BM25 sparse control", colors["secondary"], "circle"),
                ],
            )
            themed_points = [{**p, "color": colors[p["color_key"]]} for p in points]
            return draw_scatter_panel(
                canvas,
                legend_y,
                "Recall@5 vs P95 latency (matched protocols)",
                themed_points,
                x_min=4.0,
                x_max=250.0,
                x_ticks=[5, 10, 20, 50, 100, 200],
                y_max=1.0,
                y_ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
                panel_height=310,
                x_label="P95 latency (ms, log scale) →",
                y_label="Recall@5",
            )

        return _render_chart(
            theme=theme,
            title="Recall@5 vs P95 latency — matched protocols",
            description="Scatter of Recall@5 from zero to one hundred percent against log-scale P95 latency in milliseconds for native engine and BM25 control on four datasets.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="recall-latency-pareto",
        title="Recall@5 vs P95 latency — matched protocols",
        alt=alt,
        description="Scatter plot of Recall@5 versus P95 latency on a log x-axis using matched same-commit protocols; whiskers show 95% CIs.",
        csv_fields=[
            "category",
            "benchmark",
            "dataset",
            "engine",
            "recall_at_5",
            "recall_ci_low",
            "recall_ci_high",
            "p95_ms",
            "p95_ci_low",
            "p95_ci_high",
            "protocol",
            "commit",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def _extract_tier_snapshot(tier_data: dict[str, Any], key: str) -> dict[str, Any]:
    scenarios = tier_data.get("scenarios") or {}
    cold = scenarios.get("k6_cold") or {}
    warm = scenarios.get("k6_warm") or {}
    locust_name = "locust_mixed" if "locust_mixed" in scenarios else "locust_read"
    locust = scenarios.get(locust_name) or {}
    cold_metrics = cold.get("metrics") or {}
    warm_metrics = warm.get("metrics") or {}
    cold_duration = cold_metrics.get("http_req_duration") or {}
    warm_duration = warm_metrics.get("http_req_duration") or {}
    cold_requests = cold_metrics.get("http_reqs") or {}
    warm_requests = warm_metrics.get("http_reqs") or {}
    cold_checks = cold_metrics.get("checks") or {}
    warm_checks = warm_metrics.get("checks") or {}
    locust_agg = locust.get("aggregated") or {}
    def _num(value: Any) -> Optional[float]:
        if value is None:
            return None
        return float(value)
    locust_rps = _num(locust_agg.get("Requests/s"))
    locust_p95 = _num(locust_agg.get("95%"))
    locust_failures = _num(locust_agg.get("Failure Count"))
    locust_requests = _num(locust_agg.get("Request Count"))
    return {
        "tier": int(tier_data["tier"]),
        "records": int(tier_data.get("seed", {}).get("records", 0)),
        "seed_mode": str(tier_data.get("seed", {}).get("mode")),
        "seed_records_per_sec": _num(tier_data.get("seed", {}).get("records_per_sec")),
        "api_workers": tier_data.get("environment", {}).get("api_worker_processes"),
        "cold_p50": _num(cold_duration.get("med")),
        "cold_p95": _num(cold_duration.get("p(95)")),
        "cold_p99": _num(cold_duration.get("p(99)")),
        "cold_rps": _num(cold_requests.get("rate")),
        "cold_requests": _num(cold_requests.get("count")),
        "cold_failed_checks": int(cold_checks.get("fails", 0)),
        "cold_exit_code": cold.get("exit_code"),
        "cold_cache_hit_rate": _num((cold.get("cache") or {}).get("hit_rate")),
        "warm_p50": _num(warm_duration.get("med")),
        "warm_p95": _num(warm_duration.get("p(95)")),
        "warm_p99": _num(warm_duration.get("p(99)")),
        "warm_rps": _num(warm_requests.get("rate")),
        "warm_requests": _num(warm_requests.get("count")),
        "warm_failed_checks": int(warm_checks.get("fails", 0)),
        "warm_exit_code": warm.get("exit_code"),
        "warm_cache_hit_rate": _num((warm.get("cache") or {}).get("hit_rate")),
        "locust_scenario": locust_name,
        "locust_rps": locust_rps,
        "locust_p95_ms": locust_p95,
        "locust_failures": locust_failures,
        "locust_requests": locust_requests,
        "locust_cache_hit_rate": _num((locust.get("cache") or {}).get("hit_rate")),
        "recovery_latency_ms": _num((tier_data.get("recovery") or {}).get("latency_ms")),
        "source": "",
    }


def _scalability_spec(ctx: PublicationContext) -> ChartSpec:
    snapshots: dict[str, dict[str, Any]] = {}
    for key in ("tier_1000", "tier_10000", "tier_100000"):
        snap = _extract_tier_snapshot(ctx.tiers[key], key)
        snap["source"] = ctx.resolved["load_scale"][key].relative_to(ctx.root).as_posix()
        snapshots[key] = snap
    rows = []
    csv_rows = []
    for key in ("tier_1000", "tier_10000", "tier_100000"):
        s = snapshots[key]
        is_synthetic = s["seed_mode"] == "synthetic_qdrant"
        rows.append(s)
        csv_rows.append(
            {
                "tier": s["tier"],
                "status": "MEASURED" if not is_synthetic else "MEASURED (synthetic read-scale)",
                "seed_mode": s["seed_mode"],
                "records": s["records"],
                "api_workers": s["api_workers"],
                "cold_p50_ms": _fmt_float(s["cold_p50"], 2),
                "cold_p95_ms": _fmt_float(s["cold_p95"], 2),
                "cold_p99_ms": _fmt_float(s["cold_p99"], 2),
                "cold_rps": _fmt_float(s["cold_rps"], 2),
                "cold_failed_checks": s["cold_failed_checks"],
                "cold_exit_code": s["cold_exit_code"],
                "warm_p50_ms": _fmt_float(s["warm_p50"], 2),
                "warm_p95_ms": _fmt_float(s["warm_p95"], 2),
                "warm_p99_ms": _fmt_float(s["warm_p99"], 2),
                "warm_rps": _fmt_float(s["warm_rps"], 2),
                "warm_failed_checks": s["warm_failed_checks"],
                "warm_cache_hit_rate": _fmt_float(s["warm_cache_hit_rate"] * 100 if s["warm_cache_hit_rate"] is not None else None, 2),
                "locust_scenario": s["locust_scenario"],
                "locust_rps": _fmt_float(s["locust_rps"], 2),
                "locust_p95_ms": _fmt_float(s["locust_p95_ms"], 2),
                "locust_failures": _fmt_float(s["locust_failures"], 0),
                "locust_cache_hit_rate": _fmt_float(s["locust_cache_hit_rate"] * 100 if s["locust_cache_hit_rate"] is not None else None, 2),
                "recovery_latency_ms": _fmt_float(s["recovery_latency_ms"], 2),
                "note": "synthetic direct-Qdrant read-scale only; not ingestion or model quality certification" if is_synthetic else "production SDK batch seed path",
                "source": s["source"],
            }
        )
    for tier_value, label, key in ((1_000_000, "1M", "blocked_1m"), (10_000_000, "10M", "blocked_10m")):
        raw = ctx.blocked_tiers[key]
        csv_rows.append(
            {
                "tier": tier_value,
                "status": "UNAVAILABLE (BLOCKED, not executed)",
                "seed_mode": "",
                "records": "",
                "api_workers": "",
                "cold_p50_ms": "",
                "cold_p95_ms": "",
                "cold_p99_ms": "",
                "cold_rps": "",
                "cold_failed_checks": "",
                "cold_exit_code": "",
                "warm_p50_ms": "",
                "warm_p95_ms": "",
                "warm_p99_ms": "",
                "warm_rps": "",
                "warm_failed_checks": "",
                "warm_cache_hit_rate": "",
                "locust_scenario": "",
                "locust_rps": "",
                "locust_p95_ms": "",
                "locust_failures": "",
                "locust_cache_hit_rate": "",
                "recovery_latency_ms": "",
                "note": raw.get("reason", "Unavailable; not executed."),
                "source": ctx.resolved["load_scale"][key].relative_to(ctx.root).as_posix(),
            }
        )
    table_rows = []
    for tier_value, status, seed_mode, records, workers, cold_p95, cold_rps, cold_fail, warm_p95, warm_rps, warm_hit, locust_name, locust_rps, locust_fail, recovery in [
        (
            "1K",
            "MEASURED",
            snapshots["tier_1000"]["seed_mode"],
            snapshots["tier_1000"]["records"],
            snapshots["tier_1000"]["api_workers"],
            _fmt_float(snapshots["tier_1000"]["cold_p95"], 1),
            _fmt_float(snapshots["tier_1000"]["cold_rps"], 1),
            snapshots["tier_1000"]["cold_failed_checks"],
            _fmt_float(snapshots["tier_1000"]["warm_p95"], 1),
            _fmt_float(snapshots["tier_1000"]["warm_rps"], 1),
            _fmt_float((snapshots["tier_1000"]["warm_cache_hit_rate"] or 0) * 100, 2),
            snapshots["tier_1000"]["locust_scenario"],
            _fmt_float(snapshots["tier_1000"]["locust_rps"], 1),
            _fmt_float(snapshots["tier_1000"]["locust_failures"], 0),
            _fmt_float(snapshots["tier_1000"]["recovery_latency_ms"], 1),
        ),
        (
            "10K",
            "MEASURED",
            snapshots["tier_10000"]["seed_mode"],
            snapshots["tier_10000"]["records"],
            snapshots["tier_10000"]["api_workers"],
            _fmt_float(snapshots["tier_10000"]["cold_p95"], 1),
            _fmt_float(snapshots["tier_10000"]["cold_rps"], 1),
            snapshots["tier_10000"]["cold_failed_checks"],
            _fmt_float(snapshots["tier_10000"]["warm_p95"], 1),
            _fmt_float(snapshots["tier_10000"]["warm_rps"], 1),
            _fmt_float((snapshots["tier_10000"]["warm_cache_hit_rate"] or 0) * 100, 2),
            snapshots["tier_10000"]["locust_scenario"],
            _fmt_float(snapshots["tier_10000"]["locust_rps"], 1),
            _fmt_float(snapshots["tier_10000"]["locust_failures"], 0),
            _fmt_float(snapshots["tier_10000"]["recovery_latency_ms"], 1),
        ),
        (
            "100K*",
            "MEASURED — synthetic read-scale only",
            snapshots["tier_100000"]["seed_mode"],
            snapshots["tier_100000"]["records"],
            snapshots["tier_100000"]["api_workers"],
            _fmt_float(snapshots["tier_100000"]["cold_p95"], 1),
            _fmt_float(snapshots["tier_100000"]["cold_rps"], 1),
            snapshots["tier_100000"]["cold_failed_checks"],
            _fmt_float(snapshots["tier_100000"]["warm_p95"], 1),
            _fmt_float(snapshots["tier_100000"]["warm_rps"], 1),
            _fmt_float((snapshots["tier_100000"]["warm_cache_hit_rate"] or 0) * 100, 2),
            snapshots["tier_100000"]["locust_scenario"] + " (read-only)",
            _fmt_float(snapshots["tier_100000"]["locust_rps"], 1),
            _fmt_float(snapshots["tier_100000"]["locust_failures"], 0),
            _fmt_float(snapshots["tier_100000"]["recovery_latency_ms"], 1),
        ),
        ("1M", "UNAVAILABLE — not executed", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—"),
        ("10M", "UNAVAILABLE — not executed", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—"),
    ]:
        table_rows.append(
            [
                tier_value,
                status,
                seed_mode,
                records,
                workers,
                cold_p95,
                cold_rps,
                cold_fail,
                warm_p95,
                warm_rps,
                warm_hit,
                locust_name,
                locust_rps,
                locust_fail,
                recovery,
            ]
        )
    markdown = _md_table(
        [
            "Tier",
            "Status",
            "Seed mode",
            "Records",
            "API workers",
            "k6 cold P95 ms",
            "k6 cold req/s",
            "k6 cold failed checks",
            "k6 warm P95 ms",
            "k6 warm req/s",
            "k6 warm cache hit %",
            "Locust scenario",
            "Locust req/s",
            "Locust failures",
            "Recovery ms",
        ],
        table_rows,
    )
    cold_categories = [
        {"label": "1K", "value": snapshots["tier_1000"]["cold_p95"], "color_key": "primary", "value_label": f"{snapshots['tier_1000']['cold_p95']:.1f}"},
        {"label": "10K", "value": snapshots["tier_10000"]["cold_p95"], "color_key": "primary", "value_label": f"{snapshots['tier_10000']['cold_p95']:.1f}"},
        {"label": "100K*", "value": snapshots["tier_100000"]["cold_p95"], "color_key": "warning", "value_label": f"{snapshots['tier_100000']['cold_p95']:.1f}"},
        {"label": "1M", "value": None, "status": "Unavailable"},
        {"label": "10M", "value": None, "status": "Unavailable"},
    ]
    warm_categories = [
        {"label": "1K", "value": snapshots["tier_1000"]["warm_rps"], "color_key": "primary", "value_label": f"{snapshots['tier_1000']['warm_rps']:.1f}"},
        {"label": "10K", "value": snapshots["tier_10000"]["warm_rps"], "color_key": "primary", "value_label": f"{snapshots['tier_10000']['warm_rps']:.1f}"},
        {"label": "100K*", "value": snapshots["tier_100000"]["warm_rps"], "color_key": "warning", "value_label": f"{snapshots['tier_100000']['warm_rps']:.1f}"},
        {"label": "1M", "value": None, "status": "Unavailable"},
        {"label": "10M", "value": None, "status": "Unavailable"},
    ]
    alt = (
        "Two zero-based bar panels for load tiers 1K, 10K and 100K synthetic read-scale: k6 cold P95 latency in "
        "milliseconds with a 300 ms threshold, and k6 warm throughput in requests per second; 1M and 10M shown as unavailable, not zero."
    )
    subtitle = (
        "Local Apple M2 Pro 16 GB · local Qdrant 1.20.4 · SQLite · k6 v2.4.0 · standalone campaign 2026-12-29 · "
        "100K* synthetic read-scale only"
    )
    notes = [
        "Zero-based bars; panels have independent units (ms vs requests/sec). 1M and 10M are explicitly UNAVAILABLE — not executed, never shown as zero or extrapolated.",
        "1K/10K seed through the production SDK batch ingestion path; 100K* uses deterministic synthetic Qdrant vectors and measures read scale/cache/recovery only, not ingestion or model quality.",
        "100K cold unique-query P95 exceeded the 300 ms k6 threshold (176 failed latency checks, exit code 99); all scenario check failures and cache hit rates are in the table.",
        "Tier artifacts do not embed a git commit or dirty flag; published from merge commit 2f788b8 as standalone load-tier evidence and not mixed with the 08cf295 retrieval comparison.",
    ]
    content_height = 34 + 2 * (170 + 12)

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            legend_y = draw_legend(
                canvas,
                y0,
                [
                    ("1K/10K durable SDK seed", colors["primary"], "rect"),
                    ("100K* synthetic read-scale", colors["warning"], "rect"),
                    ("Unavailable (not executed)", colors["unavailable"], "rect"),
                ],
            )
            y = draw_vertical_bar_panel(
                canvas,
                legend_y,
                "Cold unique-query latency (k6 P95 ms, lower is better)",
                cold_categories,
                max_value=600.0,
                y_ticks=[0.0, 150.0, 300.0, 450.0, 600.0],
                tick_format="{:.0f}",
                panel_height=170,
                target_value=300.0,
                target_label="300 ms k6 threshold",
            )
            y = draw_vertical_bar_panel(
                canvas,
                y,
                "Warm repeated-query throughput (k6 req/s, higher is better)",
                warm_categories,
                max_value=300.0,
                y_ticks=[0.0, 100.0, 200.0, 300.0],
                tick_format="{:.0f}",
                panel_height=170,
            )
            return y

        return _render_chart(
            theme=theme,
            title="Scalability tiers — 1K / 10K / 100K*, with 1M / 10M unavailable",
            description="Load tiers 1K and 10K durable plus 100K synthetic read-scale; cold P95 latency and warm throughput; 1M and 10M explicitly marked unavailable.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="scalability-tiers",
        title="Scalability tiers — 1K / 10K / 100K*, 1M/10M unavailable",
        alt=alt,
        description="Two zero-based load tier panels: k6 cold P95 latency and k6 warm throughput for 1K/10K/100K synthetic read-scale, with 1M/10M marked unavailable.",
        csv_fields=[
            "tier",
            "status",
            "seed_mode",
            "records",
            "api_workers",
            "cold_p50_ms",
            "cold_p95_ms",
            "cold_p99_ms",
            "cold_rps",
            "cold_failed_checks",
            "cold_exit_code",
            "warm_p50_ms",
            "warm_p95_ms",
            "warm_p99_ms",
            "warm_rps",
            "warm_failed_checks",
            "warm_cache_hit_rate",
            "locust_scenario",
            "locust_rps",
            "locust_p95_ms",
            "locust_failures",
            "locust_cache_hit_rate",
            "recovery_latency_ms",
            "note",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def _evolution_spec(ctx: PublicationContext) -> ChartSpec:
    variability = ctx.supporting["variability"]["repeats"]
    specs = {
        "longmemeval": {
            "baseline": variability["longmemeval"],
            "optimized": ctx.standalone["longmemeval_default"]["report"],
            "opt_commit": ctx.standalone["longmemeval_default"]["report"]["provenance"]["git"]["commit"],
        },
        "locomo": {
            "baseline": variability["locomo"],
            "optimized": ctx.standalone["locomo_default"]["report"],
            "opt_commit": ctx.standalone["locomo_default"]["report"]["provenance"]["git"]["commit"],
        },
    }
    metrics = [
        ("latency_p95_ms", "P95 latency (ms, lower is better)", 200.0, [0.0, 50.0, 100.0, 150.0, 200.0], "{:.0f}", 1, ""),
        ("records_per_sec", "Ingestion throughput (records/sec, higher is better)", 300.0, [0.0, 100.0, 200.0, 300.0], "{:.0f}", 1, ""),
        ("recall_at_5", "Recall@5 (0–100%, higher is better)", 1.0, [0.0, 0.25, 0.5, 0.75, 1.0], "{:.0%}", 4, "%"),
    ]
    panel_specs = []
    table_rows = []
    csv_rows = []
    for metric_name, title, y_max, ticks, tick_fmt, digits, suffix in metrics:
        points = []
        metric_row: dict[str, str] = {"metric": metric_name}
        for bench in ("longmemeval", "locomo"):
            info = specs[bench]
            baseline = info["baseline"]
            row = baseline["metrics"][metric_name]
            run_1 = float(row["run_1"])
            run_2 = float(row["run_2"])
            mean_value = float(row["mean"])
            range_value = float(row["range"])
            optimized_value = (
                _ingestion(info["optimized"])
                if metric_name == "records_per_sec"
                else _metric(info["optimized"], metric_name)
            )
            if optimized_value is None:
                raise ValueError(f"standalone optimized metric missing: {bench}.{metric_name}")
            prefix = "LME" if bench == "longmemeval" else "LoCoMo"
            baseline_label = f"{prefix} baseline · 08cf295"
            optimized_label = f"{prefix} optimized · {info['opt_commit'][:7]}"
            def fmt(value: float) -> str:
                if metric_name == "recall_at_5":
                    return f"{value * 100:.1f}%"
                return f"{value:.{digits}f}"
            points.append(
                {
                    "label": baseline_label,
                    "value": mean_value,
                    "range": (run_1, run_2),
                    "value_label": fmt(mean_value),
                    "color_key": "primary_deep",
                    "shape": "circle",
                }
            )
            points.append(
                {
                    "label": optimized_label,
                    "value": optimized_value,
                    "range": None,
                    "value_label": fmt(optimized_value),
                    "color_key": "primary",
                    "shape": "diamond",
                }
            )
            metric_row[f"{bench}_baseline_mean"] = fmt(mean_value)
            metric_row[f"{bench}_baseline_range"] = f"{fmt(min(run_1, run_2))}–{fmt(max(run_1, run_2))}"
            metric_row[f"{bench}_optimized"] = fmt(optimized_value)
            metric_row[f"{bench}_baseline_commit"] = baseline.get("commit", ctx.primary_commit)
            metric_row[f"{bench}_optimized_commit"] = info["opt_commit"]
            csv_rows.append(
                {
                    "metric": metric_name,
                    "benchmark": bench,
                    "config_role": "baseline default (primary clean commit)",
                    "commit": ctx.primary_commit,
                    "run_1": fmt(run_1),
                    "run_2": fmt(run_2),
                    "mean": fmt(mean_value),
                    "range": fmt(range_value),
                    "value": "",
                    "note": "two independent clean-state runs; range = |run2-run1|",
                    "source": "docs/benchmarks/full-dataset-eval/variability.json",
                }
            )
            csv_rows.append(
                {
                    "metric": metric_name,
                    "benchmark": bench,
                    "config_role": "optimized default (standalone clean commit)",
                    "commit": info["opt_commit"],
                    "run_1": fmt(optimized_value),
                    "run_2": "",
                    "mean": fmt(optimized_value),
                    "range": "",
                    "value": fmt(optimized_value),
                    "note": "single clean-commit standalone run; equivalent default config; not pooled with baseline",
                    "source": ctx.standalone[f"{bench}_default"]["spec"]["metrics"],
                }
            )
            metric_row[f"{bench}_baseline_commit"] = baseline.get("commit", ctx.primary_commit)
        panel_specs.append(
            {
                "title": title,
                "points": points,
                "y_max": y_max,
                "ticks": ticks,
                "tick_format": tick_fmt,
            }
        )
        table_rows.append(
            [
                title,
                f"{metric_row['longmemeval_baseline_mean']} (range {metric_row['longmemeval_baseline_range']})",
                metric_row["longmemeval_optimized"],
                f"{metric_row['locomo_baseline_mean']} (range {metric_row['locomo_baseline_range']})",
                metric_row["locomo_optimized"],
            ]
        )
    markdown = _md_table(
        [
            "Metric",
            "LongMemEval-S baseline 08cf295 (two-run mean, range)",
            "LongMemEval-S optimized default (db2cfe0; separate commit)",
            "LoCoMo baseline 08cf295 (two-run mean, range)",
            "LoCoMo optimized default (76e4c1cb; separate commit)",
        ],
        table_rows,
    )
    alt = (
        "Three range/dot panels showing equivalent default-configuration evolution within release 0.6.1 for "
        "P95 latency, ingestion throughput and Recall@5: baseline 08cf295 two-run ranges versus optimized standalone clean commits."
    )
    subtitle = (
        "Equivalent default retrieval configuration · baseline 08cf295 (two clean-state runs) vs standalone optimized clean commits · "
        "different commits shown separately, not pooled"
    )
    notes = [
        "Baseline circles show min–max ranges of two independent clean-state runs at 08cf295; optimized diamonds are single clean-commit standalone runs (LongMemEval db2cfe0, LoCoMo 76e4c1cb).",
        "Only equivalent default configs are shown (same embedding/re-ranker models, ingestion modes, cutoffs, batch size and token budgets; collection names excluded). The rejected fast-ceiling-64 ablation is excluded.",
        "No benchmarks exist on earlier release tags, so no earlier-version trend is implied. Baselines and standalone follow-ups are not pooled into a single comparison or leaderboard.",
    ]
    content_height = 34 + 3 * (152 + 10)

    def render(theme: str) -> str:
        colors = THEMES[theme]

        def painter(canvas: SvgCanvas, y0: float) -> float:
            legend_y = draw_legend(
                canvas,
                y0,
                [
                    ("Baseline default (08cf295, two-run range)", colors["primary_deep"], "circle"),
                    ("Optimized default (separate clean commit)", colors["primary"], "diamond"),
                ],
            )
            y = legend_y
            for panel in panel_specs:
                themed = []
                for point in panel["points"]:
                    themed.append(
                        {
                            **point,
                            "color": colors[point["color_key"]],
                        }
                    )
                y = draw_range_panel(
                    canvas,
                    y,
                    panel["title"],
                    themed,
                    y_max=panel["y_max"],
                    y_ticks=panel["ticks"],
                    tick_format=panel["tick_format"],
                    panel_height=152,
                )
            return y

        return _render_chart(
            theme=theme,
            title="Release 0.6.1 evolution — equivalent defaults",
            description="Range and dot panels comparing baseline commit 08cf295 two-run ranges with standalone optimized clean commits for equivalent default configurations.",
            subtitle=subtitle,
            notes=notes,
            content_height=content_height,
            painter=painter,
        )

    return ChartSpec(
        id="release-evolution",
        title="Release 0.6.1 evolution — equivalent defaults",
        alt=alt,
        description="Range/dot panels for equivalent default configs: baseline two-run ranges at 08cf295 versus optimized standalone clean commits for P95, ingestion and Recall@5.",
        csv_fields=[
            "metric",
            "benchmark",
            "config_role",
            "commit",
            "run_1",
            "run_2",
            "mean",
            "range",
            "value",
            "note",
            "source",
        ],
        csv_rows=csv_rows,
        markdown=markdown,
        render=render,
    )


def build_competitor_chart_data(
    rows: Sequence[dict[str, Any]], benchmarks: Sequence[str]
) -> dict[str, Any]:
    """Return chart series for measured competitor rows only.

    Unavailable/blocked competitors belong only in the methodology/status table
    and must never be passed into a chart; passing one raises ``ValueError``.
    """
    if not rows:
        return {"series": [], "groups": []}
    measured: list[dict[str, Any]] = []
    for row in rows:
        name = row.get("name") or row.get("competitor") or "competitor"
        if row.get("status") != "MEASURED" or not isinstance(row.get("measurements"), dict):
            raise ValueError(
                f"competitor {name!r} is unavailable/blocked and must stay in the status table only"
            )
        measured.append(row)
    series = [{"key": "native", "label": "HippocampAI native"}]
    for index, row in enumerate(measured):
        series.append(
            {
                "key": f"competitor_{index}",
                "label": str(row.get("name") or "competitor"),
                "measurements": row["measurements"],
            }
        )
    groups = []
    for bench in benchmarks:
        groups.append(
            {
                "label": bench,
                "competitors": {
                    str(row.get("name") or "competitor"): (row["measurements"].get(bench) or {})
                    for row in measured
                },
            }
        )
    return {
        "series": series,
        "groups": groups,
        "measured_names": [s["label"] for s in series[1:]],
    }


# ---------------------------------------------------------------------------
# Auxiliary Markdown tables and CSV data
# ---------------------------------------------------------------------------


def _auxiliary_tables(ctx: PublicationContext) -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}

    # README compact highlights table
    highlight_rows = []
    for bench in ("longmemeval", "locomo"):
        meta = ctx.manifest["benchmarks"][bench]
        for engine_kind, report in (("native", ctx.native[bench]), ("bm25", ctx.controls[bench])):
            highlight_rows.append(
                [
                    meta["short"],
                    ENGINE_LABELS[engine_kind],
                    _fmt_float(_metric(report, "recall_at_5"), 4),
                    _fmt_float(_metric(report, "recall_at_20"), 4),
                    _fmt_float(_metric(report, "latency_p95_ms"), 1),
                    _fmt_float(_ingestion(report), 1),
                ]
            )
    tables["highlights"] = {
        "markdown": _md_table(
            [
                "Dataset",
                "Engine",
                "Recall@5",
                "Recall@20",
                "P95 latency (ms)",
                "Ingestion (records/s)",
            ],
            highlight_rows,
        ),
        "csv_fields": [
            "dataset",
            "engine",
            "recall_at_5",
            "recall_at_20",
            "p95_ms",
            "records_per_sec",
            "commit",
            "protocol",
        ],
        "csv_rows": [
            {
                "dataset": row[0],
                "engine": row[1],
                "recall_at_5": row[2],
                "recall_at_20": row[3],
                "p95_ms": row[4],
                "records_per_sec": row[5],
                "commit": ctx.primary_commit,
                "protocol": "retrieval-only adapted",
            }
            for row in highlight_rows
        ],
    }

    # Gates
    gate_source_reports = dict(ctx.native)
    gate_source_reports.update(
        {
            CONTROL_KEYS[bench]: report
            for bench, report in ctx.controls.items()
        }
    )
    gate_rows = _gate_rows(ctx.gates, gate_source_reports)
    tables["gates"] = {
        "markdown": _md_table(
            ["Gate / target family", "Metric", "Target", "Measured", "Outcome", "Threshold source"],
            [
                [
                    row["gate"],
                    row["metric"],
                    row["target"],
                    row["measured"],
                    row["status"],
                    row["source"],
                ]
                for row in gate_rows
            ],
        ),
        "csv_fields": ["gate", "metric", "target", "measured", "status", "source"],
        "csv_rows": gate_rows,
    }

    # Variability
    variability = ctx.supporting["variability"]["repeats"]
    variability_rows = []
    variability_csv = []
    for bench, payload in variability.items():
        for metric, row in (payload.get("metrics") or {}).items():
            is_rate = "records_per_sec" in metric
            is_ms = "latency" in metric
            digits = 2 if (is_rate or is_ms) else 4
            unit = " rec/s" if is_rate else " ms" if is_ms else ""
            variability_rows.append(
                [
                    bench,
                    metric,
                    f"{float(row['run_1']):.{digits}f}{unit}",
                    f"{float(row['run_2']):.{digits}f}{unit}",
                    f"{float(row['delta']):+.{digits}f}{unit}",
                    f"{float(row['stdev']):.{digits}f}",
                    f"{float(row['range']):.{digits}f}",
                ]
            )
            variability_csv.append(
                {
                    "benchmark": bench,
                    "metric": metric,
                    "run_1": f"{float(row['run_1']):.{digits}f}",
                    "run_2": f"{float(row['run_2']):.{digits}f}",
                    "delta": f"{float(row['delta']):+.{digits}f}",
                    "stdev": f"{float(row['stdev']):.{digits}f}",
                    "range": f"{float(row['range']):.{digits}f}",
                    "unit": unit.strip(),
                    "commit": ctx.primary_commit,
                    "source": "docs/benchmarks/full-dataset-eval/variability.json",
                }
            )
    tables["variability"] = {
        "markdown": _md_table(
            ["Benchmark", "Metric", "Run 1", "Run 2", "Delta", "Std dev", "Range"],
            variability_rows,
        ),
        "csv_fields": [
            "benchmark",
            "metric",
            "run_1",
            "run_2",
            "delta",
            "stdev",
            "range",
            "unit",
            "commit",
            "source",
        ],
        "csv_rows": variability_csv,
    }

    # Blocked comparisons
    blocked_rows = []
    blocked_csv = []
    for item in ctx.manifest.get("blocked_comparisons", []):
        reason = str(item.get("reason", ""))
        blocked_rows.append([item.get("name", "comparison"), item.get("status", "BLOCKED"), reason])
        blocked_csv.append(
            {
                "comparison": item.get("name", "comparison"),
                "status": item.get("status", "BLOCKED"),
                "reason": reason,
            }
        )
    tables["blocked"] = {
        "markdown": _md_table(["Comparison / suite", "Status", "Reason"], blocked_rows),
        "csv_fields": ["comparison", "status", "reason"],
        "csv_rows": blocked_csv,
    }

    # Competitor methodology/status table (unavailable items only here; no chart bars/scores)
    competitor_rows = []
    competitor_csv = []
    for item in ctx.manifest.get("competitor_status", []):
        competitor_rows.append(
            [
                item.get("name"),
                item.get("status", "BLOCKED"),
                "no" if not item.get("available") else "yes",
                item.get("reason", ""),
                "matched protocol + verified adapter required; no score claimed",
            ]
        )
        competitor_csv.append(
            {
                "competitor": item.get("name"),
                "status": item.get("status", "BLOCKED"),
                "available": "no" if not item.get("available") else "yes",
                "reason": item.get("reason", ""),
                "methodology": ctx.manifest.get("competitor_methodology", ""),
                "score": "",
            }
        )
    tables["competitor"] = {
        "markdown": _md_table(
            ["Competitor", "Status", "Available", "Reason", "Methodology / comparability"],
            competitor_rows,
        ),
        "csv_fields": ["competitor", "status", "available", "reason", "methodology", "score"],
        "csv_rows": competitor_csv,
    }

    # Diagnostics (MemoryAgentBench retrieval-only)
    diagnostic_rows = []
    diagnostic_csv = []
    for key in ("memoryagentbench_hippocampai", "memoryagentbench_bm25"):
        report = ctx.diagnostics[key]
        engine = "HippocampAI native engine" if "hippocampai" in key else "BM25 sparse control"
        counts = _counts(report, "memoryagentbench")
        retrieval_unevaluated = (
            _metric(report, "recall_at_5") is None
            and _metric(report, "complete_evidence_coverage_at_5") is None
        )
        provisional = "unevaluated (no upstream per-chunk gold evidence labels)" if retrieval_unevaluated else _fmt_float(_metric(report, "recall_at_5"), 4)
        row = [
            "MemoryAgentBench Conflict Resolution (8 rows / 800 q)",
            engine,
            ctx.commit_short,
            provisional,
            _fmt_float(_metric(report, "latency_p95_ms"), 1),
            _fmt_float(_ingestion(report), 1),
            _fmt_float(_context_tokens(report), 1),
            _failures(report),
            "Retrieval-only diagnostic; QA BLOCKED",
        ]
        diagnostic_rows.append(row)
        diagnostic_csv.append(
            {
                "dataset": "MemoryAgentBench Conflict Resolution",
                "engine": engine,
                "commit": report["provenance"]["git"]["commit"],
                "questions": counts.get("questions"),
                "samples": counts.get("samples"),
                "recall_at_5": _fmt_float(_metric(report, "recall_at_5"), 4) if _metric(report, "recall_at_5") is not None else "unevaluated",
                "complete_evidence_coverage_at_5": _fmt_float(_metric(report, "complete_evidence_coverage_at_5"), 4) if _metric(report, "complete_evidence_coverage_at_5") is not None else "unevaluated",
                "latency_p50_ms": _fmt_float(_metric(report, "latency_p50_ms"), 2),
                "latency_p95_ms": _fmt_float(_metric(report, "latency_p95_ms"), 2),
                "latency_p99_ms": _fmt_float(_metric(report, "latency_p99_ms"), 2),
                "records_per_sec": _fmt_float(_ingestion(report), 2),
                "mean_context_tokens": _fmt_float(_context_tokens(report), 2),
                "failed_queries_samples": _failures(report),
                "qa_evaluated": report.get("qa_evaluated"),
                "status": "retrieval-only diagnostic; QA BLOCKED",
                "source": ctx.resolved["diagnostics"][key].relative_to(ctx.root).as_posix(),
            }
        )
    tables["diagnostics"] = {
        "markdown": _md_table(
            ["Diagnostic run", "Engine", "Commit", "Retrieval metrics", "P95 ms", "Ingestion rec/s", "Context tokens", "Failed q/s", "Status"],
            diagnostic_rows,
        ),
        "csv_fields": [
            "dataset",
            "engine",
            "commit",
            "questions",
            "samples",
            "recall_at_5",
            "complete_evidence_coverage_at_5",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            "records_per_sec",
            "mean_context_tokens",
            "failed_queries_samples",
            "qa_evaluated",
            "status",
            "source",
        ],
        "csv_rows": diagnostic_csv,
    }

    # Standalone performance/ablation table
    standalone_rows = []
    standalone_csv = []
    for key, payload in ctx.standalone.items():
        report = payload["report"]
        spec = payload["spec"]
        role = spec.get("role")
        status = (
            "Separate clean commit; optimized default published separately (not pooled with 08cf295)"
            if role == "optimized_default"
            else "Rejected ablation; opt-in only, excluded from default evolution"
        )
        standalone_rows.append(
            [
                spec.get("label"),
                report["provenance"]["git"]["commit"][:12],
                "clean" if report["provenance"]["git"]["dirty"] is False else "dirty",
                _fmt_float(_metric(report, "recall_at_5"), 4),
                _fmt_float(_metric(report, "complete_evidence_coverage_at_5"), 4),
                _fmt_float(_metric(report, "latency_p95_ms"), 1),
                _fmt_float(_ingestion(report), 1),
                status,
            ]
        )
        standalone_csv.append(
            {
                "run": key,
                "label": spec.get("label"),
                "role": role,
                "commit": report["provenance"]["git"]["commit"],
                "dirty": report["provenance"]["git"]["dirty"],
                "timestamp": report["provenance"]["timestamp"],
                "recall_at_5": _fmt_float(_metric(report, "recall_at_5"), 4),
                "recall_at_20": _fmt_float(_metric(report, "recall_at_20"), 4),
                "complete_evidence_coverage_at_5": _fmt_float(_metric(report, "complete_evidence_coverage_at_5"), 4),
                "complete_returned_evidence_coverage_at_5": _fmt_float(_metric(report, "complete_returned_evidence_coverage_at_5"), 4),
                "complete_session_coverage_at_5": _fmt_float(_metric(report, "complete_session_coverage_at_5"), 4),
                "p50_ms": _fmt_float(_metric(report, "latency_p50_ms"), 2),
                "p95_ms": _fmt_float(_metric(report, "latency_p95_ms"), 2),
                "p99_ms": _fmt_float(_metric(report, "latency_p99_ms"), 2),
                "records_per_sec": _fmt_float(_ingestion(report), 2),
                "failed_samples": payload["report"]["ingestion"].get("failed_samples"),
                "failed_queries": payload["report"]["provenance"].get("failed_query_count"),
                "status": status,
                "source": spec.get("metrics"),
                "raw_source": spec.get("raw"),
            }
        )
    tables["standalone"] = {
        "markdown": _md_table(
            ["Run", "Commit", "Tree", "Recall@5", "Complete evidence@5", "P95 ms", "Ingestion rec/s", "Publication status"],
            standalone_rows,
        ),
        "csv_fields": [
            "run",
            "label",
            "role",
            "commit",
            "dirty",
            "timestamp",
            "recall_at_5",
            "recall_at_20",
            "complete_evidence_coverage_at_5",
            "complete_returned_evidence_coverage_at_5",
            "complete_session_coverage_at_5",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "records_per_sec",
            "failed_samples",
            "failed_queries",
            "status",
            "source",
            "raw_source",
        ],
        "csv_rows": standalone_csv,
    }

    # Provenance records table: readable grouped summary; CSV carries every per-artifact field.
    prov_rows = []
    def _prov_row(
        scope: str,
        records: list[dict[str, Any]],
        *,
        hardware: str,
        models: str,
        databases: str,
        protocol: str,
        failures: str,
        repeats: str,
        category: str,
    ) -> list[Any]:
        commits = sorted({str(r["commit"])[:12] for r in records})
        timestamps = sorted({str(r["timestamp"]) for r in records})
        dirty_values = sorted({str(r["dirty"]).lower() for r in records})
        engine_versions = ", ".join(sorted({f"{r['engine']}: {r['engine_version']}" for r in records}))
        return [
            scope,
            category,
            f"engines {engine_versions}; commits {', '.join(commits)}; dirty {', '.join(dirty_values)}; timestamps {timestamps[0]} → {timestamps[-1]}",
            hardware,
            models,
            databases,
            protocol,
            failures,
            repeats,
        ]
    primary_native_records = [
        r for r in ctx.provenance_records if r["group"] == "primary_full_dataset" and r["category"] == "B"
    ]
    primary_control_records = [
        r for r in ctx.provenance_records if r["group"] == "primary_full_dataset" and r["category"] == "A"
    ]
    prov_rows.append(
        _prov_row(
            "Category B — native full-dataset retrieval",
            primary_native_records,
            hardware="Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64",
            models="Embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c; reranker cross-encoder/ms-marco-MiniLM-L-6-v2; LLM none",
            databases="Qdrant server 1.20.4; qdrant-client 1.21.0; SQLite 3.53.1 via Python 3.13.17; local cache",
            protocol="Retrieval-only adapted; shared_depth requested_k=20, cutoffs 1/5/10/20; 500 LongMemEval questions (470 evidence-scored), 1,986 LoCoMo QA (1,973 scored), 300 SciFact queries/5,183 docs, 323 NFCorpus queries/3,633 docs; batch 128; token budgets 512/1024/2048/4096/8192; --no-qa",
            failures="0 failed queries / 0 failed samples across all published runs",
            repeats="LongMemEval-S and LoCoMo: 2 clean-state full runs + 95% bootstrap CIs; BEIR/NFCorpus: single full run + 95% CIs",
            category="B",
        )
    )
    prov_rows.append(
        _prov_row(
            "Category A — BM25 sparse controls",
            primary_control_records,
            hardware="Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64",
            models="No embedding, reranker or LLM used; pure Python Okapi BM25 k1=1.5 b=0.75 (locked embedding revision recorded in raw harness provenance only)",
            databases="Not applicable to in-process BM25 adapter (Qdrant/SQLite not used by control)",
            protocol="Same datasets/commit/protocol as native; same question counts; BM25 k1=1.5 b=0.75 raw-record control; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192",
            failures="0 failed queries / 0 failed samples",
            repeats="same-commit single full runs; variability tracked separately for native LME/LoCoMo",
            category="A",
        )
    )
    diag_records = [r for r in ctx.provenance_records if r["group"] == "diagnostic_retrieval_only"]
    prov_rows.append(
        _prov_row(
            "Category E — MemoryAgentBench CR diagnostic",
            diag_records,
            hardware="Apple M2 Pro (10 cores, 16 GB), macOS 15.8.4 arm64",
            models="Native: embedding BAAI/bge-small-en-v1.5 @ 5c38ec7c + reranker MiniLM-L-6, LLM none; BM25 control: lexical-only (no embeddings/reranker)",
            databases="Native: Qdrant server 1.20.4; qdrant-client 1.21.0; SQLite 3.53.1; local cache; BM25 control: in-process adapter (no Qdrant/SQLite)",
            protocol="Retrieval-only diagnostic; 8 rows / 800 questions; token budgets 512/1024/2048/4096/8192; --no-qa; gold evidence labels absent upstream; QA BLOCKED",
            failures="0 failed queries / 0 failed samples",
            repeats="single diagnostic run",
            category="E",
        )
    )
    for key, payload in ctx.standalone.items():
        spec = payload["spec"]
        report = payload["report"]
        prov_rows.append(
            [
                f"Category E — standalone {spec.get('label')}",
                "E",
                f"engine {report['provenance']['engine'].get('package_version')}; commit {report['provenance']['git']['commit']}; dirty false; timestamp {report['provenance']['timestamp']}",
                f"{report['provenance']['hardware'].get('cpu_model')}, {report['provenance']['hardware'].get('platform')}",
                f"Embedding {report['provenance']['models'].get('embedding')} @ {report['provenance']['models'].get('embedding_revision')}; reranker {report['provenance']['engine_settings'].get('reranker_model')}; LLM none",
                "Qdrant server 1.20.4 (same local service); qdrant-client 1.21.0; SQLite 3.53.1; local cache",
                f"Equivalent default retrieval config; {report['provenance']['config'].get('ingest_mode')} ingestion; shared_depth requested_k=20; token budgets 512/1024/2048/4096/8192; {'rejected opt-in ceiling ablation' if spec.get('role') == 'rejected_ablation' else 'optimized default'}",
                "0 failed queries / 0 failed samples",
                "single clean-commit standalone run; separate commit, not pooled with 08cf295",
            ]
        )
    prov_rows.append(
        [
            "Category D — local load and scale tiers",
            "D",
            "engine 0.6.1; measurement date 2026-12-29; git commit/dirty not embedded in tier artifact; published from merge commit 2f788b8",
            "Apple M2 Pro (10 cores, 16 GB), platform darwin arm64 (from benchmark report metadata; tier artifacts record platform)",
            "Embedding not applicable to load scenarios (1K/10K production SDK seed; 100K synthetic Qdrant vectors); reranker not used for load scenarios",
            "Qdrant 1.20.4 (local); SQLite local disposable state; local cache; k6 v2.4.0; Locust 2.49.0",
            "1K/10K production SDK batch seed + async REST recall/mixed CRUD; 100K synthetic direct-Qdrant read-only scale; 1M/10M unavailable",
            "check failures disclosed per scenario (100K cold 176 failed latency checks, exit code 99; warm 8); Locust failures 0 for mixed/read scenarios",
            "single local tier run per size; not production capacity",
        ]
    )
    prov_fields = [
        "group",
        "category",
        "benchmark",
        "engine",
        "engine_version",
        "commit",
        "dirty",
        "timestamp",
        "hardware",
        "os",
        "embedding",
        "embedding_revision",
        "reranker",
        "llm_provider",
        "db_type",
        "vector_server",
        "vector_client",
        "sqlite_version",
        "token_budgets",
        "protocol",
        "requested_k",
        "cutoffs",
        "ingest_mode",
        "ingest_batch_size",
        "samples",
        "questions",
        "questions_planned",
        "qa_evaluated",
        "failed_samples",
        "failed_queries",
        "confidence_level",
        "repeats",
        "evaluation_label",
        "source",
    ]
    tables["provenance"] = {
        "markdown": _md_table(
            [
                "Scope",
                "Cat.",
                "Commit / dirty / timestamp",
                "Hardware / OS",
                "Models",
                "Databases",
                "Protocol, budgets & counts",
                "Failures",
                "Repeats / uncertainty",
            ],
            prov_rows,
        ),
        "csv_fields": prov_fields,
        "csv_rows": [{k: r.get(k, "") for k in prov_fields} for r in ctx.provenance_records],
    }

    return tables


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _replace_marker_block(text: str, start: str, end: str, content: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"expected exactly one marker block {start}")
    prefix, remainder = text.split(start, 1)
    _old, suffix = remainder.split(end, 1)
    return f"{prefix}{start}\n{content.strip()}\n{end}{suffix}"


def _update_doc_tables(
    root: Path,
    tables: dict[str, Any],
    *,
    write: bool,
) -> list[str]:
    stale: list[str] = []
    targets = [
        (root / "README.md", README_MARKERS, {"highlights"}),
        (root / "docs" / "benchmarks.md", DOC_MARKERS, set(DOC_MARKERS)),
    ]
    for path, markers, required in targets:
        if not path.is_file():
            raise ValueError(f"required documentation page is missing: {path}")
        text = path.read_text(encoding="utf-8")
        updated = text
        for key, (start, end) in markers.items():
            if key not in required:
                continue
            content = tables[key]["markdown"] if isinstance(tables[key], dict) else tables[key]
            try:
                updated = _replace_marker_block(updated, start, end, content)
            except ValueError as exc:
                raise ValueError(f"{path.relative_to(root)}: {exc}") from exc
        if updated != text:
            stale.append(path.relative_to(root).as_posix())
            if write:
                path.write_text(updated, encoding="utf-8")
    return stale


def _check_public_text(text: str, *, name: str) -> None:
    if ABSOLUTE_PATH_RE.search(text):
        raise ValueError(f"{name}: contains an absolute local path")
    if re.search(r"\bphase\s*\d+|\bphases\s*\d+|\bphase[-_ ]?[0-9]+", text, re.IGNORECASE):
        raise ValueError(f"{name}: contains numbered phase terminology")
    if re.search(r"full[\s_-]+certification", text, re.IGNORECASE):
        raise ValueError(f"{name}: contains deprecated 'full certification' wording")


def generate(
    root: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    tables_out: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_file():
        raise ValueError(f"manifest not found: {manifest_path}")
    resolved = load_manifest(root, manifest_path)
    resolved["root"] = root
    manifest = resolved["manifest"]
    gates = _load_json(resolved["gates"])
    lock = _load_json(resolved["dataset_pins"])
    _assert_finite_numbers(gates, name="quality_gates")
    _assert_finite_numbers(lock, name="comparison_lock")

    primary_meta = manifest["provenance"]["primary"]
    expected_commit = primary_meta["expected_commit"]
    expected_version = primary_meta["expected_engine_version"]
    native_reports: dict[str, dict[str, Any]] = {}
    control_reports: dict[str, dict[str, Any]] = {}
    timestamps: list[datetime] = []
    control_version = primary_meta.get("expected_control_engine_version", "1.0")
    for bench in PRIMARY_BENCHMARKS:
        report = _load_json(resolved["native"][bench])
        info = _validate_report(
            report,
            name=f"native:{bench}",
            allowed_classes=("full_certification",),
            expected_commit=expected_commit,
            expected_dirty=False,
            expected_engine_version=expected_version,
        )
        native_reports[bench] = report
        timestamps.append(_parse_timestamp(info["timestamp"]))
        report = _load_json(resolved["controls"][bench])
        info = _validate_report(
            report,
            name=f"control:{bench}",
            allowed_classes=("full_certification",),
            expected_commit=expected_commit,
            expected_dirty=False,
            expected_engine_version=control_version,
            is_control=True,
        )
        control_reports[bench] = report
        timestamps.append(_parse_timestamp(info["timestamp"]))
    diagnostics: dict[str, dict[str, Any]] = {}
    for key, path in resolved["diagnostics"].items():
        report = _load_json(path)
        is_control = "bm25" in key
        info = _validate_report(
            report,
            name=f"diagnostic:{key}",
            allowed_classes=("diagnostic_ablation",),
            expected_commit=expected_commit,
            expected_dirty=False,
            expected_engine_version=control_version if is_control else expected_version,
            is_control=is_control,
        )
        diagnostics[key] = report
        timestamps.append(_parse_timestamp(info["timestamp"]))
    if _metric(diagnostics["memoryagentbench_hippocampai"], "recall_at_5") is not None or _metric(
        diagnostics["memoryagentbench_hippocampai"], "complete_evidence_coverage_at_5"
    ) is not None:
        raise ValueError("MemoryAgentBench retrieval evidence must remain unevaluated in published diagnostics")

    _validate_dataset_pins(
        root,
        lock,
        {**{f"native:{k}": v for k, v in native_reports.items()}, **{f"control:{k}": v for k, v in control_reports.items()}},
        native_reports,
        control_reports,
    )
    supporting = _validate_supporting(root, resolved, expected_commit, native_reports)
    standalone = _validate_standalone(root, resolved, manifest)
    tiers: dict[str, dict[str, Any]] = {}
    for key in ("tier_1000", "tier_10000", "tier_100000"):
        data = _load_json(resolved["load_scale"][key])
        _assert_finite_numbers(data, name=f"load_scale:{key}")
        expected_tier = {"tier_1000": 1000, "tier_10000": 10000, "tier_100000": 100000}[key]
        if data.get("tier") != expected_tier or data.get("status") != "MEASURED":
            raise ValueError(f"load_scale:{key} unexpected tier/status")
        if key in {"tier_1000", "tier_10000"} and (data.get("seed") or {}).get("mode") != "sdk":
            raise ValueError(f"load_scale:{key} must use production SDK seed mode")
        if key == "tier_100000" and (data.get("seed") or {}).get("mode") != "synthetic_qdrant":
            raise ValueError("tier_100000 must be clearly marked synthetic_qdrant read-scale")
        if (data.get("seed") or {}).get("records") != expected_tier:
            raise ValueError(f"load_scale:{key} record count mismatch")
        tiers[key] = data
    blocked_tiers: dict[str, dict[str, Any]] = {}
    for key, expected_tier in (("blocked_1m", 1_000_000), ("blocked_10m", 10_000_000)):
        data = _load_json(resolved["load_scale"][key])
        _assert_finite_numbers(data, name=f"load_scale:{key}")
        if data.get("tier") != expected_tier or data.get("status") != "BLOCKED":
            raise ValueError(f"load_scale:{key} must be BLOCKED/unavailable")
        if data.get("metrics"):
            raise ValueError(f"load_scale:{key} must not contain fabricated metrics")
        blocked_tiers[key] = data

    # Validate stage/gate artifact paths referenced by reproducibility metadata.
    commands = supporting["commands"]
    if commands.get("measured_commit") != expected_commit:
        raise ValueError("commands provenance mismatch")

    primary_commit = expected_commit
    commit_short = primary_commit[:7]
    ctx = PublicationContext(
        root=root,
        resolved=resolved,
        manifest=manifest,
        gates=gates,
        native=native_reports,
        controls=control_reports,
        diagnostics=diagnostics,
        supporting=supporting,
        standalone=standalone,
        tiers=tiers,
        blocked_tiers=blocked_tiers,
        provenance_records=_provenance_records(resolved, {
            "native": native_reports,
            "controls": control_reports,
            "diagnostics": diagnostics,
            "tiers": tiers,
        }, standalone),
        primary_commit=primary_commit,
        commit_short=commit_short,
    )

    specs = [
        _retrieval_quality_spec(ctx),
        _latency_spec(ctx),
        _ingestion_spec(ctx),
        _evidence_spec(ctx),
        _pareto_spec(ctx),
        _scalability_spec(ctx),
        _evolution_spec(ctx),
    ]
    # Competitor comparison chart is emitted only for measured competitor rows.
    # All seven supported competitors are currently BLOCKED, so they remain only
    # in the methodology/status table and CSV (never as zero/missing bars).
    measured_competitors = [
        row
        for row in manifest.get("competitor_status", [])
        if row.get("status") == "MEASURED" and row.get("measurements")
    ]
    competitor_series = build_competitor_chart_data(measured_competitors, PRIMARY_BENCHMARKS) if measured_competitors else {
        "series": [],
        "groups": [],
    }

    auxiliary = _auxiliary_tables(ctx)

    out = output_dir.resolve()
    data_dir = out / "data"
    out.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    for stale in [p for p in out.iterdir() if p.is_file() and p.suffix in {".svg"}]:
        stale.unlink()
    for stale in [p for p in data_dir.iterdir() if p.is_file()]:
        stale.unlink()

    tables: dict[str, dict[str, Any]] = {}
    manifest_charts = []
    sha256_map: dict[str, str] = {}
    table_key_map = {
        "retrieval-quality": "retrieval_quality",
        "latency-percentiles": "latency",
        "ingestion-throughput": "ingestion",
        "evidence-quality": "evidence",
        "recall-latency-pareto": "pareto",
        "scalability-tiers": "scalability",
        "release-evolution": "evolution",
    }
    for spec in specs:
        light_svg = spec.render("light")
        dark_svg = spec.render("dark")
        light_name = f"{spec.id}-light.svg"
        dark_name = f"{spec.id}-dark.svg"
        csv_name = f"data/{spec.id}.csv"
        csv_text = _csv_text(spec.csv_fields, spec.csv_rows)
        for name, content in ((light_name, light_svg), (dark_name, dark_svg), (csv_name, csv_text)):
            _check_public_text(content, name=name)
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            sha256_map[name] = _sha256_text(content)
        key = table_key_map[spec.id]
        tables[key] = {
            "markdown": spec.markdown,
            "csv_fields": list(spec.csv_fields),
            "csv_rows": list(spec.csv_rows),
        }
        manifest_charts.append(
            {
                "id": spec.id,
                "title": spec.title,
                "alt": spec.alt,
                "description": spec.description,
                "theme_variants": {"light": light_name, "dark": dark_name},
                "csv": csv_name,
                "table_key": key,
                "markdown_table_marker": DOC_MARKERS[key][0],
            }
        )

    tables.update(auxiliary)
    # Keep only table keys with markdown content; write accompanying CSV for auxiliary tables too.
    auxiliary_csv_map = {
        "highlights": "highlights",
        "gates": "gates",
        "variability": "variability",
        "blocked": "blocked-comparisons",
        "competitor": "competitor-status",
        "diagnostics": "diagnostics",
        "standalone": "standalone-performance",
        "provenance": "provenance",
    }
    auxiliary_csv = []
    for key, filename in auxiliary_csv_map.items():
        table = tables[key]
        csv_text = _csv_text(table["csv_fields"], table["csv_rows"])
        _check_public_text(csv_text, name=f"data/{filename}.csv")
        csv_rel = f"data/{filename}.csv"
        (out / csv_rel).write_text(csv_text, encoding="utf-8")
        sha256_map[csv_rel] = _sha256_text(csv_text)
        auxiliary_csv.append({"key": key, "csv": csv_rel, "sha256": sha256_map[csv_rel]})

    # Build rendered table strings for docs update.
    markdown_tables = {
        key: (value["markdown"] if isinstance(value, dict) else value)
        for key, value in tables.items()
    }
    for key, content in markdown_tables.items():
        _check_public_text(content, name=f"table:{key}")
    if tables_out is not None:
        tables_out.clear()
        tables_out.update(markdown_tables)

    report_sources: dict[str, Any] = {
        "native": {k: v.relative_to(root).as_posix() for k, v in resolved["native"].items()},
        "controls": {k: v.relative_to(root).as_posix() for k, v in resolved["controls"].items()},
        "diagnostics": {k: v.relative_to(root).as_posix() for k, v in resolved["diagnostics"].items()},
        "supporting": {k: v.relative_to(root).as_posix() for k, v in resolved["supporting"].items()},
        "standalone": {
            key: {
                "metrics": spec["metrics_path"].relative_to(root).as_posix(),
                "raw": spec["raw_path"].relative_to(root).as_posix(),
                "report": spec["report_path"].relative_to(root).as_posix(),
            }
            for key, spec in resolved["standalone"].items()
        },
        "load_scale": {
            key: path.relative_to(root).as_posix() for key, path in resolved["load_scale"].items()
        },
        "gates": resolved["gates"].relative_to(root).as_posix(),
        "dataset_pins": resolved["dataset_pins"].relative_to(root).as_posix(),
    }
    measurement_timestamps = [ts.isoformat() for ts in sorted(timestamps)]
    metadata = {
        "schema_version": 2,
        "benchmark_set": manifest["benchmark_set"],
        "evaluation_label": manifest["evaluation_label"],
        "source_manifest": manifest_path.relative_to(root).as_posix(),
        "primary_commit": primary_commit,
        "primary_commit_short": commit_short,
        "measurement_timestamps": {
            "earliest_primary": measurement_timestamps[0],
            "latest_primary": measurement_timestamps[-1],
            "standalone": {
                key: payload["report"]["provenance"]["timestamp"]
                for key, payload in standalone.items()
            },
            "load_scale_date": manifest["provenance"]["load_scale"]["measurement_date"],
        },
        "categories": manifest["categories"],
        "charts": manifest_charts,
        "chart_families": [
            "retrieval-quality",
            "latency-percentiles",
            "ingestion-throughput",
            "evidence-quality",
            "recall-latency-pareto",
            "scalability-tiers",
            "release-evolution",
            "competitor-comparison (methodology/status table only; no measured competitor rows, no chart bars)",
        ],
        "competitor_chart_emitted": bool(measured_competitors),
        "competitor_chart_supported": True,
        "competitor_chart_series": competitor_series["series"],
        "competitor_status": manifest["competitor_status"],
        "blocked_comparisons": manifest["blocked_comparisons"],
        "sources": report_sources,
        "csv_tables": auxiliary_csv,
        "sha256": sha256_map,
        "tables": {key: _sha256_text(content) for key, content in markdown_tables.items()},
        "provenance": manifest["provenance"],
        "provenance_records": ctx.provenance_records,
        "reproducibility": resolved["reproducibility"],
        "notes": manifest.get("notes", []),
    }
    _check_public_text(json.dumps(metadata, sort_keys=True), name="manifest.json")
    (out / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def _check_generated(root: Path, manifest_path: Path, chart_dir: Path) -> list[str]:
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hippocampai-charts-") as tmp:
        expected_dir = Path(tmp)
        tables: dict[str, str] = {}
        metadata = generate(root, manifest_path, expected_dir, tables_out=tables)
        expected_files = sorted(
            path.relative_to(expected_dir).as_posix()
            for path in expected_dir.rglob("*")
            if path.is_file()
        )
        actual_files = (
            sorted(
                path.relative_to(chart_dir).as_posix()
                for path in chart_dir.rglob("*")
                if path.is_file()
            )
            if chart_dir.is_dir()
            else []
        )
        if expected_files != actual_files:
            problems.append(
                f"chart directory file list is stale: expected {expected_files}, found {actual_files}"
            )
        for name in expected_files:
            expected_path = expected_dir / name
            existing = chart_dir / name
            if not existing.is_file() or existing.read_bytes() != expected_path.read_bytes():
                problems.append(f"docs/assets/charts/{name} is stale relative to benchmark manifest")
        try:
            doc_stale = _update_doc_tables(root, tables, write=False)
        except ValueError as exc:
            problems.append(str(exc))
            doc_stale = []
        for rel in doc_stale:
            problems.append(f"{rel} generated benchmark tables are stale relative to manifest")
        if not problems:
            print(
                "Benchmark charts, CSV tables and generated tables are up to date "
                f"(primary commit {metadata['primary_commit'][:7]}, "
                f"timestamps {metadata['measurement_timestamps']['earliest_primary']}.."
                f"{metadata['measurement_timestamps']['latest_primary']})."
            )
    return problems


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("bench/benchmark_manifest.json"),
        help="Explicit validated benchmark manifest (repository-relative or absolute)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail nonzero if committed charts/CSV or marked markdown tables are stale",
    )
    parser.add_argument(
        "--update-docs",
        action="store_true",
        help="Regenerate charts/CSV and update marked markdown tables in README/docs",
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else root / args.manifest
    out = (
        args.output_dir.resolve()
        if args.output_dir
        else root / "docs" / "assets" / "charts"
    )
    if args.check and args.update_docs:
        parser.error("--check and --update-docs are mutually exclusive")
    if args.check:
        try:
            problems = _check_generated(root, manifest_path, out)
        except ValueError as exc:
            print(f"STALE: {exc}")
            return 1
        if problems:
            for problem in problems:
                print(f"STALE: {problem}")
            return 1
        return 0
    tables: dict[str, str] = {}
    metadata = generate(root, manifest_path, out, tables_out=tables)
    if args.update_docs:
        stale_docs = _update_doc_tables(root, tables, write=True)
        if stale_docs:
            print(f"Updated generated benchmark tables in: {', '.join(stale_docs)}")
    print(
        f"Wrote deterministic benchmark charts/CSV to {out} "
        f"(primary commit {metadata['primary_commit'][:7]}, "
        f"timestamps {metadata['measurement_timestamps']['earliest_primary']}.."
        f"{metadata['measurement_timestamps']['latest_primary']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

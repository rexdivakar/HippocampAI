"""Quality/regression gates for benchmark EvalReport artifacts.

Gates check provenance/scope/failure accounting plus explicit metric thresholds;
a missing required report fails, a missing optional report is SKIPPED (never
counted as a PASS). No thresholds are relaxed implicitly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional


def _load_reports(inputs: list[str]) -> list[tuple[Path, dict[str, Any]]]:
    reports: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        candidates = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in seen or not candidate.is_file():
                continue
            seen.add(resolved)
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and "overall" in data and "provenance" in data:
                reports.append((candidate, data))
    return reports


def _report_config(report: dict[str, Any]) -> dict[str, Any]:
    return (report.get("provenance") or {}).get("config") or {}


def _is_full(report: dict[str, Any]) -> bool:
    config = _report_config(report)
    return (
        config.get("max_samples") is None
        and config.get("max_questions_per_sample") is None
    )


def evaluate_gate(
    report: dict[str, Any],
    gate: dict[str, Any],
    *,
    path: Optional[str] = None,
) -> dict[str, Any]:
    failures: list[str] = []
    config = _report_config(report)
    provenance = report.get("provenance") or {}
    overall = report.get("overall") or {}

    for field in gate.get("require_provenance", []):
        if field == "commit":
            commit = (provenance.get("git") or {}).get("commit")
            if not commit:
                failures.append("missing provenance git commit")
        elif field == "dataset":
            if not provenance.get("dataset"):
                failures.append("missing provenance dataset metadata")
        elif field == "hardware":
            if not provenance.get("hardware"):
                failures.append("missing provenance hardware metadata")
        elif field == "config":
            if not config:
                failures.append("missing provenance config")
        elif not provenance.get(field):
            failures.append(f"missing provenance field '{field}'")

    allowed_labels = gate.get("result_labels")
    if allowed_labels is not None:
        label = config.get("result_label")
        if label not in allowed_labels:
            failures.append(
                f"result_label '{label}' not in allowed labels {allowed_labels}"
            )
    if gate.get("fairness_track") is not None:
        track = config.get("fairness_track")
        if track != gate["fairness_track"]:
            failures.append(
                f"fairness_track '{track}' != required '{gate['fairness_track']}'"
            )
    if gate.get("engine") is not None:
        engine_name = (provenance.get("engine") or {}).get("name")
        if engine_name != gate["engine"]:
            failures.append(
                f"engine '{engine_name}' != required '{gate['engine']}'"
            )
    if gate.get("ingest_mode") is not None:
        actual_mode = config.get("ingest_mode", "turn")
        if actual_mode != gate["ingest_mode"]:
            failures.append(
                f"ingest_mode '{actual_mode}' != required '{gate['ingest_mode']}'"
            )
    if gate.get("dataset_sha256") is not None:
        actual_sha = (provenance.get("dataset") or {}).get("sha256")
        if actual_sha != gate["dataset_sha256"]:
            failures.append(
                f"dataset sha256 '{actual_sha}' != required '{gate['dataset_sha256']}'"
            )
    if gate.get("min_samples") is not None:
        actual_samples = report.get("num_samples")
        if actual_samples is None or int(actual_samples) < int(gate["min_samples"]):
            failures.append(
                f"num_samples {actual_samples} < required {gate['min_samples']}"
            )
    if gate.get("min_questions") is not None:
        actual_questions = report.get("num_questions")
        if actual_questions is None or int(actual_questions) < int(gate["min_questions"]):
            failures.append(
                f"num_questions {actual_questions} < required {gate['min_questions']}"
            )
    if gate.get("scope") == "full" and not _is_full(report):
        failures.append("gate requires full dataset run (subset report is not accepted)")

    max_failed_samples = gate.get("max_failed_samples")
    if max_failed_samples is not None:
        actual = overall.get("failed_samples") or 0
        if float(actual) > float(max_failed_samples):
            failures.append(
                f"failed_samples {actual} > allowed {max_failed_samples}"
            )
    max_failed_queries = gate.get("max_failed_queries")
    if max_failed_queries is not None:
        actual = overall.get("failed_queries")
        if actual is None:
            actual = overall.get("retrieval_failed_questions") or 0
        if float(actual) > float(max_failed_queries):
            failures.append(
                f"failed_queries {actual} > allowed {max_failed_queries}"
            )

    metric_results: dict[str, dict[str, Any]] = {}
    for metric, bounds in (gate.get("metrics") or {}).items():
        actual = overall.get(metric)
        passed = actual is not None
        metric_failures: list[str] = []
        if actual is None:
            metric_failures.append(f"{metric} missing from report")
        else:
            value = float(actual)
            if "min" in bounds and value < float(bounds["min"]):
                passed = False
                metric_failures.append(
                    f"{metric}={value:.6g} < min {bounds['min']}"
                )
            if "max" in bounds and value > float(bounds["max"]):
                passed = False
                metric_failures.append(
                    f"{metric}={value:.6g} > max {bounds['max']}"
                )
        if not passed:
            failures.extend(metric_failures)
        metric_results[metric] = {
            "actual": actual,
            "min": bounds.get("min"),
            "max": bounds.get("max"),
            "passed": passed,
        }

    return {
        "gate": gate.get("name"),
        "description": gate.get("description"),
        "status": "PASS" if not failures else "FAIL",
        "passed": not failures,
        "report": path,
        "dataset": report.get("dataset"),
        "engine": (provenance.get("engine") or {}).get("name"),
        "result_label": config.get("result_label"),
        "fairness_track": config.get("fairness_track"),
        "metrics": metric_results,
        "failures": failures,
    }


def run_gates(
    reports: list[tuple[Path, dict[str, Any]]],
    config: dict[str, Any],
    *,
    selected: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    gates = config.get("gates") or []
    for gate in gates:
        name = str(gate.get("name") or "")
        if selected and name not in selected:
            continue
        matched = []
        for path, report in reports:
            if report.get("dataset") != gate.get("dataset"):
                continue
            if gate.get("engine") and (
                (report.get("provenance") or {}).get("engine", {}).get("name")
                != gate.get("engine")
            ):
                continue
            matched.append((path, report))
        if not matched:
            required = bool(gate.get("required", False))
            results.append(
                {
                    "gate": name,
                    "description": gate.get("description"),
                    "status": "FAIL" if required else "SKIPPED",
                    "passed": not required,
                    "report": None,
                    "failures": (
                        [f"required report missing for gate '{name}'"] if required else []
                    ),
                    "metrics": {},
                    "reason": "no matching report artifact found",
                }
            )
            continue
        for path, report in matched:
            results.append(evaluate_gate(report, gate, path=str(path)))
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark quality/regression gates")
    parser.add_argument("--input", nargs="+", required=True, help="Report JSON file(s)/directory")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("quality_gates.json")),
        help="Gate configuration JSON",
    )
    parser.add_argument("--gate", action="append", default=None, help="Only run named gate")
    parser.add_argument("--output", default=None, help="Write gate results JSON/Markdown prefix")
    args = parser.parse_args(argv)

    reports = _load_reports(args.input)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    results = run_gates(reports, config, selected=args.gate)
    if args.gate and not results:
        print(f"No gates selected/found for {args.gate}", file=sys.stderr)
        return 2
    all_pass = all(item.get("passed", False) for item in results)
    payload = {
        "schema_version": 1,
        "passed": all_pass,
        "results": results,
        "report_count": len(reports),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output:
        prefix = Path(args.output)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        lines = ["# Benchmark quality gates", "", f"- Overall: **{'PASS' if all_pass else 'FAIL'}**", ""]
        lines += ["| Gate | Status | Report | Failures |", "| --- | --- | --- | --- |"]
        for item in results:
            lines.append(
                f"| {item.get('gate')} | {item.get('status')} | "
                f"{item.get('report') or '-'} | {'; '.join(item.get('failures') or []) or '-'} |"
            )
        prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

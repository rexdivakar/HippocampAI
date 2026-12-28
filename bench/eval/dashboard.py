"""Aggregate evaluation reports into a transparent dashboard (JSON/CSV/Markdown).

Never combines fairness tracks or result labels into one leaderboard. Each
report keeps its provenance, subset/full flag, failure counts and confidence
intervals, and target-attainment rows explicitly report achieved vs unmet or
not-measured criteria without substituting a different protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from bench.eval.provenance import EVALUATION_CLASSES, derive_evaluation_class

TARGETS: dict[str, tuple[str, float, str]] = {
    "longmemeval_recall_at_5": ("recall_at_5", 0.90, "LongMemEval full Recall@5 >= 90%"),
    "longmemeval_recall_at_20": ("recall_at_20", 0.97, "LongMemEval full Recall@20 >= 97%"),
    "longmemeval_complete_session_at_5": (
        "complete_session_coverage_at_5",
        0.90,
        "LongMemEval complete multi-session coverage@5 >= 90%",
    ),
    "longmemeval_complete_session_at_20": (
        "complete_session_coverage_at_20",
        0.90,
        "LongMemEval complete multi-session coverage@20 >= 90%",
    ),
    "longmemeval_complete_evidence_at_5": (
        "complete_evidence_coverage_at_5",
        0.90,
        "LongMemEval complete evidence coverage@5 >= 90%",
    ),
    "longmemeval_complete_evidence_at_20": (
        "complete_evidence_coverage_at_20",
        0.90,
        "LongMemEval complete evidence coverage@20 >= 90%",
    ),
}

UNMEASURED_TARGETS = [
    "Fast P95 <= 30 ms (dedicated profile latency artifact required)",
    "Balanced P95 <= 100 ms (dedicated profile latency artifact required)",
    "Deep P95 <= 300 ms (dedicated profile latency artifact required)",
    "Research P95 <= 200 ms stretch (dedicated profile latency artifact required)",
    "Batch ingestion >= 5x baseline and >= 100 records/s (sweep/ablation artifact required)",
    ">=70% fewer cross-encoder updates (ablation artifact required)",
    ">=50% fewer DB calls/write (instrumented artifact required)",
    ">=50% context-token reduction (paired context-assembly ablation required)",
    "Zero cross-tenant leakage / deleted-memory resurrection / protected evidence loss (security suite evidence)",
]


def _ci(summary: dict[str, Any], metric: str) -> dict[str, Optional[float]]:
    entry = (summary.get("confidence_intervals") or {}).get("overall", {}).get(metric) or {}
    return {
        "low": entry.get("low"),
        "high": entry.get("high"),
        "n": entry.get("n"),
    }


def extract_report_row(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    provenance = report.get("provenance") or {}
    config = provenance.get("config") or {}
    dataset = provenance.get("dataset") or {}
    engine = provenance.get("engine") or {}
    overall = report.get("overall") or {}
    ingestion = report.get("ingestion") or {}
    is_subset = (
        config.get("max_samples") is not None
        or config.get("max_questions_per_sample") is not None
    )
    results = report.get("results") or []
    ranking_details = provenance.get("ranking_protocol_details") or {}
    if not isinstance(ranking_details, dict):
        ranking_details = {}
    ranking_protocol = (
        provenance.get("ranking_protocol")
        or report.get("ranking_protocol")
        or ranking_details.get("protocol")
        or "unspecified"
    )
    ranking_requested_k = ranking_details.get("requested_k")
    if ranking_requested_k is None:
        ranking_requested_k = provenance.get("requested_k")
    if ranking_requested_k is None:
        ranking_requested_k = report.get("ranking_requested_k")
    if ranking_requested_k is None:
        ranking_requested_k = report.get("k")
    ranking_cutoffs = (
        ranking_details.get("cutoffs")
        or provenance.get("cutoffs")
        or report.get("cuts")
        or ([report.get("k")] if report.get("k") is not None else [])
    )
    evaluation_class = provenance.get("evaluation_class") or config.get("evaluation_class")
    if not isinstance(evaluation_class, str) or not evaluation_class.strip():
        try:
            evaluation_class = derive_evaluation_class(report.get("dataset"), config)
        except ValueError:
            evaluation_class = str(evaluation_class or "unspecified")
    row: dict[str, Any] = {
        "path": str(path),
        "dataset": report.get("dataset"),
        "engine": engine.get("name") or config.get("engine") or "unknown",
        "result_label": config.get("result_label", "unspecified"),
        "fairness_track": config.get("fairness_track", "unspecified"),
        "evaluation_class": evaluation_class,
        "ingest_mode": config.get("ingest_mode", "turn"),
        "ingest_batch_size": config.get("ingest_batch_size", 1),
        "is_subset": is_subset,
        "num_samples": report.get("num_samples"),
        "num_questions": report.get("num_questions"),
        "num_questions_planned": report.get("num_questions_planned", report.get("num_questions")),
        "k": report.get("k"),
        "cuts": report.get("cuts") or [report.get("k")],
        "ranking_protocol": ranking_protocol,
        "ranking_requested_k": ranking_requested_k,
        "ranking_cutoffs": ranking_cutoffs,
        "qa_evaluated": report.get("qa_evaluated"),
        "duration_sec": report.get("duration_sec"),
        "commit": (provenance.get("git") or {}).get("commit"),
        "dirty": (provenance.get("git") or {}).get("dirty"),
        "timestamp": provenance.get("timestamp"),
        "config_sha256": provenance.get("config_sha256"),
        "dataset_sha256": dataset.get("sha256"),
        "dataset_version": dataset.get("version"),
        "dataset_revision": dataset.get("revision"),
        "dataset_license": dataset.get("license"),
        "concurrency": None,
        "config": config,
        "provenance_summary": {
            "engine": engine,
            "dataset": dataset,
            "git": provenance.get("git"),
            "hardware": provenance.get("hardware"),
            "environment": provenance.get("environment"),
            "engine_settings": provenance.get("engine_settings"),
            "models": provenance.get("models"),
            "dependencies": provenance.get("dependencies"),
            "config_sha256": provenance.get("config_sha256"),
            "evaluation_class": evaluation_class,
            "seed": provenance.get("seed"),
            "warmup_policy": provenance.get("warmup_policy"),
            "timeout_policy": provenance.get("timeout_policy"),
            "ranking_protocol": ranking_protocol,
            "ranking_protocol_details": ranking_details,
        },
        "failures": report.get("failures") or [],
        "ingestion": ingestion,
        "raw_result_count": len(results) if isinstance(results, list) else None,
    }
    for key in (
        "recall_at_k",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "complete_evidence_coverage_at_5",
        "complete_evidence_coverage_at_10",
        "complete_evidence_coverage_at_20",
        "session_recall_at_5",
        "session_recall_at_10",
        "session_recall_at_20",
        "complete_session_coverage_at_5",
        "complete_session_coverage_at_10",
        "complete_session_coverage_at_20",
        "qa_accuracy",
        "qa_answerable_accuracy",
        "qa_abstention_accuracy",
        "qa_task_averaged_accuracy",
        "qa_mean_score",
        "qa_unevaluated_questions",
        "retrieval_scored_questions",
        "retrieval_failed_questions",
        "session_scored_questions",
        "mean_context_tokens",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "latency_mean_ms",
        "failed_queries",
        "failed_samples",
    ):
        row[key] = overall.get(key)
    row["ci"] = {
        metric: _ci(report, metric)
        for metric in (
            "recall_at_5",
            "recall_at_20",
            "mrr",
            "ndcg_at_k",
            "complete_evidence_coverage_at_5",
            "complete_session_coverage_at_5",
            "qa_accuracy",
            "qa_abstention_accuracy",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
        )
        if overall.get(metric) is not None
    }
    row["by_category"] = report.get("by_category") or {}
    return row


def _protocol_key(row: dict[str, Any]) -> tuple[str, ...]:
    config = row.get("config") or {}
    cuts = row.get("ranking_cutoffs") or row.get("cuts") or []
    if not isinstance(cuts, (list, tuple)):
        cuts = [cuts]
    return (
        str(row.get("dataset")),
        str(row.get("fairness_track")),
        str(row.get("result_label")),
        str(row.get("evaluation_class") or "unspecified"),
        str(row.get("ingest_mode")),
        "subset" if row.get("is_subset") else "full",
        f"max_samples={config.get('max_samples')}",
        f"max_questions={config.get('max_questions_per_sample')}",
        str(row.get("ranking_protocol") or "unspecified"),
        f"requested_k={row.get('ranking_requested_k')}",
        f"cutoffs={','.join(str(cut) for cut in cuts)}",
    )


def load_reports(inputs: Iterable[str]) -> tuple[list[dict[str, Any]], list[str]]:
    paths: list[Path] = []
    skipped: list[str] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            paths.append(path)
        elif path.is_dir():
            paths.extend(sorted(path.rglob("*.json")))
        else:
            raise FileNotFoundError(f"Dashboard input not found: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped.append(f"{path}: unreadable JSON")
            continue
        if not isinstance(data, dict) or "overall" not in data or "provenance" not in data:
            skipped.append(f"{path}: not an EvalReport JSON")
            continue
        rows.append(extract_report_row(path, data))
    return rows, skipped


def build_dashboard(rows: list[dict[str, Any]], skipped: Optional[list[str]] = None) -> dict[str, Any]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_protocol_key(row)].append(row)
    leaderboards: dict[str, dict[str, Any]] = {}
    def _leaderboard_sort(item: dict[str, Any]) -> tuple[float, str]:
        recall = item.get("recall_at_5")
        return (-(float(recall) if recall is not None else -1.0), str(item.get("engine")))

    for key, items in sorted(groups.items()):
        sorted_items = sorted(items, key=_leaderboard_sort)
        board_id = " | ".join(key)
        leaderboards[board_id] = {
            "dataset": key[0],
            "fairness_track": key[1],
            "result_label": key[2],
            "evaluation_class": key[3],
            "ingest_mode": key[4],
            "scope": key[5],
            "max_samples": key[6],
            "max_questions_per_sample": key[7],
            "ranking_protocol": key[8],
            "ranking_requested_k": items[0].get("ranking_requested_k") if items else None,
            "ranking_cutoffs": items[0].get("ranking_cutoffs") if items else None,
            "note": (
                "Separate board per evaluation class/fairness track/label/adaptation and "
                "ranking protocol; synthetic, smoke, diagnostic and full certification "
                "results are never combined."
            ),
            "rows": [
                {
                    "engine": item["engine"],
                    "evaluation_class": item.get("evaluation_class"),
                    "ranking_protocol": item.get("ranking_protocol"),
                    "ranking_requested_k": item.get("ranking_requested_k"),
                    "recall_at_1": item.get("recall_at_1"),
                    "recall_at_5": item.get("recall_at_5"),
                    "recall_at_20": item.get("recall_at_20"),
                    "mrr": item.get("mrr"),
                    "ndcg_at_k": item.get("ndcg_at_k"),
                    "complete_evidence_coverage_at_5": item.get(
                        "complete_evidence_coverage_at_5"
                    ),
                    "complete_session_coverage_at_5": item.get(
                        "complete_session_coverage_at_5"
                    ),
                    "qa_accuracy": item.get("qa_accuracy"),
                    "qa_abstention_accuracy": item.get("qa_abstention_accuracy"),
                    "mean_context_tokens": item.get("mean_context_tokens"),
                    "latency_p50_ms": item.get("latency_p50_ms"),
                    "latency_p95_ms": item.get("latency_p95_ms"),
                    "latency_p99_ms": item.get("latency_p99_ms"),
                    "retrieval_scored_questions": item.get("retrieval_scored_questions"),
                    "retrieval_failed_questions": item.get("retrieval_failed_questions"),
                    "path": item["path"],
                }
                for item in sorted_items
            ],
        }

    targets: list[dict[str, Any]] = []
    eligible = [
        row
        for row in rows
        if row.get("dataset") == "longmemeval"
        and not row.get("is_subset")
        and row.get("evaluation_class") == "full_certification"
        and str(row.get("result_label")) in {"official", "adapted"}
    ]
    for target_id, (metric, threshold, label) in TARGETS.items():
        if not eligible:
            targets.append(
                {
                    "id": target_id,
                    "target": label,
                    "metric": metric,
                    "threshold": threshold,
                    "status": "NOT_MEASURED",
                    "report": None,
                    "actual": None,
                    "reason": "Requires a full LongMemEval full_certification run labelled official/adapted (no subset, diagnostic or ablation fallback).",
                }
            )
            continue
        for row in eligible:
            actual = row.get(metric)
            if actual is None:
                status = "NOT_MEASURED"
                reason = f"Metric {metric} absent from eligible report."
            else:
                status = "PASS" if float(actual) >= threshold else "FAIL"
                reason = (
                    f"Measured {actual:.4f} vs target {threshold:.4f} "
                    f"({row.get('engine')}, track={row.get('fairness_track')}, "
                    f"ingest_mode={row.get('ingest_mode')}, "
                    f"ranking={row.get('ranking_protocol')}"
                    f"@requested_k={row.get('ranking_requested_k')})."
                )
            targets.append(
                {
                    "id": target_id,
                    "target": label,
                    "metric": metric,
                    "threshold": threshold,
                    "status": status,
                    "report": row["path"],
                    "engine": row.get("engine"),
                    "fairness_track": row.get("fairness_track"),
                    "result_label": row.get("result_label"),
                    "evaluation_class": row.get("evaluation_class"),
                    "ingest_mode": row.get("ingest_mode"),
                    "ranking_protocol": row.get("ranking_protocol"),
                    "ranking_requested_k": row.get("ranking_requested_k"),
                    "actual": actual,
                    "reason": reason,
                }
            )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Reports keep retrieval-only and QA metrics separate. Evaluation classes "
            "(synthetic/smoke/diagnostic/full certification), tracks A/B/C, result "
            "labels and protocol adaptations are never merged into a single leaderboard. "
            "All values come from measured EvalReport JSON artifacts."
        ),
        "reports": rows,
        "leaderboards": leaderboards,
        "targets": targets,
        "unmeasured_targets": UNMEASURED_TARGETS,
        "skipped_inputs": skipped or [],
    }


def write_dashboard(dashboard: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dashboard.json").write_text(
        json.dumps(dashboard, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    summary_fields = [
        "dataset",
        "engine",
        "result_label",
        "fairness_track",
        "evaluation_class",
        "ingest_mode",
        "ingest_batch_size",
        "is_subset",
        "num_samples",
        "num_questions",
        "num_questions_planned",
        "qa_evaluated",
        "ranking_protocol",
        "ranking_requested_k",
        "ranking_cutoffs",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "mrr",
        "ndcg_at_k",
        "complete_evidence_coverage_at_5",
        "complete_session_coverage_at_5",
        "qa_accuracy",
        "qa_answerable_accuracy",
        "qa_abstention_accuracy",
        "qa_mean_score",
        "qa_unevaluated_questions",
        "mean_context_tokens",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "retrieval_scored_questions",
        "retrieval_failed_questions",
        "failed_samples",
        "failed_queries",
        "records_ingested",
        "records_per_sec",
        "commit",
        "dirty",
        "config_sha256",
        "dataset_sha256",
        "dataset_version",
        "dataset_revision",
        "dataset_license",
        "timestamp",
        "path",
    ]
    with (output_dir / "dashboard.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields, extrasaction="ignore")
        writer.writeheader()
        for row in dashboard["reports"]:
            flat = dict(row)
            flat["records_ingested"] = (row.get("ingestion") or {}).get("records_ingested")
            flat["records_per_sec"] = (row.get("ingestion") or {}).get("records_per_sec")
            cuts = row.get("ranking_cutoffs") or row.get("cuts") or []
            flat["ranking_cutoffs"] = (
                ",".join(str(cut) for cut in cuts)
                if isinstance(cuts, (list, tuple))
                else cuts
            )
            writer.writerow(flat)

    category_fields = [
        "scope",
        "dataset",
        "engine",
        "result_label",
        "fairness_track",
        "evaluation_class",
        "ingest_mode",
        "ranking_protocol",
        "ranking_requested_k",
        "category",
        "count",
        "retrieval_scored_questions",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "mrr",
        "ndcg_at_k",
        "complete_evidence_coverage_at_5",
        "complete_session_coverage_at_5",
        "qa_accuracy",
        "qa_abstention_accuracy",
        "qa_mean_score",
        "mean_context_tokens",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "path",
    ]
    with (output_dir / "dashboard_categories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=category_fields, extrasaction="ignore")
        writer.writeheader()
        for row in dashboard["reports"]:
            for category, values in sorted((row.get("by_category") or {}).items()):
                writer.writerow(
                    {
                        "scope": "by_category",
                        "dataset": row.get("dataset"),
                        "engine": row.get("engine"),
                        "result_label": row.get("result_label"),
                        "fairness_track": row.get("fairness_track"),
                        "evaluation_class": row.get("evaluation_class"),
                        "ingest_mode": row.get("ingest_mode"),
                        "category": category,
                        "path": row.get("path"),
                        **values,
                    }
                )

    lines = [
        "# HippocampAI benchmark certification dashboard",
        "",
        f"Generated: {dashboard['generated_at']}",
        "",
        dashboard["note"],
        "",
        "## Reports (separated by evaluation class, fairness track and label)",
        "",
        "| Dataset | Engine | Label | Evaluation class | Track | Ingest | Ranking | Subset | Samples/Q | Recall@1 | Recall@5 | Recall@20 | MRR | Complete evidence@5 | Complete session@5 | QA acc | Abstain acc | Tokens | P50/P95 ms | Failed q | Commit | Artifact |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in dashboard["reports"]:
        ranking_cuts = row.get("ranking_cutoffs") or row.get("cuts") or []
        if isinstance(ranking_cuts, (list, tuple)):
            ranking_cuts_text = ",".join(str(cut) for cut in ranking_cuts)
        else:
            ranking_cuts_text = str(ranking_cuts)
        ranking_label = (
            f"{row.get('ranking_protocol') or 'unspecified'}"
            f"(k={row.get('ranking_requested_k')};cuts={ranking_cuts_text})"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("dataset")),
                    str(row.get("engine")),
                    str(row.get("result_label")),
                    str(row.get("evaluation_class") or "unspecified"),
                    str(row.get("fairness_track")),
                    str(row.get("ingest_mode")),
                    ranking_label,
                    "yes" if row.get("is_subset") else "no",
                    f"{row.get('num_samples')}/{row.get('num_questions')}",
                    _fmt(row.get("recall_at_1")),
                    _fmt(row.get("recall_at_5")),
                    _fmt(row.get("recall_at_20")),
                    _fmt(row.get("mrr")),
                    _fmt(row.get("complete_evidence_coverage_at_5")),
                    _fmt(row.get("complete_session_coverage_at_5")),
                    _fmt(row.get("qa_accuracy")),
                    _fmt(row.get("qa_abstention_accuracy")),
                    _fmt(row.get("mean_context_tokens"), 1),
                    f"{_fmt(row.get('latency_p50_ms'), 1)}/{_fmt(row.get('latency_p95_ms'), 1)}",
                    str(int(row.get("retrieval_failed_questions") or 0)),
                    str((row.get("commit") or "unknown")[:12]),
                    str(row.get("path") or ""),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Leaderboards (never merged across tracks/labels/adaptations)",
        "",
    ]
    for board_id, board in dashboard["leaderboards"].items():
        lines += [
            f"### {board_id}",
            "",
            f"_{board['note']}_ Ranking protocol: {board.get('ranking_protocol')} "
            f"(requested_k={board.get('ranking_requested_k')}).",
            "",
            "| Engine | Recall@5 | Recall@20 | Complete evidence@5 | Complete session@5 | QA acc | P50/P95 ms | Failures |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for entry in board["rows"]:
            lines.append(
                f"| {entry['engine']} | {_fmt(entry.get('recall_at_5'))} | "
                f"{_fmt(entry.get('recall_at_20'))} | "
                f"{_fmt(entry.get('complete_evidence_coverage_at_5'))} | "
                f"{_fmt(entry.get('complete_session_coverage_at_5'))} | "
                f"{_fmt(entry.get('qa_accuracy'))} | "
                f"{_fmt(entry.get('latency_p50_ms'), 1)}/"
                f"{_fmt(entry.get('latency_p95_ms'), 1)} | "
                f"{int(entry.get('retrieval_failed_questions') or 0)} |"
            )
        lines.append("")

    lines += [
        "## Target attainment (full LongMemEval official/adapted only)",
        "",
        "| Target | Actual | Status | Evidence / reason |",
        "| --- | --- | --- | --- |",
    ]
    for target in dashboard["targets"]:
        lines.append(
            f"| {target['target']} | {_fmt(target.get('actual'))} | "
            f"{target['status']} | {target['reason']} |"
        )
    lines += ["", "## Tracked targets not measured by EvalReport artifacts", ""]
    for item in dashboard["unmeasured_targets"]:
        lines.append(f"- {item}")
    if dashboard["skipped_inputs"]:
        lines += ["", "## Skipped inputs", ""]
        for item in dashboard["skipped_inputs"]:
            lines.append(f"- {item}")
    (output_dir / "dashboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{decimals}f}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate EvalReport artifacts into dashboard")
    parser.add_argument(
        "--input", nargs="+", action="append", required=True, help="Report JSON file or directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evaluation-class",
        action="append",
        choices=list(EVALUATION_CLASSES),
        default=None,
        help="Only include rows for this evaluation class (repeatable)",
    )
    args = parser.parse_args(argv)
    inputs = [item for group in args.input for item in group]
    rows, skipped = load_reports(inputs)
    if not rows:
        raise SystemExit("No EvalReport JSON files found in inputs")
    if args.evaluation_class:
        allowed_classes = set(args.evaluation_class)
        rows = [
            row for row in rows if row.get("evaluation_class") in allowed_classes
        ]
        if not rows:
            raise SystemExit(
                "No EvalReport JSON files found for evaluation class(es) "
                + ",".join(sorted(allowed_classes))
            )
    dashboard = build_dashboard(rows, skipped)
    write_dashboard(dashboard, args.output)
    print(
        f"Wrote dashboard with {len(rows)} reports to "
        f"{args.output / 'dashboard.json'}, dashboard.csv, dashboard_categories.csv, dashboard.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

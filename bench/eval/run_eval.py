"""CLI entry point for the HippocampAI quality evaluation harness.

Examples:
    # Offline smoke test (no LLM key, retrieval metrics + bundled data):
    python -m bench.eval.run_eval --dataset synthetic --no-qa

    # LOCOMO with end-to-end QA accuracy (needs an LLM provider configured):
    python -m bench.eval.run_eval --dataset locomo --path ./locomo10.json --k 10

    # LongMemEval, retrieval metrics only, first 50 samples:
    python -m bench.eval.run_eval --dataset longmemeval --path ./lme_s.json \\
        --no-qa --max-samples 50

    # MemoryAgentBench local export (JSON/JSONL/Parquet), one sub-dataset:
    python -m bench.eval.run_eval --dataset memoryagentbench \\
        --path ./mab_conflict_resolution.jsonl \\
        --source factconsolidation_sh_6k --max-samples 1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from bench.eval.datasets import load_dataset
from bench.eval.engines import ENGINES
from bench.eval.harness import EvalConfig, EvalHarness
from bench.eval.judge import build_default_judge
from bench.eval.provenance import collect_provenance


def _build_client() -> Any:
    from hippocampai import MemoryClient
    from hippocampai.config import Config

    # The answer/grade provider is separate; never send every ingested turn to it.
    return MemoryClient(config=Config(), llm_provider="none", allow_cloud=False)


def _build_engine(name: str) -> Any:
    from bench.eval.engines import build_engine

    return build_engine(name)


def _build_judge() -> Optional[Any]:
    """Build an LLM judge from the configured provider, or None if unavailable."""
    try:
        from hippocampai.client import _initialize_llm
        from hippocampai.config import get_config

        llm = _initialize_llm(get_config())
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[warn] could not initialize LLM for judge: {exc}", file=sys.stderr)
        return None
    return build_default_judge(llm)


def _parse_cutoffs(value: str) -> tuple[int, ...]:
    try:
        cutoffs = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("cutoffs must be comma-separated integers") from exc
    if not cutoffs or any(cut <= 0 for cut in cutoffs):
        raise argparse.ArgumentTypeError("cutoffs must be positive integers")
    return tuple(sorted(set(cutoffs)))


def _write_csvs(report: Any, prefix: Path) -> None:
    result_fields = [
        "question_id",
        "category",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "has_evidence",
        "complete_evidence_coverage_at_k",
        "session_recall_at_k",
        "complete_session_coverage_at_k",
        "qa_correct",
        "qa_score",
        "predicted",
        "context_tokens",
        "latency_ms",
        "retrieval_profile",
        "rerank_skipped",
        "rerank_pairs",
        "rerank_calls",
        "abstention",
        "retrieval_failed",
        "error",
    ]
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=result_fields, extrasaction="ignore")
        writer.writeheader()
        for result in report.results:
            writer.writerow(result.__dict__)

    summary_fields = ["scope", "category", "metric", "value", "ci_low", "ci_high", "n"]
    with prefix.with_name(prefix.name + ".summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        overall_ci = report.confidence_intervals.get("overall", {})
        for metric, value in report.overall.items():
            ci = overall_ci.get(metric, {})
            writer.writerow(
                {
                    "scope": "overall",
                    "category": "",
                    "metric": metric,
                    "value": value,
                    "ci_low": ci.get("low"),
                    "ci_high": ci.get("high"),
                    "n": ci.get("n"),
                }
            )
        category_ci = report.confidence_intervals.get("by_category", {})
        for category, metrics in sorted(report.by_category.items()):
            for metric, value in metrics.items():
                ci = category_ci.get(category, {}).get(metric, {})
                writer.writerow(
                    {
                        "scope": "category",
                        "category": category,
                        "metric": metric,
                        "value": value,
                        "ci_low": ci.get("low"),
                        "ci_high": ci.get("high"),
                        "n": ci.get("n"),
                    }
                )
        for scope, metrics in (
            ("resource", report.resources or {}),
            ("cost", report.costs or {}),
        ):
            for metric, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    writer.writerow(
                        {
                            "scope": scope,
                            "category": "",
                            "metric": metric,
                            "value": value,
                            "ci_low": "",
                            "ci_high": "",
                            "n": "",
                        }
                    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HippocampAI retrieval-quality evaluation")
    parser.add_argument(
        "--dataset",
        default="synthetic",
        choices=["synthetic", "locomo", "longmemeval", "memoryagentbench", "ruler"],
    )
    parser.add_argument(
        "--engine",
        default="hippocampai",
        choices=sorted(ENGINES),
        help="Engine adapter from bench.eval.engines (default: hippocampai)",
    )
    parser.add_argument("--path", default=None, help="Path to the benchmark JSON file")
    parser.add_argument(
        "--source",
        default=None,
        help="Optional MemoryAgentBench sub-dataset/source filter",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=1200,
        help="MemoryAgentBench context chunk size in characters (default: 1200)",
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k for retrieval")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-questions-per-sample", type=int, default=None)
    parser.add_argument(
        "--ingest-type",
        default="fact",
        help="Memory type for ingested messages. The evaluator disables the ingestion LLM. Default: fact",
    )
    parser.add_argument(
        "--no-qa",
        action="store_true",
        help="Skip LLM-as-judge QA accuracy; compute retrieval metrics only",
    )
    parser.add_argument(
        "--output", default=None, help="Write JSON + Markdown + CSV reports to this path prefix"
    )
    parser.add_argument(
        "--cutoffs",
        type=_parse_cutoffs,
        default=(1, 5, 10, 20),
        help="Comma-separated retrieval cutoffs (default: 1,5,10,20)",
    )
    parser.add_argument(
        "--token-budgets",
        type=_parse_cutoffs,
        default=(512, 1024, 2048, 4096, 8192),
        help="Comma-separated answer-context token budgets (default: 512,1024,2048,4096,8192)",
    )
    parser.add_argument(
        "--answer-tokenizer-model",
        default=os.environ.get("ANSWER_TOKENIZER_MODEL"),
        help="Tokenizer/model used for answer-context and token-budget accounting "
        "(defaults to the engine tokenizer when available; explicit failures never silently estimate)",
    )
    parser.add_argument(
        "--answer-model",
        default=os.environ.get("ANSWER_MODEL"),
        help="Answer/judge LLM model identifier recorded in provenance when QA is evaluated",
    )
    parser.add_argument(
        "--stats-samples",
        type=int,
        default=1000,
        help="Bootstrap resamples for confidence intervals (default: 1000)",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ingest-mode",
        choices=["turn", "session"],
        default="turn",
        help="One memory record per turn (default) or per session (maps all turns in a session)",
    )
    parser.add_argument(
        "--ingest-batch-size",
        type=int,
        default=1,
        help="Records per batch via MemoryClient.add_memories when supported (default: 1)",
    )
    parser.add_argument(
        "--query-timeout",
        type=float,
        default=None,
        help="Optional per-query retrieval timeout in seconds (recorded as failure)",
    )
    parser.add_argument(
        "--result-label",
        default=None,
        choices=[
            "official",
            "adapted",
            "synthetic",
            "preliminary",
            "diagnostic",
            "ablation",
            "unspecified",
        ],
        help="Honesty label for this result (default: synthetic for bundled fixture, else preliminary)",
    )
    parser.add_argument(
        "--evaluation-class",
        default=None,
        choices=[
            "synthetic_smoke_test",
            "smoke_test",
            "diagnostic_ablation",
            "full_certification",
        ],
        help="Explicit evaluation class (auto-derived from dataset/label/constraints if omitted)",
    )
    parser.add_argument(
        "--fairness-track",
        default="unspecified",
        help="Fairness track: A_controlled_retrieval | B_native_memory_engine | "
        "C_end_to_end_agent_qa | unspecified",
    )
    args = parser.parse_args(argv)

    if args.k <= 0:
        parser.error("--k must be positive")
    if args.chunk_chars <= 0:
        parser.error("--chunk-chars must be positive")
    if args.stats_samples <= 0:
        parser.error("--stats-samples must be positive")
    if not (0.0 < args.confidence < 1.0):
        parser.error("--confidence must be between 0 and 1")
    if args.query_timeout is not None and args.query_timeout <= 0:
        parser.error("--query-timeout must be positive")
    if args.ingest_batch_size <= 0:
        parser.error("--ingest-batch-size must be positive")
    dataset = load_dataset(
        args.dataset,
        args.path,
        source=args.source,
        chunk_chars=args.chunk_chars,
    )
    client = _build_engine(args.engine)
    judge = None if args.no_qa else _build_judge()
    if not args.no_qa and judge is None:
        print(
            "[error] explicit QA requested but no answer/judge LLM is configured. "
            "Configure a provider or pass --no-qa for retrieval-only evaluation.",
            file=sys.stderr,
        )
        return 2

    result_label = args.result_label
    if result_label is None:
        if args.dataset == "synthetic":
            result_label = "synthetic"
        elif args.max_samples is not None or args.max_questions_per_sample is not None:
            result_label = "preliminary"
        else:
            result_label = "adapted"

    config = EvalConfig(
        k=args.k,
        do_qa=not args.no_qa and judge is not None,
        max_samples=args.max_samples,
        max_questions_per_sample=args.max_questions_per_sample,
        ingest_type=args.ingest_type,
        cutoffs=args.cutoffs,
        stats_samples=args.stats_samples,
        confidence=args.confidence,
        seed=args.seed,
        query_timeout_sec=args.query_timeout,
        result_label=result_label,
        fairness_track=args.fairness_track,
        ingest_batch_size=args.ingest_batch_size,
        ingest_mode=args.ingest_mode,
        answer_tokenizer_model=args.answer_tokenizer_model,
        answer_model=args.answer_model,
        token_budgets=args.token_budgets,
        evaluation_class=args.evaluation_class,
    )

    harness = EvalHarness(client, judge=judge, engine_name=args.engine)
    try:
        report = harness.run(dataset, config)
    except Exception as exc:  # noqa: BLE001 - publish failure artifacts instead of losing evidence
        error = f"{type(exc).__name__}: {exc}"
        failures = [
            {
                "stage": "run",
                "sample_id": None,
                "question_id": None,
                "error": error,
            }
        ]
        provenance = collect_provenance(
            dataset=dataset,
            config=config,
            engine=client,
            seed=config.seed,
            engine_name=args.engine,
            sample_size=0,
            failed_query_count=0,
            failed_sample_count=0,
        )
        provenance["status"] = "FAILED"
        report = EvalHarness._build_report(
            dataset.name,
            config,
            0,
            [],
            0.0,
            provenance=provenance,
            failures=failures,
            num_questions_planned=0,
        )
        print(f"[error] evaluation run failed: {error}", file=sys.stderr)

    print(report.to_markdown())

    if args.output:
        prefix = Path(args.output)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(report.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
        )
        prefix.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
        _write_csvs(report, prefix)
        print(
            f"\nWrote report to {prefix.with_suffix('.json')}, "
            f"{prefix.with_suffix('.md')}, {prefix.with_suffix('.csv')} and summary CSV"
        )

    return 1 if report.provenance.get("status") == "FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Benchmark protocol verification registry and honest availability status (Phase 66).

The registry records what each official benchmark protocol requires, how this
repository adapts it for memory-engine evaluation, and which parts are currently
available versus BLOCKED in this environment. It never fabricates scores for
unavailable datasets, judges, or services.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any

_PROTOCOL_SPECS: dict[str, dict[str, Any]] = {
    "longmemeval": {
        "title": "LongMemEval (LongMemEval-S)",
        "source_url": "https://github.com/xiaowu0162/LongMemEval",
        "dataset_source": "xiaowu0162/LongMemEval (longmemeval-cleaned)",
        "license": "MIT (upstream repository/dataset card; verify redistribution terms)",
        "official_protocol": (
            "LongMemEval retrieval (print_retrieval_metrics.py) and QA autoeval "
            "(evaluate_qa.py / print_qa_metrics.py)"
        ),
        "dataset_loader": "bench.eval.datasets:LongMemEvalDataset",
        "runner": "python -m bench.eval.run_eval --dataset longmemeval --path <longmemeval.json>",
        "supported_metrics": [
            "document/turn/returned-span evidence recall",
            "complete evidence and complete session coverage",
            "MRR/nDCG/precision at cutoffs",
            "answer context token budgets",
            "QA accuracy/abstention accuracy (requires judge LLM)",
            "context tokens, latency P50/P95, ingestion throughput, process resources",
            "per-category metrics",
            "token totals and optional configured-rate cost proxy",
        ],
        "adaptation_notes": (
            "One synthetic user per sample; fresh durable collections/state per run; "
            "shared-depth ranking protocol recorded in provenance."
        ),
        "availability": (
            "Retrieval protocol IMPLEMENTED; QA/autoeval BLOCKED unless an answer/judge "
            "LLM provider is configured and recorded in provenance."
        ),
        "qa_requires_judge": True,
        "reproduction": (
            "python -m bench.eval.run_eval --dataset longmemeval --path <longmemeval.json> "
            "--engine hippocampai --no-qa --evaluation-class full_certification"
        ),
    },
    "locomo": {
        "title": "LoCoMo (LoCoMo10)",
        "source_url": "https://github.com/snap-research/locomo",
        "dataset_source": "snap-research/locomo (locomo10.json)",
        "license": "CC BY-NC 4.0 (non-commercial research use; verify upstream terms)",
        "official_protocol": "LoCoMo QA (Maharana et al., ACL 2024) task_eval/evaluation.py",
        "dataset_loader": "bench.eval.datasets:LocomoDataset",
        "runner": "python -m bench.eval.run_eval --dataset locomo --path <locomo.json>",
        "supported_metrics": [
            "evidence recall/complete evidence at cutoffs",
            "session coverage",
            "MRR/nDCG/precision",
            "per-category retrieval metrics",
            "QA accuracy/score (requires judge LLM)",
            "token budgets, latency P50/P95, ingestion throughput, resources, cost proxy",
        ],
        "adaptation_notes": (
            "Turn or session ingestion mode is recorded in provenance; category encoding "
            "matches the documented Mem0 LoCoMo mapping and can be overridden."
        ),
        "availability": (
            "Retrieval protocol IMPLEMENTED; QA scoring BLOCKED unless an answer/judge LLM "
            "is configured and recorded."
        ),
        "qa_requires_judge": True,
        "reproduction": (
            "python -m bench.eval.run_eval --dataset locomo --path <locomo.json> "
            "--engine hippocampai --no-qa --ingest-mode turn --evaluation-class full_certification"
        ),
    },
    "beir": {
        "title": "BEIR (SciFact verified local export)",
        "source_url": "https://github.com/beir-cellar/beir",
        "dataset_source": "BEIR SciFact (corpus.jsonl/queries.jsonl/qrels test.tsv)",
        "license": "Dataset-specific BEIR upstream licenses (verify dataset card)",
        "official_protocol": "BEIR IR evaluation (corpus/queries/qrels nDCG@k/Recall@k); memory-adapter ingestion adaptation",
        "dataset_loader": "bench.eval.run_beir:load_beir_directory",
        "runner": "python -m bench.eval.run_beir --path <beir_dir> --engine <engine>",
        "supported_metrics": [
            "nDCG@k/Recall@k/MRR/MAP at cutoffs",
            "per-query and per-category retrieval accounting",
            "context tokens, latency, ingestion throughput, resources, cost proxy",
        ],
        "adaptation_notes": (
            "Each corpus document is ingested as one record; official leaderboard numbers "
            "require upstream BEIR evaluators/datasets and are not claimed without full files."
        ),
        "availability": "Local adapted BEIR protocol IMPLEMENTED; full dataset run requires corpus/queries/test qrels.",
        "qa_requires_judge": False,
        "reproduction": (
            "python -m bench.eval.run_beir --path <beir_scifact_dir> --engine hippocampai "
            "--split test --cutoffs 1,5,10,20 --k 10 --evaluation-class full_certification"
        ),
    },
    "memoryagentbench": {
        "title": "MemoryAgentBench",
        "source_url": "https://github.com/HUST-AI-HYZ/MemoryAgentBench",
        "dataset_source": "ai-hyz/MemoryAgentBench (JSON/JSONL/Parquet)",
        "license": "MIT (see upstream repository and HuggingFace dataset card)",
        "official_protocol": (
            "MemoryAgentBench inject-once/query-many competencies; adaptation chunks context "
            "for memory-engine ingestion and scores QA accuracy"
        ),
        "dataset_loader": "bench.eval.datasets:MemoryAgentBenchDataset",
        "runner": "python -m bench.eval.run_eval --dataset memoryagentbench --path <rows.parquet>",
        "supported_metrics": [
            "ingestion chunk counts/tokens",
            "retrieval context tokens and latency (evidence annotations absent upstream)",
            "QA accuracy/score per competency when judge LLM is configured",
            "process resources and token/cost proxy",
        ],
        "adaptation_notes": (
            "No per-chunk evidence labels exist in upstream MemoryAgentBench exports; "
            "retrieval evidence metrics are honestly reported as unevaluated, not zero or fabricated."
        ),
        "availability": (
            "Dataset loader IMPLEMENTED; official QA accuracy BLOCKED without an answer/judge LLM "
            "provider; local parquet rows can be loaded and inspected."
        ),
        "qa_requires_judge": True,
        "reproduction": (
            "python -m bench.eval.run_eval --dataset memoryagentbench --path <mab.parquet> "
            "--engine hippocampai --no-qa --max-samples 1 --max-questions-per-sample 1"
        ),
    },
    "longmemeval_m": {
        "title": "LongMemEval-M (LongMemEval long-context / multi-session variant)",
        "source_url": "https://github.com/xiaowu0162/LongMemEval",
        "dataset_source": "Not present in bench/comparison-lock.json or local benchmark data",
        "license": "Not verified locally (upstream MIT for LongMemEval; variant terms unverified)",
        "official_protocol": "Official LongMemEval-M protocol/dataset not verified or pinned in this repository",
        "dataset_loader": None,
        "runner": None,
        "supported_metrics": [],
        "adaptation_notes": (
            "No LongMemEval-M dataset, split definition or scoring script is available/pinned "
            "locally. No substitute dataset or synthetic score is reported."
        ),
        "availability": "BLOCKED: dataset/spec unavailable in this environment",
        "qa_requires_judge": True,
        "reproduction": (
            "Obtain the official LongMemEval-M dataset and evaluation script, record its "
            "SHA-256/revision in bench/comparison-lock.json, then add a version-pinned loader "
            "and run: python -m bench.eval.run_eval --dataset longmemeval --path <dataset>"
        ),
    },
}


def protocol_names() -> list[str]:
    return sorted(_PROTOCOL_SPECS)


def protocol_status(name: str | None = None) -> dict[str, Any]:
    """Return machine-readable protocol verification/blocked status."""
    timestamp = datetime.now(timezone.utc).isoformat()
    if name is not None:
        key = name.strip().lower()
        if key not in _PROTOCOL_SPECS:
            raise ValueError(
                f"Unknown protocol '{name}'. Choices: {', '.join(protocol_names())}"
            )
        specs = {key: dict(_PROTOCOL_SPECS[key])}
    else:
        specs = {key: dict(value) for key, value in _PROTOCOL_SPECS.items()}
    for key, spec in specs.items():
        availability = str(spec.get("availability") or "")
        spec["status"] = "BLOCKED" if availability.upper().startswith("BLOCKED") else "IMPLEMENTED"
        spec["timestamp"] = timestamp
        spec["environment"] = {
            "github_sha": os.environ.get("GITHUB_SHA"),
            "platform": os.environ.get("RUNNER_OS"),
        }
    return {"registry": "hippocampai-benchmark-protocols-v1", "protocols": specs}


def comparison_protocol() -> dict[str, Any]:
    """Return the protocol registry in stable JSON-friendly form."""
    return protocol_status()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark protocol verification status")
    parser.add_argument("--status", action="store_true", help="Print JSON protocol registry status")
    parser.add_argument("--protocol", default=None, help="Limit to one protocol name")
    args = parser.parse_args(argv)
    payload = protocol_status(args.protocol)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

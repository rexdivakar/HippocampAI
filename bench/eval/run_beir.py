"""BEIR-format information-retrieval runner backed by memory-engine adapters.

Reads a local BEIR directory (``corpus.jsonl``, ``queries.jsonl`` and
``qrels/test.tsv``), ingests each corpus document once into the selected
adapter (fairness Track A controlled baseline or native engine), runs every
query and emits the same provenance-rich ``EvalReport`` JSON/Markdown/CSV
artifacts as ``bench.eval.run_eval``.

Official BEIR leaderboard numbers require the upstream package/datasets and
standard dense/lexical evaluators; this runner is an adaptation for measuring
memory adapters on identical BEIR-format inputs and must be labelled
``adapted``/``preliminary`` unless separately certified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Optional

from bench.eval.datasets import EvalQuestion
from bench.eval.engines import ENGINE_SPECS, build_engine
from bench.eval.harness import (
    EvalConfig,
    EvalHarness,
    QuestionResult,
    _call_with_timeout,
    build_cost_summary,
    resource_usage_snapshot,
    timeout_executor_stats,
)
from bench.eval.provenance import apply_ranking_protocol, collect_provenance
from bench.eval.run_eval import _parse_cutoffs, _write_csvs


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(value)
    return rows


def _find_qrels(root: Path, split: str) -> Path:
    candidates = [root / "qrels" / f"{split}.tsv"]
    if split == "test":
        candidates.append(root / "qrels" / "test.tsv")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"BEIR qrels not found under {root / 'qrels'} (expected {split}.tsv)"
    )


def load_beir_directory(
    root: str | Path, *, split: str = "test"
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]], dict[str, str]]:
    """Return (corpus, queries, qrels, file_sha256) from a local BEIR directory."""
    folder = Path(root).expanduser()
    corpus_path = folder / "corpus.jsonl"
    queries_path = folder / "queries.jsonl"
    qrels_path = _find_qrels(folder, split)
    for required in (corpus_path, queries_path, qrels_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing BEIR file: {required}")
    corpus: dict[str, str] = {}
    for row in _read_jsonl(corpus_path):
        doc_id = str(row.get("_id") or row.get("id") or "")
        text = str(row.get("text") or "")
        title = str(row.get("title") or "").strip()
        if not doc_id or not text.strip():
            continue
        if doc_id in corpus:
            raise ValueError(f"Duplicate BEIR corpus document id: {doc_id}")
        corpus[doc_id] = f"{title}\n{text}".strip() if title else text
    queries: dict[str, str] = {}
    for row in _read_jsonl(queries_path):
        query_id = str(row.get("_id") or row.get("id") or "")
        text = str(row.get("text") or "").strip()
        if query_id and text:
            if query_id in queries:
                raise ValueError(f"Duplicate BEIR query id: {query_id}")
            queries[query_id] = text
    qrels: dict[str, list[str]] = {}
    with qrels_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            query_id, doc_id, score = parts[0].strip(), parts[1].strip(), parts[2].strip()
            try:
                relevance = float(score)
            except ValueError:
                continue  # header line such as "query-id corpus-id score"
            if relevance > 0:
                qrels.setdefault(query_id, []).append(doc_id)
    checksums = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (corpus_path, queries_path, qrels_path)
    }
    return corpus, queries, qrels, checksums


def run_beir(
    *,
    root: str | Path,
    engine_name: str = "bm25_sparse",
    split: str = "test",
    max_queries: Optional[int] = None,
    cutoffs: tuple[int, ...] = (1, 5, 10, 20),
    k: int = 10,
    stats_samples: int = 1000,
    seed: int = 0,
    result_label: str = "adapted",
    fairness_track: Optional[str] = None,
    evaluation_class: Optional[str] = None,
    output_prefix: Optional[str | Path] = None,
    query_timeout: Optional[float] = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    resource_start = resource.getrusage(resource.RUSAGE_SELF)
    corpus, queries, qrels, checksums = load_beir_directory(root, split=split)
    if not corpus:
        raise ValueError("BEIR corpus is empty")
    query_ids = [qid for qid in queries if qrels.get(qid)]
    if max_queries is not None:
        query_ids = query_ids[: max(0, int(max_queries))]
    if not query_ids:
        raise ValueError("No queries with qrels found in BEIR directory")

    engine = build_engine(engine_name)
    harness = EvalHarness(engine, engine_name=engine_name)
    retrieval_context_tokens_total = 0
    spec = ENGINE_SPECS.get(engine_name, {})
    track = fairness_track or str(spec.get("fairness_track") or "A_controlled_retrieval")
    config = EvalConfig(
        k=k,
        do_qa=False,
        max_queries=max_queries,
        cutoffs=tuple(cutoffs),
        stats_samples=stats_samples,
        seed=seed,
        query_timeout_sec=query_timeout,
        result_label=result_label,
        fairness_track=track,
        ingest_mode="document",
        evaluation_class=evaluation_class,
    )
    cuts = tuple(sorted(set(cutoffs) | {k}))
    retrieval_k = max(cuts)
    failures: list[dict[str, Any]] = []
    results: list[QuestionResult] = []
    doc_to_mem: dict[str, str] = {}
    mem_to_msgs: dict[str, set[str]] = {}
    texts_by_mem: dict[str, str] = {}

    ingest_start = time.perf_counter()
    ingestion_content_tokens = 0
    for doc_id, text in corpus.items():
        ingestion_content_tokens += harness._count_context_tokens(text)
        try:
            memory = engine.remember(
                text=text, user_id="beir-corpus", session_id=doc_id, type="fact"
            )
            mem_id = getattr(memory, "id", None)
            if mem_id is None:
                raise RuntimeError("Adapter did not return a memory id")
            mem_id_s = str(mem_id)
            doc_to_mem[doc_id] = mem_id_s
            mem_to_msgs.setdefault(mem_id_s, set()).add(doc_id)
            texts_by_mem[mem_id_s] = str(getattr(memory, "text", text))
        except Exception as exc:  # noqa: BLE001 - failure accounting
            failures.append(
                {
                    "stage": "ingest",
                    "sample_id": "beir-corpus",
                    "question_id": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    ingest_duration = time.perf_counter() - ingest_start
    msg_to_session = {doc_id: doc_id for doc_id in corpus}
    session_ids = set(corpus)

    for query_id in query_ids:
        query_text = queries[query_id]

        def _retrieve(q: str = query_text) -> Any:
            return engine.recall(query=q, user_id="beir-corpus", k=retrieval_k)

        retrieved, latency_ms, error = _call_with_timeout(
            _retrieve,
            config.query_timeout_sec,
        )
        if error is not None:
            failures.append(
                {
                    "stage": "retrieve",
                    "sample_id": "beir-corpus",
                    "question_id": query_id,
                    "error": error,
                }
            )
            results.append(
                QuestionResult(
                    question_id=query_id,
                    category="beir",
                    recall_at_k=None,
                    precision_at_k=None,
                    mrr=None,
                    ndcg_at_k=None,
                    has_evidence=False,
                    retrieval_failed=True,
                    error=error,
                    latency_ms=latency_ms,
                )
            )
            continue
        retrieved_ids = [str(item.memory.id) for item in retrieved]
        retrieved_texts = [str(getattr(item.memory, "text", "")) for item in retrieved]
        gold = sorted(doc_id for doc_id in qrels.get(query_id, []) if doc_id in corpus)
        missing_gold = len(qrels.get(query_id, [])) - len(gold)
        if missing_gold > 0:
            failures.append(
                {
                    "stage": "qrels",
                    "sample_id": "beir-corpus",
                    "question_id": query_id,
                    "error": f"{missing_gold} qrel document ids absent from corpus",
                }
            )
        question = EvalQuestion(
            question_id=query_id,
            question=query_text,
            answer="",
            category="beir",
            evidence=gold,
        )
        qr = harness._score_retrieval(
            question=question,
            retrieved_ids=retrieved_ids,
            msg_to_mem=doc_to_mem,
            mem_to_msgs=mem_to_msgs,
            msg_to_session=msg_to_session,
            sample_session_ids=session_ids,
            cutoffs=cuts,
            k=k,
            retrieved_texts=retrieved_texts,
        )
        qr.latency_ms = latency_ms
        context = "\n".join(f"- {text}" for text in retrieved_texts)
        qr.context_tokens = harness._count_context_tokens(context) if context else 0
        retrieval_context_tokens_total += int(qr.context_tokens or 0)
        results.append(qr)

    duration = time.perf_counter() - start
    folder_name = Path(root).expanduser().name or "beir"
    revision_manifest = hashlib.sha256(
        json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    dataset_info = {
        "name": "beir",
        "class": "BEIR local directory",
        "path": str(Path(root).resolve()),
        "sha256": checksums.get("corpus.jsonl"),
        "size_bytes": None,
        "version": f"{folder_name}:{split}",
        "revision": revision_manifest,
        "version_source": "directory_split",
        "revision_source": "beir_file_sha256_manifest",
        "metadata": {
            "split": split,
            "file_sha256": checksums,
        },
        "source": f"BEIR local export ({Path(root).name}, split={split})",
        "source_url": "https://github.com/beir-cellar/beir",
        "source_filter": split,
        "license": "Dataset-specific BEIR upstream licenses (verify dataset card)",
        "license_url": "https://github.com/beir-cellar/beir",
        "official_protocol": "BEIR IR evaluation; memory-adapter ingestion adaptation",
    }
    provenance = collect_provenance(
        dataset=type("BeirInfo", (), {})(),
        config=config,
        engine=engine,
        seed=seed,
        engine_name=engine_name,
        sample_size=len(corpus),
        failed_query_count=len([f for f in failures if f["stage"] in {"retrieve", "qrels"}]),
        failed_sample_count=len([f for f in failures if f["stage"] == "ingest"]),
        extra={
            "dataset": dataset_info,
            "beir_file_sha256": checksums,
            "corpus_documents": len(corpus),
            "queries_evaluated": len(query_ids),
        },
    )
    provenance["timeout_executor"] = timeout_executor_stats()
    apply_ranking_protocol(
        provenance,
        requested_k=retrieval_k,
        cutoffs=cuts,
        configured_k=k,
    )
    ingestion = {
        "records_ingested": len(doc_to_mem),
        "source_messages_processed": len(corpus),
        "unique_memory_ids": len(set(doc_to_mem.values())),
        "duration_sec": ingest_duration,
        "records_per_sec": (len(doc_to_mem) / ingest_duration) if ingest_duration > 0 else 0.0,
        "failed_samples": len([f for f in failures if f["stage"] == "ingest"]),
        "mode": "single_remember",
        "batch_size": 1,
        "ingest_mode": "document",
    }
    report = EvalHarness._build_report(
        "beir",
        config,
        len(corpus),
        results,
        duration,
        provenance=provenance,
        failures=failures,
        ingestion=ingestion,
        num_questions_planned=len(query_ids),
        resources=resource_usage_snapshot(resource_start, duration),
        costs=build_cost_summary(
            ingestion_content_tokens=ingestion_content_tokens,
            retrieval_context_tokens_total=retrieval_context_tokens_total,
            qa_answer_tokens_total=0,
            tokenizer_method=getattr(harness, "_context_counter_method", "chars_div_4_estimate"),
        ),
    )
    payload = report.to_dict()
    if output_prefix is not None:
        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
        )
        prefix.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
        _write_csvs(report, prefix)
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run BEIR-format IR evaluation")
    parser.add_argument("--path", required=True, help="Local BEIR directory")
    parser.add_argument("--engine", default="bm25_sparse", choices=sorted(ENGINE_SPECS))
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--cutoffs", type=_parse_cutoffs, default=(1, 5, 10, 20))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--stats-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--result-label",
        default="adapted",
        choices=["official", "adapted", "synthetic", "preliminary", "diagnostic", "ablation"],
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
    )
    parser.add_argument("--fairness-track", default=None)
    parser.add_argument("--query-timeout", type=float, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        payload = run_beir(
            root=args.path,
            engine_name=args.engine,
            split=args.split,
            max_queries=args.max_queries,
            cutoffs=args.cutoffs,
            k=args.k,
            stats_samples=args.stats_samples,
            seed=args.seed,
            result_label=args.result_label,
            fairness_track=args.fairness_track,
            evaluation_class=args.evaluation_class,
            output_prefix=args.output,
            query_timeout=args.query_timeout,
        )
    except Exception as exc:  # noqa: BLE001 - publish failure artifacts instead of losing evidence
        error = f"{type(exc).__name__}: {exc}"
        track = args.fairness_track or str(
            ENGINE_SPECS.get(args.engine, {}).get("fairness_track")
            or "A_controlled_retrieval"
        )
        config = EvalConfig(
            k=args.k,
            do_qa=False,
            max_queries=args.max_queries,
            cutoffs=args.cutoffs,
            stats_samples=args.stats_samples,
            seed=args.seed,
            query_timeout_sec=args.query_timeout,
            result_label=args.result_label,
            fairness_track=track,
            ingest_mode="document",
            evaluation_class=args.evaluation_class,
        )
        provenance = collect_provenance(
            dataset=None,
            config=config,
            engine=None,
            seed=args.seed,
            engine_name=args.engine,
            sample_size=0,
            failed_query_count=0,
            failed_sample_count=0,
        )
        provenance["status"] = "FAILED"
        report = EvalHarness._build_report(
            "beir",
            config,
            0,
            [],
            0.0,
            provenance=provenance,
            failures=[
                {
                    "stage": "run",
                    "sample_id": "beir-corpus",
                    "question_id": None,
                    "error": error,
                }
            ],
            num_questions_planned=0,
        )
        prefix = Path(args.output)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(report.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
        )
        prefix.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
        _write_csvs(report, prefix)
        print(f"[error] BEIR evaluation failed: {error}", file=sys.stderr)
        return 1
    report = payload["overall"]
    print(
        f"BEIR {args.path}: queries={payload['num_questions']} "
        f"Recall@5={report.get('recall_at_5')} nDCG@10={report.get('ndcg_at_k')} "
        f"failed={int(report.get('retrieval_failed_questions') or 0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

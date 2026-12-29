"""Evaluation orchestrator: ingest -> retrieve -> (answer -> judge) -> metrics.

For each :class:`~bench.eval.datasets.EvalSample` the harness ingests every
message under a fresh synthetic user, tracking the memory id returned for each
source message. Each question is then answered by retrieving the top-k memories
and scoring both retrieval quality (against gold evidence) and, optionally, QA
accuracy via :class:`~bench.eval.judge.LLMJudge`.

The report separates retrieval-only metrics from end-to-end QA, keeps raw
per-question measurements, failure counts, bootstrap confidence intervals and
reproducibility provenance, and never silently converts missing evidence or
provider failures into zero scores.
"""

from __future__ import annotations

import atexit
import os
import resource
import sys
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

from bench.eval.datasets import EvalDataset, EvalQuestion, EvalSample
from bench.eval.judge import LLMJudge
from bench.eval.metrics import (
    aggregate,
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)
from bench.eval.provenance import apply_ranking_protocol, collect_provenance
from bench.eval.stats import bootstrap_ci, latency_summary, percentile


def resource_usage_snapshot(
    start_usage: Any, duration_sec: float
) -> dict[str, Any]:
    """Return deterministic process resource metrics for one evaluation run."""
    end_usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_raw = float(getattr(end_usage, "ru_maxrss", 0.0) or 0.0)
    # ru_maxrss is bytes on macOS and kilobytes on Linux/BSD.
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    cpu_user = float(end_usage.ru_utime - start_usage.ru_utime)
    cpu_system = float(end_usage.ru_stime - start_usage.ru_stime)
    return {
        "peak_rss_mb": round(max(0.0, rss_raw / divisor), 3),
        "cpu_user_sec": round(max(0.0, cpu_user), 3),
        "cpu_system_sec": round(max(0.0, cpu_system), 3),
        "cpu_total_sec": round(max(0.0, cpu_user + cpu_system), 3),
        "wall_sec": round(max(0.0, float(duration_sec)), 3),
        "platform": sys.platform,
        "scope": "process (engine, embeddings, reranker and harness share process)",
    }


def _optional_env_float(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value < 0 or value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def build_cost_summary(
    *,
    ingestion_content_tokens: int,
    retrieval_context_tokens_total: int,
    qa_answer_tokens_total: int,
    tokenizer_method: str,
) -> dict[str, Any]:
    """Build honest token/cost accounting without inventing provider charges.

    Token totals are measured content/context/answer proxies. A USD cost estimate
    is computed only when the operator explicitly supplies per-million-token
    rates; otherwise the estimate remains ``null`` with an explanatory status.
    """
    input_rate = _optional_env_float("BENCH_COST_INPUT_PER_MILLION_USD")
    output_rate = _optional_env_float("BENCH_COST_OUTPUT_PER_MILLION_USD")
    estimated = None
    pricing_status = "provider_pricing_not_configured"
    pricing_source = None
    if input_rate is not None or output_rate is not None:
        prompt_proxy = int(ingestion_content_tokens + retrieval_context_tokens_total)
        estimated = round(
            (
                prompt_proxy * (input_rate or 0.0)
                + int(qa_answer_tokens_total) * (output_rate or 0.0)
            )
            / 1_000_000.0,
            6,
        )
        pricing_status = "configured_proxy_rates"
        pricing_source = (
            "env:BENCH_COST_INPUT_PER_MILLION_USD,"
            "BENCH_COST_OUTPUT_PER_MILLION_USD"
        )
    return {
        "currency": "USD",
        "pricing_status": pricing_status,
        "pricing_source": pricing_source,
        "token_counter_method": tokenizer_method,
        "ingestion_content_tokens_total": int(ingestion_content_tokens),
        "retrieval_context_tokens_total": int(retrieval_context_tokens_total),
        "qa_answer_tokens_total": int(qa_answer_tokens_total),
        "estimated_total_cost_usd": estimated,
        "note": (
            "Token totals are measured content/context/answer proxies. Cost is "
            "reported only when explicit per-million-token rates are configured; "
            "local hardware/amortized compute is not converted into a dollar claim."
        ),
    }


@dataclass
class EvalConfig:
    """Knobs for an evaluation run."""

    k: int = 10
    do_qa: bool = True
    max_samples: Optional[int] = None
    max_questions_per_sample: Optional[int] = None
    max_queries: Optional[int] = None
    ingest_type: str = "fact"
    cutoffs: tuple[int, ...] = (1, 5, 10, 20)
    stats_samples: int = 1000
    confidence: float = 0.95
    seed: int = 0
    query_timeout_sec: Optional[float] = None
    result_label: str = "unspecified"
    fairness_track: str = "unspecified"
    ingest_batch_size: int = 1
    ingest_mode: str = "turn"
    answer_tokenizer_model: Optional[str] = None
    answer_model: Optional[str] = None
    token_budgets: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
    evaluation_class: Optional[str] = None


@dataclass
class QuestionResult:
    question_id: str
    category: str
    recall_at_k: float | None
    precision_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None
    has_evidence: bool
    qa_correct: Optional[bool] = None
    predicted: Optional[str] = None
    cutoff_metrics: dict[str, dict[str, float | None]] = field(default_factory=dict)
    complete_evidence_coverage_at_k: Optional[bool] = None
    session_recall_at_k: Optional[float] = None
    complete_session_coverage_at_k: Optional[bool] = None
    evidence_count: int = 0
    evidence_session_count: int = 0
    document_recall_at_k: Optional[float] = None
    turn_recall_at_k: Optional[float] = None
    returned_evidence_recall_at_k: Optional[float] = None
    complete_returned_evidence_coverage_at_k: Optional[bool] = None
    evidence_spans: list[dict[str, Any]] = field(default_factory=list)
    token_budget_coverage: dict[str, dict[str, Any]] = field(default_factory=dict)
    retrieval_profile: Optional[str] = None
    rerank_skipped: Optional[str] = None
    rerank_pairs: Optional[int] = None
    rerank_calls: Optional[int] = None
    retrieved_ids: Optional[list[str]] = None
    context_tokens: int = 0
    latency_ms: Optional[float] = None
    abstention: bool = False
    retrieval_failed: bool = False
    error: Optional[str] = None
    qa_score: Optional[float] = None


@dataclass
class EvalReport:
    dataset: str
    k: int
    num_samples: int
    num_questions: int
    overall: dict[str, Any]
    by_category: dict[str, dict[str, Any]]
    qa_evaluated: int
    duration_sec: float
    results: list[QuestionResult] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    confidence_intervals: dict[str, Any] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    ingestion: dict[str, Any] = field(default_factory=dict)
    by_token_budget: dict[str, dict[str, Any]] = field(default_factory=dict)
    cuts: list[int] = field(default_factory=list)
    num_questions_planned: int = 0
    ranking_protocol: str = "shared_depth"
    ranking_requested_k: Optional[int] = None
    evaluation_class: str = ""
    resources: dict[str, Any] = field(default_factory=dict)
    costs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        config = self.provenance.get("config", {}) if isinstance(self.provenance, dict) else {}
        git_info = self.provenance.get("git", {}) if isinstance(self.provenance, dict) else {}
        dataset_meta = (
            self.provenance.get("dataset", {}) if isinstance(self.provenance, dict) else {}
        )
        commit = (git_info.get("commit") or "unknown")[:12]
        sha = (dataset_meta.get("sha256") or "-")[:16]
        evaluation_class = (
            self.provenance.get("evaluation_class") or "unspecified"
            if isinstance(self.provenance, dict)
            else "unspecified"
        )
        config_sha256 = (
            self.provenance.get("config_sha256", "-")
            if isinstance(self.provenance, dict)
            else "-"
        )
        dataset_revision = dataset_meta.get("revision")
        dataset_version = dataset_meta.get("version")
        model_info = self.provenance.get("models", {}) if isinstance(self.provenance, dict) else {}
        if not isinstance(model_info, dict):
            model_info = {}
        ranking_details = (
            self.provenance.get("ranking_protocol_details", {})
            if isinstance(self.provenance, dict)
            else {}
        )
        if not isinstance(ranking_details, dict):
            ranking_details = {}
        ranking_protocol = (
            self.ranking_protocol
            or self.provenance.get("ranking_protocol")
            or ranking_details.get("protocol")
            or "unspecified"
        )
        requested_k = (
            ranking_details.get("requested_k")
            if ranking_details.get("requested_k") is not None
            else self.ranking_requested_k
        )
        if requested_k is None and isinstance(self.provenance, dict):
            requested_k = self.provenance.get("requested_k")
        if requested_k is None:
            requested_k = max(self.cuts or [self.k])
        protocol_cutoffs = (
            ranking_details.get("cutoffs")
            or (self.provenance.get("cutoffs") if isinstance(self.provenance, dict) else None)
            or (self.cuts or [self.k])
        )
        if ranking_protocol == "shared_depth":
            ranking_note = (
                f" (single retrieval request requested_k={requested_k}; cutoffs "
                f"{protocol_cutoffs} are prefix slices of that shared ranking, "
                "not independent k-specific requests)"
            )
        else:
            ranking_note = (
                f" (requested_k={requested_k}; cutoffs={protocol_cutoffs})"
            )
        lines = [
            f"# HippocampAI Quality Eval - {self.dataset}",
            "",
            f"- **Result label:** {config.get('result_label', 'unspecified')}",
            f"- **Evaluation class:** {evaluation_class}",
            f"- **Fairness track:** {config.get('fairness_track', 'unspecified')}",
            f"- **Commit:** {commit} (dirty={git_info.get('dirty')})",
            f"- **Config SHA-256:** {config_sha256}",
            f"- **Dataset SHA-256:** {sha}",
            f"- **Dataset version / revision:** {dataset_version or '-'} / {dataset_revision or '-'}",
            f"- **Embedding model / revision:** {model_info.get('embedding', '-')} / {model_info.get('embedding_revision', '-')}",
            f"- **License:** {dataset_meta.get('license', 'unspecified')}",
            f"- **Samples:** {self.num_samples}",
            f"- **Questions:** {self.num_questions} (planned {self.num_questions_planned or self.num_questions})",
            f"- **k / cutoffs:** {self.k} / {self.cuts or [self.k]}",
            f"- **Ranking protocol:** {ranking_protocol}{ranking_note}",
            f"- **QA-judged questions:** {self.qa_evaluated}",
            f"- **Failed queries / samples:** {len([f for f in self.failures if f.get('stage') != 'ingest'])} / {int(self.overall.get('failed_samples') or 0)}",
            f"- **Duration:** {self.duration_sec:.1f}s",
            "",
        ]
        ingestion = self.ingestion or {}
        if ingestion:
            lines += [
                f"- **Ingestion:** {ingestion.get('records_ingested', 0)} records in "
                f"{ingestion.get('duration_sec', 0.0):.2f}s "
                f"({ingestion.get('records_per_sec', 0.0):.1f} records/s)",
                "",
            ]

        lines += [
            "## Overall",
            "",
            "| Metric | Estimate | 95% CI low | 95% CI high | n |",
            "| --- | --- | --- | --- | --- |",
        ]
        overall_ci = self.confidence_intervals.get("overall", {})
        for key, val in self.overall.items():
            ci = overall_ci.get(key, {})
            low = _format_metric(ci.get("low"), 4)
            high = _format_metric(ci.get("high"), 4)
            n = ci.get("n", "")
            lines.append(f"| {key} | {_format_metric(val, 4)} | {low} | {high} | {n} |")

        cuts = self.cuts or [self.k]
        lines += [
            "",
            "## Retrieval by cutoff (evidence-turn coverage)",
            "",
            "| Cutoff | Recall | Hit | nDCG | MAP | Complete evidence | Session recall | Complete session |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for cut in cuts:
            lines.append(
                f"| {cut} | "
                f"{_format_metric(self.overall.get(f'recall_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'hit_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'ndcg_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'map_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'complete_evidence_coverage_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'session_recall_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'complete_session_coverage_at_{cut}'))} |"
            )

        lines += [
            "",
            "## Separate evidence accounting",
            "",
            "| Cutoff | Document recall | Turn evidence recall | Returned-span evidence recall | Complete returned evidence |",
            "| --- | --- | --- | --- | --- |",
        ]
        for cut in cuts:
            lines.append(
                f"| {cut} | "
                f"{_format_metric(self.overall.get(f'document_recall_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'turn_recall_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'returned_evidence_recall_at_{cut}'))} | "
                f"{_format_metric(self.overall.get(f'complete_returned_evidence_coverage_at_{cut}'))} |"
            )
        if self.by_token_budget:
            lines += [
                "",
                "## Evidence coverage under answer token budgets",
                "",
                "| Token budget | Mean tokens used | Mean results | Document recall | Turn recall | Returned-span recall | Complete returned |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for budget in sorted(self.by_token_budget, key=lambda item: int(item)):
                values = self.by_token_budget[budget]
                lines.append(
                    f"| {budget} | "
                    f"{_format_metric(values.get('mean_context_tokens_used'), 1)} | "
                    f"{_format_metric(values.get('mean_results_included'), 1)} | "
                    f"{_format_metric(values.get('document_recall'))} | "
                    f"{_format_metric(values.get('turn_recall'))} | "
                    f"{_format_metric(values.get('returned_evidence_recall'))} | "
                    f"{_format_metric(values.get('complete_returned_evidence_coverage'))} |"
                )

        lines += [
            "",
            "## By category",
            "",
            "| Category | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@k | "
            "Complete evidence@k | Complete session@k | QA acc | QA score | "
            "Context tokens | P50/P95/P99 ms | n |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for cat, vals in sorted(self.by_category.items()):
            lines.append(
                f"| {cat} | "
                f"{_format_metric(vals.get('recall_at_1'))} | "
                f"{_format_metric(vals.get('recall_at_5'))} | "
                f"{_format_metric(vals.get('recall_at_10'))} | "
                f"{_format_metric(vals.get('recall_at_20'))} | "
                f"{_format_metric(vals.get('mrr'))} | "
                f"{_format_metric(vals.get('ndcg_at_k'))} | "
                f"{_format_metric(vals.get('complete_evidence_coverage_at_k'))} | "
                f"{_format_metric(vals.get('complete_session_coverage_at_k'))} | "
                f"{_format_metric(vals.get('qa_accuracy'))} | "
                f"{_format_metric(vals.get('qa_mean_score'))} | "
                f"{_format_metric(vals.get('mean_context_tokens'), 1)} | "
                f"{_format_metric(vals.get('latency_p50_ms'), 1)}/"
                f"{_format_metric(vals.get('latency_p95_ms'), 1)}/"
                f"{_format_metric(vals.get('latency_p99_ms'), 1)} | "
                f"{int(vals.get('count') or 0)} |"
            )

        if self.resources:
            res = self.resources
            lines += [
                "",
                "## Resources",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Peak RSS (MB) | {_format_metric(res.get('peak_rss_mb'), 2)} |",
                f"| CPU user/system (s) | {_format_metric(res.get('cpu_user_sec'), 2)} / "
                f"{_format_metric(res.get('cpu_system_sec'), 2)} |",
                f"| CPU total (s) | {_format_metric(res.get('cpu_total_sec'), 2)} |",
                f"| Wall duration (s) | {_format_metric(res.get('wall_sec'), 2)} |",
                "",
            ]
        if self.costs:
            cost = self.costs
            lines += [
                "## Cost and token accounting",
                "",
                "| Field | Value |",
                "| --- | --- |",
                f"| Token counter | {cost.get('token_counter_method', '-')} |",
                f"| Ingestion content tokens | {cost.get('ingestion_content_tokens_total', 0)} |",
                f"| Retrieval context tokens | {cost.get('retrieval_context_tokens_total', 0)} |",
                f"| QA answer tokens | {cost.get('qa_answer_tokens_total', 0)} |",
                f"| Pricing status | {cost.get('pricing_status', '-')} |",
                f"| Estimated total cost (USD) | {_format_metric(cost.get('estimated_total_cost_usd'), 6)} |",
                "",
                f"_{cost.get('note', '')}_",
                "",
            ]
        if self.failures:
            lines += ["", "## Failures", "", "| Stage | Sample | Question | Error |", "| --- | --- | --- | --- |"]
            for item in self.failures[:50]:
                lines.append(
                    f"| {item.get('stage', '-')} | {item.get('sample_id', '-')} | "
                    f"{item.get('question_id', '-')} | {str(item.get('error', ''))[:160]} |"
                )
            if len(self.failures) > 50:
                lines.append(f"\n_({len(self.failures) - 50} more failures in JSON output)_")
        return "\n".join(lines)


def _format_metric(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _metric(values: list[float]) -> float | None:
    return aggregate(values) if values else None


def _mean_bool(values: list[bool]) -> float | None:
    return aggregate([1.0 if v else 0.0 for v in values]) if values else None


def _judge_model_identity(judge: Any) -> Optional[dict[str, Any]]:
    """Extract answer/judge model identity from a judge/provider when available."""
    if judge is None:
        return None
    candidates: list[Any] = [judge]
    llm = getattr(judge, "llm", None)
    if llm is not None:
        candidates.append(llm)
        primary = getattr(llm, "primary", None)
        if primary is not None:
            candidates.append(primary)
    provider: Optional[str] = None
    model: Optional[str] = None
    for obj in candidates:
        candidate_provider = (
            getattr(obj, "provider_name", None)
            or getattr(obj, "provider", None)
            or getattr(obj, "answer_provider", None)
        )
        candidate_model = (
            getattr(obj, "model", None)
            or getattr(obj, "model_name", None)
            or getattr(obj, "answer_model", None)
        )
        if candidate_provider and not provider:
            provider = str(candidate_provider)
        if candidate_model and not model:
            model = str(candidate_model)
        if model and provider:
            break
    if not provider and not model:
        return None
    return {
        "provider": provider,
        "model": model,
        "class": type(llm or judge).__name__,
    }


_TIMEOUT_EXECUTOR_ENV = "BENCH_EVAL_TIMEOUT_MAX_WORKERS"
_DEFAULT_TIMEOUT_MAX_WORKERS = 4
_TIMEOUT_QUEUE_FACTOR = 4
_TIMEOUT_THREAD_PREFIX = "hippocampai-eval-timeout"


def _env_timeout_max_workers() -> int:
    raw = os.environ.get(_TIMEOUT_EXECUTOR_ENV)
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    return _DEFAULT_TIMEOUT_MAX_WORKERS


class _TimeoutTaskState:
    __slots__ = ("started", "finished", "abandoned")

    def __init__(self) -> None:
        self.started = False
        self.finished = False
        self.abandoned = False


class _BoundedTimeoutPool:
    """Shared bounded worker pool for timed evaluation calls.

    A per-call ``ThreadPoolExecutor`` leaks unbounded threads whenever a query
    hangs past its timeout: the caller returns but the worker keeps running.
    This pool owns a fixed-size executor reused across calls. Timed-out calls
    whose worker cannot be cancelled remain tracked as abandoned while they
    still occupy a worker slot; queued work is cancelled on timeout, and the
    pending queue is bounded so overload degrades explicitly instead of
    creating unbounded threads or unbounded background work.
    """

    def __init__(self, max_workers: int) -> None:
        self._lock = threading.RLock()
        self._max_workers = max(1, int(max_workers))
        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed = False
        self._active = 0
        self._pending = 0
        self._abandoned = 0
        self._submitted = 0
        self._completed = 0
        self._cancelled = 0
        self._errors = 0
        self._timeouts = 0
        self._degraded = 0

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def _ensure_executor_locked(self) -> ThreadPoolExecutor:
        if self._closed:
            raise RuntimeError("timeout executor pool is closed")
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix=_TIMEOUT_THREAD_PREFIX,
            )
        return self._executor

    def _run_task(self, task: _TimeoutTaskState, fn: Callable[[], Any]) -> Any:
        with self._lock:
            task.started = True
            self._active += 1
        try:
            return fn()
        finally:
            with self._lock:
                task.finished = True
                self._active -= 1
                if task.abandoned:
                    self._abandoned -= 1

    def _on_done(self, future: Any, task: _TimeoutTaskState) -> None:
        with self._lock:
            self._pending = max(0, self._pending - 1)
            if future.cancelled():
                self._cancelled += 1
            else:
                try:
                    exc = future.exception()
                except BaseException:  # noqa: BLE001 - defensive callback isolation
                    exc = None
                if exc is not None:
                    self._errors += 1
            self._completed += 1

    def _done_callback(self, task: _TimeoutTaskState) -> Callable[[Any], None]:
        def callback(future: Any) -> None:
            self._on_done(future, task)

        return callback

    def call(
        self,
        fn: Callable[[], Any],
        timeout_sec: float,
        start: float,
    ) -> tuple[Any, float, Optional[str]]:
        with self._lock:
            queue_cap = max(1, self._max_workers * _TIMEOUT_QUEUE_FACTOR)
            if self._pending >= queue_cap:
                self._degraded += 1
                elapsed = (time.perf_counter() - start) * 1000.0
                return (
                    None,
                    elapsed,
                    (
                        "timeout executor queue full "
                        f"({self._pending}/{queue_cap} inflight, "
                        f"{self._abandoned} abandoned, max_workers={self._max_workers}); "
                        "query degraded without starting"
                    ),
                )
            try:
                executor = self._ensure_executor_locked()
                self._pending += 1
                self._submitted += 1
                task = _TimeoutTaskState()
                future = executor.submit(self._run_task, task, fn)
            except Exception as exc:  # noqa: BLE001 - explicit failure accounting
                if self._pending:
                    self._pending = max(0, self._pending - 1)
                self._errors += 1
                elapsed = (time.perf_counter() - start) * 1000.0
                return None, elapsed, f"{type(exc).__name__}: {exc}"
        future.add_done_callback(self._done_callback(task))
        try:
            result = future.result(timeout=timeout_sec)
            return result, (time.perf_counter() - start) * 1000.0, None
        except FutureTimeoutError:
            cancelled = future.cancel()
            with self._lock:
                self._timeouts += 1
                if not cancelled and not task.finished and not task.abandoned:
                    task.abandoned = True
                    self._abandoned += 1
            return (
                None,
                (time.perf_counter() - start) * 1000.0,
                f"timeout after {timeout_sec}s",
            )
        except Exception as exc:  # noqa: BLE001 - reported as explicit failure
            return None, (time.perf_counter() - start) * 1000.0, f"{type(exc).__name__}: {exc}"

    def has_pending(self) -> bool:
        with self._lock:
            return self._pending > 0 or self._active > 0

    def reset_stats(self) -> None:
        with self._lock:
            self._submitted = 0
            self._completed = 0
            self._cancelled = 0
            self._errors = 0
            self._timeouts = 0
            self._degraded = 0

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=False)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_workers": self._max_workers,
                "active_workers": self._active,
                "busy_workers": self._active,
                "inflight": self._pending,
                "queued": max(0, self._pending - self._active),
                "abandoned_workers": self._abandoned,
                "submitted": self._submitted,
                "completed": self._completed,
                "cancelled": self._cancelled,
                "errors": self._errors,
                "timeouts": self._timeouts,
                "degraded": self._degraded,
            }


_POOL_LOCK = threading.Lock()
_TIMEOUT_POOL: Optional[_BoundedTimeoutPool] = None
_RETIRED_POOLS: list[_BoundedTimeoutPool] = []
_EXPLICIT_TIMEOUT_MAX_WORKERS: Optional[int] = None


def _get_timeout_pool() -> _BoundedTimeoutPool:
    global _TIMEOUT_POOL
    retired: Optional[_BoundedTimeoutPool] = None
    with _POOL_LOCK:
        desired = (
            _EXPLICIT_TIMEOUT_MAX_WORKERS
            if _EXPLICIT_TIMEOUT_MAX_WORKERS is not None
            else _env_timeout_max_workers()
        )
        if _TIMEOUT_POOL is None:
            _TIMEOUT_POOL = _BoundedTimeoutPool(desired)
        elif (
            _EXPLICIT_TIMEOUT_MAX_WORKERS is None
            and _TIMEOUT_POOL.max_workers != desired
        ):
            retired = _TIMEOUT_POOL
            _TIMEOUT_POOL = _BoundedTimeoutPool(desired)
            _RETIRED_POOLS.append(retired)
        pool = _TIMEOUT_POOL
    if retired is not None:
        retired.close(wait=not retired.has_pending())
    return pool


def configure_timeout_executor(
    max_workers: Optional[int] = None,
    *,
    reset_stats: bool = True,
) -> dict[str, Any]:
    """Configure the shared timeout executor's bounded worker count.

    Reads ``BENCH_EVAL_TIMEOUT_MAX_WORKERS`` when ``max_workers`` is omitted.
    Reconfiguring retires the previous executor: if it is idle it is shut down
    synchronously, otherwise it stops accepting work and drains in the
    background without increasing the new pool's worker bound.
    """
    global _EXPLICIT_TIMEOUT_MAX_WORKERS, _TIMEOUT_POOL
    desired = _env_timeout_max_workers() if max_workers is None else int(max_workers)
    if desired <= 0:
        raise ValueError("timeout executor max_workers must be positive")
    with _POOL_LOCK:
        _EXPLICIT_TIMEOUT_MAX_WORKERS = desired
        current = _TIMEOUT_POOL
        if current is not None and current.max_workers == desired and not current._closed:
            if reset_stats:
                current.reset_stats()
            return current.stats()
        new_pool = _BoundedTimeoutPool(desired)
        _TIMEOUT_POOL = new_pool
        old = current
        if old is not None:
            _RETIRED_POOLS.append(old)
    if old is not None:
        old.close(wait=not old.has_pending())
    return timeout_executor_stats()


def timeout_executor_stats() -> dict[str, Any]:
    """Return bounded timeout executor occupancy/accounting counters."""
    pool = _get_timeout_pool()
    stats: dict[str, Any] = dict(pool.stats())
    stats["threads"] = sum(
        1 for thread in threading.enumerate() if thread.name.startswith(_TIMEOUT_THREAD_PREFIX)
    )
    stats["env_max_workers"] = _TIMEOUT_EXECUTOR_ENV
    return stats


def shutdown_timeout_executor(*, wait: bool = True) -> None:
    """Shut down the shared timeout executor (primarily for test teardown)."""
    global _EXPLICIT_TIMEOUT_MAX_WORKERS, _TIMEOUT_POOL
    with _POOL_LOCK:
        pool = _TIMEOUT_POOL
        _TIMEOUT_POOL = None
        _EXPLICIT_TIMEOUT_MAX_WORKERS = None
        retired = list(_RETIRED_POOLS)
        _RETIRED_POOLS.clear()
    for item in ([pool] if pool is not None else []) + retired:
        item.close(wait=wait)


def _call_with_timeout(
    fn: Callable[[], Any], timeout_sec: Optional[float]
) -> tuple[Any, float, Optional[str]]:
    """Run ``fn`` measuring wall time, optionally enforcing a per-query timeout.

    Returns ``(result, elapsed_ms, error)``; provider/client failures are
    returned as explicit errors so callers can account for them. Timed calls
    run on a shared bounded executor rather than creating a new thread pool per
    call, so hung workers are bounded and tracked instead of leaking threads.
    """
    start = time.perf_counter()
    if timeout_sec is None:
        try:
            result = fn()
            return result, (time.perf_counter() - start) * 1000.0, None
        except Exception as exc:  # noqa: BLE001 - reported as explicit failure
            return None, (time.perf_counter() - start) * 1000.0, f"{type(exc).__name__}: {exc}"
    try:
        timeout_value = float(timeout_sec)
    except (TypeError, ValueError):
        return (
            None,
            (time.perf_counter() - start) * 1000.0,
            f"invalid timeout value: {timeout_sec!r}",
        )
    if timeout_value <= 0:
        return (
            None,
            (time.perf_counter() - start) * 1000.0,
            f"timeout after {timeout_sec}s",
        )
    return _get_timeout_pool().call(fn, timeout_value, start)


atexit.register(shutdown_timeout_executor, wait=False)


class EvalHarness:
    """Runs a dataset through a memory engine and scores the results."""

    def __init__(
        self,
        client: Any,
        judge: Optional[LLMJudge] = None,
        *,
        engine_name: Optional[str] = None,
    ) -> None:
        self.client = client
        self.judge = judge
        self.engine_name = engine_name
        self._answer_tokenizer_model: Optional[str] = None
        self._tokenizer_resolved = False
        self._tokenizer: Any = None
        self._context_counter_method = "chars_div_4_estimate"
        self._tokenizer_model: Optional[str] = None
        self._last_ingest_text_tokens = 0

    @staticmethod
    def _format_message_text(msg: Any) -> str:
        text = f"{msg.speaker}: {msg.text}" if msg.speaker else msg.text
        if msg.timestamp:
            text = f"[{msg.timestamp}] {text}"
        return text

    def _source_spans(
        self,
        sample: EvalSample,
        msg_to_mem: Mapping[str, str],
        ingest_mode: str,
    ) -> dict[str, dict[str, Any]]:
        """Reconstruct exact character offsets of source turns within ingested records."""
        spans: dict[str, dict[str, Any]] = {}
        for session in sample.sessions:
            formatted = [
                (msg.msg_id, self._format_message_text(msg)) for msg in session.messages
            ]
            if ingest_mode == "session":
                combined = "\n".join(text for _mid, text in formatted)
                cursor = 0
                for msg_id, text in formatted:
                    start = combined.find(text, cursor)
                    if start < 0:
                        start = cursor if cursor <= len(combined) else len(combined)
                    end = min(len(combined), start + len(text))
                    spans[msg_id] = {
                        "source_id": msg_id,
                        "memory_id": msg_to_mem.get(msg_id),
                        "source_text": text,
                        "source_char_start": start,
                        "source_char_end": end,
                        "offset_unit": "character",
                        "offset_basis": "ingested_memory_text",
                        "ingest_mode": "session",
                    }
                    cursor = end
            else:
                for msg_id, text in formatted:
                    spans[msg_id] = {
                        "source_id": msg_id,
                        "memory_id": msg_to_mem.get(msg_id),
                        "source_text": text,
                        "source_char_start": 0,
                        "source_char_end": len(text),
                        "offset_unit": "character",
                        "offset_basis": "ingested_memory_text",
                        "ingest_mode": "turn",
                    }
        return spans

    def _resolve_tokenizer(self) -> tuple[Any, str, Optional[str]]:
        """Resolve configured answer tokenizer, engine tokenizer, or labeled estimate."""
        if self._tokenizer_resolved:
            return self._tokenizer, self._context_counter_method, self._tokenizer_model
        self._tokenizer_resolved = True
        tokenizer: Any = None
        if self._answer_tokenizer_model:
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self._answer_tokenizer_model)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "configured answer tokenizer model "
                    f"'{self._answer_tokenizer_model}' could not be loaded: {exc}"
                ) from exc
            self._tokenizer = tokenizer
            self._context_counter_method = "answer_model_tokenizer"
            self._tokenizer_model = self._answer_tokenizer_model
            return tokenizer, self._context_counter_method, self._tokenizer_model
        embedder = getattr(self.client, "embedder", None)
        model = getattr(embedder, "model", None)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            # Use a dedicated tokenizer handle for evaluation accounting so
            # concurrent ingestion embeddings (which share the model tokenizer)
            # and background token counting cannot mutate shared tokenizer state.
            clone_model = getattr(embedder, "model_name", None) or getattr(
                model, "name_or_path", None
            )
            if clone_model:
                try:
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        str(clone_model), local_files_only=True
                    )
                except Exception:  # noqa: BLE001 - fall back to engine tokenizer
                    pass
            self._tokenizer = tokenizer
            self._context_counter_method = "engine_embedding_tokenizer"
            self._tokenizer_model = (
                getattr(embedder, "model_name", None)
                or getattr(model, "name_or_path", None)
            )
        else:
            self._tokenizer = None
            self._context_counter_method = "chars_div_4_estimate"
            self._tokenizer_model = None
        return self._tokenizer, self._context_counter_method, self._tokenizer_model

    def _count_context_tokens(self, context: str) -> int:
        """Count tokens using the strongest available configured tokenizer.

        Explicit answer-model tokenizer > engine embedding tokenizer > clearly
        labelled ``chars // 4`` estimate. A configured answer tokenizer that
        cannot load is an explicit error rather than a silent estimate.
        """
        tokenizer, kind, _model = self._resolve_tokenizer()
        if tokenizer is not None:
            try:
                encoded = tokenizer.encode(context, add_special_tokens=False)
                return len(encoded)
            except Exception as exc:  # noqa: BLE001
                if kind == "answer_model_tokenizer":
                    raise RuntimeError(f"answer tokenizer encode failed: {exc}") from exc
        return len(context) // 4

    def _count_context_tokens_once(self, texts: Sequence[str]) -> Optional[int]:
        """Count tokens for one batch (or return None for fallback semantics)."""
        if not texts:
            return 0
        tokenizer, _kind, _model = self._resolve_tokenizer()
        if tokenizer is None:
            return None
        try:
            encoded = tokenizer(
                list(texts),
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_length=True,
            )
        except Exception:  # noqa: BLE001 - fall back to per-text semantics
            return None
        if not hasattr(encoded, "get"):
            return None
        lengths = encoded.get("length")
        if isinstance(lengths, (list, tuple)) and len(lengths) == len(texts):
            return sum(int(value) for value in lengths)
        input_ids = encoded.get("input_ids")
        if input_ids is not None and len(input_ids) == len(texts):
            total = 0
            for row in input_ids:
                if hasattr(row, "tolist"):
                    row = row.tolist()
                total += len(row)
            return total
        return None

    def _count_context_tokens_batch(self, texts: Sequence[str]) -> int:
        """Count context tokens for many texts with exact batched tokenization.

        Large inputs are tokenized in bounded parallel chunks (the Rust fast
        tokenizer releases the GIL) with ``return_length`` avoiding millions of
        intermediate Python token objects. Counts stay identical to per-text
        ``encode`` counts; failures fall back to existing per-text semantics.
        """
        if not texts:
            return 0
        tokenizer, _kind, _model = self._resolve_tokenizer()
        if tokenizer is not None:
            workers = min(8, max(1, os.cpu_count() or 1))
            if len(texts) >= 32 and workers > 1:
                chunk_size = max(1, (len(texts) + workers - 1) // workers)
                chunks = [
                    list(texts[start : start + chunk_size])
                    for start in range(0, len(texts), chunk_size)
                ]
                results: list[Optional[int]] = []
                try:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        results = list(executor.map(self._count_context_tokens_once, chunks))
                except Exception:  # noqa: BLE001 - fall back to per-text semantics
                    results = []
                if results and all(value is not None for value in results):
                    return int(sum(int(value) for value in results if value is not None))
            single = self._count_context_tokens_once(texts)
            if single is not None:
                return single
        return sum(self._count_context_tokens(text) for text in texts)

    def _ingest_batches(
        self,
        units: list[tuple[list[str], str, str]],
        batch_add: Callable[[list[dict[str, Any]], str], Any],
        user_id: str,
        ingest_type: str,
        batch_size: int,
        assign: Callable[[list[Any], list[tuple[list[str], str, str]]], None],
    ) -> None:
        for start in range(0, len(units), batch_size):
            chunk = units[start : start + batch_size]
            payload = [
                {
                    "text": text,
                    "session_id": session_id,
                    "type": ingest_type,
                    "user_id": user_id,
                }
                for _msg_ids, session_id, text in chunk
            ]
            memories = batch_add(payload, user_id)
            if not isinstance(memories, list) or len(memories) != len(chunk):
                raise RuntimeError(
                    "Batch ingestion returned unexpected result count: "
                    f"{len(memories) if isinstance(memories, list) else type(memories)}"
                    f" != {len(chunk)}"
                )
            assign(memories, chunk)

    def _ingest(
        self,
        sample: EvalSample,
        user_id: str,
        ingest_type: str,
        *,
        batch_size: int = 1,
        ingest_mode: str = "turn",
    ) -> dict[str, str]:
        """Ingest all messages; return a map of source msg_id -> memory id.

        ``ingest_mode`` is ``"turn"`` (one record per conversation turn, default)
        or ``"session"`` (one record per conversation session, mapping every turn
        in that session to its returned memory id). When ``batch_size > 1`` and
        the adapter exposes HippocampAI's public ``add_memories(memories,
        user_id)`` batch API, records are ingested in deterministic chunks
        through that path. Other adapters keep their single-record contract.
        """
        units: list[tuple[list[str], str, str]] = []
        for session in sample.sessions:
            formatted: list[tuple[str, str]] = []
            for msg in session.messages:
                text = f"{msg.speaker}: {msg.text}" if msg.speaker else msg.text
                if msg.timestamp:
                    text = f"[{msg.timestamp}] {text}"
                formatted.append((msg.msg_id, text))
            if ingest_mode == "turn":
                for msg_id, text in formatted:
                    units.append(([msg_id], session.session_id, text))
            elif ingest_mode == "session":
                if formatted:
                    combined = "\n".join(text for _msg_id, text in formatted)
                    units.append(
                        ([msg_id for msg_id, _text in formatted], session.session_id, combined)
                    )
            else:
                raise ValueError(
                    f"Unknown ingest_mode '{ingest_mode}'. Choose: turn, session."
                )

        texts_for_accounting = [text for _msg_ids, _session_id, text in units]

        def assign(memories: list[Any], chunk: list[tuple[list[str], str, str]]) -> None:
            for (msg_ids, _session_id, _text), memory in zip(chunk, memories, strict=True):
                mem_id = getattr(memory, "id", None)
                if mem_id is None:
                    raise RuntimeError("Evaluation ingestion did not return a memory ID")
                for msg_id in msg_ids:
                    msg_to_mem[msg_id] = str(mem_id)

        msg_to_mem: dict[str, str] = {}
        batch_add = getattr(self.client, "add_memories", None)
        if batch_size > 1 and callable(batch_add):
            # Exact content-token accounting overlaps the ingestion calls; both
            # complete before _ingest returns so timed ingestion includes both.
            with ThreadPoolExecutor(max_workers=1) as count_executor:
                token_future = count_executor.submit(
                    self._count_context_tokens_batch, texts_for_accounting
                )
                try:
                    self._ingest_batches(
                        units, batch_add, user_id, ingest_type, batch_size, assign
                    )
                finally:
                    try:
                        self._last_ingest_text_tokens = int(token_future.result())
                    except Exception:
                        if not token_future.done():
                            token_future.cancel()
                        raise
            return msg_to_mem

        self._last_ingest_text_tokens = self._count_context_tokens_batch(
            texts_for_accounting
        )
        for _msg_ids, session_id, text in units:
            memory = self.client.remember(
                text=text,
                user_id=user_id,
                session_id=session_id,
                type=ingest_type,
            )
            assign([memory], [(_msg_ids, session_id, text)])
        return msg_to_mem

    @staticmethod
    def _returned_span_match(
        source_id: str,
        top_ids: Sequence[str],
        top_texts: Sequence[str],
        source_spans: Optional[Mapping[str, dict[str, Any]]],
    ) -> Optional[dict[str, Any]]:
        """Locate the exact source evidence text in its returned memory excerpt."""
        if source_spans is None:
            return None
        span = source_spans.get(source_id)
        if not span:
            return None
        memory_id = span.get("memory_id")
        needle = span.get("source_text")
        if not memory_id or not isinstance(needle, str) or not needle:
            return None
        for index, (doc_id, text) in enumerate(zip(top_ids, top_texts)):
            if doc_id != memory_id or not isinstance(text, str):
                continue
            start = text.find(needle)
            if start >= 0:
                return {
                    "returned_rank": index + 1,
                    "returned_char_start": start,
                    "returned_char_end": start + len(needle),
                }
        return None

    @staticmethod
    def _score_retrieval(
        *,
        question: EvalQuestion,
        retrieved_ids: list[str],
        msg_to_mem: dict[str, str],
        mem_to_msgs: dict[str, set[str]],
        msg_to_session: dict[str, str],
        sample_session_ids: set[str],
        cutoffs: tuple[int, ...],
        k: int,
        retrieved_texts: Optional[Sequence[str]] = None,
        source_spans: Optional[Mapping[str, dict[str, Any]]] = None,
    ) -> QuestionResult:
        expected_mem_ids = {
            msg_to_mem[evidence_id]
            for evidence_id in question.evidence
            if evidence_id in msg_to_mem
        }
        has_evidence = bool(question.evidence) and all(
            evidence_id in msg_to_mem for evidence_id in question.evidence
        )
        expected_sessions = set(question.evidence_sessions)
        has_session_evidence = (
            bool(expected_sessions)
            and expected_sessions.issubset(sample_session_ids)
            and all(evidence_id in msg_to_mem for evidence_id in question.evidence)
        )
        texts: Sequence[str] = (
            retrieved_texts
            if retrieved_texts is not None and len(retrieved_texts) == len(retrieved_ids)
            else []
        )

        def covered_sources(top_ids: list[str]) -> set[str]:
            sources: set[str] = set()
            for memory_id in top_ids:
                sources.update(mem_to_msgs.get(memory_id, set()))
            return sources

        cutoff_metrics: dict[str, dict[str, float | None]] = {}
        if has_evidence:
            gold_sources = set(question.evidence)
            for cut in cutoffs:
                top_ids = retrieved_ids[:cut]
                top_texts = list(texts[:cut]) if len(texts) >= len(retrieved_ids) else []
                top_sources = covered_sources(top_ids)
                evidence_hits = len(top_sources & gold_sources)
                recall = evidence_hits / len(gold_sources)
                complete = 1.0 if gold_sources.issubset(top_sources) else 0.0
                document_hits = len(set(top_ids) & expected_mem_ids)
                document_recall = (
                    document_hits / len(expected_mem_ids) if expected_mem_ids else None
                )
                precision = precision_at_k(retrieved_ids, expected_mem_ids, cut)
                hit = 1.0 if evidence_hits > 0 else 0.0
                ndcg = ndcg_at_k(retrieved_ids, expected_mem_ids, cut)
                ap = average_precision_at_k(retrieved_ids, expected_mem_ids, cut)
                mrr = reciprocal_rank(top_ids, expected_mem_ids)
                returned_recall: Optional[float] = None
                complete_returned: Optional[float] = None
                if source_spans is not None:
                    returned_hits = sum(
                        1
                        for source_id in gold_sources
                        if EvalHarness._returned_span_match(
                            source_id, top_ids, top_texts, source_spans
                        )
                        is not None
                    )
                    returned_recall = returned_hits / len(gold_sources)
                    complete_returned = (
                        1.0 if returned_hits == len(gold_sources) else 0.0
                    )
                session_recall: Optional[float] = None
                complete_session: Optional[float] = None
                if has_session_evidence:
                    retrieved_sessions = {
                        msg_to_session[source_id]
                        for memory_id in top_ids
                        for source_id in mem_to_msgs.get(memory_id, set())
                        if source_id in msg_to_session
                    }
                    session_hits = len(retrieved_sessions & expected_sessions)
                    session_recall = session_hits / len(expected_sessions)
                    complete_session = (
                        1.0 if expected_sessions.issubset(retrieved_sessions) else 0.0
                    )
                cutoff_metrics[str(cut)] = {
                    "recall": recall,
                    "turn_recall": recall,
                    "document_recall": document_recall,
                    "returned_evidence_recall": returned_recall,
                    "complete_returned_evidence": complete_returned,
                    "precision": precision,
                    "hit": hit,
                    "ndcg": ndcg,
                    "map": ap,
                    "mrr": mrr,
                    "complete_evidence": complete,
                    "session_recall": session_recall,
                    "complete_session": complete_session,
                }
        else:
            for cut in cutoffs:
                cutoff_metrics[str(cut)] = {
                    "recall": None,
                    "turn_recall": None,
                    "document_recall": None,
                    "returned_evidence_recall": None,
                    "complete_returned_evidence": None,
                    "precision": None,
                    "hit": None,
                    "ndcg": None,
                    "map": None,
                    "mrr": None,
                    "complete_evidence": None,
                    "session_recall": None,
                    "complete_session": None,
                }

        evidence_spans: list[dict[str, Any]] = []
        if source_spans is not None:
            top_k_ids = retrieved_ids[:k]
            top_k_texts = list(texts[:k]) if len(texts) >= len(retrieved_ids) else []
            for source_id in question.evidence:
                span = dict(source_spans.get(source_id, {"source_id": source_id}))
                memory_id = span.get("memory_id")
                rank = (
                    top_k_ids.index(memory_id) + 1
                    if memory_id is not None and memory_id in top_k_ids
                    else None
                )
                match = (
                    EvalHarness._returned_span_match(
                        source_id, top_k_ids, top_k_texts, source_spans
                    )
                    if top_k_texts
                    else None
                )
                span.update(
                    {
                        "retrieved_rank": rank,
                        "in_retrieved_document": bool(rank is not None),
                        "in_returned_excerpt": bool(match is not None),
                        "returned_rank": match.get("returned_rank") if match else None,
                        "returned_char_start": (
                            match.get("returned_char_start") if match else None
                        ),
                        "returned_char_end": match.get("returned_char_end") if match else None,
                    }
                )
                evidence_spans.append(span)

        at_k = cutoff_metrics.get(str(k), {})
        values = [v for v in at_k.values() if v is not None]
        return QuestionResult(
            question_id=question.question_id,
            category=question.category,
            recall_at_k=at_k.get("recall"),
            precision_at_k=at_k.get("precision"),
            mrr=at_k.get("mrr") if values else None,
            ndcg_at_k=at_k.get("ndcg"),
            has_evidence=has_evidence,
            cutoff_metrics=cutoff_metrics,
            complete_evidence_coverage_at_k=(
                bool(at_k.get("complete_evidence")) if at_k.get("complete_evidence") is not None else None
            ),
            session_recall_at_k=at_k.get("session_recall"),
            complete_session_coverage_at_k=(
                bool(at_k.get("complete_session")) if at_k.get("complete_session") is not None else None
            ),
            document_recall_at_k=at_k.get("document_recall"),
            turn_recall_at_k=at_k.get("turn_recall"),
            returned_evidence_recall_at_k=at_k.get("returned_evidence_recall"),
            complete_returned_evidence_coverage_at_k=(
                bool(at_k.get("complete_returned_evidence"))
                if at_k.get("complete_returned_evidence") is not None
                else None
            ),
            evidence_spans=evidence_spans,
            evidence_count=len(question.evidence),
            evidence_session_count=len(question.evidence_sessions),
            retrieved_ids=retrieved_ids,
            abstention=question.abstention,
        )

    def _token_budget_coverage(
        self,
        *,
        question: EvalQuestion,
        retrieved_ids: Sequence[str],
        retrieved_texts: Sequence[str],
        msg_to_mem: dict[str, str],
        mem_to_msgs: dict[str, set[str]],
        msg_to_session: dict[str, str],
        sample_session_ids: set[str],
        source_spans: Mapping[str, dict[str, Any]],
        budgets: Sequence[int],
    ) -> dict[str, dict[str, Any]]:
        """Measure evidence coverage when answer context is hard-capped by tokens.

        Every document selected under a budget is scored together (the previous
        implementation scored only cutoff=1 even when multiple documents fit).
        Token usage is validated against the exact serialized answer-context
        string (``"\n".join("- <text>")``) so separator boundary tokens cannot
        push a supposedly in-budget context over the hard limit.
        """
        if not budgets:
            return {}
        lines = [f"- {text}" for text in retrieved_texts]
        line_tokens = [self._count_context_tokens(line) for line in lines]
        pairs = list(zip(retrieved_ids, retrieved_texts, line_tokens))
        output: dict[str, dict[str, Any]] = {}
        for raw_budget in budgets:
            budget = max(0, int(raw_budget))
            selected_ids: list[str] = []
            selected_texts: list[str] = []
            used = 0
            for doc_id, text, tokens in pairs:
                if used + tokens > budget:
                    continue
                selected_ids.append(str(doc_id))
                selected_texts.append(str(text))
                used += tokens

            # Validate against the actual serialized context (tokenization is
            # not strictly additive across the newline separators). Trim from
            # the tail until the hard budget is truly satisfied.
            serialized_context = "\n".join(f"- {text}" for text in selected_texts)
            exact_used = (
                self._count_context_tokens(serialized_context)
                if serialized_context
                else 0
            )
            while selected_ids and exact_used > budget:
                selected_ids.pop()
                selected_texts.pop()
                serialized_context = "\n".join(
                    f"- {text}" for text in selected_texts
                )
                exact_used = (
                    self._count_context_tokens(serialized_context)
                    if serialized_context
                    else 0
                )
            used = exact_used

            selected_count = len(selected_ids)
            score_cutoff = max(1, selected_count)
            scored = self._score_retrieval(
                question=question,
                retrieved_ids=selected_ids,
                retrieved_texts=selected_texts,
                msg_to_mem=msg_to_mem,
                mem_to_msgs=mem_to_msgs,
                msg_to_session=msg_to_session,
                sample_session_ids=sample_session_ids,
                cutoffs=(score_cutoff,),
                k=score_cutoff,
                source_spans=source_spans,
            )
            raw_entry = scored.cutoff_metrics.get(str(score_cutoff), {})
            entry: dict[str, Any] = {
                key: raw_entry.get(key)
                for key in (
                    "document_recall",
                    "turn_recall",
                    "recall",
                    "returned_evidence_recall",
                    "complete_evidence",
                    "complete_returned_evidence",
                    "session_recall",
                    "complete_session",
                    "precision",
                    "hit",
                    "ndcg",
                    "mrr",
                )
            }
            entry.update(
                {
                    "token_budget": budget,
                    "context_tokens_used": used,
                    "context_tokens_within_budget": used <= budget,
                    "results_included": selected_count,
                    "selected_results_cutoff": selected_count,
                    "serialized_context_tokens": exact_used,
                    "tokenizer": self._context_counter_method,
                }
            )
            output[str(budget)] = entry
        return output

    def _grade_question(
        self,
        dataset_name: str,
        question: EvalQuestion,
        context: str,
    ) -> tuple[Optional[str], Optional[bool], Optional[float], Optional[str]]:
        """Return predicted text, binary correctness, continuous score, error."""
        if self.judge is None:
            return None, None, None, None
        try:
            if dataset_name == "longmemeval" and hasattr(
                self.judge, "answer_and_grade_longmemeval"
            ):
                predicted, correct = self.judge.answer_and_grade_longmemeval(
                    question.category,
                    question.question,
                    question.answer,
                    context,
                    abstention=question.abstention,
                    question_date=question.question_date,
                )
                score = (1.0 if correct else 0.0) if correct is not None else None
                return str(predicted or ""), correct, score, None
            if dataset_name == "locomo" and hasattr(self.judge, "answer_and_score_locomo"):
                predicted, score = self.judge.answer_and_score_locomo(
                    question.question,
                    question.answer,
                    context,
                    category=question.category,
                )
                return str(predicted or ""), None, score, None
            predicted, correct = self.judge.answer_and_grade(
                question.question, question.answer, context
            )
            score = (1.0 if correct else 0.0) if correct is not None else None
            return str(predicted or ""), correct, score, None
        except Exception as exc:  # noqa: BLE001 - recorded as failure, not zero score
            return None, None, None, f"{type(exc).__name__}: {exc}"

    def run(self, dataset: EvalDataset, config: EvalConfig) -> EvalReport:
        start = time.perf_counter()
        resource_start = resource.getrusage(resource.RUSAGE_SELF)
        ingestion_content_tokens = 0
        retrieval_context_tokens_total = 0
        qa_answer_tokens_total = 0
        self._answer_tokenizer_model = getattr(config, "answer_tokenizer_model", None)
        self._tokenizer_resolved = False
        self._tokenizer = None
        self._context_counter_method = "chars_div_4_estimate"
        self._tokenizer_model = None
        self._resolve_tokenizer()
        results: list[QuestionResult] = []
        failures: list[dict[str, Any]] = []
        num_samples = 0
        num_questions_planned = 0
        ingest_duration = 0.0
        records_ingested = 0
        ingest_failures = 0
        source_messages_total = 0
        unique_memory_ids = 0
        cuts = tuple(sorted(set(config.cutoffs) | {config.k}))
        retrieval_k = max(cuts)

        for sample in dataset.load():
            if config.max_samples is not None and num_samples >= config.max_samples:
                break
            num_samples += 1
            selected_questions = sample.questions
            if config.max_questions_per_sample is not None:
                selected_questions = selected_questions[: config.max_questions_per_sample]
            num_questions_planned += len(selected_questions)

            user_id = f"eval_{dataset.name}_{uuid.uuid4().hex}"
            ingest_start = time.perf_counter()
            try:
                msg_to_mem = self._ingest(
                    sample,
                    user_id,
                    config.ingest_type,
                    batch_size=max(1, int(getattr(config, "ingest_batch_size", 1))),
                    ingest_mode=str(getattr(config, "ingest_mode", "turn")),
                )
            except Exception as exc:  # noqa: BLE001 - failure accounting
                ingest_duration += time.perf_counter() - ingest_start
                ingest_failures += 1
                failures.append(
                    {
                        "stage": "ingest",
                        "sample_id": sample.sample_id,
                        "question_id": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            ingest_duration += time.perf_counter() - ingest_start
            ingestion_content_tokens += int(
                getattr(self, "_last_ingest_text_tokens", 0) or 0
            )
            source_messages = sum(len(session.messages) for session in sample.sessions)
            source_messages_total += source_messages
            records_ingested += (
                len(sample.sessions)
                if str(getattr(config, "ingest_mode", "turn")) == "session"
                else source_messages
            )
            unique_memory_ids += len(set(msg_to_mem.values()))

            mem_to_msgs: dict[str, set[str]] = defaultdict(set)
            for source_msg_id, memory_id in msg_to_mem.items():
                mem_to_msgs[memory_id].add(source_msg_id)
            msg_to_session = {
                msg.msg_id: session.session_id
                for session in sample.sessions
                for msg in session.messages
            }
            session_ids = {session.session_id for session in sample.sessions}
            source_spans = self._source_spans(
                sample,
                msg_to_mem,
                str(getattr(config, "ingest_mode", "turn")),
            )

            for q in selected_questions:
                def _retrieve(q: EvalQuestion = q) -> Any:
                    return self.client.recall(
                        query=q.question, user_id=user_id, k=retrieval_k
                    )

                retrieved, latency_ms, retrieval_error = _call_with_timeout(
                    _retrieve,
                    config.query_timeout_sec,
                )
                if retrieval_error is not None:
                    failures.append(
                        {
                            "stage": "retrieve",
                            "sample_id": sample.sample_id,
                            "question_id": q.question_id,
                            "error": retrieval_error,
                        }
                    )
                    results.append(
                        QuestionResult(
                            question_id=q.question_id,
                            category=q.category,
                            recall_at_k=None,
                            precision_at_k=None,
                            mrr=None,
                            ndcg_at_k=None,
                            has_evidence=False,
                            retrieval_failed=True,
                            error=retrieval_error,
                            abstention=q.abstention,
                            latency_ms=latency_ms,
                        )
                    )
                    continue

                retrieved_ids = [str(r.memory.id) for r in retrieved]
                retrieved_texts = [str(r.memory.text) for r in retrieved]
                first_breakdown = (
                    getattr(retrieved[0], "breakdown", None) if retrieved else None
                )
                if not isinstance(first_breakdown, dict):
                    first_breakdown = {}
                qr = self._score_retrieval(
                    question=q,
                    retrieved_ids=retrieved_ids,
                    retrieved_texts=retrieved_texts,
                    msg_to_mem=msg_to_mem,
                    mem_to_msgs=mem_to_msgs,
                    msg_to_session=msg_to_session,
                    sample_session_ids=session_ids,
                    cutoffs=cuts,
                    k=config.k,
                    source_spans=source_spans,
                )
                qr.token_budget_coverage = self._token_budget_coverage(
                    question=q,
                    retrieved_ids=retrieved_ids,
                    retrieved_texts=retrieved_texts,
                    msg_to_mem=msg_to_mem,
                    mem_to_msgs=mem_to_msgs,
                    msg_to_session=msg_to_session,
                    sample_session_ids=session_ids,
                    source_spans=source_spans,
                    budgets=tuple(getattr(config, "token_budgets", ()) or ()),
                )
                qr.latency_ms = latency_ms
                profile = first_breakdown.get("profile")
                qr.retrieval_profile = str(profile) if profile is not None else None
                skipped = first_breakdown.get("rerank_skipped")
                qr.rerank_skipped = str(skipped) if skipped is not None else None
                pairs = first_breakdown.get("rerank_pairs")
                qr.rerank_pairs = int(pairs) if isinstance(pairs, (int, float)) else None
                calls = first_breakdown.get("rerank_calls")
                qr.rerank_calls = int(calls) if isinstance(calls, (int, float)) else None
                # Answer context and token accounting use the configured top-k;
                # larger cutoffs may retrieve extra candidates only for Recall@K
                # scoring, not for answer/context budgeting.
                context_texts = retrieved_texts[: config.k]
                context = "\n".join(f"- {text}" for text in context_texts)
                qr.context_tokens = self._count_context_tokens(context) if context else 0
                retrieval_context_tokens_total += int(qr.context_tokens or 0)

                if config.do_qa and self.judge is not None:
                    predicted, correct, score, error = self._grade_question(
                        dataset.name, q, context
                    )
                    qr.predicted = predicted
                    qr.qa_correct = correct
                    qr.qa_score = score
                    if isinstance(predicted, str) and predicted:
                        qa_answer_tokens_total += self._count_context_tokens(predicted)
                    if error is not None:
                        qr.error = error
                        failures.append(
                            {
                                "stage": "qa",
                                "sample_id": sample.sample_id,
                                "question_id": q.question_id,
                                "error": error,
                            }
                        )
                results.append(qr)

        duration = time.perf_counter() - start
        provenance = collect_provenance(
            dataset=dataset,
            config=config,
            engine=self.client,
            seed=config.seed,
            timeout_policy=(
                f"per-query timeout {config.query_timeout_sec}s"
                if config.query_timeout_sec is not None
                else "no per-query timeout configured; client defaults apply"
            ),
            engine_name=self.engine_name,
            sample_size=num_samples,
            failed_query_count=len([f for f in failures if f.get("stage") != "ingest"]),
            failed_sample_count=ingest_failures,
        )
        apply_ranking_protocol(
            provenance,
            requested_k=retrieval_k,
            cutoffs=cuts,
            configured_k=config.k,
        )
        answer_model = getattr(config, "answer_model", None)
        if not answer_model:
            identity = _judge_model_identity(self.judge)
            if identity is not None:
                answer_model = identity.get("model") or identity.get("provider")
                provenance["answer_model_details"] = identity
        if answer_model:
            provenance["answer_model"] = str(answer_model)
            models = provenance.get("models")
            if isinstance(models, dict):
                models["answer_model"] = str(answer_model)
        provenance["context_token_counting"] = self._context_counter_method
        provenance["context_tokenizer"] = {
            "method": self._context_counter_method,
            "model": self._tokenizer_model,
            "estimated": self._context_counter_method == "chars_div_4_estimate",
        }
        provenance["timeout_executor"] = timeout_executor_stats()
        batch_size = max(1, int(getattr(config, "ingest_batch_size", 1)))
        uses_batch = batch_size > 1 and callable(getattr(self.client, "add_memories", None))
        ingestion = {
            "records_ingested": records_ingested,
            "source_messages_processed": source_messages_total,
            "unique_memory_ids": unique_memory_ids,
            "duration_sec": ingest_duration,
            "records_per_sec": (records_ingested / ingest_duration) if ingest_duration > 0 else 0.0,
            "failed_samples": ingest_failures,
            "mode": "batch_add_memories" if uses_batch else "single_remember",
            "batch_size": batch_size if uses_batch else 1,
            "ingest_mode": str(getattr(config, "ingest_mode", "turn")),
            "searchable_records_per_sec": (records_ingested / ingest_duration)
            if ingest_duration > 0
            else 0.0,
        }
        token_budget_keys = [
            str(max(0, int(budget)))
            for budget in (getattr(config, "token_budgets", ()) or ())
        ]
        by_token_budget: dict[str, dict[str, Any]] = {}
        for budget_key in dict.fromkeys(token_budget_keys):
            entries = [
                r.token_budget_coverage[budget_key]
                for r in results
                if budget_key in r.token_budget_coverage
            ]
            if not entries:
                continue
            by_token_budget[budget_key] = {
                "budget": int(budget_key),
                "scored_questions": float(len(entries)),
                "mean_context_tokens_used": _metric(
                    [float(e.get("context_tokens_used") or 0.0) for e in entries]
                ),
                "mean_results_included": _metric(
                    [float(e.get("results_included") or 0.0) for e in entries]
                ),
                "document_recall": _metric(
                    [
                        float(e["document_recall"])
                        for e in entries
                        if e.get("document_recall") is not None
                    ]
                ),
                "turn_recall": _metric(
                    [
                        float(e["turn_recall"])
                        for e in entries
                        if e.get("turn_recall") is not None
                    ]
                ),
                "returned_evidence_recall": _metric(
                    [
                        float(e["returned_evidence_recall"])
                        for e in entries
                        if e.get("returned_evidence_recall") is not None
                    ]
                ),
                "complete_evidence_coverage": _metric(
                    [
                        float(e["complete_evidence"])
                        for e in entries
                        if e.get("complete_evidence") is not None
                    ]
                ),
                "complete_returned_evidence_coverage": _metric(
                    [
                        float(e["complete_returned_evidence"])
                        for e in entries
                        if e.get("complete_returned_evidence") is not None
                    ]
                ),
                "session_recall": _metric(
                    [
                        float(e["session_recall"])
                        for e in entries
                        if e.get("session_recall") is not None
                    ]
                ),
                "complete_session_coverage": _metric(
                    [
                        float(e["complete_session"])
                        for e in entries
                        if e.get("complete_session") is not None
                    ]
                ),
            }
        return self._build_report(
            dataset.name,
            config,
            num_samples,
            results,
            duration,
            provenance=provenance,
            failures=failures,
            ingestion=ingestion,
            by_token_budget=by_token_budget,
            num_questions_planned=num_questions_planned,
            resources=resource_usage_snapshot(resource_start, duration),
            costs=build_cost_summary(
                ingestion_content_tokens=ingestion_content_tokens,
                retrieval_context_tokens_total=retrieval_context_tokens_total,
                qa_answer_tokens_total=qa_answer_tokens_total,
                tokenizer_method=self._context_counter_method,
            ),
        )

    @staticmethod
    def _build_report(
        dataset_name: str,
        config: EvalConfig,
        num_samples: int,
        results: list[QuestionResult],
        duration: float,
        *,
        provenance: Optional[dict[str, Any]] = None,
        failures: Optional[list[dict[str, Any]]] = None,
        ingestion: Optional[dict[str, Any]] = None,
        by_token_budget: Optional[dict[str, dict[str, Any]]] = None,
        num_questions_planned: Optional[int] = None,
        resources: Optional[dict[str, Any]] = None,
        costs: Optional[dict[str, Any]] = None,
    ) -> EvalReport:
        cuts = sorted(set(getattr(config, "cutoffs", (1, 5, 10, 20))) | {config.k})
        ranking_protocol = "shared_depth"
        ranking_details: dict[str, Any] = {}
        if provenance is not None:
            raw_details = provenance.get("ranking_protocol_details")
            if isinstance(raw_details, dict):
                ranking_details = raw_details
            ranking_protocol = str(
                provenance.get("ranking_protocol")
                or ranking_details.get("protocol")
                or ranking_protocol
            )
            if not provenance.get("ranking_protocol"):
                apply_ranking_protocol(
                    provenance,
                    requested_k=max(cuts),
                    cutoffs=cuts,
                    configured_k=config.k,
                    protocol=ranking_protocol,
                )
                ranking_details = provenance.get("ranking_protocol_details") or {}
        requested_k_value = ranking_details.get("requested_k")
        if requested_k_value is None and isinstance(provenance, dict):
            requested_k_value = provenance.get("requested_k")
        ranking_requested_k = (
            int(requested_k_value) if requested_k_value is not None else max(cuts)
        )
        qa_scored_items = [
            r for r in results if r.qa_score is not None or r.qa_correct is not None
        ]

        def cutoff_values(items: list[QuestionResult], cut: int, key: str) -> list[float]:
            values: list[float] = []
            for item in items:
                entry = item.cutoff_metrics.get(str(cut)) if item.cutoff_metrics else None
                raw = entry.get(key) if entry is not None else None
                if raw is None:
                    continue
                values.append(float(raw))
            return values

        def cutoff_metric(items: list[QuestionResult], cut: int, key: str) -> float | None:
            return _metric(cutoff_values(items, cut, key))

        def group_overall(items: list[QuestionResult]) -> dict[str, Any]:
            ev_items = [r for r in items if r.has_evidence and not r.retrieval_failed]
            qa_items = [r for r in items if r.qa_correct is not None]
            qa_abst = [r for r in qa_items if r.abstention]
            qa_ans = [r for r in qa_items if not r.abstention]
            scores = [float(r.qa_score) for r in items if r.qa_score is not None]
            lat = [
                float(r.latency_ms)
                for r in items
                if r.latency_ms is not None and not r.retrieval_failed
            ]
            latency_sum = latency_summary(lat)
            session_scored = sum(
                1
                for r in ev_items
                if r.cutoff_metrics
                and r.cutoff_metrics.get(str(config.k), {}).get("session_recall") is not None
            )
            group: dict[str, Any] = {
                "recall_at_k": _metric(
                    [
                        float(r.recall_at_k)
                        for r in ev_items
                        if r.recall_at_k is not None
                    ]
                ),
                "precision_at_k": _metric(
                    [
                        float(r.precision_at_k)
                        for r in ev_items
                        if r.precision_at_k is not None
                    ]
                ),
                "mrr": _metric(
                    [
                        float(r.mrr)
                        for r in ev_items
                        if r.mrr is not None
                    ]
                ),
                "ndcg_at_k": _metric(
                    [float(r.ndcg_at_k) for r in ev_items if r.ndcg_at_k is not None]
                ),
                "complete_evidence_coverage_at_k": _mean_bool(
                    [
                        r.complete_evidence_coverage_at_k
                        for r in ev_items
                        if r.complete_evidence_coverage_at_k is not None
                    ]
                ),
                "session_recall_at_k": _metric(
                    [
                        float(r.session_recall_at_k)
                        for r in ev_items
                        if r.session_recall_at_k is not None
                    ]
                ),
                "complete_session_coverage_at_k": _mean_bool(
                    [
                        r.complete_session_coverage_at_k
                        for r in ev_items
                        if r.complete_session_coverage_at_k is not None
                    ]
                ),
                "document_recall_at_k": _metric(
                    [
                        float(r.document_recall_at_k)
                        for r in ev_items
                        if r.document_recall_at_k is not None
                    ]
                ),
                "turn_recall_at_k": _metric(
                    [
                        float(r.turn_recall_at_k)
                        for r in ev_items
                        if r.turn_recall_at_k is not None
                    ]
                ),
                "returned_evidence_recall_at_k": _metric(
                    [
                        float(r.returned_evidence_recall_at_k)
                        for r in ev_items
                        if r.returned_evidence_recall_at_k is not None
                    ]
                ),
                "complete_returned_evidence_coverage_at_k": _mean_bool(
                    [
                        r.complete_returned_evidence_coverage_at_k
                        for r in ev_items
                        if r.complete_returned_evidence_coverage_at_k is not None
                    ]
                ),
                "returned_evidence_scored_questions": float(
                    sum(
                        1
                        for r in ev_items
                        if r.returned_evidence_recall_at_k is not None
                    )
                ),
                "qa_accuracy": _mean_bool([bool(r.qa_correct) for r in qa_items]),
                "qa_answerable_accuracy": _mean_bool(
                    [bool(r.qa_correct) for r in qa_ans]
                ),
                "qa_abstention_accuracy": _mean_bool(
                    [bool(r.qa_correct) for r in qa_abst]
                ),
                "qa_mean_score": _metric(scores),
                "qa_unevaluated_questions": float(len(items) - len(qa_scored_items))
                if config.do_qa
                else 0.0,
                "retrieval_scored_questions": float(len(ev_items)),
                "retrieval_failed_questions": float(
                    sum(1 for r in items if r.retrieval_failed)
                ),
                "session_scored_questions": float(session_scored),
                "total_questions": float(len(items)),
                "mean_context_tokens": _metric(
                    [float(r.context_tokens) for r in items if not r.retrieval_failed]
                ),
                "latency_p50_ms": latency_sum.get("p50"),
                "latency_p95_ms": latency_sum.get("p95"),
                "latency_p99_ms": latency_sum.get("p99"),
                "latency_mean_ms": latency_sum.get("mean"),
                "latency_count": float(latency_sum.get("count") or 0),
                "mean_rerank_pairs": _metric(
                    [float(r.rerank_pairs) for r in items if r.rerank_pairs is not None]
                ),
                "mean_rerank_calls": _metric(
                    [float(r.rerank_calls) for r in items if r.rerank_calls is not None]
                ),
                "rerank_skipped_questions": float(
                    sum(
                        1
                        for r in items
                        if r.rerank_skipped is not None
                        and r.rerank_skipped != "disabled"
                    )
                ),
            }
            for cut in cuts:
                group[f"recall_at_{cut}"] = cutoff_metric(ev_items, cut, "recall")
                group[f"hit_at_{cut}"] = cutoff_metric(ev_items, cut, "hit")
                group[f"precision_at_{cut}"] = cutoff_metric(ev_items, cut, "precision")
                group[f"ndcg_at_{cut}"] = cutoff_metric(ev_items, cut, "ndcg")
                group[f"map_at_{cut}"] = cutoff_metric(ev_items, cut, "map")
                group[f"complete_evidence_coverage_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "complete_evidence"
                )
                group[f"session_recall_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "session_recall"
                )
                group[f"complete_session_coverage_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "complete_session"
                )
                group[f"document_recall_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "document_recall"
                )
                group[f"turn_recall_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "turn_recall"
                )
                group[f"returned_evidence_recall_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "returned_evidence_recall"
                )
                group[f"complete_returned_evidence_coverage_at_{cut}"] = cutoff_metric(
                    ev_items, cut, "complete_returned_evidence"
                )
            return group

        overall = group_overall(results)
        overall["qa_unevaluated_questions"] = (
            float(len(results) - len(qa_scored_items)) if config.do_qa else 0.0
        )
        overall["metric_scored_questions"] = overall["retrieval_scored_questions"]

        buckets: dict[str, list[QuestionResult]] = defaultdict(list)
        for result in results:
            buckets[result.category].append(result)
        by_category: dict[str, dict[str, Any]] = {}
        for category, items in buckets.items():
            group = group_overall(items)
            group["count"] = float(len(items))
            group["qa_scored_questions"] = float(
                sum(
                    1
                    for r in items
                    if r.qa_score is not None or r.qa_correct is not None
                )
            )
            by_category[category] = group

        category_accuracies = [
            float(values["qa_accuracy"])
            for values in by_category.values()
            if values.get("qa_accuracy") is not None
        ]
        overall["qa_task_averaged_accuracy"] = (
            aggregate(category_accuracies) if category_accuracies else None
        )
        category_scores = [
            float(values["qa_mean_score"])
            for values in by_category.values()
            if values.get("qa_mean_score") is not None
        ]
        overall["qa_task_averaged_score"] = (
            aggregate(category_scores) if category_scores else None
        )
        overall["failed_samples"] = float(
            sum(1 for f in (failures or []) if f.get("stage") == "ingest")
        )
        overall["failed_queries"] = float(
            sum(1 for f in (failures or []) if f.get("stage") != "ingest")
        )

        # Bootstrap intervals for the headline metrics (overall and per category).
        ci_keys: list[str] = []
        for cut in cuts:
            ci_keys.extend(
                [
                    f"recall_at_{cut}",
                    f"complete_evidence_coverage_at_{cut}",
                    f"session_recall_at_{cut}",
                    f"complete_session_coverage_at_{cut}",
                    f"document_recall_at_{cut}",
                    f"turn_recall_at_{cut}",
                    f"returned_evidence_recall_at_{cut}",
                    f"complete_returned_evidence_coverage_at_{cut}",
                ]
            )
        ci_keys.extend(["mrr", "ndcg_at_k", "qa_accuracy", "qa_abstention_accuracy", "qa_mean_score"])

        def metric_series(items: list[QuestionResult], key: str) -> list[float]:
            ev_items = [r for r in items if r.has_evidence and not r.retrieval_failed]
            if key == "mrr":
                return [
                    float(r.mrr)
                    for r in ev_items
                    if r.mrr is not None
                ]
            if key == "qa_accuracy":
                return [
                    1.0 if r.qa_correct else 0.0
                    for r in items
                    if r.qa_correct is not None
                ]
            if key == "qa_abstention_accuracy":
                return [
                    1.0 if r.qa_correct else 0.0
                    for r in items
                    if r.qa_correct is not None and r.abstention
                ]
            if key == "qa_mean_score":
                return [float(r.qa_score) for r in items if r.qa_score is not None]
            if key.startswith("recall_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "recall")
            if key.startswith("complete_evidence_coverage_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "complete_evidence")
            if key.startswith("session_recall_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "session_recall")
            if key.startswith("complete_session_coverage_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "complete_session")
            if key.startswith("document_recall_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "document_recall")
            if key.startswith("turn_recall_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "turn_recall")
            if key.startswith("returned_evidence_recall_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "returned_evidence_recall")
            if key.startswith("complete_returned_evidence_coverage_at_"):
                cut = int(key.rsplit("_", 1)[1])
                return cutoff_values(ev_items, cut, "complete_returned_evidence")
            if key == "ndcg_at_k":
                return cutoff_values(ev_items, config.k, "ndcg")
            return []

        def compute_cis(items: list[QuestionResult], metric_values: dict[str, Any]) -> dict[str, Any]:
            output: dict[str, Any] = {}
            samples = max(1, int(getattr(config, "stats_samples", 1000)))
            confidence = float(getattr(config, "confidence", 0.95))
            seed = int(getattr(config, "seed", 0))
            for key in ci_keys:
                if metric_values.get(key) is None:
                    continue
                series = metric_series(items, key)
                if not series:
                    continue
                ci = bootstrap_ci(
                    series,
                    samples=samples,
                    confidence=confidence,
                    seed=seed,
                )
                output[key] = {**ci, "n": len(series)}
            latencies_all = [
                float(r.latency_ms)
                for r in items
                if r.latency_ms is not None and not r.retrieval_failed
            ]
            if latencies_all:
                for label, frac in (
                    ("latency_p50_ms", 0.50),
                    ("latency_p95_ms", 0.95),
                    ("latency_p99_ms", 0.99),
                ):
                    def _percentile_stat(values: Sequence[float], fraction: float = frac) -> float:
                        return percentile(values, fraction)

                    output[label] = {
                        **bootstrap_ci(
                            latencies_all,
                            samples=samples,
                            confidence=confidence,
                            seed=seed,
                            statistic=_percentile_stat,
                        ),
                        "n": len(latencies_all),
                    }
            return output

        confidence_intervals = {
            "overall": compute_cis(results, overall),
            "by_category": {
                category: compute_cis(items, by_category[category])
                for category, items in buckets.items()
            },
        }

        resolved_evaluation_class = ""
        if isinstance(provenance, dict):
            raw_class = provenance.get("evaluation_class")
            if isinstance(raw_class, str):
                resolved_evaluation_class = raw_class
        if not resolved_evaluation_class:
            raw_config_class = getattr(config, "evaluation_class", None)
            if isinstance(raw_config_class, str):
                resolved_evaluation_class = raw_config_class
        return EvalReport(
            dataset=dataset_name,
            k=config.k,
            num_samples=num_samples,
            num_questions=len(results),
            overall=overall,
            by_category=by_category,
            qa_evaluated=len(qa_scored_items),
            duration_sec=duration,
            results=results,
            provenance=provenance or {},
            confidence_intervals=confidence_intervals,
            failures=list(failures or []),
            ingestion=ingestion or {},
            by_token_budget=by_token_budget or {},
            cuts=cuts,
            num_questions_planned=(
                num_questions_planned if num_questions_planned is not None else len(results)
            ),
            ranking_protocol=ranking_protocol,
            ranking_requested_k=ranking_requested_k,
            evaluation_class=resolved_evaluation_class,
            resources=resources or {},
            costs=costs or {},
        )


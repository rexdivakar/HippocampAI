"""Quality/regression gates for benchmark EvalReport artifacts.

Gates check provenance/scope/failure accounting plus explicit metric thresholds;
a missing required report fails, a missing optional report is SKIPPED (never
counted as a PASS). No thresholds are relaxed implicitly.

Strict checks are opt-in through gate configuration keys so legacy artifacts
remain auditable while current gates can require exact identity/counts, valid
commit SHAs, complete finite artifacts, failure-accounting consistency, QA
answer-model identity and actual token-budget coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional, TypeGuard

CHARS_DIV_4_ESTIMATE = "chars_div_4_estimate"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_QA_METRIC_KEYS = (
    "qa_accuracy",
    "qa_answerable_accuracy",
    "qa_abstention_accuracy",
    "qa_mean_score",
)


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
    config = (report.get("provenance") or {}).get("config") or {}
    return config if isinstance(config, dict) else {}


def _is_full(report: dict[str, Any]) -> bool:
    config = _report_config(report)
    return (
        config.get("max_samples") is None
        and config.get("max_questions_per_sample") is None
    )


def _finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_count(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _nonfinite_paths(
    value: Any,
    path: str = "report",
    *,
    limit: int = 20,
) -> list[str]:
    found: list[str] = []

    def _walk(item: Any, prefix: str) -> None:
        if len(found) >= limit:
            return
        if isinstance(item, dict):
            for key, child in item.items():
                _walk(child, f"{prefix}.{key}")
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                _walk(child, f"{prefix}[{index}]")
        elif isinstance(item, float) and not math.isfinite(item):
            found.append(f"{prefix}={item!r}")

    _walk(value, path)
    return found


def _json_safe_metric(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _normalize_budgets(value: Any) -> Optional[list[int]]:
    if not isinstance(value, (list, tuple)):
        return None
    budgets: list[int] = []
    for item in value:
        count = _as_count(item)
        if count is None or count <= 0:
            return None
        budgets.append(count)
    return sorted(set(budgets))


def _answer_model_candidates(report: dict[str, Any]) -> list[dict[str, Optional[str]]]:
    provenance = report.get("provenance") or {}
    config = _report_config(report)
    candidates: list[dict[str, Optional[str]]] = []

    def _add_field(value: Any, source: str) -> None:
        if isinstance(value, str) and value.strip():
            candidates.append({"model": value.strip(), "provider": None, "source": source})
        elif isinstance(value, dict):
            model = value.get("model") or value.get("model_name")
            provider = value.get("provider") or value.get("provider_name")
            if isinstance(model, str) and model.strip():
                candidates.append(
                    {
                        "model": model.strip(),
                        "provider": str(provider).strip() if provider else None,
                        "source": source,
                    }
                )
            elif isinstance(provider, str) and provider.strip():
                candidates.append(
                    {"model": None, "provider": provider.strip(), "source": source}
                )

    _add_field(config.get("answer_model"), "config.answer_model")
    _add_field(provenance.get("answer_model"), "provenance.answer_model")
    _add_field(provenance.get("answer_model_details"), "provenance.answer_model_details")
    models = provenance.get("models")
    if isinstance(models, dict):
        for model_key in ("answer_model", "judge_model", "llm_model", "answer", "judge"):
            _add_field(models.get(model_key), f"provenance.models.{model_key}")
    qa_meta = provenance.get("qa")
    if isinstance(qa_meta, dict):
        _add_field(qa_meta, "provenance.qa")
    judge = provenance.get("judge")
    if isinstance(judge, dict):
        _add_field(judge.get("model"), "provenance.judge.model")
    model_candidates: list[dict[str, Optional[str]]] = []
    seen: set[tuple[Optional[str], Optional[str]]] = set()
    for item in candidates:
        dedupe_key = (item.get("provider"), item.get("model"))
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        model_candidates.append(item)
    return model_candidates


def _qa_was_evaluated(report: dict[str, Any]) -> bool:
    qa_evaluated = _as_count(report.get("qa_evaluated"))
    if qa_evaluated is not None and qa_evaluated > 0:
        return True
    overall = report.get("overall") or {}
    if isinstance(overall, dict):
        for key in _QA_METRIC_KEYS:
            if overall.get(key) is not None:
                return True
    return bool(_report_config(report).get("do_qa"))


def _matches_answer_model(
    candidate: dict[str, Optional[str]], expected: str
) -> bool:
    expected_norm = expected.strip()
    model = candidate.get("model")
    provider = candidate.get("provider")
    if model and expected_norm == model:
        return True
    if model and provider and expected_norm in {f"{provider}:{model}", f"{provider}/{model}"}:
        return True
    return False


def _check_provenance_commit(
    provenance: dict[str, Any],
    failures: list[str],
) -> None:
    commit = (provenance.get("git") or {}).get("commit")
    if not commit:
        failures.append("missing provenance git commit")
        return
    if not _COMMIT_SHA_RE.match(str(commit).strip()):
        failures.append(f"invalid provenance git commit SHA '{commit}'")


def _check_artifact_completeness(
    report: dict[str, Any],
    provenance: dict[str, Any],
    failures: list[str],
) -> None:
    required_fields = (
        "dataset",
        "num_samples",
        "num_questions",
        "overall",
        "by_category",
        "provenance",
        "results",
        "failures",
    )
    for field in required_fields:
        if field not in report:
            failures.append(f"artifact missing required field '{field}'")
    results = report.get("results")
    num_questions = _as_count(report.get("num_questions"))
    if not isinstance(results, list):
        failures.append("artifact results missing or not a list")
    else:
        if num_questions is None:
            failures.append("num_questions missing/invalid for result completeness")
        elif len(results) != num_questions:
            failures.append(
                f"results length {len(results)} != num_questions {num_questions} "
                "(missing/extra results)"
            )
        for index, result in enumerate(results):
            if not isinstance(result, dict):
                failures.append(f"result[{index}] is not an object")
                break
            if "question_id" not in result:
                failures.append(f"result[{index}] missing question_id")
                break
    failures_list = report.get("failures")
    if not isinstance(failures_list, list):
        failures.append("artifact failures accounting list missing or not a list")
    else:
        for index, item in enumerate(failures_list):
            if not isinstance(item, dict) or not item.get("stage"):
                failures.append(f"failure[{index}] missing stage")
                break
    if not isinstance(report.get("overall"), dict) or not report.get("overall"):
        failures.append("artifact overall metrics missing or empty")
    if not isinstance(report.get("by_category"), dict):
        failures.append("artifact by_category metrics missing or not an object")
    num_samples = _as_count(report.get("num_samples"))
    sample_size = _as_count(provenance.get("sample_size"))
    if num_samples is None or num_samples < 0:
        failures.append("num_samples missing or invalid")
    elif sample_size is not None and sample_size != num_samples:
        failures.append(
            f"provenance sample_size {sample_size} != num_samples {num_samples}"
        )


def _check_answer_model(
    report: dict[str, Any],
    gate: dict[str, Any],
    failures: list[str],
) -> Optional[dict[str, Optional[str]]]:
    expected = (
        gate.get("answer_model")
        or gate.get("answer_model_identity")
    )
    allowed = gate.get("allowed_answer_models") or gate.get("answer_models")
    requires = bool(
        gate.get("require_answer_model")
        or gate.get("require_answer_model_identity")
        or gate.get("require_qa_answer_model")
    )
    if not requires and expected is None and allowed is None:
        return None
    if not _qa_was_evaluated(report):
        return None
    candidates = _answer_model_candidates(report)
    with_model = [item for item in candidates if item.get("model")]
    if not with_model:
        failures.append(
            "answer model identity missing from provenance/config while QA was evaluated"
        )
        return candidates[0] if candidates else None
    if isinstance(expected, str) and expected.strip():
        if not any(_matches_answer_model(item, expected) for item in with_model):
            failures.append(
                f"answer_model identity does not match required '{expected}'"
            )
    if isinstance(allowed, list) and allowed:
        expected_values = [str(item) for item in allowed]
        if not any(
            _matches_answer_model(candidate, expected_value)
            for candidate in with_model
            for expected_value in expected_values
        ):
            failures.append(
                f"answer_model identity not in allowed models {allowed}"
            )
    return with_model[0]


def _check_token_budgets(
    report: dict[str, Any],
    gate: dict[str, Any],
    config: dict[str, Any],
    provenance: dict[str, Any],
    failures: list[str],
) -> None:
    gate_budgets = gate.get("token_budgets")
    if gate_budgets is None:
        gate_budgets = gate.get("required_token_budgets")
    if gate_budgets is None:
        gate_budgets = gate.get("actual_token_budgets")
    require_budgets = bool(
        gate.get("require_token_budgets")
        or gate.get("require_token_budget_coverage")
        or gate.get("require_actual_token_budgets")
    )
    if not require_budgets and gate_budgets is None:
        return
    config_budgets = _normalize_budgets(config.get("token_budgets"))
    if not config_budgets:
        failures.append("configured token_budgets missing/invalid in provenance config")
        return
    if gate_budgets is not None:
        requested = _normalize_budgets(gate_budgets)
        if not requested:
            failures.append("gate token_budgets configuration invalid")
            return
        missing_config = [budget for budget in requested if budget not in config_budgets]
        if missing_config:
            failures.append(
                f"configured token_budgets {config_budgets} missing required {missing_config}"
            )
        required = requested
    else:
        required = config_budgets
    by_budget = report.get("by_token_budget")
    if not isinstance(by_budget, dict):
        failures.append("by_token_budget coverage missing or not an object")
        return
    for budget in required:
        key = str(budget)
        entry = by_budget.get(key)
        if not isinstance(entry, dict):
            failures.append(f"by_token_budget missing required budget {budget}")
            continue
        entry_paths = _nonfinite_paths(entry, f"by_token_budget.{key}", limit=5)
        if entry_paths:
            failures.extend(f"non-finite token-budget metric {path}" for path in entry_paths)
        entry_budget = _as_count(entry.get("budget"))
        if entry_budget != budget:
            failures.append(
                f"by_token_budget[{key}].budget {entry.get('budget')} != {budget}"
            )
        mean_tokens = entry.get("mean_context_tokens_used")
        if not _finite_number(mean_tokens):
            failures.append(
                f"by_token_budget[{key}].mean_context_tokens_used missing/non-finite"
            )
        elif float(mean_tokens) < 0 or float(mean_tokens) > budget + 1e-9:
            failures.append(
                f"by_token_budget[{key}].mean_context_tokens_used {mean_tokens} "
                f"exceeds budget {budget}"
            )
        scored_questions = entry.get("scored_questions")
        if not _finite_number(scored_questions):
            failures.append(f"by_token_budget[{key}].scored_questions missing/non-finite")
    require_actual_tokenizer = bool(gate.get("require_actual_tokenizer"))
    counting_method = provenance.get("context_token_counting")
    tokenizer_info = provenance.get("context_tokenizer") or {}
    if require_actual_tokenizer:
        if counting_method == "chars_div_4_estimate":
            failures.append(
                "token budgets require actual tokenizer but provenance reports "
                "chars_div_4_estimate"
            )
        if isinstance(tokenizer_info, dict) and tokenizer_info.get("estimated") is True:
            failures.append(
                "provenance context_tokenizer is marked estimated; actual tokenizer required"
            )
    results = report.get("results")
    if isinstance(results, list):
        for index, result in enumerate(results):
            if not isinstance(result, dict) or result.get("retrieval_failed"):
                continue
            coverage = result.get("token_budget_coverage")
            if not isinstance(coverage, dict):
                failures.append(
                    f"result[{index}] missing token_budget_coverage (required budgets {required})"
                )
                break
            for budget in required:
                key = str(budget)
                entry = coverage.get(key)
                if not isinstance(entry, dict):
                    failures.append(
                        f"result[{index}] missing token_budget_coverage[{key}]"
                    )
                    continue
                tokens_used = _as_count(entry.get("context_tokens_used"))
                if tokens_used is None or tokens_used < 0:
                    failures.append(
                        f"result[{index}].token_budget_coverage[{key}] "
                        "context_tokens_used missing/invalid"
                    )
                elif tokens_used > budget:
                    failures.append(
                        f"result[{index}].token_budget_coverage[{key}] used "
                        f"{tokens_used} tokens > budget {budget}"
                    )
                if entry.get("context_tokens_within_budget") is not True:
                    failures.append(
                        f"result[{index}].token_budget_coverage[{key}] "
                        "context_tokens_within_budget is not true"
                    )
                if require_actual_tokenizer:
                    tokenizer = entry.get("tokenizer")
                    if not tokenizer or tokenizer == CHARS_DIV_4_ESTIMATE:
                        failures.append(
                            f"result[{index}].token_budget_coverage[{key}] "
                            f"uses non-actual tokenizer '{tokenizer}'"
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
    if not isinstance(provenance, dict):
        provenance = {}
    overall = report.get("overall") or {}
    if not isinstance(overall, dict):
        overall = {}

    required_dataset = gate.get("dataset")
    if required_dataset is not None:
        actual_dataset = report.get("dataset")
        if actual_dataset != required_dataset:
            failures.append(
                f"dataset '{actual_dataset}' != required '{required_dataset}'"
            )
        dataset_meta = provenance.get("dataset") or {}
        if not isinstance(dataset_meta, dict):
            dataset_meta = {}
        provenance_dataset = dataset_meta.get("name")
        if not provenance_dataset:
            if gate.get("require_dataset_identity") or "dataset" in gate.get(
                "require_provenance", []
            ):
                failures.append("missing provenance dataset name")
        elif provenance_dataset != required_dataset:
            failures.append(
                f"provenance dataset name '{provenance_dataset}' "
                f"!= required '{required_dataset}'"
            )

    strict_complete = bool(
        gate.get("require_complete_artifact")
        or gate.get("require_artifact_completeness")
        or gate.get("require_results")
    )
    if strict_complete:
        _check_artifact_completeness(report, provenance, failures)

    require_provenance_fields = list(gate.get("require_provenance", []))
    if gate.get("require_valid_commit") and "commit" not in require_provenance_fields:
        require_provenance_fields.append("commit")
    if gate.get("require_ranking_protocol") and "ranking_protocol" not in require_provenance_fields:
        require_provenance_fields.append("ranking_protocol")

    for field in require_provenance_fields:
        if field == "commit":
            _check_provenance_commit(provenance, failures)
        elif field == "dataset":
            dataset_meta = provenance.get("dataset")
            if not isinstance(dataset_meta, dict) or not dataset_meta:
                failures.append("missing provenance dataset metadata")
        elif field == "hardware":
            hardware = provenance.get("hardware")
            if not isinstance(hardware, dict) or not hardware:
                failures.append("missing provenance hardware metadata")
        elif field == "config":
            if not config:
                failures.append("missing provenance config")
        elif field == "ranking_protocol":
            if not provenance.get("ranking_protocol"):
                failures.append("missing provenance ranking_protocol label")
        elif not provenance.get(field):
            failures.append(f"missing provenance field '{field}'")

    if gate.get("require_clean_commit"):
        dirty = (provenance.get("git") or {}).get("dirty")
        if dirty is not False:
            failures.append(
                f"provenance git dirty={dirty} but gate requires a clean commit"
            )

    expected_protocol = gate.get("ranking_protocol")
    if isinstance(expected_protocol, str) and expected_protocol:
        actual_protocol = provenance.get("ranking_protocol") or report.get(
            "ranking_protocol"
        )
        if actual_protocol != expected_protocol:
            failures.append(
                f"ranking_protocol '{actual_protocol}' != required '{expected_protocol}'"
            )
    if gate.get("require_ranking_details") or gate.get("require_ranking_protocol"):
        details = provenance.get("ranking_protocol_details")
        if not isinstance(details, dict):
            failures.append("missing provenance ranking_protocol_details")
        else:
            requested_k = _as_count(details.get("requested_k"))
            cutoffs = details.get("cutoffs")
            if requested_k is None or requested_k <= 0:
                failures.append("ranking_protocol_details.requested_k missing/invalid")
            if (
                not isinstance(cutoffs, list)
                or not cutoffs
                or any((_as_count(cut) or 0) <= 0 for cut in cutoffs)
            ):
                failures.append("ranking_protocol_details.cutoffs missing/invalid")
            if details.get("independent_k_requests") is True and (
                provenance.get("ranking_protocol") == "shared_depth"
                or details.get("protocol") == "shared_depth"
            ):
                failures.append(
                    "shared_depth ranking protocol cannot claim independent_k_requests"
                )

    if gate.get("dataset_size_bytes") is not None:
        actual_size = (provenance.get("dataset") or {}).get("size_bytes")
        if _as_count(actual_size) != _as_count(gate.get("dataset_size_bytes")):
            failures.append(
                f"dataset size_bytes {actual_size} != required {gate['dataset_size_bytes']}"
            )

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
    allowed_tracks = gate.get("fairness_tracks")
    if allowed_tracks is not None:
        track = config.get("fairness_track")
        if track not in allowed_tracks:
            failures.append(
                f"fairness_track '{track}' not in allowed tracks {allowed_tracks}"
            )
    if gate.get("engine") is not None:
        engine_name = (provenance.get("engine") or {}).get("name")
        if engine_name != gate["engine"]:
            failures.append(
                f"engine '{engine_name}' != required '{gate['engine']}'"
            )
    if gate.get("ingest_mode") is not None:
        if "ingest_mode" not in config:
            failures.append("provenance config missing ingest_mode")
        else:
            actual_mode = config.get("ingest_mode")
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
        actual_samples = _as_count(report.get("num_samples"))
        minimum = _as_count(gate["min_samples"])
        if actual_samples is None:
            failures.append(
                f"num_samples {report.get('num_samples')} missing/invalid "
                f"(minimum required {gate['min_samples']})"
            )
        elif minimum is not None and actual_samples < minimum:
            failures.append(
                f"num_samples {actual_samples} < required {gate['min_samples']}"
            )
    if gate.get("min_questions") is not None:
        actual_questions = _as_count(report.get("num_questions"))
        minimum = _as_count(gate["min_questions"])
        if actual_questions is None:
            failures.append(
                f"num_questions {report.get('num_questions')} missing/invalid "
                f"(minimum required {gate['min_questions']})"
            )
        elif minimum is not None and actual_questions < minimum:
            failures.append(
                f"num_questions {actual_questions} < required {gate['min_questions']}"
            )
    for gate_key, report_key in (
        ("exact_samples", "num_samples"),
        ("expected_samples", "num_samples"),
        ("exact_questions", "num_questions"),
        ("expected_questions", "num_questions"),
    ):
        if gate.get(gate_key) is not None:
            expected_count = _as_count(gate[gate_key])
            actual_count = _as_count(report.get(report_key))
            if expected_count is None:
                failures.append(f"gate {gate_key} configuration invalid")
            elif actual_count is None:
                failures.append(f"{report_key} missing/invalid for exact count check")
            elif actual_count != expected_count:
                failures.append(
                    f"{report_key} {actual_count} != required exact {expected_count}"
                )
    scope = gate.get("scope")
    if scope == "full":
        if not _is_full(report):
            failures.append(
                "gate requires full dataset run (subset report is not accepted)"
            )
        planned = _as_count(report.get("num_questions_planned"))
        questions = _as_count(report.get("num_questions"))
        if planned is not None and questions is not None and planned != questions:
            failures.append(
                f"full-scope report incomplete: num_questions {questions} "
                f"!= num_questions_planned {planned}"
            )
    elif scope == "subset":
        if _is_full(report):
            failures.append("gate requires subset report but received full dataset run")

    strict_failure_accounting = bool(gate.get("require_failure_accounting"))
    max_failed_samples = gate.get("max_failed_samples")
    if max_failed_samples is not None or strict_failure_accounting:
        raw_failed_samples = overall.get("failed_samples")
        failed_samples = _as_count(raw_failed_samples)
        if failed_samples is None or failed_samples < 0:
            failures.append("failed_samples missing/invalid from report overall")
        elif max_failed_samples is not None and failed_samples > float(max_failed_samples):
            failures.append(
                f"failed_samples {raw_failed_samples} > allowed {max_failed_samples}"
            )
    max_failed_queries = gate.get("max_failed_queries")
    if max_failed_queries is not None or strict_failure_accounting:
        raw_failed_queries = overall.get("failed_queries")
        if raw_failed_queries is None:
            raw_failed_queries = overall.get("retrieval_failed_questions")
        failed_queries = _as_count(raw_failed_queries)
        if failed_queries is None or failed_queries < 0:
            failures.append("failed_queries missing/invalid from report overall")
        elif max_failed_queries is not None and failed_queries > float(max_failed_queries):
            failures.append(
                f"failed_queries {raw_failed_queries} > allowed {max_failed_queries}"
            )
    if (
        strict_failure_accounting
        or max_failed_samples is not None
        or max_failed_queries is not None
    ):
        failures_list = report.get("failures")
        if isinstance(failures_list, list):
            malformed = any(
                not isinstance(item, dict) for item in failures_list
            )
            if malformed:
                failures.append("failures list contains non-object entries")
            else:
                ingest_count = sum(
                    1 for item in failures_list if item.get("stage") == "ingest"
                )
                query_count = len(failures_list) - ingest_count
                recorded_samples = _as_count(overall.get("failed_samples"))
                recorded_queries = _as_count(overall.get("failed_queries"))
                if (
                    recorded_samples is not None
                    and recorded_samples != ingest_count
                ):
                    failures.append(
                        f"failed_samples {recorded_samples} != ingest failures "
                        f"{ingest_count} in failures list"
                    )
                if (
                    recorded_queries is not None
                    and recorded_queries != query_count
                ):
                    failures.append(
                        f"failed_queries {recorded_queries} != non-ingest failures "
                        f"{query_count} in failures list"
                    )
                if strict_failure_accounting:
                    prov_query = _as_count(provenance.get("failed_query_count"))
                    prov_sample = _as_count(provenance.get("failed_sample_count"))
                    if prov_query is None or prov_sample is None:
                        failures.append(
                            "provenance failed_query_count/failed_sample_count missing/invalid"
                        )
                    else:
                        if prov_query != query_count:
                            failures.append(
                                f"provenance failed_query_count {prov_query} != "
                                f"failures list non-ingest count {query_count}"
                            )
                        if prov_sample != ingest_count:
                            failures.append(
                                f"provenance failed_sample_count {prov_sample} != "
                                f"failures list ingest count {ingest_count}"
                            )
        elif (
            strict_failure_accounting
            or max_failed_samples is not None
            or max_failed_queries is not None
        ):
            failures.append("failures list missing for failure-accounting validation")

    metric_results: dict[str, dict[str, Any]] = {}
    require_metrics = gate.get("require_metrics")
    if require_metrics is True and not overall:
        failures.append("report overall metrics missing or empty")
    if isinstance(require_metrics, list):
        for metric_name in require_metrics:
            actual = overall.get(metric_name)
            if actual is None:
                failures.append(f"required metric {metric_name} missing from report")
            elif not _finite_number(actual):
                failures.append(
                    f"required metric {metric_name} is non-finite or non-numeric: "
                    f"{actual!r}"
                )
    for metric, bounds in (gate.get("metrics") or {}).items():
        actual = overall.get(metric)
        passed = actual is not None
        metric_failures: list[str] = []
        if actual is None:
            metric_failures.append(f"{metric} missing from report")
        elif isinstance(actual, bool):
            passed = False
            metric_failures.append(f"{metric} is boolean, expected finite numeric")
        else:
            try:
                value = float(actual)
            except (TypeError, ValueError):
                passed = False
                metric_failures.append(f"{metric} is not numeric: {actual!r}")
            else:
                if not math.isfinite(value):
                    passed = False
                    metric_failures.append(f"{metric} is non-finite: {actual!r}")
                else:
                    min_bound = bounds.get("min")
                    max_bound = bounds.get("max")
                    if min_bound is not None:
                        if not _finite_number(min_bound):
                            failures.append(
                                f"gate metric {metric} min bound is non-finite: {min_bound!r}"
                            )
                        elif value < float(min_bound):
                            passed = False
                            metric_failures.append(
                                f"{metric}={value:.6g} < min {min_bound}"
                            )
                    if max_bound is not None:
                        if not _finite_number(max_bound):
                            failures.append(
                                f"gate metric {metric} max bound is non-finite: {max_bound!r}"
                            )
                        elif value > float(max_bound):
                            passed = False
                            metric_failures.append(
                                f"{metric}={value:.6g} > max {max_bound}"
                            )
        if not passed:
            failures.extend(metric_failures)
        metric_results[metric] = {
            "actual": _json_safe_metric(actual),
            "min": bounds.get("min"),
            "max": bounds.get("max"),
            "passed": passed,
        }

    nonfinite: list[str] = []
    for scope_label, payload in (
        ("overall", overall),
        ("by_category", report.get("by_category") or {}),
        ("by_token_budget", report.get("by_token_budget") or {}),
    ):
        nonfinite.extend(_nonfinite_paths(payload, scope_label, limit=10))
    if (
        gate.get("require_finite_metrics")
        or require_metrics
        or strict_complete
    ):
        nonfinite.extend(_nonfinite_paths(report, "report", limit=20))
    seen_nonfinite: set[str] = set()
    for item in nonfinite:
        if item in seen_nonfinite:
            continue
        seen_nonfinite.add(item)
        failures.append(f"non-finite numeric metric at {item}")

    answer_model_checked = None
    if (
        gate.get("require_answer_model")
        or gate.get("require_answer_model_identity")
        or gate.get("require_qa_answer_model")
        or gate.get("answer_model") is not None
        or gate.get("answer_model_identity") is not None
        or gate.get("allowed_answer_models") is not None
        or gate.get("answer_models") is not None
    ):
        answer_model_checked = _check_answer_model(report, gate, failures)
    _check_token_budgets(report, gate, config, provenance, failures)

    return {
        "gate": gate.get("name"),
        "description": gate.get("description"),
        "status": "PASS" if not failures else "FAIL",
        "passed": not failures,
        "report": path,
        "dataset": report.get("dataset"),
        "engine": (provenance.get("engine") or {}).get("name"),
        "ingest_mode": config.get("ingest_mode"),
        "result_label": config.get("result_label"),
        "fairness_track": config.get("fairness_track"),
        "ranking_protocol": provenance.get("ranking_protocol")
        or report.get("ranking_protocol"),
        "answer_model": (
            answer_model_checked.get("model")
            if isinstance(answer_model_checked, dict)
            else None
        ),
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
        "status": "PASS" if all_pass else "FAIL",
        "results": results,
        "report_count": len(reports),
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.output:
        prefix = Path(args.output)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(rendered + "\n", encoding="utf-8")
        lines = [
            "# Benchmark quality gates",
            "",
            f"- Overall: **{'PASS' if all_pass else 'FAIL'}**",
            "",
        ]
        lines += ["| Gate | Status | Report | Failures |", "| --- | --- | --- | --- |"]
        for item in results:
            failures_text = "; ".join(item.get("failures") or []) or "-"
            lines.append(
                f"| {item.get('gate')} | {item.get('status')} | "
                f"{item.get('report') or '-'} | {failures_text} |"
            )
        prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

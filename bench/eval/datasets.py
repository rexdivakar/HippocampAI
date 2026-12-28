"""Dataset abstractions and loaders for memory-quality evaluation.

A dataset yields :class:`EvalSample` objects. Each sample is one conversation
(mapped to one synthetic user) consisting of multiple sessions of messages, plus
a set of question/answer pairs to probe recall over that history.

Loaders read the *official* on-disk JSON for each benchmark from a local path you
provide (no network access). A small bundled :class:`SyntheticDataset` lets the
harness run offline out of the box.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional


@dataclass
class EvalMessage:
    """A single conversational turn to be ingested as memory."""

    speaker: str
    text: str
    msg_id: str
    timestamp: Optional[str] = None


@dataclass
class EvalSession:
    """An ordered group of messages (a conversation session)."""

    session_id: str
    messages: list[EvalMessage]


@dataclass
class EvalQuestion:
    """A probe over the ingested history.

    ``evidence`` holds the message ids (``EvalMessage.msg_id``) that contain the
    answer, when the benchmark provides them. They drive retrieval metrics; QA
    accuracy via the judge does not require them.
    """

    question_id: str
    question: str
    answer: str
    category: str = "single_hop"
    evidence: list[str] = field(default_factory=list)
    question_date: Optional[str] = None
    abstention: bool = False
    evidence_sessions: list[str] = field(default_factory=list)


@dataclass
class EvalSample:
    """One conversation (one user) plus its questions."""

    sample_id: str
    sessions: list[EvalSession]
    questions: list[EvalQuestion]

    def iter_messages(self) -> Iterator[EvalMessage]:
        for session in self.sessions:
            yield from session.messages


class EvalDataset(ABC):
    """Base class for evaluation datasets."""

    name: str = "dataset"

    @abstractmethod
    def load(self) -> Iterator[EvalSample]:
        """Yield evaluation samples."""


def _read_json(path: str | Path) -> Any:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {p}. Download the official benchmark JSON and "
            f"pass its path via --path."
        )
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _parse_jsonish(value: Any) -> Any:
    """Decode JSON-encoded cell values (as exported by HuggingFace dataset viewers)."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in "[{" and stripped[-1:] in "]}":
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _coerce_list(value: Any) -> list[Any]:
    """Normalize a scalar, list, or JSON-encoded list into a Python list."""
    parsed = _parse_jsonish(value)
    if parsed is None:
        return []
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, tuple):
        return list(parsed)
    return [parsed]


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read dataset rows from JSON, JSONL, or Parquet without network access."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}.")
    suffix = p.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{p}:{line_no} is not a JSON object")
                rows.append(row)
        return rows
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Reading .parquet benchmark exports requires pyarrow. Install "
                "hippocampai[parquet] or pass a .json/.jsonl export instead."
            ) from exc
        return list(pq.read_table(p).to_pylist())
    raw = _read_json(p)
    if isinstance(raw, dict):
        for key in ("data", "rows", "samples"):
            if isinstance(raw.get(key), list):
                rows = []
                for row in raw[key]:
                    if isinstance(row, dict) and isinstance(row.get("row"), dict):
                        # HuggingFace datasets-server `/rows` response wrapper.
                        row = row["row"]
                    if isinstance(row, dict):
                        rows.append(row)
                return rows
        if "context" in raw or "questions" in raw:
            return [raw]
        raise ValueError(f"Dataset file {p} does not contain a list of rows")
    if isinstance(raw, list):
        rows = [row for row in raw if isinstance(row, dict)]
        if len(rows) != len(raw):
            raise ValueError(f"Dataset file {p} contains non-object rows")
        return rows
    raise ValueError(f"Dataset file {p} must contain a JSON list or object")


def _chunk_text(text: str, chunk_chars: int) -> list[str]:
    """Deterministically split a long context into model-ingestible chunks."""
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return []
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if not buffer:
            buffer = paragraph
        elif len(buffer) + 2 + len(paragraph) <= chunk_chars:
            buffer = f"{buffer}\n\n{paragraph}"
        else:
            chunks.extend(_hard_split(buffer, chunk_chars))
            buffer = paragraph
    if buffer:
        chunks.extend(_hard_split(buffer, chunk_chars))
    return chunks


def _hard_split(text: str, chunk_chars: int) -> list[str]:
    """Split one overlong paragraph on whitespace boundaries where possible."""
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > chunk_chars:
        window = remaining[:chunk_chars]
        split_at = window.rfind(" ")
        if split_at < chunk_chars // 2:
            split_at = chunk_chars
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _answer_text(value: Any) -> str:
    """Flatten one or more acceptable gold answers into a judge-readable string."""
    parsed = _parse_jsonish(value)

    def flatten(item: Any) -> list[str]:
        if isinstance(item, (list, tuple)):
            output: list[str] = []
            for child in item:
                output.extend(flatten(child))
            return output
        if item is None:
            return []
        text = str(item).strip()
        return [text] if text else []

    alternatives = list(dict.fromkeys(flatten(parsed)))
    return " OR ".join(alternatives)


# LOCOMO numeric category codes -> human-readable buckets used in reports.
#
# WARNING: the integer->label encoding is NOT stable across LOCOMO releases and
# differs between published evaluation scripts. This default follows the encoding
# used by the widely-cited Mem0 eval. If your file uses a different schema, pass a
# ``category_map`` to ``LocomoDataset`` (or {} to keep the raw integer as a label).
# Per-category report rows are only meaningful if this matches your source file;
# overall metrics are unaffected by the mapping.
_LOCOMO_CATEGORY = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}


class LocomoDataset(EvalDataset):
    """Loader for the LOCOMO benchmark JSON.

    Expected shape (per the public LOCOMO release): a list of items, each with a
    ``conversation`` object holding ``session_1``, ``session_2``, ... arrays of
    ``{"speaker", "text", "dia_id"}`` turns, and a ``qa`` array of
    ``{"question", "answer", "evidence", "category"}``.

    Args:
        path: local JSON path.
        category_map: optional override for the numeric-category encoding. Defaults
            to :data:`_LOCOMO_CATEGORY`; pass ``{}`` to label questions by their raw
            integer code instead of guessing.
    """

    name = "locomo"
    source = "snap-research/locomo (locomo10.json)"
    source_url = "https://github.com/snap-research/locomo"
    license = "CC BY-NC 4.0 (see upstream LICENSE.txt; non-commercial research use)"
    license_url = "https://github.com/snap-research/locomo/blob/main/LICENSE.txt"
    official_protocol = "LoCoMo QA (Maharana et al., ACL 2024) task_eval/evaluation.py"

    def __init__(self, path: str | Path, category_map: Optional[dict[int, str]] = None) -> None:
        self.path = path
        self.category_map = _LOCOMO_CATEGORY if category_map is None else category_map

    def load(self) -> Iterator[EvalSample]:
        raw = _read_json(self.path)
        items = raw if isinstance(raw, list) else raw.get("data", [])
        for idx, item in enumerate(items):
            conv = item.get("conversation", {})
            sessions: list[EvalSession] = []
            for key in sorted(
                (k for k in conv if k.startswith("session_") and isinstance(conv[k], list)),
                key=lambda k: int(k.split("_")[1]) if k.split("_")[1].isdigit() else 0,
            ):
                turns = conv[key]
                messages: list[EvalMessage] = []
                for t_idx, turn in enumerate(turns):
                    if not isinstance(turn, dict):
                        continue
                    text = turn.get("text") or turn.get("clean_text") or ""
                    caption = turn.get("blip_caption")
                    if isinstance(caption, str) and caption.strip():
                        text = f"{text}\nImage caption: {caption}".strip()
                    if not text:
                        continue
                    messages.append(
                        EvalMessage(
                            speaker=turn.get("speaker", "unknown"),
                            text=text,
                            msg_id=str(turn.get("dia_id") or f"{key}:{t_idx}"),
                            timestamp=turn.get("timestamp") or conv.get(f"{key}_date_time"),
                        )
                    )
                if messages:
                    sessions.append(EvalSession(session_id=key, messages=messages))

            msg_to_session = {
                msg.msg_id: session.session_id
                for session in sessions
                for msg in session.messages
            }
            questions: list[EvalQuestion] = []
            for q_idx, qa in enumerate(item.get("qa", [])):
                if not isinstance(qa, dict) or "question" not in qa:
                    continue
                cat = qa.get("category")
                category = self.category_map.get(cat, str(cat)) if cat is not None else "unknown"
                evidence = qa.get("evidence") or []
                if isinstance(evidence, str):
                    evidence = [evidence]
                evidence = [str(e) for e in evidence]
                evidence_sessions = list(
                    dict.fromkeys(
                        msg_to_session[ev]
                        for ev in evidence
                        if ev in msg_to_session
                    )
                )
                answer_value = qa.get("answer")
                if answer_value is None:
                    answer_value = qa.get("adversarial_answer", "")
                questions.append(
                    EvalQuestion(
                        question_id=f"{idx}:{q_idx}",
                        question=str(qa["question"]),
                        answer=str(answer_value or ""),
                        category=category,
                        evidence=evidence,
                        evidence_sessions=evidence_sessions,
                    )
                )

            if sessions and questions:
                yield EvalSample(
                    sample_id=str(item.get("sample_id", idx)),
                    sessions=sessions,
                    questions=questions,
                )


class LongMemEvalDataset(EvalDataset):
    """Loader for the LongMemEval benchmark JSON.

    Expected shape: a list of items, each with ``question_id``, ``question``,
    ``answer``, ``question_type``, and ``haystack_sessions`` (a list of sessions,
    each a list of ``{"role", "content"}`` turns). ``answer_session_ids`` /
    per-turn ``has_answer`` flags, when present, populate evidence. Session-only
    labels are not expanded into turn-level evidence.
    """

    name = "longmemeval"
    source = "xiaowu0162/LongMemEval (longmemeval-cleaned)"
    source_url = "https://github.com/xiaowu0162/LongMemEval"
    license = "MIT (see upstream repository and HuggingFace dataset card)"
    license_url = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    official_protocol = (
        "LongMemEval retrieval (print_retrieval_metrics.py) and QA autoeval "
        "(evaluate_qa.py / print_qa_metrics.py)"
    )

    def __init__(self, path: str | Path) -> None:
        self.path = path

    def load(self) -> Iterator[EvalSample]:
        raw = _read_json(self.path)
        items = raw if isinstance(raw, list) else raw.get("data", [])
        for idx, item in enumerate(items):
            qid = str(item.get("question_id", idx))
            haystack = item.get("haystack_sessions", [])
            session_ids = item.get("haystack_session_ids") or [
                f"sess_{i}" for i in range(len(haystack))
            ]
            session_dates = item.get("haystack_dates") or []

            sessions: list[EvalSession] = []
            evidence: list[str] = []
            for s_idx, turns in enumerate(haystack):
                sid = str(session_ids[s_idx]) if s_idx < len(session_ids) else f"sess_{s_idx}"
                session_date = session_dates[s_idx] if s_idx < len(session_dates) else None
                messages: list[EvalMessage] = []
                for t_idx, turn in enumerate(turns):
                    if not isinstance(turn, dict):
                        continue
                    content = turn.get("content") or turn.get("text") or ""
                    if not content:
                        continue
                    msg_id = f"{sid}:{t_idx}"
                    messages.append(
                        EvalMessage(
                            speaker=turn.get("role", "user"),
                            text=content,
                            msg_id=msg_id,
                            timestamp=turn.get("timestamp") or session_date,
                        )
                    )
                    # Session labels alone do not identify a relevant individual turn.
                    if turn.get("has_answer") is True:
                        evidence.append(msg_id)
                if messages:
                    sessions.append(EvalSession(session_id=sid, messages=messages))

            abstention = qid.endswith("_abs")
            evidence_sessions = [str(sid) for sid in (item.get("answer_session_ids") or [])]
            if abstention:
                # Abstention probes are unanswerable: any has_answer flags or
                # answer_session_ids come from related/partial sessions and are
                # not retrieval gold evidence (official retrieval metrics skip
                # them; abstention is scored by QA only).
                evidence = []
                evidence_sessions = []
            elif not evidence and evidence_sessions:
                # Older/alternate exports may omit turn-level has_answer flags;
                # fall back to all turns in annotated evidence sessions.
                allowed = set(evidence_sessions)
                evidence = [
                    msg.msg_id
                    for session in sessions
                    if session.session_id in allowed
                    for msg in session.messages
                ]
            question = EvalQuestion(
                question_id=qid,
                question=str(item.get("question", "")),
                answer=str(item.get("answer", "")),
                category=str(item.get("question_type", "unknown")),
                evidence=evidence,
                question_date=str(item.get("question_date", "")) or None,
                abstention=abstention,
                evidence_sessions=evidence_sessions,
            )
            if sessions and question.question:
                yield EvalSample(sample_id=qid, sessions=sessions, questions=[question])


class MemoryAgentBenchDataset(EvalDataset):
    """Loader for MemoryAgentBench exports (JSON, JSONL, or Parquet).

    MemoryAgentBench uses an "inject once, query multiple times" layout: one row
    contains a long ``context`` and a parallel list of ``questions``/``answers``.
    The context is split into deterministic paragraph-bounded chunks and ingested
    as messages under one session; each question is evaluated against that
    history. The benchmark does not annotate per-chunk evidence, so retrieval
    metrics are reported as unevaluated and QA accuracy is the primary metric.

    HuggingFace exports store list-valued columns (``questions``, ``answers``,
    ``metadata``) either natively or as JSON strings; both forms are accepted.
    Use ``source`` to select one sub-dataset (for example ``factconsolidation_sh_6k``).
    """

    name = "memoryagentbench"
    source = "ai-hyz/MemoryAgentBench"
    source_url = "https://github.com/HUST-AI-HYZ/MemoryAgentBench"
    license = "MIT (see upstream repository and HuggingFace dataset card)"
    license_url = "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench"
    official_protocol = (
        "MemoryAgentBench inject-once/query-many competencies; adaptation chunks context "
        "for memory engine ingestion and uses QA accuracy"
    )

    def __init__(
        self,
        path: str | Path,
        *,
        source: Optional[str] = None,
        category: Optional[str] = None,
        chunk_chars: int = 1200,
    ) -> None:
        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")
        self.path = path
        self.source_filter = source
        self.category = category
        self.chunk_chars = chunk_chars

    def load(self) -> Iterator[EvalSample]:
        for row_index, row in enumerate(_read_rows(self.path)):
            metadata = _parse_jsonish(row.get("metadata"))
            if isinstance(metadata, list) and len(metadata) == 1 and isinstance(metadata[0], dict):
                metadata = metadata[0]
            if not isinstance(metadata, dict):
                metadata = {}
            row_source = row.get("source") or metadata.get("source")
            if self.source_filter and str(row_source or "") != self.source_filter:
                continue

            context = row.get("context")
            if context is None:
                context = row.get("context_chunks")
            if isinstance(context, (list, tuple)):
                context_text = "\n\n".join(str(part) for part in context if str(part).strip())
            else:
                context_text = str(context or "")
            if not context_text.strip():
                sessions_raw = row.get("haystack_sessions") or metadata.get("haystack_sessions")
                if isinstance(sessions_raw, list):
                    context_text = "\n\n".join(
                        f"{turn.get('role', 'user')}: {turn.get('content', '')}"
                        for session in sessions_raw
                        if isinstance(session, list)
                        for turn in session
                        if isinstance(turn, dict) and turn.get("content")
                    )
            chunks = _chunk_text(context_text, self.chunk_chars)
            if not chunks:
                continue

            row_id = str(
                row.get("sample_id")
                or metadata.get("sample_id")
                or row.get("id")
                or f"mab_{row_index}"
            )
            messages = [
                EvalMessage(
                    speaker="context",
                    text=chunk,
                    msg_id=f"{row_id}:c{chunk_index}",
                )
                for chunk_index, chunk in enumerate(chunks)
            ]
            session = EvalSession(session_id=f"{row_id}:context", messages=messages)

            raw_questions = _coerce_list(row.get("questions", row.get("question")))
            raw_answers = _coerce_list(row.get("answers", row.get("answer")))
            question_types = _coerce_list(metadata.get("question_types"))
            question_ids = _coerce_list(metadata.get("question_ids"))
            qa_pair_ids = _coerce_list(metadata.get("qa_pair_ids"))

            questions: list[EvalQuestion] = []
            for q_index, raw_question in enumerate(raw_questions):
                question_text = str(_parse_jsonish(raw_question) or "").strip()
                if not question_text:
                    continue
                raw_answer = raw_answers[q_index] if q_index < len(raw_answers) else ""
                answer = _answer_text(raw_answer)
                if not answer:
                    continue
                if q_index < len(question_types) and question_types[q_index]:
                    q_category = str(question_types[q_index])
                elif self.category:
                    q_category = self.category
                elif row_source:
                    q_category = str(row_source)
                else:
                    q_category = "memoryagentbench"
                qid = ""
                if q_index < len(question_ids) and question_ids[q_index]:
                    qid = str(question_ids[q_index])
                elif q_index < len(qa_pair_ids) and qa_pair_ids[q_index]:
                    qid = str(qa_pair_ids[q_index])
                questions.append(
                    EvalQuestion(
                        question_id=qid or f"{row_id}:{q_index}",
                        question=question_text,
                        answer=answer,
                        category=q_category,
                        evidence=[],
                    )
                )

            if questions:
                yield EvalSample(sample_id=row_id, sessions=[session], questions=questions)


class RulerDataset(EvalDataset):
    """Loader for RULER-style long-context QA exports (JSON/JSONL/Parquet).

    Accepts rows with a long ``context``/``input`` plus scalar or list
    ``question(s)`` and ``answer(s)`` fields (or ``query``/``outputs`` aliases).
    Context is split into deterministic chunks and ingested once per row, then
    all row questions are evaluated against that history. RULER's official
    evaluation uses generation models and task-specific scoring; this loader is
    an explicitly adapted memory-engine protocol (no fabricated official score).
    """

    name = "ruler"
    source = "NVIDIA/RULER"
    source_url = "https://github.com/NVIDIA/RULER"
    license = "Apache-2.0 (see upstream repository)"
    license_url = "https://github.com/NVIDIA/RULER"
    official_protocol = (
        "RULER long-context tasks; adapted chunked ingestion + question evaluation "
        "(official generation scoring requires configured answer LLM)"
    )

    def __init__(
        self,
        path: str | Path,
        *,
        source: Optional[str] = None,
        chunk_chars: int = 1200,
    ) -> None:
        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")
        self.path = path
        self.source_filter = source
        self.chunk_chars = chunk_chars

    def load(self) -> Iterator[EvalSample]:
        for row_index, row in enumerate(_read_rows(self.path)):
            metadata = _parse_jsonish(row.get("metadata"))
            if isinstance(metadata, list) and len(metadata) == 1 and isinstance(metadata[0], dict):
                metadata = metadata[0]
            if not isinstance(metadata, dict):
                metadata = {}
            task_name = (
                row.get("task")
                or row.get("task_type")
                or metadata.get("task")
                or metadata.get("source")
                or self.source_filter
                or "ruler"
            )
            if self.source_filter and str(task_name) != self.source_filter:
                continue
            context = (
                row.get("context")
                or row.get("context_text")
                or row.get("input")
                or row.get("prompt")
                or ""
            )
            if isinstance(context, (list, tuple)):
                context_text = "\n\n".join(str(part) for part in context if str(part).strip())
            else:
                context_text = str(context)
            chunks = _chunk_text(context_text, self.chunk_chars)
            if not chunks:
                continue
            row_id = str(
                row.get("sample_id")
                or row.get("id")
                or metadata.get("sample_id")
                or f"ruler_{row_index}"
            )
            session = EvalSession(
                session_id=f"{row_id}:context",
                messages=[
                    EvalMessage(speaker="context", text=chunk, msg_id=f"{row_id}:c{index}")
                    for index, chunk in enumerate(chunks)
                ],
            )
            raw_questions = _coerce_list(
                row.get(
                    "questions",
                    row.get("question", row.get("queries", row.get("query"))),
                )
            )
            raw_answers = _coerce_list(
                row.get("answers", row.get("answer", row.get("outputs", row.get("output"))))
            )
            question_types = _coerce_list(metadata.get("question_types") or row.get("question_types"))
            questions: list[EvalQuestion] = []
            for q_index, raw_question in enumerate(raw_questions):
                question_text = str(_parse_jsonish(raw_question) or "").strip()
                if not question_text:
                    continue
                raw_answer = raw_answers[q_index] if q_index < len(raw_answers) else ""
                answer = _answer_text(raw_answer)
                if not answer:
                    continue
                category = (
                    str(question_types[q_index])
                    if q_index < len(question_types) and question_types[q_index]
                    else str(task_name)
                )
                questions.append(
                    EvalQuestion(
                        question_id=f"{row_id}:{q_index}",
                        question=question_text,
                        answer=answer,
                        category=category,
                    )
                )
            if questions:
                yield EvalSample(sample_id=row_id, sessions=[session], questions=questions)


class SyntheticDataset(EvalDataset):
    """Tiny, fully offline dataset so the harness runs with zero setup.

    Not a benchmark score -- a smoke test and a worked example of the data model.
    """

    name = "synthetic"
    version = "bundled-v1"
    revision = "bundled-synthetic-v1"
    source = "bundled synthetic smoke fixture (not a benchmark)"
    source_url = None
    license = "internal test fixture"
    license_url = None
    official_protocol = None

    def load(self) -> Iterator[EvalSample]:
        sessions = [
            EvalSession(
                session_id="s1",
                messages=[
                    EvalMessage(
                        "alice", "I just moved to Berlin for a new job at a fintech.", "s1:0"
                    ),
                    EvalMessage("alice", "I'm allergic to peanuts, so I avoid Thai food.", "s1:1"),
                    EvalMessage("alice", "My sister Maria is visiting me next month.", "s1:2"),
                ],
            ),
            EvalSession(
                session_id="s2",
                messages=[
                    EvalMessage(
                        "alice", "The fintech job is going well; I lead the payments team.", "s2:0"
                    ),
                    EvalMessage("alice", "I adopted a dog named Pixel last weekend.", "s2:1"),
                    EvalMessage(
                        "alice", "Maria arrived and we visited the Brandenburg Gate.", "s2:2"
                    ),
                ],
            ),
        ]
        questions = [
            EvalQuestion("q1", "Which city does Alice live in?", "Berlin", "single_hop", ["s1:0"]),
            EvalQuestion("q2", "What is Alice allergic to?", "Peanuts", "single_hop", ["s1:1"]),
            EvalQuestion("q3", "What is the name of Alice's dog?", "Pixel", "single_hop", ["s2:1"]),
            EvalQuestion(
                "q4",
                "Who visited Alice and what landmark did they see together?",
                "Her sister Maria; they visited the Brandenburg Gate.",
                "multi_hop",
                ["s1:2", "s2:2"],
            ),
        ]
        yield EvalSample(sample_id="alice", sessions=sessions, questions=questions)


def load_dataset(
    name: str,
    path: Optional[str] = None,
    *,
    source: Optional[str] = None,
    chunk_chars: int = 1200,
) -> EvalDataset:
    """Factory: build a dataset by name.

    Args:
        name: one of ``locomo``, ``longmemeval``, ``memoryagentbench``, ``synthetic``.
        path: local JSON/JSONL/Parquet path (required for all but ``synthetic``).
        source: optional MemoryAgentBench sub-dataset source filter.
        chunk_chars: MemoryAgentBench context chunk size in characters.
    """
    key = name.lower()
    if key == "synthetic":
        return SyntheticDataset()
    if path is None:
        raise ValueError(f"Dataset '{name}' requires --path to its JSON file.")
    if key == "locomo":
        return LocomoDataset(path)
    if key == "longmemeval":
        return LongMemEvalDataset(path)
    if key == "memoryagentbench":
        return MemoryAgentBenchDataset(path, source=source, chunk_chars=chunk_chars)
    if key == "ruler":
        return RulerDataset(path, source=source, chunk_chars=chunk_chars)
    raise ValueError(
        f"Unknown dataset '{name}'. Choose: locomo, longmemeval, memoryagentbench, ruler, synthetic."
    )

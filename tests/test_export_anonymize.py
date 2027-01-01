"""An anonymized export must not leak PII through metadata, tags or vectors."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from hippocampai.models.memory import Memory, MemoryType
from hippocampai.portability.exporter import MemoryExporter
from hippocampai.portability.formats import ExportFormat, ExportOptions

pytestmark = pytest.mark.unit


class _Vector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _Embedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode_single(self, text: str) -> _Vector:
        self.texts.append(text)
        return _Vector([0.1, 0.2])


class _Client:
    def __init__(self) -> None:
        self.embedder = _Embedder()


def _memory() -> Memory:
    now = datetime.now(timezone.utc)
    return Memory(
        id="m1",
        text="Call Alice on (555) 123-4567 or mail alice+work@example.com",
        user_id="alice",
        type=MemoryType.FACT,
        tags=["alice@example.com", "work"],
        created_at=now,
        updated_at=now,
        metadata={
            "namespace": "work",
            "source": "email from bob.smith@example.org",
            "contacts": [{"phone": "+1 555 987 6543"}],
            "count": 3,
        },
    )


def _exporter() -> tuple[MemoryExporter, _Client]:
    client = _Client()
    return MemoryExporter(client), client  # type: ignore[arg-type]


def test_text_patterns_cover_plus_emails_and_bracketed_phones():
    exporter, _ = _exporter()
    record = exporter._memory_to_record(
        _memory(), ExportOptions(format=ExportFormat.JSON, anonymize=True)
    )

    assert record is not None
    assert record.text == "Call Alice on [PHONE] or mail [EMAIL]"


def test_metadata_and_tags_are_anonymized_without_touching_the_memory():
    exporter, _ = _exporter()
    memory = _memory()
    record = exporter._memory_to_record(
        memory, ExportOptions(format=ExportFormat.JSON, anonymize=True, include_metadata=True)
    )

    assert record is not None
    assert record.metadata == {
        "namespace": "work",
        "source": "email from [EMAIL]",
        "contacts": [{"phone": "[PHONE]"}],
        "count": 3,
    }
    assert record.tags == ["[EMAIL]", "work"]
    assert record.namespace == "work"
    # The live memory keeps its data.
    assert memory.metadata["source"] == "email from bob.smith@example.org"
    assert memory.tags == ["alice@example.com", "work"]


def test_vector_is_built_from_the_anonymized_text():
    exporter, client = _exporter()
    exporter._memory_to_record(
        _memory(),
        ExportOptions(format=ExportFormat.JSON, anonymize=True, include_vectors=True),
    )

    assert client.embedder.texts == ["Call Alice on [PHONE] or mail [EMAIL]"]


def test_plain_export_is_unchanged():
    exporter, client = _exporter()
    memory = _memory()
    record = exporter._memory_to_record(
        memory, ExportOptions(format=ExportFormat.JSON, include_vectors=True)
    )

    assert record is not None
    assert record.text == memory.text
    assert record.metadata == memory.metadata
    assert record.tags == memory.tags
    assert client.embedder.texts == [memory.text]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("555-123-4567", "[PHONE]"),
        ("555.123.4567", "[PHONE]"),
        ("SSN 123-45-6789", "SSN [SSN]"),
        ("order 20251231 shipped", "order 20251231 shipped"),
        ("version 1.2.3", "version 1.2.3"),
    ],
)
def test_anonymize_patterns(text, expected):
    exporter, _ = _exporter()
    assert exporter._anonymize(text) == expected

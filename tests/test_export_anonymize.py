"""An anonymized export must not leak PII through metadata, tags or vectors."""

from __future__ import annotations

import hashlib
import json
import time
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
        "contacts": [{"phone": "[REDACTED]"}],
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


def test_metadata_keys_sets_and_numbers_are_scrubbed():
    exporter, _ = _exporter()
    cleaned = exporter._anonymize_value(
        {
            "contacts": {"alice@example.com": "friend", "bob@example.com": "work"},
            "emails": {"carol@example.com"},
            "phone": 5551234567,
            "mobileNumber": 81234567,
            "count": 42,
            "ok": True,
            "raw": 5551234567,
            "created_ts": 1718000000,
            "work_phone": "+44 20 7946 0958",
            "ssn": "123456789",
        }
    )
    assert cleaned["contacts"] == {"[EMAIL]": "friend", "[EMAIL]_2": "work"}
    assert cleaned["emails"] == ["[EMAIL]"]
    assert cleaned["phone"] == "[REDACTED]"
    assert cleaned["mobileNumber"] == "[REDACTED]"
    # A bare number is left alone, since it may be a timestamp
    assert cleaned["raw"] == 5551234567
    assert cleaned["created_ts"] == 1718000000
    assert cleaned["work_phone"] == "[REDACTED]"
    assert cleaned["ssn"] == "[REDACTED]"
    assert cleaned["count"] == 42
    assert cleaned["ok"] is True


def test_id_fields_and_namespace_are_scrubbed_consistently():
    now = datetime.now(timezone.utc)
    memory = Memory(
        id="m2",
        text="note",
        user_id="alice@example.com",
        session_id="call-555-123-4567",
        agent_id="agent-1",
        type=MemoryType.FACT,
        created_at=now,
        updated_at=now,
        metadata={"namespace": "alice@example.com/notes"},
    )
    exporter, _ = _exporter()
    record = exporter._memory_to_record(memory, ExportOptions(anonymize=True))
    assert record is not None
    assert record.user_id is not None and record.user_id.startswith("anon-")
    assert "alice" not in record.user_id
    assert record.session_id == "call-[PHONE]"
    assert record.agent_id == "agent-1"
    assert record.namespace == "[EMAIL]/notes"
    assert record.metadata["namespace"] == record.namespace
    assert memory.user_id == "alice@example.com"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("call +6581234567", "call +[PHONE]"),
        ("call +555-123-4567", "call +[PHONE]"),
        ("call +1 555 123 4567", "call [PHONE]"),
    ],
)
def test_phones_after_a_plus_are_still_redacted(text, expected):
    exporter, _ = _exporter()
    assert exporter._anonymize(text) == expected


def test_email_pattern_is_fast_on_long_text_without_at():
    exporter, _ = _exporter()
    text = "a" * 50_000 + " " + "b." * 20_000
    start = time.perf_counter()
    assert exporter._anonymize(text) == text
    assert time.perf_counter() - start < 1.0


def test_user_pseudonyms_stay_distinct_and_erasable(tmp_path):
    exporter, _ = _exporter()
    key = b"export-secret"
    alice = exporter._pseudonymize_user_id("alice@example.com", key)
    bob = exporter._pseudonymize_user_id("bob@example.com", key)
    assert alice != bob
    assert alice == exporter._pseudonymize_user_id("alice@example.com", key)
    assert exporter._pseudonymize_user_id("alice", key) == "alice"
    # Keyed: hashing a guessed address without the key doesn't give the pseudonym
    plain = "anon-" + hashlib.sha256(b"alice@example.com").hexdigest()[:24]
    assert alice != plain
    assert alice != exporter._pseudonymize_user_id("alice@example.com", b"other-key")

    path = tmp_path / "export.json"
    path.write_text(
        json.dumps(
            {
                "memories": [
                    {"id": "m1", "user_id": alice, "text": "a"},
                    {"id": "m2", "user_id": bob, "text": "b"},
                ]
            }
        ),
        encoding="utf-8",
    )
    removed = exporter.forget_from_export(
        str(path), user_id="alice@example.com", pseudonym_key="export-secret"
    )
    assert removed == 1
    kept = json.loads(path.read_text(encoding="utf-8"))["memories"]
    assert [record["id"] for record in kept] == ["m2"]


def test_export_uses_the_pseudonym_key_option():
    exporter, _ = _exporter()
    now = datetime.now(timezone.utc)
    memory = Memory(
        id="m3",
        text="note",
        user_id="alice@example.com",
        type=MemoryType.FACT,
        created_at=now,
        updated_at=now,
    )
    record = exporter._memory_to_record(
        memory, ExportOptions(anonymize=True, pseudonym_key="export-secret")
    )
    assert record is not None
    assert record.user_id == exporter._pseudonymize_user_id("alice@example.com", b"export-secret")


def test_contact_context_reaches_nested_values_and_plural_keys():
    exporter, _ = _exporter()
    cleaned = exporter._anonymize_value(
        {
            "phone": {"home": "+44 20 7946 0958", "work": 5551234567},
            "phones": [81234567, "+44 20 7946 0958"],
            "profile": {"age": 30},
        }
    )
    assert cleaned["phone"] == {"home": "[REDACTED]", "work": "[REDACTED]"}
    assert cleaned["phones"] == ["[REDACTED]", "[REDACTED]"]
    assert cleaned["profile"] == {"age": 30}

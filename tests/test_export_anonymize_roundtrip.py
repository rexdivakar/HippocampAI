"""Anonymized exports: international numbers, key-based erasure and strict mode.

All numbers, addresses and ids here are synthetic.
"""

from __future__ import annotations

import csv
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from hippocampai.models.memory import Memory, MemoryType
from hippocampai.portability.exporter import ErasureUnsupportedError, MemoryExporter
from hippocampai.portability.formats import ExportFormat, ExportOptions

pytestmark = pytest.mark.unit

KEY = "synthetic-export-key"


class _Vector:
    def tolist(self) -> list[float]:
        return [0.1, 0.2]


class _Embedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode_single(self, text: str) -> _Vector:
        self.texts.append(text)
        return _Vector()


class _Client:
    def __init__(self, memories: list[Memory]) -> None:
        self.embedder = _Embedder()
        self._memories = memories

    def get_memories(self, user_id: str, limit: int = 100) -> list[Memory]:
        return [memory for memory in self._memories if memory.user_id == user_id]


def _memory(memory_id: str, user_id: str, text: str, **extra: Any) -> Memory:
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    return Memory(
        id=memory_id,
        text=text,
        user_id=user_id,
        type=MemoryType.FACT,
        created_at=now,
        updated_at=now,
        **extra,
    )


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MemoryExporter.PSEUDONYM_KEY_ENV, raising=False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # With a country code, in ordinary text
        ("ring +44 20 7946 0958 today", "ring [PHONE] today"),
        ("ring +91 98765 43210", "ring [PHONE]"),
        ("ring +49 30 1234567", "ring [PHONE]"),
        ("ring 0049 30 1234567", "ring [PHONE]"),
        ("ring +(65) 8123-4567", "ring [PHONE]"),
        ("ring +33 6 12 34 56 78", "ring [PHONE]"),
        # Without a country code
        ("ring 020 7946 0958", "ring [PHONE]"),
        ("ring 06 12 34 56 78", "ring [PHONE]"),
        ("ring 98765 43210", "ring [PHONE]"),
        ("ring (030) 12345678", "ring [PHONE]"),
        ("ring 13812345678", "ring [PHONE]"),
        ("ring 9876543210", "ring [PHONE]"),
        # Left as they are
        ("at 1718000000 the job ran", "at 1718000000 the job ran"),
        ("ts 1718000000123", "ts 1718000000123"),
        ("on 2026-01-02 10:30:00", "on 2026-01-02 10:30:00"),
        ("on 02/01/2026", "on 02/01/2026"),
        ("host 192.168.100.200", "host 192.168.100.200"),
        ("total 1.234.567.890", "total 1.234.567.890"),
        ("count 42 of 1,234,567", "count 42 of 1,234,567"),
        ("build 2.10.15", "build 2.10.15"),
    ],
)
def test_international_and_grouped_numbers(text: str, expected: str) -> None:
    exporter = MemoryExporter(_Client([]))
    assert exporter._anonymize(text) == expected


def test_international_numbers_in_tags_ids_keys_and_nested_metadata() -> None:
    memory = _memory(
        "m1",
        "+44 20 7946 0958",
        "note",
        tags=["+91 98765 43210", "work"],
        session_id="call-020 7946 0958",
        metadata={
            "+33 6 12 34 56 78": "friend",
            "contact": {"work line": "ring 0049 30 1234567", "phone": "+65 8123 4567"},
            "notes": ["cell 06 12 34 56 78"],
            "created_ts": 1718000000,
            "count": 7,
        },
    )
    exporter = MemoryExporter(_Client([memory]))
    record = exporter._memory_to_record(memory, ExportOptions(anonymize=True, pseudonym_key=KEY))
    assert record is not None
    assert record.user_id is not None and record.user_id.startswith("anon-")
    assert record.tags == ["[PHONE]", "work"]
    assert record.session_id == "call-[PHONE]"
    assert record.metadata == {
        "[PHONE]": "friend",
        "contact": {"work line": "ring [PHONE]", "phone": "[REDACTED]"},
        "notes": ["cell [PHONE]"],
        "created_ts": 1718000000,
        "count": 7,
    }
    dumped = json.dumps(record.to_dict())
    for digits in ("7946", "98765", "1234567", "8123", "12 34 56"):
        assert digits not in dumped


def _read_records(path: Path) -> list[dict[str, Any]]:
    opener: Any = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        if ".jsonl" in path.name:
            rows = [json.loads(line) for line in handle if line.strip()]
            return [row for row in rows if "schema" not in row]
        if ".json" in path.name:
            data: dict[str, Any] = json.load(handle)
            return list(data["memories"])
        return list(csv.DictReader(handle))


FORMATS = [
    (ExportFormat.JSON, False, "export.json"),
    (ExportFormat.JSON, True, "export.json"),
    (ExportFormat.JSONL, False, "export.jsonl"),
    (ExportFormat.JSONL, True, "export.jsonl"),
    (ExportFormat.CSV, False, "export.csv"),
    (ExportFormat.CSV, True, "export.csv"),
]


def _export_two_users(
    tmp_path: Path, fmt: ExportFormat, compress: bool, name: str, **options: Any
) -> tuple[MemoryExporter, Path]:
    memories = [
        _memory("a1", "alice@example.com", "Alice's number is +44 20 7946 0958"),
        _memory("a2", "alice@example.com", "Alice likes tea"),
        _memory("b1", "bob@example.com", "Bob likes coffee"),
    ]
    exporter = MemoryExporter(_Client(memories))
    path = tmp_path / name
    first = str(path)
    for user_id in ("alice@example.com", "bob@example.com"):
        target = tmp_path / f"{user_id}-{name}"
        stats = exporter._export(
            str(target),
            user_id,
            ExportOptions(format=fmt, compress=compress, anonymize=True, **options),
        )
        assert not stats.errors, stats.errors
        assert stats.metadata["anonymization"]["pseudonym_key_id"]
    # Join both users' records into one file of the same format
    alice_path = Path(str(tmp_path / f"alice@example.com-{name}") + (".gz" if compress else ""))
    bob_path = Path(str(tmp_path / f"bob@example.com-{name}") + (".gz" if compress else ""))
    records = _read_records(alice_path) + _read_records(bob_path)
    joined = Path(first + (".gz" if compress else ""))
    opener: Any = gzip.open if compress else open
    with opener(joined, "wt", encoding="utf-8", newline="") as handle:
        if fmt is ExportFormat.JSON:
            json.dump({"schema": "x", "memories": records}, handle)
        elif fmt is ExportFormat.JSONL:
            handle.write(json.dumps({"schema": "x"}) + "\n")
            handle.writelines(json.dumps(record) + "\n" for record in records)
        else:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return exporter, joined


@pytest.mark.parametrize(("fmt", "compress", "name"), FORMATS)
def test_round_trip_erasure_with_the_configured_key(
    tmp_path: Path, fmt: ExportFormat, compress: bool, name: str
) -> None:
    exporter, path = _export_two_users(tmp_path, fmt, compress, name, pseudonym_key=KEY)
    records = _read_records(path)
    assert len(records) == 3
    assert all(record["user_id"].startswith("anon-") for record in records)
    assert "example.com" not in json.dumps(records)
    assert "7946" not in json.dumps(records)

    removed = exporter.forget_from_export(str(path), user_id="alice@example.com", pseudonym_key=KEY)
    assert removed == 2
    assert [record["id"] for record in _read_records(path)] == ["b1"]


@pytest.mark.parametrize(("fmt", "compress", "name"), FORMATS)
def test_erasure_without_the_key_fails_instead_of_removing_nothing(
    tmp_path: Path, fmt: ExportFormat, compress: bool, name: str
) -> None:
    exporter, path = _export_two_users(tmp_path, fmt, compress, name, pseudonym_key=KEY)
    before = path.read_bytes()
    with pytest.raises(ErasureUnsupportedError):
        exporter.forget_from_export(str(path), user_id="alice@example.com")
    with pytest.raises(ErasureUnsupportedError):
        exporter.forget_from_export(str(path), user_id="alice@example.com", pseudonym_key="wrong")
    assert path.read_bytes() == before
    # Erasure by memory id needs no key
    assert exporter.forget_from_export(str(path), memory_ids=["a1"]) == 1


def test_random_key_export_says_erasure_by_user_id_is_unsupported(tmp_path: Path) -> None:
    memories = [_memory("a1", "alice@example.com", "note")]
    exporter = MemoryExporter(_Client(memories))
    path = tmp_path / "export.json"
    stats = exporter._export(
        str(path),
        "alice@example.com",
        ExportOptions(format=ExportFormat.JSON, compress=False, anonymize=True),
    )
    assert not stats.errors
    info = stats.metadata["anonymization"]
    assert info["user_id_erasure"] == "unsupported"
    assert info["pseudonym_key"] == "random"
    assert any("not supported" in warning for warning in stats.warnings)
    header = json.loads(path.read_text(encoding="utf-8"))
    assert header["anonymization"]["user_id_erasure"] == "unsupported"
    # The key itself is never written out
    assert exporter._random_pseudonym_key.hex() not in path.read_text(encoding="utf-8")
    # Another exporter (e.g. after a restart) can't recompute the random key
    with pytest.raises(ErasureUnsupportedError):
        MemoryExporter(_Client([])).forget_from_export(str(path), user_id="alice@example.com")
    # The exporter that made the file still holds its random key
    assert exporter.forget_from_export(str(path), user_id="alice@example.com") == 1


def test_email_in_text_without_spaces_is_redacted() -> None:
    exporter = MemoryExporter(_Client([]))
    text = "联系" * 60 + "alice@example.com然后"
    assert exporter._anonymize(text) == "联系" * 60 + "[EMAIL]然后"


def test_old_keys_still_erase_after_rotation(tmp_path: Path) -> None:
    memories = [_memory("a1", "alice@example.com", "note")]
    exporter = MemoryExporter(_Client(memories))
    path = tmp_path / "export.jsonl"
    exporter._export(
        str(path),
        "alice@example.com",
        ExportOptions(
            format=ExportFormat.JSONL, compress=False, anonymize=True, pseudonym_key="old"
        ),
    )
    removed = exporter.forget_from_export(
        str(path), user_id="alice@example.com", pseudonym_key=["new", "old"]
    )
    assert removed == 1


def test_plain_user_ids_erase_without_a_key(tmp_path: Path) -> None:
    # A user_id without PII is stored as it is, so no key is needed
    memories = [_memory("a1", "alice", "Call +44 20 7946 0958")]
    exporter = MemoryExporter(_Client(memories))
    path = tmp_path / "export.json"
    exporter._export(
        str(path), "alice", ExportOptions(format=ExportFormat.JSON, compress=False, anonymize=True)
    )
    assert exporter.forget_from_export(str(path), user_id="alice") == 1


def test_strict_mode_keeps_only_redacted_text(tmp_path: Path) -> None:
    memory = _memory(
        "a1",
        "alice",
        "Alice said to ring +44 20 7946 0958",
        tags=["Alice Smith"],
        session_id="alice-home",
        agent_id="assistant-alice",
        metadata={"namespace": "alice", "address": "1 Example Street"},
    )
    exporter = MemoryExporter(_Client([memory]))
    path = tmp_path / "export.json"
    stats = exporter._export(
        str(path),
        "alice",
        ExportOptions(
            format=ExportFormat.JSON,
            compress=False,
            anonymize=True,
            anonymization_mode="strict",
            pseudonym_key=KEY,
            include_vectors=True,
        ),
    )
    assert not stats.errors
    record = _read_records(path)[0]
    assert record["text"] == "Alice said to ring [PHONE]"
    assert record["user_id"].startswith("anon-")
    assert record["tags"] == []
    assert record["metadata"] == {}
    assert record.get("session_id") is None
    assert record.get("agent_id") is None
    assert record.get("namespace") is None
    assert record.get("vector") is None
    assert exporter.client.embedder.texts == []
    assert any("vectors" in warning for warning in stats.warnings)
    assert exporter.forget_from_export(str(path), user_id="alice", pseudonym_key=KEY) == 1


def test_strict_mode_needs_a_configured_key(tmp_path: Path) -> None:
    exporter = MemoryExporter(_Client([_memory("a1", "alice", "note")]))
    path = tmp_path / "export.json"
    stats = exporter._export(
        str(path),
        "alice",
        ExportOptions(
            format=ExportFormat.JSON, compress=False, anonymize=True, anonymization_mode="strict"
        ),
    )
    assert stats.errors and "pseudonym_key" in stats.errors[0]
    assert not path.exists()


def test_unknown_mode_is_rejected(tmp_path: Path) -> None:
    exporter = MemoryExporter(_Client([_memory("a1", "alice", "note")]))
    stats = exporter._export(
        str(tmp_path / "export.json"),
        "alice",
        ExportOptions(anonymize=True, anonymization_mode="paranoid", pseudonym_key=KEY),
    )
    assert stats.errors and "anonymization_mode" in stats.errors[0]


@pytest.mark.parametrize(("fmt", "compress", "name"), FORMATS)
def test_plain_export_is_unchanged(
    tmp_path: Path, fmt: ExportFormat, compress: bool, name: str
) -> None:
    memory = _memory(
        "a1",
        "alice@example.com",
        "Call +44 20 7946 0958",
        tags=["+91 98765 43210"],
        metadata={"phone": "+65 8123 4567"},
    )
    exporter = MemoryExporter(_Client([memory]))
    path = tmp_path / name
    stats = exporter._export(
        str(path), "alice@example.com", ExportOptions(format=fmt, compress=compress)
    )
    assert not stats.errors
    assert "anonymization" not in stats.metadata
    record = _read_records(Path(stats.file_path))[0]
    assert record["text"] == "Call +44 20 7946 0958"
    assert record["user_id"] == "alice@example.com"
    if fmt is ExportFormat.CSV:
        assert json.loads(record["tags"]) == ["+91 98765 43210"]
    else:
        assert record["tags"] == ["+91 98765 43210"]
        assert record["metadata"] == {"phone": "+65 8123 4567"}
        assert "anonymization" not in json.dumps(record)
    assert exporter.forget_from_export(stats.file_path, user_id="alice@example.com") == 1


def test_number_patterns_stay_fast_on_long_adversarial_text() -> None:
    exporter = MemoryExporter(_Client([]))
    for text in ("1 " * 50_000, "12-" * 30_000, "(1) " * 30_000, "00 1" * 25_000, "0" * 100_000):
        start = time.perf_counter()
        exporter._anonymize(text)
        assert time.perf_counter() - start < 1.0

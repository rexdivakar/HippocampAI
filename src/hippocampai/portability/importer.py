"""Memory importer for restore and migration."""

import gzip
import hashlib
import inspect
import json
import logging
import time
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterator, Optional
from uuid import uuid4

from hippocampai.portability.formats import (
    ExportFormat,
    ImportOptions,
    ImportStats,
    MemoryRecord,
)
from hippocampai.utils.time import parse_iso_datetime

if TYPE_CHECKING:
    from hippocampai.client import MemoryClient

logger = logging.getLogger(__name__)


class MemoryImporter:
    """Import memories from portable formats.

    Supports JSON, JSONL, Parquet, and CSV formats with merge
    strategies and validation.

    Example:
        >>> importer = MemoryImporter(client)
        >>> stats = importer.import_json("backup.json", user_id="alice")
        >>> print(f"Imported {stats.imported_memories} memories")
    """

    def __init__(self, client: "MemoryClient"):
        self.client = client

    def import_json(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        options: Optional[ImportOptions] = None,
    ) -> ImportStats:
        """Import memories from JSON file."""
        options = options or ImportOptions(format=ExportFormat.JSON)
        return self._import(file_path, user_id, options)

    def import_jsonl(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        options: Optional[ImportOptions] = None,
    ) -> ImportStats:
        """Import memories from JSON Lines file."""
        options = options or ImportOptions(format=ExportFormat.JSONL)
        options.format = ExportFormat.JSONL
        return self._import(file_path, user_id, options)

    def import_parquet(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        options: Optional[ImportOptions] = None,
    ) -> ImportStats:
        """Import memories from Parquet file."""
        options = options or ImportOptions(format=ExportFormat.PARQUET)
        options.format = ExportFormat.PARQUET
        return self._import(file_path, user_id, options)

    def import_csv(
        self,
        file_path: str,
        user_id: Optional[str] = None,
        options: Optional[ImportOptions] = None,
    ) -> ImportStats:
        """Import memories from CSV file."""
        options = options or ImportOptions(format=ExportFormat.CSV)
        options.format = ExportFormat.CSV
        return self._import(file_path, user_id, options)

    def _import(
        self,
        file_path: str,
        user_id: Optional[str],
        options: ImportOptions,
    ) -> ImportStats:
        """Internal import implementation."""
        start_time = time.time()
        stats = ImportStats(
            format=options.format,
            file_path=file_path,
            dry_run=options.dry_run,
        )

        try:
            # Read records
            records = list(self._read_records(file_path, options))
            stats.total_records = len(records)

            # Process in batches. Each rollback entry records the action, the
            # affected memory id, its owner, and the pre-import snapshot (for
            # replace/merge) so rollback can restore rather than drop records.
            batch = []
            created_for_rollback: list[tuple[str, str, str, Optional[dict[str, Any]]]] = []
            try:
                for record in records:
                    # Remap user if specified
                    if options.remap_user_id:
                        record.user_id = options.remap_user_id
                    elif user_id:
                        record.user_id = user_id

                    # Remap namespace if specified
                    if options.remap_namespace:
                        record.namespace = options.remap_namespace

                    # Generate new ID if not preserving
                    if not options.preserve_ids:
                        record.id = str(uuid4())

                    batch.append(record)

                    if len(batch) >= options.batch_size:
                        self._import_batch(batch, options, stats, created_for_rollback)
                        batch = []

                # Import remaining
                if batch:
                    self._import_batch(batch, options, stats, created_for_rollback)
            except Exception:
                if options.rollback_on_error:
                    for action, memory_id, owner, snapshot in reversed(created_for_rollback):
                        try:
                            if action == "imported":
                                deleted = self.client.delete_memory(memory_id, user_id=owner)
                                if deleted is False:
                                    raise RuntimeError("delete_memory returned False")
                            else:
                                self._restore_snapshot(snapshot, owner)
                            if action == "imported":
                                stats.imported_memories = max(0, stats.imported_memories - 1)
                            elif action == "replaced":
                                stats.replaced_memories = max(0, stats.replaced_memories - 1)
                            elif action == "merged":
                                stats.merged_memories = max(0, stats.merged_memories - 1)
                        except Exception as rollback_exc:  # noqa: BLE001
                            stats.errors.append(f"Rollback failed for {memory_id}: {rollback_exc}")
                    stats.errors.append(
                        f"Rolled back {len(created_for_rollback)} records after failure (best effort)"
                    )
                raise

            stats.duration_seconds = time.time() - start_time
            logger.info(
                f"Imported {stats.imported_memories} memories from {file_path} "
                f"in {stats.duration_seconds:.2f}s"
            )

        except Exception as e:
            stats.errors.append(f"Import failed: {e}")
            logger.error(f"Import failed: {e}")

        return stats

    def _read_records(
        self,
        file_path: str,
        options: ImportOptions,
    ) -> Iterator[MemoryRecord]:
        """Read records from file."""
        if options.format == ExportFormat.JSON:
            yield from self._read_json(file_path)
        elif options.format == ExportFormat.JSONL:
            yield from self._read_jsonl(file_path)
        elif options.format == ExportFormat.PARQUET:
            yield from self._read_parquet(file_path)
        elif options.format == ExportFormat.CSV:
            yield from self._read_csv(file_path)

    def _read_json(self, file_path: str) -> Iterator[MemoryRecord]:
        """Read records from JSON file."""
        is_gzip = file_path.endswith(".gz")
        opener = gzip.open if is_gzip else open

        with opener(file_path, "rt", encoding="utf-8") as f:
            data = json.load(f)

        # Validate schema
        if data.get("schema") != "hippocampai-memory-export":
            logger.warning(f"Unknown schema: {data.get('schema')}")

        for memory_data in data.get("memories", []):
            yield MemoryRecord.from_dict(memory_data)

    def _read_jsonl(self, file_path: str) -> Iterator[MemoryRecord]:
        """Read records from JSON Lines file."""
        is_gzip = file_path.endswith(".gz")
        opener = gzip.open if is_gzip else open

        with opener(file_path, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                # Skip header line
                if i == 0 and "schema" in data:
                    continue
                yield MemoryRecord.from_dict(data)

    def _read_parquet(self, file_path: str) -> Iterator[MemoryRecord]:
        """Read records from Parquet file."""
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for Parquet import: pip install pyarrow")

        table = pq.read_table(file_path)
        for row in table.to_pylist():
            tags = row.get("tags")
            metadata = row.get("metadata")
            yield MemoryRecord(
                id=row["id"],
                text=row["text"],
                user_id=row["user_id"],
                type=row["type"],
                importance=float(row["importance"]),
                confidence=float(row["confidence"]),
                tags=json.loads(tags) if isinstance(tags, str) and tags else (tags or []),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                session_id=row.get("session_id") or None,
                namespace=row.get("namespace") or None,
                metadata=json.loads(metadata)
                if isinstance(metadata, str) and metadata
                else (metadata or {}),
            )

    def _read_csv(self, file_path: str) -> Iterator[MemoryRecord]:
        """Read records from CSV file."""
        import csv

        is_gzip = file_path.endswith(".gz")
        opener = gzip.open if is_gzip else open

        with opener(file_path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield MemoryRecord(
                    id=row["id"],
                    text=row["text"],
                    user_id=row["user_id"],
                    type=row["type"],
                    importance=float(row["importance"]),
                    confidence=float(row["confidence"]),
                    tags=json.loads(row["tags"]) if row["tags"] else [],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    session_id=row.get("session_id") or None,
                    namespace=row.get("namespace") or None,
                )

    def _import_batch(
        self,
        records: list[MemoryRecord],
        options: ImportOptions,
        stats: ImportStats,
        created_for_rollback: Optional[list[tuple[str, str, str, Optional[dict[str, Any]]]]] = None,
    ) -> None:
        """Import a batch of records."""
        for record in records:
            try:
                result, created_id, snapshot = self._import_record(record, options, stats)
                if result == "imported":
                    stats.imported_memories += 1
                    if created_id and created_for_rollback is not None:
                        created_for_rollback.append((result, created_id, record.user_id, None))
                elif result == "skipped":
                    stats.skipped_memories += 1
                elif result == "merged":
                    stats.merged_memories += 1
                    if created_id and created_for_rollback is not None:
                        created_for_rollback.append((result, created_id, record.user_id, snapshot))
                elif result == "replaced":
                    stats.replaced_memories += 1
                    if created_id and created_for_rollback is not None:
                        created_for_rollback.append((result, created_id, record.user_id, snapshot))
            except Exception as e:
                stats.failed_memories += 1
                stats.errors.append(f"Failed to import {record.id}: {e}")
                if options.rollback_on_error:
                    raise

    @staticmethod
    def _snapshot_memory(existing: Any) -> Optional[dict[str, Any]]:
        """Capture a JSON-safe snapshot of an existing record for rollback."""
        if existing is None:
            return None
        if hasattr(existing, "model_dump"):
            data = existing.model_dump(mode="json")
            return data if isinstance(data, dict) else None
        if isinstance(existing, dict):
            return dict(existing)
        if hasattr(existing, "__dict__"):
            return dict(existing.__dict__)
        return None

    @staticmethod
    def _call_with_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> Any:
        """Call ``fn`` keeping only keyword arguments its signature accepts."""
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(**kwargs)
        parameters = signature.parameters
        if any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        ):
            return fn(**kwargs)
        filtered = {key: value for key, value in kwargs.items() if key in parameters}
        return fn(**filtered)

    def _remember_target(self) -> Any:
        """Prefer the private field-preserving path on MemoryClient."""
        target = getattr(self.client, "_remember_record", None)
        return target if callable(target) else self.client.remember

    def _update_target(self) -> Any:
        """Prefer the private metadata-replacing update path on MemoryClient."""
        target = getattr(self.client, "_update_memory_record", None)
        return target if callable(target) else self.client.update_memory

    @staticmethod
    def _parse_record_datetime(value: Any) -> Optional[datetime]:
        if isinstance(value, datetime):
            return value
        if not value:
            return None
        try:
            return parse_iso_datetime(str(value))
        except (TypeError, ValueError):
            return None

    def _optional_remember_kwargs(
        self,
        record: MemoryRecord,
        options: ImportOptions,
    ) -> dict[str, Any]:
        """Fields the target client supports for faithful record restoration."""
        optional: dict[str, Any] = {
            "metadata": dict(record.metadata or {}),
            "confidence": record.confidence,
        }
        if options.preserve_timestamps:
            created_at = self._parse_record_datetime(record.created_at)
            updated_at = self._parse_record_datetime(record.updated_at)
            if created_at is not None:
                optional["created_at"] = created_at
            if updated_at is not None:
                optional["updated_at"] = updated_at
        if options.preserve_ids:
            optional["memory_id"] = record.id
        return {key: value for key, value in optional.items() if value is not None}

    def _restore_snapshot(self, snapshot: Optional[dict[str, Any]], owner: str) -> None:
        """Restore a pre-import memory snapshot after a failed import batch."""
        if not snapshot:
            raise RuntimeError("Missing pre-import snapshot for rollback")
        memory_id = str(snapshot.get("id") or "")
        if not memory_id:
            raise RuntimeError("Snapshot is missing memory id")
        snapshot_owner = str(snapshot.get("user_id") or owner)
        existing: Any = None
        try:
            existing = self.client.get_memory(memory_id)
        except Exception:  # noqa: BLE001 - missing/deleted record falls through to re-create
            existing = None
        if existing is not None:
            updated = self._call_with_supported_kwargs(
                self._update_target(),
                {
                    "memory_id": memory_id,
                    "text": snapshot.get("text"),
                    "importance": snapshot.get("importance"),
                    "tags": list(snapshot.get("tags") or []),
                    "metadata": dict(snapshot.get("metadata") or {}),
                    "confidence": snapshot.get("confidence"),
                    "raise_on_error": True,
                    "replace_metadata": True,
                    "expected_owner": snapshot_owner,
                },
            )
            if updated is None:
                raise RuntimeError(f"Could not restore memory {memory_id}")
            return

        content = str(snapshot.get("text") or "")
        if not content:
            raise RuntimeError(f"Snapshot for {memory_id} has no text")
        remember_kwargs: dict[str, Any] = {
            "text": content,
            "user_id": snapshot_owner,
            "session_id": snapshot.get("session_id"),
            "type": str(snapshot.get("type") or "fact"),
            "importance": snapshot.get("importance"),
            "tags": list(snapshot.get("tags") or []),
        }
        optional: dict[str, Any] = {
            "metadata": dict(snapshot.get("metadata") or {}),
            "confidence": snapshot.get("confidence"),
            "memory_id": memory_id,
        }
        created_at = self._parse_record_datetime(snapshot.get("created_at"))
        updated_at = self._parse_record_datetime(snapshot.get("updated_at"))
        if created_at is not None:
            optional["created_at"] = created_at
        if updated_at is not None:
            optional["updated_at"] = updated_at
        for key, value in optional.items():
            if value is not None:
                remember_kwargs[key] = value
        self._call_with_supported_kwargs(self._remember_target(), remember_kwargs)

    @staticmethod
    def _owner_of(memory: Any) -> Optional[str]:
        """Return the stored owner of a memory or payload, or None if unknown."""
        if isinstance(memory, dict):
            owner = memory.get("user_id")
        else:
            owner = getattr(memory, "user_id", None)
        if owner is None or str(owner) == "":
            return None
        return str(owner)

    @staticmethod
    def _owner_conflict_message(record: MemoryRecord) -> str:
        return (
            f"Memory id {record.id} already belongs to another user or has no known "
            "owner; import it with preserve_ids=False to create a copy"
        )

    def _check_preserved_id_owner(self, record: MemoryRecord) -> None:
        """Refuse a preserved id whose stored point isn't owned by the record's user.

        ``get_memory`` hides deleted and retracted memories and turns lookup
        errors into None, so it can't tell "free id" from "someone else's
        hidden memory" or "lookup failed". Read the raw points instead, and
        fail closed: a failed lookup or a point with no owner stops this record.
        """
        store = getattr(self.client, "qdrant", None)
        config = getattr(self.client, "config", None)
        if store is None or config is None or not hasattr(store, "get"):
            return
        for collection in (
            getattr(config, "collection_facts", None),
            getattr(config, "collection_prefs", None),
        ):
            if not collection:
                continue
            try:
                point = store.get(collection_name=collection, id=record.id, raise_on_error=True)
            except Exception as e:
                raise RuntimeError(
                    f"Could not check the owner of memory id {record.id}: {e}"
                ) from e
            if not point:
                continue
            payload = point.get("payload") if isinstance(point, dict) else None
            if self._owner_of(payload or {}) != str(record.user_id):
                raise PermissionError(self._owner_conflict_message(record))

    def _import_record(
        self,
        record: MemoryRecord,
        options: ImportOptions,
        stats: ImportStats,
    ) -> tuple[str, Optional[str], Optional[dict[str, Any]]]:
        """Import a single record and return (action, memory_id, rollback_snapshot)."""
        if options.dry_run:
            return "imported", None, None
        write_lock = getattr(self.client, "write_lock", None)
        if options.preserve_ids and callable(write_lock) and not self._client_enforces_id_owner():
            # A client without its own check: hold a lock on the preserved id
            # from the owner check to the write, so two imports of the same id
            # can't both pass the check and then overwrite each other.
            # MemoryClient does this itself, under the owner's lock and then the
            # id's lock, right at the write; taking the id lock here as well
            # would lock it twice.
            with write_lock(self._preserved_id_lock_key(record.id)):
                return self._import_record_unlocked(record, options, stats)
        return self._import_record_unlocked(record, options, stats)

    def _client_enforces_id_owner(self) -> bool:
        """True when the client checks preserved-id owners itself at the write."""
        return callable(getattr(self.client, "_require_id_owner", None))

    # A fixed number of lock keys, so the lock collection doesn't grow by one
    # point for every imported id
    PRESERVED_ID_LOCK_BUCKETS = 256

    @classmethod
    def _preserved_id_lock_key(cls, memory_id: str) -> str:
        """Bucket a memory id into one of a fixed set of lock keys.

        Spellings of the same UUID share a bucket, since the canonical value is used.
        """
        try:
            value = uuid.UUID(str(memory_id)).int
        except ValueError:
            value = int.from_bytes(
                hashlib.sha256(str(memory_id).encode("utf-8")).digest()[:8], "big"
            )
        return f"import-preserved-id:{value % cls.PRESERVED_ID_LOCK_BUCKETS}"

    def _import_record_unlocked(
        self,
        record: MemoryRecord,
        options: ImportOptions,
        stats: ImportStats,
    ) -> tuple[str, Optional[str], Optional[dict[str, Any]]]:

        # Check for existing memory with same ID
        existing = None
        if options.preserve_ids:
            # Memory ids are global, so a preserved id can already belong to
            # another user, e.g. when a backup is restored with remap_user_id.
            # Check the stored owner first, hidden (deleted or retracted)
            # records included, so that user's memory is never skipped into,
            # replaced, merged or reused.
            self._check_preserved_id_owner(record)
            try:
                existing = self._call_with_supported_kwargs(
                    self.client.get_memory,
                    {"memory_id": record.id, "raise_on_error": True},
                )
            except (KeyError, ValueError, LookupError):
                # Memory not found - expected for new imports
                existing = None

        if existing:
            if self._owner_of(existing) != str(record.user_id):
                raise PermissionError(self._owner_conflict_message(record))
            snapshot = self._snapshot_memory(existing)
            if options.merge_strategy == "skip":
                return "skipped", None, None
            if options.merge_strategy == "replace":
                self._check_preserved_id_owner(record)
                updated = self._call_with_supported_kwargs(
                    self._update_target(),
                    {
                        "memory_id": record.id,
                        "text": record.text,
                        "importance": record.importance,
                        "tags": list(record.tags),
                        "metadata": dict(record.metadata or {}),
                        "confidence": record.confidence,
                        "raise_on_error": True,
                        "replace_metadata": True,
                        "expected_owner": str(record.user_id),
                    },
                )
                if updated is None:
                    raise RuntimeError(f"Could not replace existing memory {record.id}")
                return "replaced", record.id, snapshot
            if options.merge_strategy != "merge":
                raise ValueError(f"Unknown merge_strategy: {options.merge_strategy!r}")
            # Merge metadata and update in place while preserving the original id.
            old_metadata = getattr(existing, "metadata", None)
            old_importance = getattr(existing, "importance", record.importance)
            old_tags = getattr(existing, "tags", None)
            if not isinstance(old_metadata, dict):
                old_metadata = snapshot.get("metadata", {}) if snapshot else {}
            if not isinstance(old_importance, (int, float)):
                old_importance = record.importance
            if not isinstance(old_tags, list):
                old_tags = snapshot.get("tags", []) if snapshot else []
            merged_metadata = {**old_metadata, **record.metadata}
            self._check_preserved_id_owner(record)
            updated = self._call_with_supported_kwargs(
                self._update_target(),
                {
                    "memory_id": record.id,
                    "text": record.text,
                    "importance": max(float(old_importance), record.importance),
                    "tags": list(set([str(tag) for tag in old_tags] + list(record.tags))),
                    "metadata": merged_metadata,
                    "confidence": record.confidence,
                    "raise_on_error": True,
                    "replace_metadata": True,
                    "expected_owner": str(record.user_id),
                },
            )
            if updated is None:
                raise RuntimeError(f"Could not merge existing memory {record.id}")
            return "merged", record.id, snapshot

        # Check for duplicates by content
        if options.skip_duplicates:
            results = self.client.recall(record.text, user_id=record.user_id, k=1)
            if results and results[0].score > 0.95:
                return "skipped", None, None

        # Import the memory, preserving supported fields when the client allows.
        remember_kwargs: dict[str, Any] = {
            "text": record.text,
            "user_id": record.user_id,
            "session_id": record.session_id,
            "type": record.type,
            "importance": record.importance,
            "tags": list(record.tags),
        }
        remember_kwargs.update(self._optional_remember_kwargs(record, options))
        if options.preserve_ids:
            # Check again right before writing with the preserved id, so a point
            # another user created since the first check isn't upserted over.
            self._check_preserved_id_owner(record)
        created = self._call_with_supported_kwargs(self._remember_target(), remember_kwargs)
        created_id = str(getattr(created, "id", record.id))
        return "imported", created_id, None

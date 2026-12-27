"""Durable per-job checkpoints for global lifecycle maintenance tasks."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

JOB_CHECKPOINT_NAMESPACE = "job_checkpoints"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_job_checkpoint_store(service: Any) -> Optional[Any]:
    """Return the service lifecycle store when it supports lifecycle_state operations."""
    store = getattr(service, "lifecycle_store", None)
    if store is None:
        return None
    if not hasattr(store, "get") or not hasattr(store, "put"):
        return None
    return store


class GlobalJobCheckpoint:
    """Resumable checkpoint state for a named global maintenance job.

    A checkpoint is marked ``running`` with completed user IDs and accumulated
    stats persisted after every user. A new invocation resumes the same
    checkpoint until it is marked ``completed``; subsequent invocations start a
    fresh run. If no durable store is available, the checkpoint degrades to an
    in-memory object without changing job behavior.
    """

    def __init__(
        self,
        job_name: str,
        store: Optional[Any] = None,
        *,
        run_id: Optional[str] = None,
        force_restart: bool = False,
    ) -> None:
        self.job_name = job_name
        self.store = store
        self.run_id = run_id
        self.state: dict[str, Any] = self._load(force_restart=force_restart)

    def _fresh(self) -> dict[str, Any]:
        return {
            "job": self.job_name,
            "status": "running",
            "run_id": self.run_id,
            "started_at": _now(),
            "updated_at": _now(),
            "completed_users": [],
            "stats": {},
        }

    def _load(self, *, force_restart: bool) -> dict[str, Any]:
        if force_restart or self.store is None:
            return self._fresh()
        try:
            stored = self.store.get(JOB_CHECKPOINT_NAMESPACE, self.job_name)
        except Exception:  # noqa: BLE001
            stored = None
        if not isinstance(stored, dict) or stored.get("job") != self.job_name:
            return self._fresh()
        if stored.get("status") != "running":
            return self._fresh()
        if not isinstance(stored.get("completed_users"), list):
            stored["completed_users"] = []
        if not isinstance(stored.get("stats"), dict):
            stored["stats"] = {}
        stored["resumed"] = True
        stored["updated_at"] = _now()
        return stored

    def is_completed(self, user_id: str) -> bool:
        return user_id in set(str(item) for item in self.state.get("completed_users", []))

    def mark_user_complete(self, user_id: str, stats: dict[str, Any]) -> None:
        completed = self.state.setdefault("completed_users", [])
        key = str(user_id)
        if key not in completed:
            completed.append(key)
        self.state["stats"] = dict(stats)
        self.state["updated_at"] = _now()
        self.save()

    def update_stats(self, stats: dict[str, Any]) -> None:
        self.state["stats"] = dict(stats)
        self.state["updated_at"] = _now()
        self.save()

    def save(self) -> None:
        if self.store is None:
            return
        try:
            self.store.put(
                JOB_CHECKPOINT_NAMESPACE,
                self.job_name,
                self.state,
            )
        except Exception:  # noqa: BLE001 - maintenance continues; next run may repeat idempotent work
            return

    def finish(self, stats: dict[str, Any]) -> dict[str, Any]:
        self.state["stats"] = dict(stats)
        self.state["status"] = "completed"
        self.state["completed_at"] = _now()
        self.state["pending_users"] = []
        self.state["updated_at"] = _now()
        self.save()
        return dict(stats)

    def fail(self, error: str, stats: dict[str, Any]) -> None:
        self.state["stats"] = dict(stats)
        self.state["last_error"] = str(error)[:500]
        self.state["updated_at"] = _now()
        self.save()

    def pending_users(self, user_ids: list[str]) -> list[str]:
        return [user_id for user_id in user_ids if not self.is_completed(user_id)]

    def finish_if_complete(
        self, user_ids: list[str], stats: dict[str, Any]
    ) -> dict[str, Any]:
        """Finish only once every enumerated user completed.

        If any user failed or was interrupted, keep the durable checkpoint in
        ``running`` state so the next invocation resumes only the pending users.
        Historical per-user errors from earlier attempts remain in the stats but
        do not keep an otherwise complete job unfinished.
        """
        pending = self.pending_users(user_ids)
        if pending:
            self.state["pending_users"] = pending
            self.fail(
                f"{len(pending)} user(s) pending: {', '.join(pending[:5])}",
                stats,
            )
            return dict(stats)
        return self.finish(stats)

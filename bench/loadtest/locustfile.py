"""Locust load-test script for public REST memory operations.

Usage (isolated/non-production data only; API key comes from environment):
    API_KEY=... USER_ID=... locust -f bench/loadtest/locustfile.py \
        --host http://127.0.0.1:8000 --headless -u 8 -r 8 -t 30s

Optional environment controls:
- ``USER_IDS``: comma-separated seeded tenant ids (default ``USER_ID``).
- ``QUERY_MODE``: ``warm`` (stable query) or ``cold`` (unique per iteration).
- ``MIXED_OPS=true``: enable weighted read/create/update/delete tasks.
- ``MEMORY_IDS_FILE``: JSON map ``{user_id: [memory_id, ...]}`` for safe
  mixed-op updates/deletes (several seeded ids consumed once per worker).
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict, deque

try:
    from locust import HttpUser, between, task
except ImportError:  # pragma: no cover - optional external load-test dependency
    HttpUser = object  # type: ignore[assignment,misc]
    between = None  # type: ignore[assignment]
    task = None  # type: ignore[assignment]


def _task(function=None, weight: int = 1):
    # Locust's ``task`` is ``@task`` for weight 1 and ``@task(weight)`` for a
    # weighted task; it returns the original function with the weight attached.
    if task is None:
        if function is None:
            return lambda fn: fn
        return function
    if function is None:
        return task(weight)  # type: ignore[no-untyped-call,no-any-return]
    return task(function)  # type: ignore[no-untyped-call,no-any-return]


class MemoryRecallUser(HttpUser):  # type: ignore[misc]
    """Issue authenticated recall and optional mixed memory operations."""

    _state_lock = threading.Lock()
    _user_counter = 0
    _seeded_ids: dict[str, deque[str]] = {}
    _seeded_loaded = False

    if between is not None:
        wait_time = between(
            float(os.getenv("LOCUST_MIN_WAIT", "0.05")),
            float(os.getenv("LOCUST_MAX_WAIT", "0.2")),
        )

    @classmethod
    def _load_seeded_ids(cls) -> None:
        with cls._state_lock:
            if cls._seeded_loaded:
                return
            cls._seeded_loaded = True
            path = os.getenv("MEMORY_IDS_FILE", "")
            if not path or not os.path.exists(path):
                return
            try:
                with open(path, encoding="utf-8") as handle:
                    raw = json.load(handle)
            except Exception:  # noqa: BLE001 - malformed load-test state skips mutations
                return
            if not isinstance(raw, dict):
                return
            cls._seeded_ids = defaultdict(
                deque,
                {
                    str(user_id): deque(str(item) for item in ids)
                    for user_id, ids in raw.items()
                    if isinstance(ids, list)
                },
            )

    def on_start(self) -> None:
        self._load_seeded_ids()
        self.api_key = os.getenv("API_KEY", "")
        user_ids = [
            value.strip()
            for value in os.getenv(
                "USER_IDS", os.getenv("USER_ID", "loadtest-user")
            ).split(",")
            if value.strip()
        ]
        with type(self)._state_lock:
            index = type(self)._user_counter
            type(self)._user_counter += 1
        self.user_id = user_ids[index % len(user_ids)] if user_ids else "loadtest-user"
        self.k = int(os.getenv("K", "5"))
        self.query = os.getenv("QUERY", "What tea does the user prefer?")
        self.query_mode = os.getenv("QUERY_MODE", "warm").lower()
        self.mixed_ops = os.getenv("MIXED_OPS", "false").lower() in {"1", "true", "yes"}
        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["X-API-Key"] = self.api_key
            self.headers["Authorization"] = f"Bearer {self.api_key}"

    def _take_memory_id(self) -> str | None:
        with type(self)._state_lock:
            ids = type(self)._seeded_ids.get(self.user_id)
            if ids:
                return ids.popleft()
        return None

    def _return_memory_id(self, memory_id: str) -> None:
        with type(self)._state_lock:
            type(self)._seeded_ids.setdefault(self.user_id, deque()).appendleft(memory_id)

    @_task(7)
    def recall(self) -> None:
        query = self.query
        if self.query_mode == "cold":
            query = f"{self.query} cold {os.getpid()}-{id(self)}-{self._take_counter()}"
        with self.client.post(
            "/v1/memories/recall",
            json={"query": query, "user_id": self.user_id, "k": self.k},
            headers=self.headers,
            catch_response=True,
            name="recall",
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            else:
                try:
                    payload = response.json()
                except Exception:  # noqa: BLE001
                    payload = []
                if not isinstance(payload, list) or not payload:
                    response.failure("empty recall response")

    def _take_counter(self) -> int:
        with type(self)._state_lock:
            value = getattr(type(self), "_iteration_counter", 0) + 1
            type(self)._iteration_counter = value
            return value

    @_task(1)
    def remember(self) -> None:
        if not self.mixed_ops:
            return
        marker = self._take_counter()
        with self.client.post(
            "/v1/memories:remember",
            json={
                "text": f"Locust load memory {marker} for {self.user_id} planning tea",
                "user_id": self.user_id,
                "session_id": "loadtest-mixed",
                "type": "fact",
            },
            headers=self.headers,
            catch_response=True,
            name="remember",
        ) as response:
            if response.status_code not in {200, 201}:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                memory_id = response.json().get("id")
            except Exception:  # noqa: BLE001
                memory_id = None
            if memory_id:
                self._return_memory_id(str(memory_id))

    @_task(1)
    def update_memory(self) -> None:
        if not self.mixed_ops:
            return
        memory_id = self._take_memory_id()
        if not memory_id:
            return
        with self.client.patch(
            "/v1/memories:update",
            json={
                "memory_id": memory_id,
                "text": f"Locust updated memory {memory_id} planning topic",
            },
            headers=self.headers,
            catch_response=True,
            name="update",
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            else:
                self._return_memory_id(memory_id)

    @_task(1)
    def delete_memory(self) -> None:
        if not self.mixed_ops:
            return
        memory_id = self._take_memory_id()
        if not memory_id:
            return
        with self.client.request(
            "DELETE",
            "/v1/memories:delete",
            json={"memory_id": memory_id, "user_id": self.user_id},
            headers=self.headers,
            catch_response=True,
            name="delete",
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")

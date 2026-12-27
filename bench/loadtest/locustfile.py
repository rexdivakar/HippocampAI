"""Locust load-test script for the public REST recall endpoint.

Usage (isolated/non-production data only; API key comes from environment):
    API_KEY=... USER_ID=... locust -f bench/loadtest/locustfile.py \
        --host http://127.0.0.1:8000 --headless -u 8 -r 8 -t 30s
"""

from __future__ import annotations

import os

try:
    from locust import HttpUser, between, task
except ImportError:  # pragma: no cover - optional external load-test dependency
    HttpUser = object  # type: ignore[assignment,misc]
    between = None  # type: ignore[assignment]
    task = None  # type: ignore[assignment]


def _task(function):
    return task(function) if task is not None else function


class MemoryRecallUser(HttpUser):  # type: ignore[misc]
    """Issue authenticated recall requests against a seeded isolated user."""

    if between is not None:
        wait_time = between(
            float(os.getenv("LOCUST_MIN_WAIT", "0.05")),
            float(os.getenv("LOCUST_MAX_WAIT", "0.2")),
        )

    def on_start(self) -> None:
        self.api_key = os.getenv("API_KEY", "")
        self.user_id = os.getenv("USER_ID", "loadtest-user")
        self.k = int(os.getenv("K", "5"))
        self.query = os.getenv("QUERY", "What tea does the user prefer?")
        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["X-API-Key"] = self.api_key
            self.headers["Authorization"] = f"Bearer {self.api_key}"

    @_task
    def recall(self) -> None:
        self.client.post(
            "/v1/memories/recall",
            json={"query": self.query, "user_id": self.user_id, "k": self.k},
            headers=self.headers,
            name="recall",
        )

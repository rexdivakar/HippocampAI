#!/usr/bin/env python3
"""Execute primary quickstart examples against disposable infrastructure.

Requires a reachable Qdrant server (default http://127.0.0.1:6333). Uses unique
disposable collections/SQLite paths and deletes only its own collections.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return json.loads(body) if body else None


def run_sdk_quickstart(qdrant_url: str, tmp: Path) -> None:
    suffix = uuid.uuid4().hex[:8]
    facts = f"quick_facts_{suffix}"
    prefs = f"quick_prefs_{suffix}"
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "")
    os.environ.update(
        {
            "QDRANT_URL": qdrant_url,
            "QDRANT_API_KEY": qdrant_api_key,
            "CACHE_BACKEND": "local",
            "LLM_PROVIDER": "none",
            "ALLOW_CLOUD": "false",
            "ENABLE_TELEMETRY": "false",
            "ENABLE_RERANKING": "false",
            "ENABLE_SPAN_VECTORS": "false",
            "SQLITE_PATH": str(tmp / f"auth_{suffix}.db"),
            "JOBS_SQLITE_PATH": str(tmp / f"jobs_{suffix}.db"),
            "LEXICAL_DB_PATH": str(tmp / f"lexical_{suffix}.db"),
            "COLLECTION_FACTS": facts,
            "COLLECTION_PREFS": prefs,
        }
    )
    from hippocampai import MemoryClient

    client = MemoryClient(
        qdrant_url=qdrant_url,
        collection_facts=facts,
        collection_prefs=prefs,
        enable_telemetry=False,
    )
    try:
        memory = client.remember(
            "Alice prefers oat milk and works remotely on Tuesdays",
            user_id="alice",
            type="preference",
            tags=["preferences", "schedule"],
        )
        results = client.recall("Where does Alice work and what does she drink?", user_id="alice", k=5)
        assert results, "quickstart recall returned no results"
        assert any("oat milk" in result.memory.text for result in results)
        updated = client.update_memory(memory.id, importance=7.0)
        assert updated is not None and updated.importance == 7.0
        assert client.delete_memory(memory.id) is True
    finally:
        try:
            from qdrant_client import QdrantClient

            qc = QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=10)
            for name in (facts, prefs, f"{facts}__span_vectors", f"{prefs}__span_vectors"):
                if qc.collection_exists(name):
                    qc.delete_collection(name)
        except Exception:
            pass
    print("PASS: SDK quickstart execute/recall/update/delete")


def run_rest_quickstart(qdrant_url: str, tmp: Path) -> None:
    suffix = uuid.uuid4().hex[:8]
    facts = f"quickrest_facts_{suffix}"
    prefs = f"quickrest_prefs_{suffix}"
    port = _free_port()
    env = {
        **os.environ,
        "QDRANT_URL": qdrant_url,
        "QDRANT_API_KEY": os.getenv("QDRANT_API_KEY", ""),
        "DEPLOYMENT_PROFILE": "standalone",
        "DB_TYPE": "sqlite",
        "CACHE_BACKEND": "local",
        "SQLITE_PATH": str(tmp / f"rest_auth_{suffix}.db"),
        "JOBS_SQLITE_PATH": str(tmp / f"rest_jobs_{suffix}.db"),
        "LEXICAL_DB_PATH": str(tmp / f"rest_lexical_{suffix}.db"),
        "COLLECTION_FACTS": facts,
        "COLLECTION_PREFS": prefs,
        "COLLECTION_SESSIONS": f"quickrest_sessions_{suffix}",
        "LLM_PROVIDER": "none",
        "ALLOW_CLOUD": "false",
        "USER_AUTH_ENABLED": "false",
        "ENABLE_RERANKING": "false",
        "ENABLE_TELEMETRY": "false",
        "ENABLE_SPAN_VECTORS": "false",
        "ENABLE_SCHEDULER": "false",
        "ENABLE_BACKGROUND_TASKS": "false",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "hippocampai.api.async_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 45
        while time.time() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"uvicorn exited early: {output[-1000:]}")
            try:
                health = _request(f"http://127.0.0.1:{port}/healthz", timeout=2)
                if isinstance(health, dict):
                    break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError("uvicorn did not become healthy")
        memory = _request(
            f"http://127.0.0.1:{port}/v1/memories:remember",
            {"text": "Alice prefers oat milk", "user_id": "alice", "type": "preference"},
        )
        assert memory.get("id")
        results = _request(
            f"http://127.0.0.1:{port}/v1/memories:recall",
            {"query": "coffee preference", "user_id": "alice", "k": 5},
        )
        assert isinstance(results, list) and results
        print("PASS: REST quickstart remember/recall")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            from qdrant_client import QdrantClient

            qc = QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=10)
            for name in (facts, prefs, f"quickrest_sessions_{suffix}"):
                if qc.collection_exists(name):
                    qc.delete_collection(name)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--sdk-only", action="store_true", help="Skip the REST smoke test")
    parser.add_argument(
        "--work-dir",
        default=os.getenv("RUNNER_TEMP") or str(Path("/tmp") / "hippocampai-quickstart"),
    )
    args = parser.parse_args(argv)
    tmp = Path(args.work_dir) / f"quickstart-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    run_sdk_quickstart(args.qdrant_url, tmp)
    if not args.sdk_only:
        run_rest_quickstart(args.qdrant_url, tmp)
    print("QUICKSTART VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

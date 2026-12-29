#!/usr/bin/env python3
"""Local isolated HTTP API + Qdrant load test substitute (Phase 91).

Starts real uvicorn API + configured local Qdrant/SQLite/Redis, seeds memories
through the public batch endpoint, runs concurrent recall load, measures
throughput/errors/latency/child CPU/RSS/disk/Qdrant index lag, restarts the API
process against the same durable state and verifies recall recovery, then
writes a JSON artifact. For isolated/non-production data only; credentials come
from the environment and are never written to the artifact.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Optional

import requests


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(base_url: str, timeout: float = 90.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            response = requests.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.25)
    return False


def _start_server(
    port: int,
    env_overrides: dict[str, str],
    log_path: Path,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env.update(env_overrides)
    log_file = log_path.open("ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "hippocampai.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if not _wait_health(f"http://127.0.0.1:{port}"):
        proc.terminate()
        raise RuntimeError("API server did not become healthy")
    return proc


def _stop_server(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001
        proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:  # noqa: BLE001
            proc.kill()
        proc.wait(timeout=5)


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * len(ordered) + 0.5) - 1))
    return float(ordered[index])


def _qdrant_points(
    qdrant_url: str, api_key: str, collections: list[str]
) -> Optional[int]:
    """Return the total indexed point count across the configured collections."""
    try:
        headers = {"api-key": api_key} if api_key else {}
        total = 0
        for collection in collections:
            response = requests.get(
                f"{qdrant_url.rstrip('/')}/collections/{collection}",
                headers=headers,
                timeout=3,
            )
            if response.status_code != 200:
                return None
            total += int(response.json()["result"].get("points_count") or 0)
        return total
    except Exception:  # noqa: BLE001
        return None


def run_loadtest(args: argparse.Namespace) -> dict[str, Any]:
    port = _free_port()
    workdir = Path(args.state_dir).expanduser().resolve() if args.state_dir else Path(
        tempfile.mkdtemp(prefix="hippocampai-load-")
    )
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "api.log"
    namespace = args.namespace or f"p91load_{uuid.uuid4().hex[:8]}"
    user_id = args.user_id
    env_overrides = {
        "PYTHONPATH": os.pathsep.join(
            [str(Path(__file__).resolve().parents[2] / "src"), str(Path.cwd())]
        ),
        "SQLITE_PATH": str(workdir / "auth.db"),
        "COLLECTION_FACTS": f"{namespace}_f",
        "COLLECTION_PREFS": f"{namespace}_p",
        "COLLECTION_SESSIONS": f"{namespace}_s",
        "QDRANT_URL": args.qdrant_url,
        "QDRANT_API_KEY": os.getenv("QDRANT_API_KEY", ""),
        "REDIS_URL": os.getenv("REDIS_URL", "redis://127.0.0.1:6399/0"),
        "CACHE_BACKEND": "local",
        "AUTH_ENABLED": "false",
        "USER_AUTH_ENABLED": "false",
        "ALLOW_CLOUD": "false",
        "LLM_PROVIDER": "none",
        "ENABLE_TELEMETRY": "false",
        "ENABLE_SPAN_VECTORS": "false",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if args.embed_device:
        env_overrides["EMBED_DEVICE"] = args.embed_device
    if args.rerank_device:
        env_overrides["RERANK_DEVICE"] = args.rerank_device

    proc = _start_server(port, env_overrides, log_path)
    base_url = f"http://127.0.0.1:{port}"
    seed_response = None
    try:
        seed_payload = {
            "memories": [
                {
                    "text": f"Load memory {i}: user prefers tea, planning topic {i % 11}",
                    "user_id": user_id,
                    "session_id": f"session-{i % 7}",
                    "type": "fact",
                }
                for i in range(args.seed_memories)
            ]
        }
        seed_started = time.perf_counter()
        response = requests.post(
            f"{base_url}/v1/memories/batch", json=seed_payload, timeout=120
        )
        response.raise_for_status()
        seed_response = response.json()
        seed_duration = time.perf_counter() - seed_started
        if not isinstance(seed_response, list) or len(seed_response) != args.seed_memories:
            raise RuntimeError(f"Unexpected seed response: {seed_response!r}")
        # Qdrant index lag: wait for seeded point count to reach the requested count.
        expected_points = args.seed_memories
        collections = [
            f"{namespace}_f",
            f"{namespace}_p",
            f"{namespace}_s",
        ]
        lag_start = time.perf_counter()
        points = _qdrant_points(
            args.qdrant_url, os.getenv("QDRANT_API_KEY", ""), collections
        )
        while (
            points is not None
            and points < expected_points
            and time.perf_counter() - lag_start < 30
        ):
            time.sleep(0.1)
            points = _qdrant_points(
                args.qdrant_url, os.getenv("QDRANT_API_KEY", ""), collections
            )
        index_lag_ms = (time.perf_counter() - lag_start) * 1000.0
        # Warm-up request.
        requests.post(
            f"{base_url}/v1/memories:recall",
            json={"query": "tea planning topic", "user_id": user_id, "k": args.k},
            timeout=30,
        ).raise_for_status()
        latencies: list[float] = []
        errors: list[str] = []
        non_empty_responses = 0
        statuses: dict[str, int] = {}

        def worker(
            _index: int,
        ) -> tuple[list[float], list[str], dict[str, int], int]:
            session = requests.Session()
            local_latencies: list[float] = []
            local_errors: list[str] = []
            local_statuses: dict[str, int] = {}
            local_non_empty = 0
            for req_index in range(args.requests_per_worker):
                started = time.perf_counter()
                try:
                    resp = session.post(
                        f"{base_url}/v1/memories:recall",
                        json={
                            "query": f"tea planning topic {req_index % 11}",
                            "user_id": user_id,
                            "k": args.k,
                        },
                        timeout=60,
                    )
                    elapsed = (time.perf_counter() - started) * 1000.0
                    code = str(resp.status_code)
                    local_statuses[code] = local_statuses.get(code, 0) + 1
                    if resp.status_code == 200:
                        local_latencies.append(elapsed)
                        if resp.json():
                            local_non_empty += 1
                    else:
                        local_errors.append(f"HTTP {resp.status_code}: {resp.text[:200]}")
                except Exception as exc:  # noqa: BLE001
                    local_errors.append(f"{type(exc).__name__}: {exc}")
            return local_latencies, local_errors, local_statuses, local_non_empty

        load_started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for (
                local_latencies,
                local_errors,
                local_statuses,
                local_non_empty,
            ) in pool.map(worker, range(args.concurrency)):
                latencies.extend(local_latencies)
                errors.extend(local_errors)
                non_empty_responses += local_non_empty
                for code, count in local_statuses.items():
                    statuses[code] = statuses.get(code, 0) + count
        load_duration = time.perf_counter() - load_started
        disk_bytes = _dir_size(workdir)
        # Recovery: stop and restart the API process against the same durable state.
        _stop_server(proc)
        proc = _start_server(port, env_overrides, log_path)
        recovery_started = time.perf_counter()
        recovery_response = requests.post(
            f"{base_url}/v1/memories:recall",
            json={"query": "tea planning topic", "user_id": user_id, "k": args.k},
            timeout=60,
        )
        recovery_ms = (time.perf_counter() - recovery_started) * 1000.0
        recovery_ok = recovery_response.status_code == 200 and bool(recovery_response.json())
        child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        total_requests = args.concurrency * args.requests_per_worker
        result: dict[str, Any] = {
            "schema_version": 1,
            "name": args.name,
            "status": "MEASURED",
            "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "environment": {
                "platform": f"{sys.platform} {os.uname().machine}",
                "api": f"uvicorn hippocampai.api.app:app on 127.0.0.1:{port}",
                "qdrant": args.qdrant_url,
                "redis": "local/configured REDIS_URL",
                "cache_backend": "local",
                "llm_provider": "none",
                "span_vectors": False,
            },
            "workload": {
                "seeded_memories": args.seed_memories,
                "seed_endpoint": "/v1/memories/batch",
                "endpoint": "/v1/memories:recall",
                "concurrency_workers": args.concurrency,
                "requests_per_worker": args.requests_per_worker,
                "total_requests": total_requests,
                "query_top_k": args.k,
            },
            "results": {
                "successful_responses": int(len(latencies)),
                "non_empty_recall_responses": non_empty_responses,
                "errors": len(errors),
                "status_codes": statuses,
                "wall_sec": round(load_duration, 3),
                "throughput_rps": round(len(latencies) / max(load_duration, 1e-9), 2),
                "latency_mean_ms": round(mean(latencies), 2) if latencies else None,
                "latency_p50_ms": round(_percentile(latencies, 50), 2) if latencies else None,
                "latency_p95_ms": round(_percentile(latencies, 95), 2) if latencies else None,
                "latency_p99_ms": round(_percentile(latencies, 99), 2) if latencies else None,
                "seed_duration_sec": round(seed_duration, 3),
                "seeded_response_count": len(seed_response),
                "qdrant_points_after_seed": points,
                "index_lag_ms": round(index_lag_ms, 2),
                "sqlite_state_disk_bytes": disk_bytes,
                "child_cpu_user_sec": round(child_usage.ru_utime, 3),
                "child_cpu_system_sec": round(child_usage.ru_stime, 3),
                "child_peak_rss_bytes": int(child_usage.ru_maxrss),
                "recovery_restart_ok": bool(recovery_ok),
                "recovery_recall_ms": round(recovery_ms, 2),
            },
            "errors_sample": errors[:5],
            "notes": [
                "Real local uvicorn API + real local Qdrant/SQLite; isolated disposable state and collections.",
                "Restart recovery reuses the same SQLite state/collections after graceful server stop.",
                "This is a local isolated substitute for missing k6/Locust generators, not a production capacity SLA.",
            ],
        }
        if args.keep_state:
            result["state_dir"] = str(workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
        return result
    finally:
        if proc.poll() is None:
            _stop_server(proc)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", default="phase91-local-api-loadtest")
    args_out = parser.parse_args(argv)
    args_out.qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    args_out.user_id = os.getenv("USER_ID", "loadtest-user")
    args_out.concurrency = int(os.getenv("CONCURRENCY", "8"))
    args_out.requests_per_worker = int(os.getenv("REQUESTS_PER_WORKER", "25"))
    args_out.seed_memories = int(os.getenv("SEED_MEMORIES", "100"))
    args_out.k = int(os.getenv("K", "5"))
    args_out.state_dir = os.getenv("STATE_DIR")
    args_out.namespace = os.getenv("LOAD_NAMESPACE")
    args_out.embed_device = os.getenv("EMBED_DEVICE")
    args_out.rerank_device = os.getenv("RERANK_DEVICE")
    args_out.keep_state = os.getenv("KEEP_STATE") == "1"
    result = run_loadtest(args_out)
    out_path = Path(args_out.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["results"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

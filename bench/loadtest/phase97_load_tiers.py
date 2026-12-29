#!/usr/bin/env python3
"""Phase 97 isolated real-API load tiers with k6 and Locust.

Starts fresh disposable local state (SQLite + local Qdrant collections), seeds
one of the requested scale tiers, drives the public async REST API with real
k6 and Locust binaries when available, scrapes Prometheus cache metrics and
records server CPU/RSS, latency percentiles, errors, index lag and restart
recovery. Never touches production data; credentials come from the environment
and are never written to the artifact.

Tier seeding modes:
- ``sdk`` (1K/10K): real MemoryClient batch ingestion path before starting the
  API server, so API reads exercise durable Qdrant/SQLite/lexical state.
- ``synthetic_qdrant`` (100K): deterministic synthetic vectors/payloads
  uploaded directly to local Qdrant because full model ingestion of 100K
  records exceeds the interactive local-run budget. Read/scale data only; it
  is not an ingestion throughput certification and its output says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(base_url: str, timeout: float = 120.0) -> bool:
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
    *,
    app_target: str = "hippocampai.api.async_app:app",
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env.update(env_overrides)
    log_file = log_path.open("ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            app_target,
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
        _stop_server(proc)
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
    try:
        headers = {"api-key": api_key} if api_key else {}
        total = 0
        for collection in collections:
            response = requests.get(
                f"{qdrant_url.rstrip('/')}/collections/{collection}",
                headers=headers,
                timeout=5,
            )
            if response.status_code != 200:
                return None
            total += int(response.json()["result"].get("points_count") or 0)
        return total
    except Exception:  # noqa: BLE001
        return None


def _parse_cpu_time(value: str) -> float:
    parts = value.strip().split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return 0.0
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60.0 + number
    return seconds


def _sample_server_process(pids: list[int]) -> tuple[float, float]:
    """Return (cumulative CPU seconds, RSS bytes) for server child PIDs."""
    if not pids:
        return 0.0, 0.0
    try:
        output = subprocess.check_output(
            ["ps", "-o", "pid=,time=,rss=", "-p", ",".join(str(pid) for pid in pids)],
            text=True,
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        return 0.0, 0.0
    cpu = 0.0
    rss_kb = 0.0
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        cpu += _parse_cpu_time(fields[1])
        try:
            rss_kb += float(fields[2])
        except ValueError:
            continue
    return cpu, rss_kb * 1024.0


class _ServerMonitor:
    def __init__(self, pids: list[int], interval: float = 0.2) -> None:
        self.pids = pids
        self.interval = interval
        self.peak_rss_bytes = 0.0
        self.cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            cpu, rss = _sample_server_process(self.pids)
            self.cpu_samples.append(cpu)
            self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def cpu_delta_sec(self) -> float:
        if not self.cpu_samples:
            return 0.0
        return max(0.0, max(self.cpu_samples) - min(self.cpu_samples))


def _scrape_cache_metrics(base_urls: list[str]) -> dict[str, float]:
    """Sum query-cache hit/miss counters across all server workers."""
    hits = 0.0
    misses = 0.0
    cache_metrics_found = False
    pattern = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)\{([^}]*)\}\s+([0-9.eE+-]+)$")
    for base_url in base_urls:
        try:
            response = requests.get(f"{base_url}/metrics", timeout=10)
            if response.status_code != 200:
                continue
        except Exception:  # noqa: BLE001
            continue
        for line in response.text.splitlines():
            match = pattern.match(line.strip())
            if not match:
                continue
            name, labels, value = match.groups()
            if 'cache_type="query"' not in labels:
                continue
            if name == "hippocampai_cache_hits_total":
                hits += float(value)
                cache_metrics_found = True
            elif name == "hippocampai_cache_misses_total":
                misses += float(value)
                cache_metrics_found = True
    return {
        "hits": hits,
        "misses": misses,
        "available": float(cache_metrics_found),
    }


def _run_k6(
    *,
    binary: str,
    script: Path,
    output_dir: Path,
    cases: list[dict[str, Any]],
    env: dict[str, str],
    log_path: Path,
) -> dict[str, Any]:
    summary_path = output_dir / f"{cases[0]['case']}_k6_summary.json"
    environment = os.environ.copy()
    environment.update(env)
    command = [
        binary,
        "run",
        "--summary-export",
        str(summary_path),
        "--summary-trend-stats",
        "avg,min,med,p(90),p(95),p(99),max",
        "--quiet",
        str(script),
    ]
    started = time.perf_counter()
    proc = subprocess.run(
        command,
        env=environment,
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    duration = time.perf_counter() - started
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            summary = {}
    metrics = summary.get("metrics") or {}
    requests_metric = metrics.get("http_reqs") or {}
    checks_metric = metrics.get("checks") or {}
    non_empty_metric = metrics.get("recall_non_empty") or {}
    failed_metric = metrics.get("http_req_failed") or {}
    duration_metric = metrics.get("http_req_duration") or {}
    parsed = {
        "requests": int(requests_metric.get("count") or 0),
        "request_rate_rps": round(float(requests_metric.get("rate") or 0.0), 2),
        "checks_failed": int(checks_metric.get("fails") or 0),
        "checks_passed": int(checks_metric.get("passes") or 0),
        "non_empty_recall": int(non_empty_metric.get("count") or 0),
        "http_error_rate": float(failed_metric.get("value") or 0.0),
        "latency_avg_ms": round(float(duration_metric.get("avg") or 0.0), 2),
        "latency_p50_ms": round(float(duration_metric.get("med") or 0.0), 2),
        "latency_p95_ms": round(float(duration_metric.get("p(95)") or 0.0), 2),
        "latency_p99_ms": round(float(duration_metric.get("p(99)") or 0.0), 2),
        "latency_max_ms": round(float(duration_metric.get("max") or 0.0), 2),
        "thresholds_exit_ok": proc.returncode == 0,
    }
    return {
        "generator": "k6",
        "exit_code": proc.returncode,
        "duration_sec": round(duration, 3),
        "summary_file": summary_path.name,
        "parsed": parsed,
        "summary": summary,
        "metrics": metrics,
        "stdout_tail": proc.stdout[-1500:],
        "stderr_tail": proc.stderr[-1500:],
    }


def _run_locust(
    *,
    locust_pythonpath: str,
    script: Path,
    host: str,
    output_dir: Path,
    case_name: str,
    env: dict[str, str],
    log_path: Path,
    users: int,
    spawn_rate: int,
    duration: str,
) -> dict[str, Any]:
    prefix = output_dir / f"{case_name}_locust"
    environment = os.environ.copy()
    environment.update(env)
    pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        [part for part in (locust_pythonpath, pythonpath) if part]
    )
    command = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(script),
        "--host",
        host,
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        duration,
        "--csv",
        str(prefix),
        "--only-summary",
        "--exit-code-on-error",
        "0",
    ]
    started = time.perf_counter()
    proc = subprocess.run(
        command,
        env=environment,
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    wall = time.perf_counter() - started
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    stats_rows: list[dict[str, str]] = []
    stats_file = prefix.with_name(prefix.name + "_stats.csv")
    if stats_file.exists():
        with stats_file.open(encoding="utf-8") as handle:
            stats_rows = list(csv.DictReader(handle))
    aggregated: dict[str, str] = {}
    endpoints: list[dict[str, str]] = []
    for row in stats_rows:
        if (row.get("Name") or "").strip() == "Aggregated":
            aggregated = row
        else:
            endpoints.append(row)
    failures_file = prefix.with_name(prefix.name + "_failures.csv")
    failure_rows = 0
    if failures_file.exists():
        with failures_file.open(encoding="utf-8") as handle:
            failure_rows = max(0, sum(1 for _ in csv.DictReader(handle)) - 1)
    return {
        "generator": "locust",
        "exit_code": proc.returncode,
        "wall_sec": round(wall, 3),
        "stats_file": stats_file.name,
        "aggregated": aggregated,
        "endpoints": endpoints,
        "failure_rows": failure_rows,
        "stdout_tail": proc.stdout[-1000:],
        "stderr_tail": proc.stderr[-1000:],
    }


def _seed_sdk(
    *,
    total: int,
    tenants: int,
    batch_size: int,
    env_overrides: dict[str, str],
    state_dir: Path,
) -> dict[str, Any]:
    ids_file = state_dir / "seeded_memory_ids.json"
    helper = r"""
import json, os, sys, time
from collections import defaultdict
from hippocampai.client import MemoryClient
from hippocampai.config import Config
total = int(sys.argv[1]); tenants = int(sys.argv[2]); batch = int(sys.argv[3]); ids_file = sys.argv[4]; seed_limit = int(sys.argv[5])
client = MemoryClient(config=Config(_env_file=None), llm_provider="none", allow_cloud=False)
started = time.perf_counter()
ids = defaultdict(list)
created = 0
for tenant in range(tenants):
    tenant_user = f"load-tenant-{tenant}"
    per_tenant = total // tenants + (1 if tenant < total % tenants else 0)
    for start in range(0, per_tenant, batch):
        count = min(batch, per_tenant - start)
        offset = sum(total // tenants + (1 if t < total % tenants else 0) for t in range(tenant)) + start
        payloads = []
        for j in range(count):
            idx = offset + j
            payloads.append({
                "text": f"Load memory {idx}: tenant {tenant} prefers tea planning topic {idx % 11} marker {idx % 97}",
                "user_id": tenant_user,
                "session_id": f"session-{idx % 13}",
                "type": "fact",
                "importance": 5.0,
                "tags": ["loadtest"],
            })
        memories = client.add_memories(payloads, tenant_user)
        created += len(memories)
        if len(ids[tenant_user]) < seed_limit:
            for memory in memories:
                mid = getattr(memory, "id", None)
                if mid and len(ids[tenant_user]) < seed_limit:
                    ids[tenant_user].append(str(mid))
duration = time.perf_counter() - started
with open(ids_file, "w", encoding="utf-8") as handle:
    json.dump(dict(ids), handle)
print(json.dumps({"records": created, "duration_sec": duration, "records_per_sec": created / max(duration, 1e-9), "ids_per_tenant": {k: len(v) for k, v in ids.items()}}))
"""
    env = os.environ.copy()
    env.update(env_overrides)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            helper,
            str(total),
            str(tenants),
            str(batch_size),
            str(ids_file),
            "100",
        ],
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SDK seeding failed (exit {proc.returncode}): {proc.stderr[-2000:]}"
        )
    stats = json.loads(proc.stdout.strip().splitlines()[-1])
    stats["mode"] = "sdk_batch_add_memories"
    return stats


def _seed_synthetic_qdrant(
    *,
    total: int,
    tenants: int,
    env_overrides: dict[str, str],
    state_dir: Path,
) -> dict[str, Any]:
    ids_file = state_dir / "seeded_memory_ids.json"
    helper = r"""
import json, sys, time, uuid
from datetime import datetime, timezone
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
url = sys.argv[1]; total = int(sys.argv[2]); tenants = int(sys.argv[3]); ids_file = sys.argv[4]
facts = sys.argv[5]; prefs = sys.argv[6]; sessions = sys.argv[7]
client = QdrantClient(url=url, timeout=60)
for name in (facts, prefs, sessions):
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=VectorParams(size=384, distance=Distance.COSINE))
rng = np.random.default_rng(97)
now = datetime.now(timezone.utc).isoformat()
ids = {f"load-tenant-{t}": [] for t in range(tenants)}
started = time.perf_counter()
batch_size = 500
for start in range(0, total, batch_size):
    count = min(batch_size, total - start)
    vectors = rng.normal(size=(count, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    points = []
    for offset in range(count):
        idx = start + offset
        tenant = idx % tenants
        user_id = f"load-tenant-{tenant}"
        memory_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"phase97-load:{idx}"))
        payload = {
            "id": memory_id,
            "text": f"Load memory {idx}: tenant {tenant} prefers tea planning topic {idx % 11} marker {idx % 97}",
            "user_id": user_id,
            "session_id": f"session-{idx % 13}",
            "type": "fact",
            "importance": 5.0,
            "confidence": 0.9,
            "tags": ["loadtest"],
            "created_at": now,
            "updated_at": now,
            "metadata": {},
            "is_deleted": False,
            "is_archived": False,
        }
        points.append(PointStruct(id=memory_id, vector=vectors[offset].tolist(), payload=payload))
        if len(ids[user_id]) < 100:
            ids[user_id].append(memory_id)
    client.upsert(collection_name=facts, points=points, wait=True)
duration = time.perf_counter() - started
with open(ids_file, "w", encoding="utf-8") as handle:
    json.dump(ids, handle)
counts = {}
for name in (facts, prefs, sessions):
    info = client.get_collection(name)
    counts[name] = int(getattr(info, "points_count", 0) or 0)
print(json.dumps({"records": sum(counts.values()), "duration_sec": duration, "records_per_sec": sum(counts.values()) / max(duration, 1e-9), "collection_points": counts}))
"""
    env = os.environ.copy()
    env.update(env_overrides)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            helper,
            env_overrides["QDRANT_URL"],
            str(total),
            str(tenants),
            str(ids_file),
            env_overrides["COLLECTION_FACTS"],
            env_overrides["COLLECTION_PREFS"],
            env_overrides["COLLECTION_SESSIONS"],
        ],
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Synthetic seeding failed (exit {proc.returncode}): {proc.stderr[-2000:]}"
        )
    stats = json.loads(proc.stdout.strip().splitlines()[-1])
    stats["mode"] = "synthetic_qdrant_vectors"
    return stats


def _warmup(tenants: list[str], base_urls: list[str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, user_id in enumerate(tenants):
        base_url = base_urls[index % len(base_urls)]
        started = time.perf_counter()
        response = requests.post(
            f"{base_url}/v1/memories/recall",
            json={
                "query": "tea planning topic 0",
                "user_id": user_id,
                "k": 5,
            },
            timeout=180,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        results.append(
            {
                "user_id": user_id,
                "base_url": base_url,
                "status": response.status_code,
                "latency_ms": round(elapsed, 2),
                "non_empty": bool(response.ok and response.json()),
            }
        )
    return results


def run_tier(args: argparse.Namespace) -> dict[str, Any]:
    tier = int(args.tier)
    if tier not in {1000, 10000, 100000}:
        raise SystemExit(
            "This local runner executes measured tiers 1K/10K/100K only; "
            "1M/10M require separate infrastructure and are recorded as BLOCKED."
        )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dir = Path(
        args.state_dir
        or tempfile.mkdtemp(prefix=f"hippocampai-phase97-{tier}-")
    ).expanduser().resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / "api.log"
    namespace = args.namespace or f"p97_{tier}_{uuid.uuid4().hex[:8]}"
    tenants = int(args.tenants or 4)
    user_ids = [f"load-tenant-{index}" for index in range(tenants)]
    repo_root = Path(__file__).resolve().parents[2]
    env_overrides = {
        "PYTHONPATH": os.pathsep.join([str(repo_root / "src"), str(repo_root)]),
        "SQLITE_PATH": str(state_dir / "auth.db"),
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
        "ENABLE_SCHEDULER": "false",
        "ENABLE_BACKGROUND_TASKS": "false",
    }
    if args.embed_device:
        env_overrides["EMBED_DEVICE"] = args.embed_device
    if args.rerank_device:
        env_overrides["RERANK_DEVICE"] = args.rerank_device

    seed_mode = args.seed_mode
    if seed_mode == "auto":
        seed_mode = "synthetic_qdrant" if tier >= 100000 else "sdk"
    collections = [
        env_overrides["COLLECTION_FACTS"],
        env_overrides["COLLECTION_PREFS"],
        env_overrides["COLLECTION_SESSIONS"],
    ]

    procs: list[subprocess.Popen[bytes]] = []
    base_urls: list[str] = []
    if seed_mode == "sdk":
        seed_stats = _seed_sdk(
            total=tier,
            tenants=tenants,
            batch_size=args.seed_batch_size,
            env_overrides=env_overrides,
            state_dir=state_dir,
        )
    elif seed_mode == "synthetic_qdrant":
        seed_stats = _seed_synthetic_qdrant(
            total=tier,
            tenants=tenants,
            env_overrides=env_overrides,
            state_dir=state_dir,
        )
    else:
        raise SystemExit(f"Unknown seed mode: {seed_mode}")
    seed_end = time.perf_counter()
    points = _qdrant_points(
        args.qdrant_url, os.getenv("QDRANT_API_KEY", ""), collections
    )
    expected_points = int(seed_stats.get("records", tier))
    while (
        points is not None
        and points < expected_points
        and time.perf_counter() - seed_end < 60
    ):
        time.sleep(0.1)
        points = _qdrant_points(
            args.qdrant_url, os.getenv("QDRANT_API_KEY", ""), collections
        )
    index_lag_ms = max(0.0, (time.perf_counter() - seed_end) * 1000.0)

    server_workers = int(args.api_workers or 1)
    if seed_mode == "synthetic_qdrant":
        server_workers = min(server_workers, int(args.synthetic_api_workers or 1))
    server_workers = max(1, server_workers)
    try:
        for _ in range(max(1, server_workers)):
            port = _free_port()
            proc = _start_server(port, env_overrides, log_path)
            procs.append(proc)
            base_urls.append(f"http://127.0.0.1:{port}")
        monitor = _ServerMonitor([proc.pid for proc in procs])
        monitor.start()
        monitor_started = _sample_server_process([proc.pid for proc in procs])

        warmup_results = _warmup(user_ids, base_urls)
        scenarios: dict[str, Any] = {}
        k6_bin = args.k6_bin or os.getenv("K6_BIN") or shutil.which("k6")
        locust_pythonpath = args.locust_pythonpath or os.getenv("LOCUST_PYTHONPATH", "")
        scenario_duration = str(args.scenario_duration or "10s")
        p95_threshold = str(args.p95_threshold or 300)

        def run_read_scenario(name: str, query_mode: str) -> dict[str, Any]:
            if not k6_bin:
                return {"status": "BLOCKED", "reason": "k6 binary not available"}
            before_metrics = _scrape_cache_metrics(base_urls)
            before_cpu, _ = _sample_server_process([proc.pid for proc in procs])
            k6_env = {
                "API_URLS": ",".join(base_urls),
                "USER_IDS": ",".join(user_ids),
                "QUERY_MODE": query_mode,
                "QUERY": "What tea does the user prefer planning topic?",
                "K": str(args.k),
                "VUS": str(args.vus),
                "DURATION": scenario_duration,
                "PAUSE": str(args.pause),
                "P95_THRESHOLD": p95_threshold,
            }
            result = _run_k6(
                binary=str(k6_bin),
                script=repo_root / "bench/loadtest/k6_retrieval.js",
                output_dir=output_dir,
                cases=[{"case": name}],
                env=k6_env,
                log_path=output_dir / f"{name}_k6.log",
            )
            after_metrics = _scrape_cache_metrics(base_urls)
            after_cpu, _ = _sample_server_process([proc.pid for proc in procs])
            result["cache"] = {
                "hits_delta": max(0.0, after_metrics["hits"] - before_metrics["hits"]),
                "misses_delta": max(
                    0.0, after_metrics["misses"] - before_metrics["misses"]
                ),
                "metrics_available": bool(after_metrics["available"]),
            }
            total_lookups = (
                result["cache"]["hits_delta"] + result["cache"]["misses_delta"]
            )
            result["cache"]["hit_rate"] = (
                round(result["cache"]["hits_delta"] / total_lookups, 4)
                if total_lookups > 0
                else None
            )
            result["server_cpu_delta_sec"] = round(max(0.0, after_cpu - before_cpu), 3)
            return result

        scenarios["k6_cold"] = run_read_scenario("k6_cold", "cold")
        scenarios["k6_warm"] = run_read_scenario("k6_warm", "warm")

        mixed_supported = seed_mode == "sdk"
        sqlite_multi_worker_write_note = None
        if not locust_pythonpath:
            scenarios["locust_mixed" if mixed_supported else "locust_read"] = {
                "status": "BLOCKED",
                "reason": "Locust package path (--locust-pythonpath) not provided",
            }
        else:
            mixed = bool(mixed_supported and args.mixed_ops)
            case_name = "locust_mixed" if mixed else "locust_read"
            before_metrics = _scrape_cache_metrics(base_urls)
            before_cpu, _ = _sample_server_process([proc.pid for proc in procs])
            locust_env = {
                "USER_IDS": ",".join(user_ids),
                "MEMORY_IDS_FILE": str(state_dir / "seeded_memory_ids.json")
                if mixed
                else "",
                "QUERY_MODE": "warm",
                "QUERY": "What tea does the user prefer planning topic?",
                "K": str(args.k),
                "MIXED_OPS": "true" if mixed else "false",
                "LOCUST_MIN_WAIT": str(args.pause),
                "LOCUST_MAX_WAIT": str(max(args.pause, 0.05)),
            }
            result = _run_locust(
                locust_pythonpath=locust_pythonpath,
                script=repo_root / "bench/loadtest/locustfile.py",
                host=base_urls[0],
                output_dir=output_dir,
                case_name=case_name,
                env=locust_env,
                log_path=output_dir / f"{case_name}_locust.log",
                users=int(args.locust_users),
                spawn_rate=int(args.locust_users),
                duration=scenario_duration,
            )
            after_metrics = _scrape_cache_metrics(base_urls)
            after_cpu, _ = _sample_server_process([proc.pid for proc in procs])
            result["cache"] = {
                "hits_delta": max(0.0, after_metrics["hits"] - before_metrics["hits"]),
                "misses_delta": max(
                    0.0, after_metrics["misses"] - before_metrics["misses"]
                ),
                "metrics_available": bool(after_metrics["available"]),
            }
            lookups = result["cache"]["hits_delta"] + result["cache"]["misses_delta"]
            result["cache"]["hit_rate"] = (
                round(result["cache"]["hits_delta"] / lookups, 4) if lookups else None
            )
            result["mixed_ops"] = mixed
            result["api_worker_processes"] = len(base_urls)
            result["server_cpu_delta_sec"] = round(max(0.0, after_cpu - before_cpu), 3)
            scenarios[case_name] = result

        # Graceful restart against the same durable state/collections.
        for proc in procs:
            _stop_server(proc)
        procs = []
        port = _free_port()
        proc = _start_server(port, env_overrides, log_path)
        procs.append(proc)
        monitor.pids = [proc.pid]
        recovery_url = f"http://127.0.0.1:{port}"
        recovery_started = time.perf_counter()
        recovery_response = requests.post(
            f"{recovery_url}/v1/memories/recall",
            json={"query": "tea planning topic 0", "user_id": user_ids[0], "k": 5},
            timeout=180,
        )
        recovery_ms = (time.perf_counter() - recovery_started) * 1000.0
        recovery = {
            "restart_ok": bool(recovery_response.status_code == 200),
            "non_empty": bool(recovery_response.ok and recovery_response.json()),
            "latency_ms": round(recovery_ms, 2),
        }
        monitor.stop()
        monitor_end_cpu, _ = _sample_server_process([proc.pid for proc in procs])
        scenario_cpu = sum(
            float(scenario.get("server_cpu_delta_sec", 0.0) or 0.0)
            for scenario in scenarios.values()
            if isinstance(scenario, dict)
        )
        server_cpu_sec = max(
            monitor.cpu_delta_sec(),
            scenario_cpu,
            max(0.0, monitor_end_cpu - monitor_started[0]),
        )
        disk_bytes = _dir_size(state_dir)
        qdrant_points = _qdrant_points(
            args.qdrant_url, os.getenv("QDRANT_API_KEY", ""), collections
        )

        def command_version(command: list[str]) -> Optional[str]:
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=10, check=False
                )
                text = (result.stdout + result.stderr).strip()
                return text.splitlines()[0] if text else None
            except Exception:  # noqa: BLE001
                return None

        artifact: dict[str, Any] = {
            "schema_version": 1,
            "phase": 97,
            "status": "MEASURED",
            "tier": tier,
            "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "seed": {
                **seed_stats,
                "mode": seed_mode,
                "tenants": tenants,
                "tenant_user_ids": user_ids,
                "qdrant_points_after_seed": points,
                "qdrant_points_final": qdrant_points,
                "index_lag_ms": round(index_lag_ms, 2),
            },
            "environment": {
                "platform": f"{sys.platform} {os.uname().machine}",
                "api": "uvicorn hippocampai.api.async_app:app on 127.0.0.1",
                "api_worker_processes": server_workers,
                "qdrant": args.qdrant_url,
                "cache_backend": "local",
                "llm_provider": "none",
                "span_vectors": False,
                "mixed_ops_supported": mixed_supported,
                "sqlite_multi_worker_write_note": sqlite_multi_worker_write_note,
            },
            "generators": {
                "k6_binary": str(k6_bin) if k6_bin else None,
                "k6_version": command_version([str(k6_bin), "version"]) if k6_bin else None,
                "locust_pythonpath": locust_pythonpath or None,
                "locust_version": command_version(
                    [sys.executable, "-m", "locust", "--version"]
                )
                if locust_pythonpath
                else None,
            },
            "workload": {
                "vus": int(args.vus),
                "locust_users": int(args.locust_users),
                "scenario_duration": scenario_duration,
                "query_k": int(args.k),
                "pause_sec": float(args.pause),
            },
            "warmup": warmup_results,
            "scenarios": scenarios,
            "recovery": recovery,
            "resources": {
                "server_cpu_sec": round(server_cpu_sec, 3),
                "server_peak_rss_bytes": int(monitor.peak_rss_bytes),
                "sqlite_and_files_disk_bytes": disk_bytes,
            },
            "notes": [
                note for note in [
                "Isolated disposable local SQLite + local Qdrant collections; no production data or secrets.",
                "1K/10K tiers use the production SDK batch ingestion path before starting the API server; 100K uses deterministic synthetic Qdrant vectors (scale/read only, not ingestion certification).",
                "Cache hit/miss deltas come from Prometheus query-cache counters scraped before/after each scenario; unavailable counters are reported honestly.",
                "k6 cold uses unique queries per iteration; warm repeats a stable query per tenant.",
                sqlite_multi_worker_write_note,
                "1M/10M tiers are blocked by local machine capacity and are not fabricated.",
                "Server CPU/RSS are sampled child-process ps values; they include API server processes only, not load generators.",
                ] if note
            ],
        }
        return artifact
    finally:
        for proc in procs:
            if proc.poll() is None:
                _stop_server(proc)
        try:
            from qdrant_client import QdrantClient

            qdrant = QdrantClient(url=args.qdrant_url, timeout=10)
            for collection in [
                *collections,
                f"{env_overrides['COLLECTION_FACTS']}_locks",
            ]:
                try:
                    qdrant.delete_collection(collection)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        if args.keep_state:
            pass
        else:
            shutil.rmtree(state_dir, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, type=int, choices=[1000, 10000, 100000])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--seed-mode", choices=["auto", "sdk", "synthetic_qdrant"], default="auto")
    parser.add_argument("--seed-batch-size", type=int, default=128)
    parser.add_argument("--tenants", type=int, default=4)
    parser.add_argument("--api-workers", type=int, default=2)
    parser.add_argument("--synthetic-api-workers", type=int, default=1)
    parser.add_argument("--vus", type=int, default=8)
    parser.add_argument("--locust-users", type=int, default=8)
    parser.add_argument("--scenario-duration", default="10s")
    parser.add_argument("--pause", type=float, default=0.02)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--p95-threshold", type=float, default=300)
    parser.add_argument("--mixed-ops", action="store_true")
    parser.add_argument("--k6-bin", default=None)
    parser.add_argument("--locust-pythonpath", default=None)
    parser.add_argument("--embed-device", default=None)
    parser.add_argument("--rerank-device", default=None)
    parser.add_argument("--keep-state", action="store_true")
    args = parser.parse_args(argv)
    artifact = run_tier(args)
    output_path = Path(args.output_dir).expanduser().resolve() / f"tier_{args.tier}.json"
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tier": args.tier, "output": str(output_path), "status": artifact["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

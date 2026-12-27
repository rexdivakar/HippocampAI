"""Optional P1/P2 industry-suite runners with honest availability reporting.

The official BEIR, MTEB, VectorDBBench, ANN-Benchmarks, RULER, SWE-bench
Verified, k6 and Locust workflows depend on external packages, datasets,
Docker services, binaries or credentials. This module never fabricates scores:
when a dependency or dataset is absent it writes a machine-readable BLOCKED
status artifact naming the missing requirement and reproducible command.

Locally runnable protocols live elsewhere in the repository:
- BEIR-format IR evaluation: ``python -m bench.eval.run_beir``
- RULER-style long-context QA adaptation: ``python -m bench.eval.run_eval --dataset ruler``
- Load scripts: ``bench/loadtest/k6_retrieval.js`` and
  ``bench/loadtest/locustfile.py``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from bench.eval.provenance import collect_provenance, hardware_info

_REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SCRIPTS = {
    "k6": _REPO_ROOT / "bench/loadtest/k6_retrieval.js",
    "locust": _REPO_ROOT / "bench/loadtest/locustfile.py",
}

SUITES: dict[str, dict[str, Any]] = {
    "mteb": {
        "title": "MTEB retrieval/embedding benchmark",
        "package": "mteb",
        "import_name": "mteb",
        "license": "Apache-2.0 (mteb package; tasks/datasets vary by license)",
        "source_url": "https://github.com/embeddings-benchmark/mteb",
        "command": (
            "pip install mteb && python -m bench.eval.optional_suites --suite mteb "
            "--output DIR --model-name BAAI/bge-small-en-v1.5 --tasks <task1,task2>"
        ),
        "note": "Uses the same configured embedding model; task list must be supplied.",
    },
    "vectordb_bench": {
        "title": "VectorDBBench vector database benchmark",
        "package": "vectordb_bench",
        "import_name": "vectordb_bench",
        "license": "Apache-2.0 (upstream; verify workload)",
        "source_url": "https://github.com/zilliztech/VectorDBBench",
        "command": (
            "pip install vectordb-bench && vectordb_bench ... "
            "(record exact CLI invocation in status artifact)"
        ),
        "note": "Requires a running database service and pinned workload/client config.",
    },
    "ann_benchmarks": {
        "title": "ANN-Benchmarks nearest-neighbor benchmark",
        "package": "ann_benchmarks",
        "import_name": "ann_benchmarks",
        "license": "MIT (upstream; HDF5 dataset licenses vary)",
        "source_url": "https://github.com/erikbern/ann-benchmarks",
        "command": (
            "pip install ann-benchmarks && python run.py --algorithm qdrant ... "
            "(record pinned dataset/algorithms)"
        ),
        "note": "Requires ANN-Benchmarks checkout/datasets and configured algorithms.",
    },
    "swe_bench": {
        "title": "SWE-bench Verified end-to-end coding-agent experiment",
        "package": "swebench",
        "import_name": "swebench",
        "license": "MIT (harness); task dataset terms per upstream",
        "source_url": "https://github.com/SWE-bench/SWE-bench",
        "command": (
            "pip install swebench && python -m bench.eval.optional_suites --suite swe_bench "
            "--output DIR --predictions PREDICTIONS.jsonl --workers 4 "
            "[--run-id ID] [--dataset-name princeton-nlp/SWE-bench_Verified]"
        ),
        "note": (
            "Official evaluation requires Docker images, patched SWE-bench harness, "
            "a coding agent and predictions JSONL; no local score is claimed."
        ),
    },
    "loadtest": {
        "title": "k6 / Locust HTTP load testing",
        "package": None,
        "import_name": None,
        "license": "Scripts are repository-internal; k6 (AGPL-3.0) and Locust (MIT) separate",
        "source_url": "https://k6.io/ ; https://locust.io/",
        "command": (
            "k6 run -e API_URL=http://127.0.0.1:8000 -e API_KEY=... bench/loadtest/k6_retrieval.js ; "
            "locust -f bench/loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 8 -r 8 -t 30s"
        ),
        "note": "Requires a running isolated API service and seeded memories; scripts never contain secrets.",
    },
}


def _module_available(import_name: Optional[str]) -> bool:
    if not import_name:
        return False
    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        return False


def _package_version(package: Optional[str]) -> Optional[str]:
    if not package:
        return None
    try:
        import importlib.metadata

        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def suite_status(name: str) -> dict[str, Any]:
    key = name.lower()
    if key not in SUITES:
        raise ValueError(f"Unknown suite '{name}'. Choices: {sorted(SUITES)}")
    spec = SUITES[key]
    if key == "loadtest":
        k6_path = shutil.which("k6")
        locust_available = _module_available("locust")
        script_status = {
            label: {
                "path": str(path),
                "exists": path.is_file(),
            }
            for label, path in EXPECTED_SCRIPTS.items()
        }
        available = (k6_path is not None or locust_available) and all(
            item["exists"] for item in script_status.values()
        )
        return {
            "suite": key,
            "title": spec["title"],
            "available": bool(available),
            "k6_binary": k6_path,
            "locust_module": locust_available,
            "locust_version": _package_version("locust"),
            "scripts": script_status,
            "command": spec["command"],
            "note": spec["note"],
        }
    available = _module_available(spec.get("import_name"))
    return {
        "suite": key,
        "title": spec["title"],
        "available": bool(available),
        "package": spec.get("package"),
        "package_version": _package_version(spec.get("package")),
        "command": spec["command"],
        "note": spec["note"],
        "license": spec["license"],
        "source_url": spec["source_url"],
    }


def _write_status(payload: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{payload['suite']}_status.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# Optional suite status: {payload['suite']}",
        "",
        f"- **Status:** {payload['status']}",
        f"- **Title:** {payload['title']}",
        f"- **Available:** {payload['availability']['available']}",
        f"- **Dependency/package:** {payload['availability'].get('package')}",
        f"- **Command:** `{payload['availability'].get('command')}`",
        f"- **Note:** {payload['availability'].get('note')}",
    ]
    if payload.get("reason"):
        lines.append(f"- **Reason:** {payload['reason']}")
    if payload.get("metrics"):
        lines.append(f"- **Metrics:** `{json.dumps(payload['metrics'], sort_keys=True)}`")
    lines.append("")
    (output_dir / f"{payload['suite']}_status.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_suite(
    name: str,
    output_dir: str | Path,
    *,
    parameters: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run an optional suite if available, else write a truthful BLOCKED artifact."""
    key = name.lower()
    status = suite_status(key)
    output = Path(output_dir)
    payload: dict[str, Any] = {
        "suite": key,
        "title": status["title"],
        "status": "BLOCKED",
        "availability": status,
        "parameters": parameters or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_info(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "metrics": {},
    }
    if not status["available"]:
        if key == "loadtest":
            missing = []
            if not status.get("k6_binary"):
                missing.append("k6 binary")
            if not status.get("locust_module"):
                missing.append("locust Python package")
            if missing:
                payload["reason"] = "Missing load tool(s): " + ", ".join(missing)
            else:
                payload["reason"] = "Load-test scripts missing or not runnable"
        else:
            payload["reason"] = (
                f"Required package/import '{status.get('package') or status.get('import_name')}' "
                "is not installed or external dataset/service is unavailable."
            )
        _write_status(payload, output)
        return payload

    parameters = parameters or {}
    started = time.perf_counter()
    if key == "swe_bench":
        predictions = parameters.get("predictions")
        if not predictions:
            payload["reason"] = "SWE-bench Verified requires --predictions JSONL from a coding agent."
            _write_status(payload, output)
            return payload
        try:
            from swebench.harness.run_evaluation import run_evaluation  # type: ignore

            result = run_evaluation(
                dataset_name=str(
                    parameters.get("dataset_name") or "princeton-nlp/SWE-bench_Verified"
                ),
                predictions_path=str(predictions),
                max_workers=int(parameters.get("workers") or 1),
                run_id=str(parameters.get("run_id") or f"hippocampai-{int(time.time())}"),
            )
            payload["status"] = "COMPLETED"
            payload["result"] = result if isinstance(result, dict) else str(result)
        except Exception as exc:  # noqa: BLE001 - recorded honestly
            payload["status"] = "FAILED"
            payload["reason"] = f"{type(exc).__name__}: {exc}"
    elif key == "mteb":
        tasks = parameters.get("tasks") or []
        if isinstance(tasks, str):
            tasks = [task.strip() for task in tasks.split(",") if task.strip()]
        if not tasks:
            payload["reason"] = "MTEB requires --tasks (comma-separated task names)."
            _write_status(payload, output)
            return payload
        try:
            from mteb import MTEB  # type: ignore

            model_name = str(parameters.get("model_name") or "BAAI/bge-small-en-v1.5")
            evaluated = MTEB(tasks=list(tasks)).run(model_name, output_folder=str(output))
            payload["status"] = "COMPLETED"
            payload["result"] = str(evaluated)
        except Exception as exc:  # noqa: BLE001
            payload["status"] = "FAILED"
            payload["reason"] = f"{type(exc).__name__}: {exc}"
    elif key in {"vectordb_bench", "ann_benchmarks"}:
        command = parameters.get("command")
        if not command:
            payload["reason"] = (
                f"{key} CLI/config is external; pass --command with the exact invocation "
                "and record dataset/service provenance."
            )
            _write_status(payload, output)
            return payload
        try:
            completed = subprocess.run(
                command,
                shell=isinstance(command, str),
                capture_output=True,
                text=True,
                timeout=int(parameters.get("timeout") or 1800),
                check=False,
            )
            payload["status"] = "COMPLETED" if completed.returncode == 0 else "FAILED"
            payload["exit_code"] = completed.returncode
            payload["stdout_tail"] = completed.stdout[-4000:]
            payload["stderr_tail"] = completed.stderr[-4000:]
            if completed.returncode != 0:
                payload["reason"] = f"Command exited with {completed.returncode}"
        except Exception as exc:  # noqa: BLE001
            payload["status"] = "FAILED"
            payload["reason"] = f"{type(exc).__name__}: {exc}"
    elif key == "loadtest":
        payload["reason"] = (
            "Load tools available; start an isolated API service, seed the user corpus, "
            "then run the k6 or Locust command recorded above against it."
        )
    payload["duration_sec"] = time.perf_counter() - started
    provenance = collect_provenance(
        dataset=None,
        config=dict(parameters),
        engine=None,
        engine_name=key,
        extra={"suite": key, "status": payload["status"]},
    )
    payload["provenance"] = provenance
    _write_status(payload, output)
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Optional P1/P2 industry benchmark suites")
    parser.add_argument("--suite", choices=sorted(SUITES), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--model-name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--command", default=None)
    args = parser.parse_args(argv)
    parameters = {
        key: value
        for key, value in {
            "model_name": args.model_name,
            "tasks": args.tasks,
            "predictions": args.predictions,
            "workers": args.workers,
            "run_id": args.run_id,
            "dataset_name": args.dataset_name,
            "command": args.command,
        }.items()
        if value is not None
    }
    if args.status_only:
        status = suite_status(args.suite)
        payload = {
            "suite": args.suite,
            "title": status["title"],
            "status": "AVAILABLE" if status["available"] else "BLOCKED",
            "availability": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": {},
        }
        _write_status(payload, Path(args.output))
        print(json.dumps(payload, indent=2))
        return 0 if status["available"] else 2
    payload = run_suite(args.suite, args.output, parameters=parameters)
    print(
        f"{args.suite}: {payload['status']}"
        + (f" ({payload.get('reason')})" if payload.get("reason") else "")
    )
    return 0 if payload["status"] == "COMPLETED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

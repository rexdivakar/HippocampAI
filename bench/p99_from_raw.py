"""Deterministically compute P50/P95/P99 latency summaries from certified raw reports.

The Phase 62–70 metrics artifacts predate the harness P99 field. Instead of
re-running or editing those clean-commit artifacts, this tool recomputes the
same percentile summary (`bench.eval.stats.latency_summary`) directly from the
packaged raw per-question measurements and records raw/metrics SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval.stats import latency_summary  # noqa: E402

CERT = Path("docs/archive/benchmarks/phase62-70-certification")
DEFAULT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "longmemeval",
        f"{CERT}/longmemeval_full_engine.raw.json.gz",
        f"{CERT}/longmemeval_full_engine_metrics.json",
    ),
    (
        "locomo",
        f"{CERT}/locomo_full_engine.raw.json.gz",
        f"{CERT}/locomo_full_engine_metrics.json",
    ),
    (
        "beir_native",
        f"{CERT}/beir_scifact_hippocampai.raw.json.gz",
        f"{CERT}/beir_scifact_hippocampai_metrics.json",
    ),
)


def _load_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_p99_summary(
    root: Path = ROOT,
    specs: tuple[tuple[str, str, str], ...] = DEFAULT_SPECS,
) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for name, raw_rel, metrics_rel in specs:
        raw_path = root / raw_rel
        metrics_path = root / metrics_rel
        raw = _load_json(raw_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        latencies = [
            float(item["latency_ms"])
            for item in raw.get("results", [])
            if item.get("latency_ms") is not None and not item.get("retrieval_failed")
        ]
        summary = latency_summary(latencies)
        overall = metrics.get("overall", {})
        reports[name] = {
            "dataset": raw.get("dataset"),
            "questions": summary["count"],
            "latency_ms": summary,
            "matches_existing_p50": bool(
                summary["p50"] is not None
                and overall.get("latency_p50_ms") is not None
                and round(float(summary["p50"]), 6) == round(float(overall["latency_p50_ms"]), 6)
            ),
            "matches_existing_p95": bool(
                summary["p95"] is not None
                and overall.get("latency_p95_ms") is not None
                and round(float(summary["p95"]), 6) == round(float(overall["latency_p95_ms"]), 6)
            ),
            "raw_artifact": raw_rel,
            "raw_sha256": _sha256(raw_path),
            "metrics_artifact": metrics_rel,
            "metrics_sha256": _sha256(metrics_path),
            "report_commit": (metrics.get("provenance", {}).get("git", {}) or {}).get("commit"),
            "dirty": (metrics.get("provenance", {}).get("git", {}) or {}).get("dirty"),
        }
        if not (
            reports[name]["matches_existing_p50"] and reports[name]["matches_existing_p95"]
        ):
            raise ValueError(f"Computed P50/P95 mismatch for {name}")
        if reports[name]["dirty"] is not False:
            raise ValueError(f"Packaged metrics artifact for {name} is not clean-commit")
    return {
        "schema_version": 1,
        "method": (
            "bench.eval.stats.latency_summary over successful per-question latency_ms "
            "values from packaged raw artifacts; linear-interpolated P50/P95/P99; no rerun."
        ),
        "reports": reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / CERT / "p99_latency.json",
    )
    args = parser.parse_args(argv)
    payload = compute_p99_summary()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, report in payload["reports"].items():
        lat = report["latency_ms"]
        print(
            f"{name}: n={lat['count']} P50={lat['p50']:.1f}ms "
            f"P95={lat['p95']:.1f}ms P99={lat['p99']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Convert check_gates CLI output into explicit workflow status artifacts.

Used by benchmark workflows after capturing the gate command's exit code so a
failing gate produces a machine-readable ``gate_status.json`` and a clear
``threshold-not-met`` vs ``failed-quality`` summary while still letting the job
fail via the original exit code.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

_THRESHOLD_FAILURE_RE = re.compile(r" (?:< min|> max) ")


def _failures_from_payload(payload: Optional[dict[str, Any]]) -> list[str]:
    if not isinstance(payload, dict):
        return []
    failures: list[str] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        for failure in item.get("failures") or []:
            failures.append(str(failure))
    return failures


def classify_gate_status(
    exit_code: int, payload: Optional[dict[str, Any]]
) -> tuple[str, list[str]]:
    """Return ``(status, failures)`` for a captured gate exit code/output."""
    failures = _failures_from_payload(payload)
    if exit_code == 0 and (payload is None or payload.get("passed") is not False):
        return "PASS", failures
    if (
        failures
        and payload is not None
        and payload.get("passed") is False
        and all(_THRESHOLD_FAILURE_RE.search(failure) for failure in failures)
    ):
        return "threshold-not-met", failures
    return "failed-quality", failures


def write_gate_status(
    *,
    gate_name: str,
    exit_code: int,
    gate_json: Optional[Path] = None,
    gate_md: Optional[Path] = None,
    status_json: Path,
    summary_path: Optional[Path] = None,
) -> dict[str, Any]:
    gate_payload: Optional[dict[str, Any]] = None
    if gate_json is not None and gate_json.is_file():
        try:
            parsed = json.loads(gate_json.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                gate_payload = parsed
        except (OSError, ValueError):
            gate_payload = None
    status, failures = classify_gate_status(exit_code, gate_payload)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "gate": gate_name,
        "exit_code": int(exit_code),
        "status": status,
        "passed": status == "PASS",
        "threshold_not_met": status == "threshold-not-met",
        "failed_quality": status == "failed-quality",
        "failures": failures,
        "gate_output": str(gate_json) if gate_json is not None else None,
    }
    if gate_payload is not None:
        payload["gate_passed"] = gate_payload.get("passed")
        payload["report_count"] = gate_payload.get("report_count")
    status_json.parent.mkdir(parents=True, exist_ok=True)
    status_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_line = (
        f"## {gate_name} quality gate: {status}\n\n"
        f"- Exit code: {int(exit_code)}\n"
        f"- Explicit status: `{status}` (PASS / threshold-not-met / failed-quality)\n"
        f"- Status artifact: `{status_json.name}`\n"
    )
    if failures:
        summary_line += "- Failures:\n" + "".join(
            f"  - {failure}\n" for failure in failures[:20]
        )
    if summary_path is not None:
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with summary_path.open("a", encoding="utf-8") as handle:
                handle.write(summary_line)
                if gate_md is not None and gate_md.is_file():
                    handle.write("\n" + gate_md.read_text(encoding="utf-8"))
                if not summary_line.endswith("\n"):
                    handle.write("\n")
        except OSError:
            pass
    print(f"{gate_name}: gate status {status} (exit code {exit_code})")
    return payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write gate status JSON and step summary")
    parser.add_argument("--gate-name", required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--gate-json", default=None)
    parser.add_argument("--gate-md", default=None)
    parser.add_argument("--status-json", required=True)
    parser.add_argument("--summary-path", default=None)
    args = parser.parse_args(argv)
    write_gate_status(
        gate_name=args.gate_name,
        exit_code=args.exit_code,
        gate_json=Path(args.gate_json) if args.gate_json else None,
        gate_md=Path(args.gate_md) if args.gate_md else None,
        status_json=Path(args.status_json),
        summary_path=Path(args.summary_path) if args.summary_path else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI for machine-readable competitor readiness/status reporting.

Usage:
    python -m bench.eval.engines status    # availability JSON (exit 0 even if BLOCKED)
    python -m bench.eval.engines protocol  # tracks, workload protocol, pins + status

The command never imports optional competitor SDKs, never claims an engine is
installed when it is not, and never emits fabricated competitor scores. A
BLOCKED status includes exact install/credential/reproduction instructions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from bench.eval.engines.registry import comparison_protocol, engine_availability


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.eval.engines",
        description=(
            "Print honest Phase 67 engine availability or fair-comparison protocol "
            "as machine-readable JSON (exit 0; BLOCKED engines are reported, not mocked)."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="status",
        choices=("status", "protocol"),
        help="'status' prints engine_availability(); 'protocol' prints fairness/workload metadata",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the JSON payload (stdout still receives it).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    payload: dict[str, Any]
    if args.command == "protocol":
        payload = comparison_protocol()
    else:
        payload = engine_availability()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

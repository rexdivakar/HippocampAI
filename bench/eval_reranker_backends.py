"""Reproducible local evaluation of optional reranker backends with honest fallbacks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from hippocampai.retrieval.rerank import Reranker


def _attempt(label: str, **kwargs: Any) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {"label": label, "requested": kwargs}
    try:
        reranker = Reranker(cache_ttl=1, **kwargs)
        cache = getattr(reranker, "cache", None)
        clear = getattr(cache, "clear", None)
        if callable(clear):
            clear()
        reranker.preload()
        scores = reranker.rerank(
            "which editor is preferred for programming",
            [
                ("d1", "Alice prefers VS Code for programming.", 0.5),
                ("d2", "Bob works in Raleigh.", 0.4),
            ],
            top_k=2,
        )
        record.update(
            {
                "status": "ok",
                "effective_backend": reranker.stats().get("backend"),
                "effective_int8": reranker.stats().get("int8"),
                "scores": [round(float(row[3]), 4) for row in scores],
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }
        )
        reranker.close()
    except Exception as exc:  # noqa: BLE001
        record.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:400],
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }
        )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    model = os.environ.get(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    logging.basicConfig(level=logging.WARNING)
    records = [
        _attempt("torch_fp32", model_name=model, backend="torch"),
        _attempt("ptq_int8", model_name=model, backend="torch", int8=True),
        _attempt("onnx", model_name=model, backend="onnx"),
        _attempt("openvino", model_name=model, backend="openvino"),
    ]
    payload = {
        "model": model,
        "note": (
            "Attempts record effective runtime after Reranker's built-in fallback; "
            "torch fallback is not an ONNX/OpenVINO/INT8 speedup."
        ),
        "attempts": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

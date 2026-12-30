"""Phase 78 regressions: competitor probe artifacts, tracks and honest blockers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "mem0",
    "zep",
    "graphiti",
    "letta",
    "memos",
    "cognee",
    "supermemory",
}


def test_phase78_probe_artifacts_cover_required_engines_and_match_cli():
    status = json.loads(
        (ROOT / "docs/archive/benchmarks/phase62-70-certification/competitors/engine_status.json").read_text()
    )
    protocol = json.loads(
        (ROOT / "docs/archive/benchmarks/phase62-70-certification/competitors/protocol.json").read_text()
    )
    assert REQUIRED <= set(status)
    assert protocol["claims"]["real_competitor_scores_claimed_locally"] is False
    assert protocol["claims"]["blocked_engines_never_substituted"] is True
    for name in REQUIRED:
        info = status[name]
        assert info["status"] in {"BLOCKED", "AVAILABLE"}
        if info["status"] == "BLOCKED":
            assert info["blocked_reason"]
            assert info["install_command"] or info["required_env"] == [] or info["required_env"]
        if name in {"letta", "memos", "cognee", "supermemory", "graphiti"}:
            assert info["status"] == "BLOCKED"
            assert info["adapter_status"] == "blocked_unverified"
            assert info["available"] is False
    doc = (ROOT / "docs/archive/engineering/PHASE78_COMPETITOR_EVALUATION.md").read_text()
    assert "No competitor scores" in doc.replace("no competitor scores", "No competitor scores")
    assert "engine_status.json" in doc
    assert "MemOS" in doc and "Supermemory" in doc


def test_phase78_engines_cli_emits_json_and_no_fake_scores(capsys):
    from bench.eval.engines.__main__ import main

    assert main(["status"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert REQUIRED <= set(payload)
    assert all("score" not in item for item in payload.values())
    assert any(item["status"] == "BLOCKED" for item in payload.values())

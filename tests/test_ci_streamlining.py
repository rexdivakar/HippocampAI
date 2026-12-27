"""Regression tests for the streamlined CI workflow surface (no external tools)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

WORKFLOWS = Path(".github/workflows")


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text()


def test_active_workflow_set_is_streamlined():
    active = {path.name for path in WORKFLOWS.glob("*.yml")}
    assert active == {
        "benchmark-gates.yml",
        "ci.yml",
        "core-compose.yml",
        "memory-comparison.yml",
        "publish-pypi.yml",
        "security.yml",
    }
    # Removed redundant/external-dependent or disabled workflows.
    for removed in ("sonar_scan.yml", "qdrant-cloud.yml", "publish-test-pypi.yml"):
        assert not (WORKFLOWS / removed).exists()


def test_memory_comparison_is_manual_only_and_not_profiling_on_pr():
    text = _text("memory-comparison.yml")
    assert "pull_request:" not in text
    assert "schedule:" not in text
    assert "workflow_dispatch:" in text
    assert "performance_experiment:" not in text
    assert "profile_memory" not in text
    assert "persist-credentials: false" in text
    assert "benchmark:" in text
    assert "report:" in text


def test_benchmark_gate_only_runs_for_benchmark_harness_changes():
    text = _text("benchmark-gates.yml")
    triggers = text.split("permissions:", 1)[0]
    assert "bench/eval/**" in triggers
    assert "src/hippocampai/**" not in triggers
    assert "bench/loadtest/**" not in triggers
    assert "pyproject.toml" not in triggers
    assert "src/hippocampai/retrieval/**" in triggers
    assert "src/hippocampai/vector/**" in triggers
    assert "beir_scifact_bm25" in text
    assert "beir_scifact_slice_hippocampai" in text
    assert "--engine hippocampai" in text
    assert "workflow_dispatch:" in text
    assert "cancel-in-progress: true" in text


def test_core_compose_paths_are_narrowed_and_cancel_stale_runs():
    text = _text("core-compose.yml")
    assert "compose.core.yml" in text
    assert "Dockerfile" in text
    assert "src/hippocampai/api/**" in text
    assert "src/hippocampai/config.py" in text
    assert "src/hippocampai/client.py" in text
    assert "src/hippocampai/services/**" in text
    assert "src/hippocampai/**" not in text
    assert "cancel-in-progress" in text
    assert "workflow_dispatch:" in text


def test_ci_and_security_keep_blocking_gates_without_warn_only_steps():
    ci = _text("ci.yml")
    security = _text("security.yml")
    for job in ("frontend-build:", "lint:", "test:", "integration:", "build:"):
        assert job in ci
    assert "Mypy (blocking" in ci
    assert "Ruff lint (blocking)" in ci
    assert "Ruff format (warn only)" not in ci
    assert "python-coverage" in ci
    assert "publish-pypi.yml" in {path.name for path in WORKFLOWS.glob("*.yml")}
    assert "ci.yml" in _text("publish-pypi.yml")
    assert "Gitleaks (blocking; scan history)" in security
    assert "Zizmor workflow security audit (blocking)" in security
    assert "Trivy filesystem and configuration scan" in security
    assert "zizmor: ignore" not in security  # blocking checks should not need ignores
    assert "cancel-in-progress" in security
    assert "continue-on-error: true" not in security
    # Frontend dependency audit should not rebuild an extra Docker target just to run npm audit.
    assert "frontend-audit" not in ci
    assert "npm audit --audit-level=high" in ci

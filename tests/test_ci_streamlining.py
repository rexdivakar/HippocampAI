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
        "large-scale.yml",
        "memory-comparison.yml",
        "nightly-benchmarks.yml",
        "pr-branch-sync.yml",
        "publish-pypi.yml",
        "qdrant-cloud.yml",
        "security.yml",
        "sonar_scan.yml",
    }
    # Disabled duplicate release workflow remains removed.
    assert not (WORKFLOWS / "publish-test-pypi.yml").exists()


def test_memory_comparison_schedules_weekly_research_and_is_off_pr_path():
    text = _text("memory-comparison.yml")
    assert "pull_request:" not in text
    assert "schedule:" in text
    assert "cron: '0 4 * * 1'" in text
    assert "github.event_name == 'schedule' && 'research'" in text
    assert "workflow_dispatch:" in text
    assert "performance_experiment:" not in text
    assert "profile_memory" not in text
    assert "persist-credentials: false" in text
    assert "benchmark:" in text
    assert "report:" in text


def test_scheduled_and_manual_workflows_stay_off_pr_hot_path():
    for name in ("nightly-benchmarks.yml", "qdrant-cloud.yml", "large-scale.yml"):
        text = _text(name)
        assert "pull_request:" not in text
        assert "workflow_dispatch:" in text
        assert "persist-credentials: false" in text
    for name in ("nightly-benchmarks.yml", "qdrant-cloud.yml"):
        assert "schedule:" in _text(name)
    large = _text("large-scale.yml")
    for scale in ("1000", "10000", "100000", "1000000", "10000000"):
        assert scale in large
    for concurrency in ("1", "8", "32", "64", "128", "256"):
        assert concurrency in large
    nightly = _text("nightly-benchmarks.yml")
    assert "longmemeval.json" in nightly
    assert "locomo.json" in nightly
    assert "scifact.zip" in nightly
    assert "--engine hippocampai" in nightly
    cloud = _text("qdrant-cloud.yml")
    assert "QDRANT_TEST_NAMESPACE" in cloud
    assert "cleanup_qdrant_test_collections.py" in cloud
    sonar = _text("sonar_scan.yml")
    assert "qualitygate.wait=true" in sonar
    assert "persist-credentials: false" in sonar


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


def test_pr_branch_sync_stays_on_trusted_main_and_respects_branch_permissions():
    text = _text("pr-branch-sync.yml")
    triggers = text.split("permissions:", 1)[0]
    assert "branches: [main]" in triggers
    assert "schedule:" in triggers
    assert "workflow_dispatch:" in triggers
    assert "default: true" in triggers  # Manual dispatch defaults to dry run.
    assert "pull_request:" not in triggers
    assert "pull_request_target:" not in triggers
    assert "github.ref == 'refs/heads/main'" in text
    assert "environment: pr-branch-sync" in text
    assert "actions/checkout" not in text
    assert "permission-contents: write" in text
    assert "permission-pull-requests: read" in text
    assert "secrets.PR_SYNC_APP_PRIVATE_KEY != ''" in text
    assert "env.APP_CONFIGURED == 'true'" in text
    assert "permission-administration:" not in text
    assert "permission-workflows:" not in text
    assert ".head.repo.full_name == $repo" in text
    assert ".draft == false" in text
    assert ".mergeable == true" in text
    assert 'if [[ "$APPLY" != true ]]' in text
    assert '.base.ref == "main" and .base.sha == $base' in text
    assert ".head.ref == $ref and .head.sha == $head" in text
    assert 'if [[ "$head_ref" == main ]]' in text
    assert '--method POST "repos/$repo/merges"' in text
    assert '-f base="$head_ref" -f head="$base_sha"' in text
    assert '--method PUT "repos/$repo/pulls/' not in text
    assert "gh pr merge" not in text
    assert "git push" not in text

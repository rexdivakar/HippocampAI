"""Phase 75 regressions: security workflow integrity, allowlists and quality gate."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_gitleaks_workflow_scans_history_with_narrow_ignore_path():
    workflow = _read(".github/workflows/security.yml")
    assert "gitleaks:v8.30.1@sha256:" in workflow
    assert "git --redact --gitleaks-ignore-path .gitleaksignore /repo" in workflow
    assert "dangerously" not in workflow.lower()
    assert "GITLEAKS_DISABLE" not in workflow
    assert "exit-code: '1'" in workflow


def test_gitleaks_ignore_contains_only_verified_main_false_positives():
    lines = [
        line.strip()
        for line in _read(".gitleaksignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    # Three newly documented false positives from rebased main commits.
    expected = {
        "ea9506d9704bd09c260e70b5d31634a47d4f7d90:bench/eval/check_gates.py:generic-api-key:430",
        "4875fc7d3adc1ee25d83858b126ca0a1ed322393:docs/benchmarks/phase60-certification/baselines/locomo_bm25_turn_metrics.json:generic-api-key:2582",
        "4875fc7d3adc1ee25d83858b126ca0a1ed322393:docs/benchmarks/phase60-certification/baselines/longmemeval_bm25_session_metrics.json:generic-api-key:2989",
    }
    assert expected <= set(lines)
    for line in lines:
        # Narrow commit:path:rule:line fingerprints only; no repo-wide wildcard.
        assert line.count(":") >= 3
        assert "*" not in line
        commit, path, rule, number = line.split(":", 3)
        assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
        assert path.lower().endswith((".py", ".json", ".md", ".properties")) or "sonar" in path
        assert rule and number.isdigit()


def test_dependency_audit_and_trivy_remain_blocking():
    security = _read(".github/workflows/security.yml")
    assert "Python dependency audit (blocking with documented allowlist)" in security
    assert "pip-audit --path" in security
    assert "trivy-action@" in security and "sha" not in security.split("trivy-action@", 1)[1][:8]
    assert "exit-code: '1'" in security
    allowlist = [
        line.strip()
        for line in _read(".pip-audit-ignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert allowlist
    assert all(
        line.startswith(("CVE-", "PYSEC-", "GHSA-")) and "*" not in line for line in allowlist
    )


def test_sonarqube_workflow_enforces_quality_gate_wait():
    sonar = _read(".github/workflows/sonar_scan.yml")
    assert "enforce quality gate" in sonar
    assert "-Dsonar.qualitygate.wait=true" in sonar
    assert "qualitygate.wait=false" not in sonar
    assert "SONAR_TOKEN" in sonar and "SONAR_HOST_URL" in sonar
    assert "Report Sonar quality gate conditions on failure" in sonar
    assert "/api/qualitygates/project_status" in sonar
    assert "/api/issues/search" in sonar
    assert "/api/measures/component_tree" in sonar
    assert "permissions:" in sonar and "contents: read" in sonar

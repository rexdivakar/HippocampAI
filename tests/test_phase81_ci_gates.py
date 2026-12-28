"""Phase 81: CI gate enforcement, constructor parity and branch check contracts."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from hippocampai.config import Config
from hippocampai.core.contracts import EngineSettings, RetrievalSettings
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.services.memory_service import MemoryManagementService

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


def test_engine_service_kwargs_preserve_candidate_prune_limit_and_signature():
    cfg = Config(_env_file=None)
    cfg.retrieval_candidate_prune_limit = 37
    settings = EngineSettings.from_config(cfg)
    kwargs = settings.service_kwargs()
    assert kwargs["candidate_prune_limit"] == 37
    assert RetrievalSettings.from_config(cfg).retriever_kwargs()["candidate_prune_limit"] == 37
    service_sig = inspect.signature(MemoryManagementService.__init__)
    retriever_sig = inspect.signature(HybridRetriever.__init__)
    assert set(kwargs) <= set(service_sig.parameters)
    assert set(settings.retrieval_kwargs()) <= set(retriever_sig.parameters)

    service = MemoryManagementService(
        qdrant_store=MagicMock(),
        embedder=MagicMock(),
        reranker=MagicMock(),
        redis_store=MagicMock(),
        **kwargs,
    )
    assert service.retriever.candidate_prune_limit == 37


def test_memory_client_wires_candidate_prune_limit_from_config(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    from hippocampai.client import MemoryClient

    class _Embedder:
        dimension = 384

        def encode_single(self, text):
            import numpy as np

            return np.zeros(384, dtype=np.float32)

        def encode(self, texts):
            import numpy as np

            return np.zeros((len(texts), 384), dtype=np.float32)

    class _Reranker:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: _Embedder())
    monkeypatch.setattr("hippocampai.client.Reranker", _Reranker)
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.enable_mutation_coordination = False
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "meta.db")
    config.retrieval_candidate_prune_limit = 23
    client = MemoryClient(config=config)
    assert client.retriever.candidate_prune_limit == 23


def test_nightly_workflow_enforces_every_required_benchmark_gate_and_lm_e_engineering():
    workflow = (ROOT / ".github/workflows/nightly-benchmarks.yml").read_text(encoding="utf-8")
    for gate, output in (
        ("longmemeval-full-targets", "longmemeval_gate"),
        ("longmemeval-engineering-targets", "longmemeval_engineering_gate"),
        ("locomo-full-targets", "locomo_gate"),
        ("locomo-engineering-targets", "locomo_engineering_gate"),
        ("locomo-regression-complete-evidence", "locomo_regression_gate"),
    ):
        assert f"--gate {gate}" in workflow
        assert f"--output \"$RUNNER_TEMP/reports/{output}\"" in workflow
        assert f"--gate-name {gate}" in workflow
        assert f"--status-json \"$RUNNER_TEMP/reports/{output}_status.json\"" in workflow
    # Every gate step must propagate the real check_gates exit code, not swallow it.
    assert workflow.count("exit \"$rc\"") >= 6
    assert "|| true" not in workflow
    assert "continue-on-error: true" not in workflow


def test_quality_gates_enforce_locomo_ingestion_thresholds_and_new_gates():
    gates = json.loads((ROOT / "bench/eval/quality_gates.json").read_text(encoding="utf-8"))
    by_name = {gate["name"]: gate for gate in gates["gates"]}
    assert by_name["locomo-full-targets"]["metrics"]["ingestion.records_per_sec"] == {
        "min": 250.0
    }
    assert by_name["locomo-engineering-targets"]["metrics"]["ingestion.records_per_sec"] == {
        "min": 250.0
    }
    assert by_name["locomo-regression-complete-evidence"]["metrics"] == {
        "complete_evidence_coverage_at_5": {"min": 0.8},
        "complete_session_coverage_at_5": {"min": 0.85},
    }
    assert by_name["longmemeval-engineering-targets"]["metrics"]["ingestion.records_per_sec"] == {
        "min": 200.0
    }


def test_required_ci_and_security_job_names_exist_for_branch_protection():
    import yaml

    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    security = yaml.safe_load((ROOT / ".github/workflows/security.yml").read_text(encoding="utf-8"))
    # Contexts configured as required status checks on main must match real job names.
    ci_names: set[str] = set()
    for job in ci["jobs"].values():
        name = str(job.get("name") or "")
        versions = (job.get("strategy") or {}).get("matrix", {}).get("python-version", [])
        if "${{ matrix.python-version }}" in name and versions:
            ci_names.update(name.replace("${{ matrix.python-version }}", str(v)) for v in versions)
        elif name:
            ci_names.add(name)
    security_names = {job.get("name") or key for key, job in security["jobs"].items()}
    expected_ci = {
        "Frontend Docker build",
        "Lint and type checks",
        "Test and Lint (Python 3.11)",
        "Test and Lint (Python 3.12)",
        "Integration tests",
        "Documentation and quickstart validation",
        "Build Package",
    }
    assert expected_ci <= ci_names, sorted(expected_ci - ci_names)
    assert security_names >= {"secrets-and-workflows", "python-security", "trivy"}

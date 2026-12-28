"""Phase 84: device selection and candidate-pruning configuration regressions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hippocampai.config import Config
from hippocampai.core.contracts import EngineSettings, RetrievalSettings
from hippocampai.embed import embedder as embedder_module
from hippocampai.retrieval.rerank import Reranker
from hippocampai.utils.model_loading import resolve_model_device

pytestmark = pytest.mark.unit


def test_resolve_model_device_explicit_and_auto():
    assert resolve_model_device("cpu") == "cpu"
    assert resolve_model_device("mps") == "mps"
    auto = resolve_model_device("auto")
    assert auto in (None, "mps", "cuda")


def test_reranker_resolves_explicit_device_without_loading(monkeypatch):
    reranker = Reranker(model_name="fake", cache_ttl=0, device="cpu")
    assert reranker.device == "cpu"
    assert reranker.stats()["device"] in (None, "cpu", "cpu:0")
    stats = reranker.stats()
    assert stats["ready"] is False


def test_get_embedder_cache_key_includes_resolved_device(monkeypatch):
    created = []

    class _FakeEmbedder:
        def __init__(
            self,
            model_name,
            batch_size=32,
            quantized=False,
            dimension=384,
            max_seq_length=512,
            device=None,
        ):
            self.model_name = model_name
            self.device = resolve_model_device(device or "auto") or "default"
            created.append(self)

        def encode(self, texts):
            import numpy as np

            return np.zeros((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(embedder_module, "Embedder", _FakeEmbedder)
    embedder_module._embedder_instances.clear()
    try:
        first = embedder_module.get_embedder("fake-model", device="cpu")
        second = embedder_module.get_embedder("fake-model", device="cpu")
        third = embedder_module.get_embedder("fake-model", device="mps")
        assert first is second
        assert first is not third
    finally:
        embedder_module._embedder_instances.clear()


def test_phase84_defaults_enable_pruning_and_auto_embedding_device():
    cfg = Config(_env_file=None)
    assert cfg.retrieval_candidate_prune_limit == 40
    assert cfg.embed_device == "auto"
    settings = EngineSettings.from_config(cfg)
    assert settings.retrieval.candidate_prune_limit == 40
    assert RetrievalSettings.from_config(cfg).retriever_kwargs()[
        "candidate_prune_limit"
    ] == 40


def test_embedder_config_reads_device_alias(monkeypatch):
    monkeypatch.setenv("EMBED_DEVICE", "cpu")
    cfg = Config(_env_file=None)
    assert cfg.embed_device == "cpu"


def test_result_excerpt_budget_tail_compaction_requires_default_sized_budget():
    from hippocampai.retrieval.retriever import HybridRetriever

    stub = SimpleNamespace(excerpt_max_chars=1800)
    assert HybridRetriever._result_excerpt_budget(
        stub, 6, assistant_intent=False
    ) == 600
    small = SimpleNamespace(excerpt_max_chars=700)
    assert HybridRetriever._result_excerpt_budget(
        small, 6, assistant_intent=False
    ) == 700


def test_embedder_constructor_resolves_device_with_fake_local_model(monkeypatch):
    class _FakeModel:
        max_seq_length = 512

        def encode(self, texts, **kwargs):
            import numpy as np

            return np.zeros((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(
        embedder_module, "load_model_local_first", lambda *args, **kwargs: _FakeModel()
    )
    embedder = embedder_module.Embedder(
        model_name="fake-local-model",
        max_seq_length=128,
        device="cpu",
    )
    assert embedder.device == "cpu"
    import numpy as np

    assert embedder.encode(["hello"]).shape == (1, 384)
    assert np.asarray(embedder.encode_single("hello")).shape == (384,)


def test_create_embedder_passes_embed_device_and_provenance_records_it(monkeypatch):
    from bench.eval import provenance
    from hippocampai.embed import embedder as embed_mod

    captured = {}

    def _fake_get_embedder(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(embed_mod, "get_embedder", _fake_get_embedder)
    config = SimpleNamespace(
        embedding_provider="local",
        embed_model="fake",
        embed_batch_size=64,
        embed_quantized=False,
        embed_dimension=384,
        embed_max_seq_length=128,
        embed_device="mps",
    )
    embed_mod.create_embedder(config)
    assert captured["device"] == "mps"

    monkeypatch.setenv("EMBED_DEVICE", "mps")
    assert provenance.environment_info()["EMBED_DEVICE"] == "mps"
    settings = provenance.engine_settings(
        SimpleNamespace(config=SimpleNamespace(embed_device="mps"))
    )
    assert settings["embed_device"] == "mps"

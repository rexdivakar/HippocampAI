"""Unit tests for Phase 6 feedback ranking, context provenance and consolidation safety."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from starlette.requests import Request

from hippocampai.api import feedback_routes
from hippocampai.context.assembler import ContextAssembler
from hippocampai.context.models import ContextConstraints, DropReason
from hippocampai.feedback.feedback_manager import FeedbackManager, FeedbackType
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult
from hippocampai.models.search import SearchMode
from hippocampai.pipeline.consolidate import MemoryConsolidator, is_protected_memory
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.services.memory_service import MemoryManagementService

pytestmark = pytest.mark.unit


def _memory(memory_id: str, text: str, **kwargs) -> Memory:
    fields = {
        "id": memory_id,
        "text": text,
        "user_id": "alice",
        "type": MemoryType.FACT,
        "tags": [],
        "created_at": datetime.now(timezone.utc),
    }
    fields.update(kwargs)
    return Memory(**fields)


class TestFeedbackRanking:
    def test_feedback_scores_are_user_scoped_and_cleanable(self):
        manager = FeedbackManager()
        manager.record_feedback("m1", "alice", FeedbackType.RELEVANT, "q")
        manager.record_feedback("m1", "bob", FeedbackType.NOT_RELEVANT, "q")

        assert manager.get_memory_feedback_score("m1") == pytest.approx(0.5)
        assert manager.get_memory_feedback_score("m1", user_id="alice") == pytest.approx(1.0)
        assert manager.get_memory_feedback_score("m1", user_id="bob") == pytest.approx(0.0)
        assert manager.get_memory_feedback_score("m1", user_id="carol") == 0.5

        alice_aggregate = manager.get_aggregated_score("m1", user_id="alice")
        assert alice_aggregate is not None
        assert alice_aggregate["event_count"] == 1.0
        assert alice_aggregate["relevant"] == 1.0
        assert len(manager.get_feedback_events("m1", user_id="alice")) == 1
        assert len(manager.get_feedback_events("m1", user_id="bob")) == 1

        assert manager.remove_memory("m1") is True
        assert manager.get_memory_feedback_score("m1", user_id="alice") == 0.5
        assert manager.get_feedback_events("m1") == []

    def test_retriever_applies_user_feedback_with_breakdown(self):
        payload = {
            "text": "Alice likes coffee in the morning",
            "user_id": "alice",
            "type": "fact",
            "importance": 5.0,
            "confidence": 0.9,
            "tags": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": None,
            "access_count": 0,
            "metadata": {},
        }

        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def search(self, *, collection_name, vector, limit, filters=None):
                return [{"id": "m1", "score": 0.8, "payload": payload}]

        class FakeEmbedder:
            def encode_single(self, text):
                return np.array([0.1, 0.2], dtype=float)

        manager = FeedbackManager()
        retriever = HybridRetriever(
            qdrant_store=FakeQdrant(),
            embedder=FakeEmbedder(),
            reranker=MagicMock(),
            feedback_manager=manager,
        )
        assert retriever.weights["feedback"] == pytest.approx(0.1)

        query = "coffee preference"
        before = retriever.retrieve(
            query, "alice", k=1, search_mode=SearchMode.VECTOR_ONLY, enable_reranking=False
        )
        assert len(before) == 1
        neutral_score = before[0].score
        assert before[0].breakdown["feedback"] == pytest.approx(0.5)

        manager.record_feedback("m1", "alice", FeedbackType.RELEVANT, query)
        manager.record_feedback("m1", "bob", FeedbackType.NOT_RELEVANT, query)
        after = retriever.retrieve(
            query, "alice", k=1, search_mode=SearchMode.VECTOR_ONLY, enable_reranking=False
        )
        assert after[0].score > neutral_score
        assert after[0].breakdown["feedback"] == pytest.approx(1.0)
        assert "feedback" in after[0].breakdown

        # Outdated feedback on the same user lowers the score below neutral.
        manager2 = FeedbackManager()
        manager2.record_feedback("m1", "alice", FeedbackType.OUTDATED, query)
        retriever.feedback_manager = manager2
        outdated = retriever.retrieve(
            query, "alice", k=1, search_mode=SearchMode.VECTOR_ONLY, enable_reranking=False
        )
        assert outdated[0].score < neutral_score
        assert outdated[0].breakdown["feedback"] == pytest.approx(0.1)


class TestContextProvenanceAndSummaries:
    def test_context_preserves_breakdown_summarizes_without_summarizer_and_reports_drops(self):
        class FakeClient:
            def __init__(self, results):
                self._results = results
                # Real client exposes an LLM even if no separate summarizer attr.
                self.llm = SimpleNamespace(generate=MagicMock(return_value="short summary"))

            def recall(self, **kwargs):
                return self._results

        results = [
            RetrievalResult(
                memory=_memory("first", "a" * 100),
                score=0.9,
                breakdown={"sim": 0.9, "feedback": 1.0, "final": 0.9},
            ),
            RetrievalResult(
                memory=_memory("second", "b" * 500),
                score=0.8,
                breakdown={"sim": 0.8, "feedback": 0.2, "final": 0.8},
            ),
            RetrievalResult(
                memory=_memory("low", "irrelevant"),
                score=0.01,
                breakdown={"sim": 0.01, "feedback": 0.5, "final": 0.01},
            ),
        ]
        constraints = ContextConstraints(
            token_budget=120,
            max_items=2,
            allow_summaries=True,
            recency_bias=0.0,
            min_relevance=0.1,
            deduplicate=False,
        )
        pack = ContextAssembler(FakeClient(results)).assemble_context(
            query="anything", user_id="alice", constraints=constraints
        )

        assert [item.memory_id for item in pack.selected_items] == ["first", "second"]
        first = pack.selected_items[0]
        second = pack.selected_items[1]
        assert first.score_breakdown["feedback"] == pytest.approx(1.0)
        assert second.metadata["summarized"] is True
        assert second.score_breakdown["feedback"] == pytest.approx(0.2)
        assert second.relevance_score == pytest.approx(0.8)
        assert pack.metadata["drop_reasons"] == {DropReason.LOW_RELEVANCE.value: 1}
        assert pack.metadata["tokens_remaining"] == constraints.token_budget - pack.total_tokens


class TestEvidencePreservingConsolidation:
    def test_heuristic_preserves_all_distinct_evidence_and_provenance(self):
        m1 = _memory(
            "m1",
            "Alice likes coffee in the morning",
            type=MemoryType.PREFERENCE,
            importance=4.0,
            tags=["coffee", "morning"],
            access_count=2,
        )
        m2 = _memory(
            "m2",
            "Alice likes coffee in the morning",
            type=MemoryType.PREFERENCE,
            importance=6.0,
            tags=["morning"],
            access_count=3,
        )
        m3 = _memory(
            "m3",
            "Alice prefers espresso after lunch",
            type=MemoryType.PREFERENCE,
            importance=5.0,
            tags=["coffee"],
            access_count=1,
        )
        merged = MemoryConsolidator().consolidate([m1, m2, m3])
        assert merged is not None
        assert (
            merged.text == "Alice likes coffee in the morning; Alice prefers espresso after lunch"
        )
        assert merged.importance == 6.0
        assert merged.access_count == 6
        assert merged.tags == ["coffee", "morning"]
        assert merged.metadata["consolidated_from"] == ["m1", "m2", "m3"]
        assert merged.metadata["consolidation_strategy"] == "heuristic"
        assert merged.metadata["evidence_texts"] == [
            "Alice likes coffee in the morning",
            "Alice prefers espresso after lunch",
        ]
        assert merged.metadata["source_count"] == 3

    def test_llm_output_must_be_grounded_and_falls_back_safely(self):
        m1 = _memory("m1", "Alice likes coffee in the morning", type=MemoryType.PREFERENCE)
        m2 = _memory("m2", "Alice drinks coffee before work", type=MemoryType.PREFERENCE)

        grounded_llm = SimpleNamespace(generate=MagicMock(return_value="Alice likes coffee"))
        grounded = MemoryConsolidator(llm=grounded_llm).consolidate([m1, m2])
        assert grounded is not None
        assert grounded.text == "Alice likes coffee"
        assert grounded.metadata["consolidation_strategy"] == "llm"

        hallucinating = SimpleNamespace(generate=MagicMock(return_value="Zebras fly over Mars"))
        fallback = MemoryConsolidator(llm=hallucinating).consolidate([m1, m2])
        assert fallback is not None
        assert "Zebras" not in fallback.text
        assert "Alice likes coffee" in fallback.text
        assert fallback.metadata["consolidation_strategy"] == "heuristic_fallback"

        failing = SimpleNamespace(generate=MagicMock(side_effect=RuntimeError("boom")))
        fallback_error = MemoryConsolidator(llm=failing).consolidate([m1, m2])
        assert fallback_error is not None
        assert "Alice drinks coffee before work" in fallback_error.text
        assert fallback_error.metadata["consolidation_strategy"] == "heuristic_fallback"

    def test_protected_detection(self):
        assert is_protected_memory(_memory("m", "x", metadata={"pinned": True})) is True
        assert is_protected_memory(_memory("m", "x", tags=["PROTECTED"])) is True
        assert is_protected_memory(_memory("m", "x", tags=["normal"])) is False


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, memories):
        self.memories = memories

    def scroll(self, collection_name, filters=None, limit=10000):
        owner = (filters or {}).get("user_id")
        return [
            {"id": memory.id, "payload": memory.model_dump(mode="json")}
            for memory in self.memories
            if memory.type in {MemoryType.FACT, MemoryType.PREFERENCE}
            and (owner is None or memory.user_id == owner)
        ]


class _FakeReranker:
    def rerank_single(self, first: str, second: str) -> float:
        return 0.95


def _fake_client_for_consolidation(memories):
    from hippocampai.client import MemoryClient

    client = MemoryClient.__new__(MemoryClient)
    client.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")
    client.qdrant = _FakeQdrant(memories)
    client.reranker = _FakeReranker()
    client.consolidator = MemoryConsolidator()
    client.remember = MagicMock()
    client.update_memory = MagicMock()
    client.delete_memory = MagicMock(return_value=True)
    client.delete_memories = MagicMock()
    return client


class TestClientConsolidationSafety:
    def _preference_pair(self, **second_kwargs):
        first = _memory("m1", "Alice likes coffee in the morning", type=MemoryType.PREFERENCE)
        second = _memory(
            "m2",
            "Alice drinks coffee before work",
            type=MemoryType.PREFERENCE,
            **second_kwargs,
        )
        return [first, second]

    def test_preview_and_dry_run_make_no_changes_and_report_provenance(self):
        client = _fake_client_for_consolidation(self._preference_pair())
        preview = client.preview_consolidation(user_id="alice", similarity_threshold=0.5)
        assert preview["dry_run"] is True
        assert preview["would_consolidate"] == 1
        cluster = preview["clusters"][0]
        assert cluster["memory_ids"] == ["m1", "m2"]
        assert cluster["provenance"]["consolidated_from"] == ["m1", "m2"]
        assert "Alice likes coffee" in cluster["merged_text"]
        assert "Alice drinks coffee" in cluster["merged_text"]

        assert client.consolidate_all_memories(similarity_threshold=0.5, dry_run=True) == 1
        client.remember.assert_not_called()
        client.delete_memories.assert_not_called()
        assert len(client.qdrant.memories) == 2

    def test_protected_cluster_is_skipped(self):
        client = _fake_client_for_consolidation(self._preference_pair(metadata={"pinned": True}))
        preview = client.preview_consolidation(user_id="alice", similarity_threshold=0.5)
        assert preview["clusters"] == []
        assert preview["skipped"][0]["reason"] == "protected_memory"
        assert client.consolidate_all_memories(similarity_threshold=0.5) == 0
        client.remember.assert_not_called()

    def test_store_success_precedes_source_deletion_and_metadata_is_attached(self):
        client = _fake_client_for_consolidation(self._preference_pair())
        merged = _memory(
            "new-id",
            "Alice likes coffee in the morning; Alice drinks coffee before work",
            type=MemoryType.PREFERENCE,
            metadata={"consolidated_from": ["m1", "m2"]},
        )
        client.remember.return_value = merged
        client.update_memory.return_value = merged
        client.delete_memories.return_value = 2
        assert client.consolidate_all_memories(similarity_threshold=0.5, user_id="alice") == 1
        client.remember.assert_called_once()
        client.update_memory.assert_called_once()
        metadata = client.update_memory.call_args.kwargs["metadata"]
        assert metadata["consolidated_from"] == ["m1", "m2"]
        assert metadata["consolidation_strategy"] == "heuristic"
        assert metadata["evidence_texts"] == [
            "Alice likes coffee in the morning",
            "Alice drinks coffee before work",
        ]
        client.delete_memories.assert_called_once_with(["m1", "m2"], "alice")

    def test_store_or_provenance_failure_preserves_original_memories(self):
        client = _fake_client_for_consolidation(self._preference_pair())
        client.remember.side_effect = RuntimeError("qdrant down")
        assert client.consolidate_all_memories(similarity_threshold=0.5, user_id="alice") == 0
        client.delete_memories.assert_not_called()

        client2 = _fake_client_for_consolidation(self._preference_pair())
        merged = _memory("new-id", "merged", type=MemoryType.PREFERENCE)
        client2.remember.return_value = merged
        client2.update_memory.return_value = None
        assert client2.consolidate_all_memories(similarity_threshold=0.5, user_id="alice") == 0
        client2.delete_memory.assert_called_once_with("new-id", user_id="alice")
        client2.delete_memories.assert_not_called()


class TestFeedbackRouteSecurity:
    def _request(self, actor="alice"):
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": b"",
            "app": SimpleNamespace(state=SimpleNamespace(user_auth_enabled=True)),
        }
        request = Request(scope)
        request.state.user_id = actor
        request.state.is_local_mode = False
        request.state.scopes = ["memories:read", "memories:write"]
        return request

    def test_submit_feedback_requires_body_owner_and_memory_owner(self):
        recorder = MagicMock()
        client = SimpleNamespace(
            get_memory=lambda memory_id, raise_on_error=False: SimpleNamespace(
                id=memory_id, user_id="bob" if memory_id == "bob-memory" else "alice"
            ),
            feedback_manager=SimpleNamespace(record_feedback=recorder),
        )
        body = feedback_routes.FeedbackRequest(user_id="bob", feedback_type="relevant", query="q")
        with pytest.raises(Exception) as exc:
            feedback_routes.submit_feedback(
                "alice-memory", body, self._request("alice"), client=client
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]

        body = feedback_routes.FeedbackRequest(user_id="alice", feedback_type="relevant", query="q")
        with pytest.raises(Exception) as exc:
            feedback_routes.submit_feedback(
                "bob-memory", body, self._request("alice"), client=client
            )
        assert exc.value.status_code == 404  # type: ignore[attr-defined]
        recorder.assert_not_called()

    def test_feedback_stats_reject_cross_tenant_query(self):
        client = SimpleNamespace(
            feedback_manager=SimpleNamespace(get_user_feedback_stats=lambda user_id: {"total": 0})
        )
        with pytest.raises(Exception) as exc:
            feedback_routes.get_feedback_stats(self._request("alice"), user_id="bob", client=client)
        assert exc.value.status_code == 403  # type: ignore[attr-defined]
        response = feedback_routes.get_feedback_stats(
            self._request("alice"), user_id="alice", client=client
        )
        assert response.user_id == "alice"


class TestServiceConsolidation:
    @pytest.mark.asyncio
    async def test_service_dry_run_preview_and_protected_skip(self):
        memory1 = _memory("m1", "Alice likes coffee", type=MemoryType.PREFERENCE, tags=["drink"])
        memory2 = _memory(
            "m2",
            "Alice prefers coffee",
            type=MemoryType.PREFERENCE,
            tags=["drink"],
            metadata={"protected": True},
        )

        class SameEmbedder:
            def encode_single(self, text):
                return np.array([1.0, 0.0])

        service = MemoryManagementService.__new__(MemoryManagementService)
        service.embedder = SameEmbedder()
        service.consolidator = MemoryConsolidator()
        service.llm = None
        service.get_memories = AsyncMock(return_value=[memory1, memory2])
        service.create_memory = AsyncMock()
        service.delete_memory = AsyncMock(return_value=True)

        result = await service.consolidate_memories("alice", similarity_threshold=0.5, dry_run=True)
        assert result["groups_found"] == 1
        assert result["proposed_consolidations"] == 0
        assert result["skipped"][0]["reason"] == "protected_memory"
        assert result["groups"] == []

        memory2.metadata = {}
        result = await service.consolidate_memories("alice", similarity_threshold=0.5, dry_run=True)
        assert result["proposed_consolidations"] == 1
        assert result["groups"][0]["memory_ids"] == ["m1", "m2"]
        assert result["groups"][0]["provenance"]["consolidated_from"] == ["m1", "m2"]
        service.create_memory.assert_not_awaited()
        service.delete_memory.assert_not_awaited()

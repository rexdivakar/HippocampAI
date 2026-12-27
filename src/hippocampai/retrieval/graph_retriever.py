"""Graph-based retriever with bounded, tenant-filtered single traversal."""

import logging
import time
from collections import deque
from typing import Any

from hippocampai.graph.knowledge_graph import KnowledgeGraph, NodeType
from hippocampai.pipeline.entity_recognition import EntityRecognizer

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Retrieves memories by traversing the knowledge graph with explicit budgets.

    Tenant filtering happens before expansion: only memory nodes owned by the
    requested user can be scored or enqueued. Each entity uses one bounded BFS
    carrying accumulated edge weights instead of repeated shortest-path calls.
    """

    def __init__(
        self,
        graph: KnowledgeGraph,
        entity_recognizer: EntityRecognizer,
        max_depth: int = 2,
        *,
        max_nodes: int = 2000,
        max_edges: int = 10000,
        time_budget_ms: float = 50.0,
    ) -> None:
        self.graph = graph
        self.entity_recognizer = entity_recognizer
        self.max_depth = max(1, int(max_depth))
        self.max_nodes = max(1, int(max_nodes))
        self.max_edges = max(1, int(max_edges))
        self.time_budget_ms = max(0.1, float(time_budget_ms))
        self.last_search_stats: dict[str, Any] = {}

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
    ) -> list[tuple[str, float]]:
        """Search the knowledge graph for memories related to the query."""
        started = time.perf_counter()
        deadline = started + self.time_budget_ms / 1000.0
        entities = self.entity_recognizer.extract_entities(query)
        if not entities or top_k <= 0:
            self.last_search_stats = {
                "entities": 0,
                "nodes_visited": 0,
                "edges_scanned": 0,
                "elapsed_ms": 0.0,
                "budget_exhausted": False,
            }
            return []

        memory_scores: dict[str, float] = {}
        g = self.graph.graph
        user_memories = self.graph._user_graphs.get(user_id, set())
        if not user_memories:
            self.last_search_stats = {
                "entities": len(entities),
                "nodes_visited": 0,
                "edges_scanned": 0,
                "elapsed_ms": (time.perf_counter() - started) * 1000,
                "budget_exhausted": False,
            }
            return []
        nodes_visited = 0
        edges_scanned = 0
        budget_exhausted = False

        for entity in entities:
            if budget_exhausted or time.perf_counter() > deadline:
                budget_exhausted = True
                break
            entity_node_id = self.graph._entity_index.get(entity.entity_id, "")
            if not entity_node_id or entity_node_id not in g:
                continue
            nodes_visited += 1

            direct_memories = self.graph.get_entity_memories(entity.entity_id)
            for mem_id in direct_memories:
                if mem_id in user_memories:
                    self._accumulate_score(memory_scores, mem_id, entity.confidence * 1.0)

            # One bounded BFS carrying accumulated path weights; never enqueue memory
            # nodes and never expand into nodes explicitly owned by another tenant.
            queue: deque[tuple[str, int, float]] = deque([(entity_node_id, 0, 1.0)])
            best: dict[str, tuple[int, float]] = {entity_node_id: (0, 1.0)}
            while queue:
                if nodes_visited >= self.max_nodes or edges_scanned >= self.max_edges:
                    budget_exhausted = True
                    break
                if time.perf_counter() > deadline:
                    budget_exhausted = True
                    break
                node, distance, path_weight = queue.popleft()
                if distance >= self.max_depth:
                    continue
                try:
                    neighbors = g.out_edges(node, data=True)
                except Exception:  # noqa: BLE001
                    continue
                for _u, neighbor, edge_data in neighbors:
                    edges_scanned += 1
                    if edges_scanned > self.max_edges:
                        budget_exhausted = True
                        break
                    next_depth = distance + 1
                    edge_weight = float((edge_data or {}).get("weight", 1.0))
                    next_weight = path_weight * edge_weight
                    node_data = g.nodes.get(neighbor, {})
                    node_type = node_data.get("node_type")
                    owner_attr = node_data.get("user_id")
                    if owner_attr is not None and str(owner_attr) != str(user_id):
                        continue
                    if node_type == NodeType.MEMORY:
                        if neighbor not in user_memories:
                            continue
                        score = entity.confidence * next_weight / (1 + next_depth)
                        self._accumulate_score(memory_scores, neighbor, score)
                        continue
                    previous = best.get(neighbor)
                    if previous is not None and (
                        previous[0] <= next_depth and previous[1] >= next_weight
                    ):
                        continue
                    if nodes_visited >= self.max_nodes:
                        budget_exhausted = True
                        break
                    best[neighbor] = (next_depth, next_weight)
                    nodes_visited += 1
                    if next_depth < self.max_depth:
                        queue.append((neighbor, next_depth, next_weight))
                if budget_exhausted:
                    break

        filtered = {
            mid: score for mid, score in memory_scores.items() if mid in user_memories
        }
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.last_search_stats = {
            "entities": len(entities),
            "nodes_visited": nodes_visited,
            "edges_scanned": edges_scanned,
            "elapsed_ms": elapsed_ms,
            "budget_exhausted": budget_exhausted,
        }
        if not filtered:
            return []

        max_score = max(filtered.values())
        if max_score > 0:
            normalized = {mid: score / max_score for mid, score in filtered.items()}
        else:
            normalized = filtered
        ranked = sorted(normalized.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _accumulate_score(scores: dict[str, float], memory_id: str, score: float) -> None:
        """Accumulate the best score for a memory_id."""
        if memory_id in scores:
            scores[memory_id] = max(scores[memory_id], score)
        else:
            scores[memory_id] = score

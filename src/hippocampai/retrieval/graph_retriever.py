"""Graph-based retriever with bounded, tenant-filtered single traversal."""

import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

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

    @staticmethod
    def _parse_time(value: Any) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

    @classmethod
    def _valid_at(cls, attrs: Any, as_of: Optional[datetime]) -> bool:
        if as_of is None or not isinstance(attrs, dict):
            return True
        valid_from = cls._parse_time(attrs.get("valid_from"))
        valid_to = cls._parse_time(attrs.get("valid_to"))
        remembered_at = cls._parse_time(
            attrs.get("recorded_at") or attrs.get("created_at")
        )
        if remembered_at is not None and remembered_at > as_of:
            return False
        if valid_from is not None and as_of < valid_from:
            return False
        if valid_to is not None and as_of >= valid_to:
            return False
        return True

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
        *,
        relation_types: Optional[Iterable[str]] = None,
        min_confidence: float = 0.0,
        as_of: Optional[Any] = None,
        deadline: Optional[float] = None,
        max_fanout: Optional[int] = None,
    ) -> list[tuple[str, float]]:
        """Search the knowledge graph with bounded temporal/relation filters.

        ``as_of`` enforces valid-time and recorded-time semantics on nodes/edges
        carrying time intervals; ``relation_types`` and ``min_confidence`` filter
        traversed edges; ``deadline`` composes with the internal time budget;
        ``max_fanout`` bounds per-node neighbor expansion.
        """
        started = time.perf_counter()
        budget_deadline = started + self.time_budget_ms / 1000.0
        effective_deadline = (
            min(budget_deadline, float(deadline)) if deadline is not None else budget_deadline
        )
        as_of_dt = self._parse_time(as_of)
        allowed_relations = {
            str(item).strip().casefold() for item in (relation_types or []) if str(item).strip()
        }
        min_confidence = max(0.0, min(1.0, float(min_confidence)))
        fanout_limit = max(1, int(max_fanout)) if max_fanout is not None else None
        filtered_edges = 0
        filtered_nodes = 0
        entities = self.entity_recognizer.extract_entities(query)
        if not entities or top_k <= 0:
            self.last_search_stats = {
                "entities": 0,
                "nodes_visited": 0,
                "edges_scanned": 0,
                "filtered_edges": 0,
                "filtered_nodes": 0,
                "elapsed_ms": 0.0,
                "budget_exhausted": False,
                "deadline_exhausted": False,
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
            if budget_exhausted or time.perf_counter() > effective_deadline:
                budget_exhausted = True
                break
            entity_node_id = self.graph._entity_index.get(entity.entity_id, "")
            if not entity_node_id or entity_node_id not in g:
                continue
            nodes_visited += 1

            direct_memories = self.graph.get_entity_memories(entity.entity_id)
            for mem_id in direct_memories:
                if mem_id not in user_memories:
                    continue
                node_attrs = g.nodes.get(mem_id, {})
                if not self._valid_at(node_attrs, as_of_dt):
                    filtered_nodes += 1
                    continue
                edge_dict = g.get_edge_data(entity_node_id, mem_id, default={})
                if not isinstance(edge_dict, dict) or not edge_dict:
                    reverse = g.get_edge_data(mem_id, entity_node_id, default={})
                    edge_dict = reverse if isinstance(reverse, dict) else {}
                relation = str(
                    edge_dict.get("original_relation")
                    or edge_dict.get("relation")
                    or edge_dict.get("relation_type")
                    or edge_dict.get("edge_type")
                    or ""
                ).casefold()
                if allowed_relations and relation not in allowed_relations:
                    filtered_edges += 1
                    continue
                if not self._valid_at(edge_dict, as_of_dt):
                    filtered_edges += 1
                    continue
                raw_weight = edge_dict.get("weight", edge_dict.get("confidence"))
                edge_weight = (
                    float(raw_weight)
                    if isinstance(raw_weight, (int, float))
                    else 1.0
                )
                if edge_weight < min_confidence:
                    filtered_edges += 1
                    continue
                self._accumulate_score(
                    memory_scores, mem_id, entity.confidence * min(1.0, max(0.0, edge_weight))
                )

            # One bounded BFS carrying accumulated path weights; never enqueue memory
            # nodes and never expand into nodes explicitly owned by another tenant.
            queue: deque[tuple[str, int, float]] = deque([(entity_node_id, 0, 1.0)])
            best: dict[str, tuple[int, float]] = {entity_node_id: (0, 1.0)}
            while queue:
                if nodes_visited >= self.max_nodes or edges_scanned >= self.max_edges:
                    budget_exhausted = True
                    break
                if time.perf_counter() > effective_deadline:
                    budget_exhausted = True
                    break
                node, distance, path_weight = queue.popleft()
                if distance >= self.max_depth:
                    continue
                try:
                    neighbors = list(g.out_edges(node, data=True))
                except Exception:  # noqa: BLE001
                    continue
                if fanout_limit is not None and len(neighbors) > fanout_limit:
                    # Preserve strongest/highest-weight edges within the fanout
                    # budget, deterministic tie-break by neighbor id.
                    neighbors = sorted(
                        neighbors,
                        key=lambda item: (
                            -float((item[2] or {}).get("weight", 1.0)),
                            str(item[1]),
                        ),
                    )[:fanout_limit]
                for _u, neighbor, edge_data in neighbors:
                    if time.perf_counter() > effective_deadline:
                        budget_exhausted = True
                        break
                    edges_scanned += 1
                    if edges_scanned > self.max_edges:
                        budget_exhausted = True
                        break
                    next_depth = distance + 1
                    edge_dict = edge_data if isinstance(edge_data, dict) else {}
                    relation = str(
                        edge_dict.get("original_relation")
                        or edge_dict.get("relation")
                        or edge_dict.get("relation_type")
                        or edge_dict.get("edge_type")
                        or ""
                    ).casefold()
                    if allowed_relations and relation not in allowed_relations:
                        filtered_edges += 1
                        continue
                    if not self._valid_at(edge_dict, as_of_dt):
                        filtered_edges += 1
                        continue
                    raw_weight = edge_dict.get("weight", edge_dict.get("confidence"))
                    edge_weight = (
                        float(raw_weight)
                        if isinstance(raw_weight, (int, float))
                        else 1.0
                    )
                    if edge_weight < min_confidence:
                        filtered_edges += 1
                        continue
                    next_weight = path_weight * max(0.0, min(1.0, edge_weight))
                    node_data = g.nodes.get(neighbor, {})
                    if not self._valid_at(node_data, as_of_dt):
                        filtered_nodes += 1
                        continue
                    node_type = node_data.get("node_type")
                    owner_attr = node_data.get("user_id")
                    if owner_attr is not None and str(owner_attr) != str(user_id):
                        filtered_nodes += 1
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
            "filtered_edges": filtered_edges,
            "filtered_nodes": filtered_nodes,
            "elapsed_ms": elapsed_ms,
            "budget_exhausted": budget_exhausted,
            "deadline_exhausted": time.perf_counter() > effective_deadline,
            "relation_filter": sorted(allowed_relations),
            "min_confidence": min_confidence,
            "as_of": as_of_dt.isoformat() if as_of_dt else None,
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

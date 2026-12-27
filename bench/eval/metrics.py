"""Retrieval-quality metrics.

All functions take an ordered list of retrieved ids (best first) and a set of
relevant/expected ids. Binary relevance is assumed, which matches how LOCOMO /
LongMemEval supply evidence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant ids that appear in the top-k retrieved."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    top = set(retrieved[:k])
    return len(top & rel) / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top-k retrieved that are relevant."""
    if k <= 0:
        return 0.0
    rel = set(relevant)
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = len(set(top) & rel)
    return hits / k


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant id (0 if none retrieved)."""
    rel = set(relevant)
    for idx, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Normalized discounted cumulative gain at k (binary relevance)."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for idx, r in enumerate(retrieved[:k], start=1):
        if r in rel and r not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(r)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def aggregate(values: list[float]) -> float:
    """Mean of a list, 0.0 when empty."""
    return mean(values) if values else 0.0

def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant id appears in the top-k retrieved, else 0.0."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    return 1.0 if rel.intersection(retrieved[:k]) else 0.0


def average_precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Average precision at k with duplicate retrieved ids counted once."""
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    hits = 0
    seen: set[str] = set()
    precision_sum = 0.0
    for idx, item in enumerate(retrieved[:k], start=1):
        if item in rel and item not in seen:
            seen.add(item)
            hits += 1
            precision_sum += hits / idx
    return precision_sum / len(rel)


def mean_average_precision_at_k(
    rankings: Sequence[Sequence[str]],
    relevant_sets: Sequence[Iterable[str]],
    k: int,
) -> float:
    """MAP@k across a list of query rankings."""
    if not rankings:
        return 0.0
    values = [
        average_precision_at_k(ranking, relevant, k)
        for ranking, relevant in zip(rankings, relevant_sets)
    ]
    return mean(values) if values else 0.0


def complete_evidence_coverage(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 when every annotated relevant id is retrieved within top-k."""
    rel = set(relevant)
    if not rel:
        return 0.0
    return 1.0 if rel.issubset(set(retrieved[:k])) else 0.0


def ndcg_at_k_graded(
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float:
    """nDCG@k with graded relevance gains ``2**rel - 1`` (duplicates counted once)."""
    if not relevance or k <= 0:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for idx, item in enumerate(retrieved[:k], start=1):
        if item in relevance and item not in seen:
            seen.add(item)
            gain = (2.0 ** float(relevance[item])) - 1.0
            dcg += gain / math.log2(idx + 1)
    ideal_gains = sorted(
        ((2.0 ** float(value)) - 1.0 for value in relevance.values()), reverse=True
    )[:k]
    idcg = sum(gain / math.log2(index + 1) for index, gain in enumerate(ideal_gains, 1))
    return dcg / idcg if idcg > 0 else 0.0

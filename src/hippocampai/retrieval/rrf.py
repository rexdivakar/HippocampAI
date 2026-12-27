"""Reciprocal Rank Fusion."""


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]],
    k: int = 60,
    c: int = 60,
    *,
    normalize: bool = False,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        rankings: List of ranked results [(id, score), ...].
        k: Ranking depth (how many positions from each list contribute).
        c: RRF smoothing constant (config ``RRF_K``), distinct from depth.
        normalize: Divide fused scores by the theoretical maximum for the number
            of active (non-empty) arms so scores stay in [0, 1] regardless of c
            and how many arms produced results.

    Returns:
        Fused ranking [(id, rrf_score), ...].
    """
    rrf_scores: dict[str, float] = {}
    depth = max(0, int(k))
    constant = max(0, int(c))
    active_arms = 0
    for ranking in rankings:
        if not ranking or depth <= 0:
            continue
        active_arms += 1
        for rank, (doc_id, _) in enumerate(ranking[:depth], start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rank + constant)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    if normalize and active_arms:
        maximum = active_arms / (1.0 + constant)
        if maximum > 0:
            fused = [(doc_id, score / maximum) for doc_id, score in fused]
    return fused

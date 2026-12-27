"""Deterministic statistical helpers for benchmark reports (no SciPy required)."""

from __future__ import annotations

import random
from statistics import mean
from typing import Callable, Optional, Sequence


def bootstrap_ci(
    values: Sequence[float],
    *,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    statistic: Callable[[Sequence[float]], float] = mean,
) -> dict[str, Optional[float] | int]:
    """Percentile bootstrap confidence interval for the mean (or supplied statistic)."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {
            "mean": None,
            "low": None,
            "high": None,
            "confidence": confidence,
            "samples": 0,
            "seed": seed,
        }
    observed = float(statistic(clean))
    if len(clean) == 1 or samples <= 0:
        return {
            "mean": observed,
            "low": observed,
            "high": observed,
            "confidence": confidence,
            "samples": 0,
            "seed": seed,
        }
    rng = random.Random(seed)
    estimates: list[float] = []
    n = len(clean)
    for _ in range(samples):
        resample = [clean[rng.randrange(n)] for _ in range(n)]
        estimates.append(float(statistic(resample)))
    estimates.sort()
    alpha = max(0.0, min(1.0, 1.0 - confidence))
    low_index = max(0, int((alpha / 2) * samples))
    high_index = min(samples - 1, int((1.0 - alpha / 2) * samples))
    return {
        "mean": observed,
        "low": estimates[low_index],
        "high": estimates[high_index],
        "confidence": confidence,
        "samples": samples,
        "seed": seed,
    }


def paired_bootstrap_delta(
    candidate: Sequence[Optional[float]],
    baseline: Sequence[Optional[float]],
    *,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Optional[float] | int]:
    """Paired bootstrap mean difference (candidate - baseline) over shared questions.

    Missing values in either arm are excluded pair-wise and counted explicitly.
    """
    pairs = [
        (float(a), float(b))
        for a, b in zip(candidate, baseline)
        if a is not None and b is not None
    ]
    if not pairs:
        return {
            "delta": None,
            "low": None,
            "high": None,
            "pairs": 0,
            "missing": max(len(candidate), len(baseline)),
            "confidence": confidence,
            "samples": 0,
            "seed": seed,
            "p_value": None,
        }
    deltas = [a - b for a, b in pairs]
    ci = bootstrap_ci(deltas, samples=samples, confidence=confidence, seed=seed)
    observed = float(mean(deltas))
    rng = random.Random(seed + 1)
    extreme = 0
    for _ in range(max(1, samples)):
        signs = [1 if rng.random() < 0.5 else -1 for _ in deltas]
        mean_permuted = sum(sign * value for sign, value in zip(signs, deltas)) / len(deltas)
        if abs(mean_permuted) >= abs(observed):
            extreme += 1
    return {
        "delta": observed,
        "low": ci["low"],
        "high": ci["high"],
        "pairs": len(pairs),
        "missing": max(len(candidate), len(baseline)) - len(pairs),
        "confidence": confidence,
        "samples": samples,
        "seed": seed,
        "p_value": extreme / max(1, samples),
    }


def summary_with_ci(
    values: Sequence[float],
    *,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Optional[float] | int]:
    return bootstrap_ci(
        values, samples=samples, confidence=confidence, seed=seed
    )


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile (fraction in [0, 1]) with explicit empty handling."""
    clean = sorted(float(value) for value in values if value is not None)
    if not clean:
        return 0.0
    fraction = max(0.0, min(1.0, float(fraction)))
    index = (len(clean) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(clean) - 1)
    return clean[low] + (index - low) * (clean[high] - clean[low])


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, Optional[float] | int]:
    """Count/min/mean/P50/P95/P99 summary for per-query latency measurements."""
    clean = [float(value) for value in latencies_ms if value is not None]
    if not clean:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }
    return {
        "count": len(clean),
        "min": min(clean),
        "mean": float(mean(clean)),
        "p50": percentile(clean, 0.50),
        "p95": percentile(clean, 0.95),
        "p99": percentile(clean, 0.99),
    }

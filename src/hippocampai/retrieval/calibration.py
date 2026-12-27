"""Validation-backed confidence calibration for retrieval/reranking gates.

Raw cross-encoder logits are not treated as calibrated probabilities. This
module fits a regularized logistic calibrator on a labelled validation split
and exposes Brier/ECE diagnostics; runtime gates use calibrated probabilities
only when a validated calibration artifact is present (or the conservative
default threshold forces reranking).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

FEATURE_NAMES = (
    "top_score",
    "margin",
    "exact_match",
    "query_coverage",
    "identifier_presence",
)


def _sigmoid(value: float) -> float:
    if value >= 35:
        return 1.0
    if value <= -35:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


@dataclass(frozen=True)
class CalibrationArtifact:
    feature_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    intercept: float
    threshold: float
    validation: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationArtifact":
        names = tuple(data.get("feature_names") or FEATURE_NAMES)
        coefficients = tuple(float(value) for value in data["coefficients"])
        return cls(
            feature_names=names,
            coefficients=coefficients,
            intercept=float(data.get("intercept", 0.0)),
            threshold=float(data.get("threshold", 0.9)),
            validation={
                str(key): float(value)
                for key, value in (data.get("validation") or {}).items()
                if isinstance(value, (int, float))
            },
            provenance=dict(data.get("provenance") or {}),
        )

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> Optional["CalibrationArtifact"]:
        target = Path(path) if path else Path(__file__).with_name("calibration.json")
        if not target.exists():
            return None
        try:
            return cls.from_dict(json.loads(target.read_text()))
        except Exception:  # noqa: BLE001
            return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "coefficients": list(self.coefficients),
            "intercept": self.intercept,
            "threshold": self.threshold,
            "validation": dict(self.validation),
            "provenance": dict(self.provenance),
        }


def feature_vector(features: dict[str, float], names: Iterable[str] = FEATURE_NAMES) -> list[float]:
    return [float(features.get(name, 0.0)) for name in names]


class PreRerankCalibrator:
    """Regularized logistic calibrator with offline validation metrics."""

    def __init__(self, artifact: Optional[CalibrationArtifact] = None) -> None:
        self.artifact = artifact

    @property
    def available(self) -> bool:
        return self.artifact is not None

    def predict(self, features: dict[str, float]) -> Optional[float]:
        artifact = self.artifact
        if artifact is None:
            return None
        vector = feature_vector(features, artifact.feature_names)
        logit = artifact.intercept + sum(
            coefficient * value
            for coefficient, value in zip(artifact.coefficients, vector)
        )
        return _sigmoid(logit)

    def threshold(self) -> float:
        if self.artifact is None:
            return 1.1  # unreachable: always rerank when no validated artifact
        return self.artifact.threshold

    @staticmethod
    def fit(
        samples: list[tuple[dict[str, float], float]],
        *,
        l2: float = 0.01,
        iterations: int = 500,
        learning_rate: float = 0.2,
        threshold: float = 0.9,
        validation: Optional[dict[str, float]] = None,
        provenance: Optional[dict[str, Any]] = None,
    ) -> CalibrationArtifact:
        if len(samples) < 4:
            raise ValueError("At least four calibration samples are required")
        names = FEATURE_NAMES
        n = float(len(samples))
        weights = [0.0] * len(names)
        bias = 0.0
        x_rows = [feature_vector(features, names) for features, _ in samples]
        y_rows = [max(0.0, min(1.0, float(label))) for _, label in samples]
        # Full-batch gradient descent on regularized log-loss (deterministic).
        for _ in range(max(1, int(iterations))):
            grad_w = [0.0] * len(names)
            grad_b = 0.0
            for x, y in zip(x_rows, y_rows):
                logit = bias + sum(w * xi for w, xi in zip(weights, x))
                pred = _sigmoid(logit)
                error = pred - y
                grad_b += error
                for idx, xi in enumerate(x):
                    grad_w[idx] += error * xi
            bias -= learning_rate * grad_b / n
            for idx in range(len(weights)):
                weights[idx] -= learning_rate * (
                    grad_w[idx] / n + l2 * weights[idx]
                )
        artifact = CalibrationArtifact(
            feature_names=names,
            coefficients=tuple(weights),
            intercept=bias,
            threshold=float(threshold),
            validation=dict(validation or {}),
            provenance=dict(provenance or {}),
        )
        return artifact

    @staticmethod
    def metrics(
        artifact: CalibrationArtifact,
        samples: list[tuple[dict[str, float], float]],
        bins: int = 10,
    ) -> dict[str, float]:
        calibrator = PreRerankCalibrator(artifact)
        predictions: list[tuple[float, float]] = []
        for features, label in samples:
            probability = calibrator.predict(features)
            if probability is None:
                continue
            predictions.append((probability, max(0.0, min(1.0, float(label)))))
        if not predictions:
            return {"count": 0.0}
        brier = sum((prob - label) ** 2 for prob, label in predictions) / len(predictions)
        bucket_pairs: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
        for prob, label in predictions:
            index = min(bins - 1, max(0, int(prob * bins)))
            bucket_pairs[index].append((prob, label))
        ece = 0.0
        for bucket in bucket_pairs:
            if not bucket:
                continue
            avg_prob = sum(p for p, _ in bucket) / len(bucket)
            avg_label = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / len(predictions)) * abs(avg_prob - avg_label)
        accuracy = sum(1.0 for prob, label in predictions if (prob >= 0.5) == (label >= 0.5))
        return {
            "count": float(len(predictions)),
            "brier": brier,
            "ece": ece,
            "accuracy": accuracy / len(predictions),
            "mean_prediction": sum(prob for prob, _ in predictions) / len(predictions),
            "positive_rate": sum(label for _, label in predictions) / len(predictions),
        }


def default_pre_rerank_calibrator() -> PreRerankCalibrator:
    return PreRerankCalibrator(CalibrationArtifact.load())

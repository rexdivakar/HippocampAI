"""Fit and validate pre-rerank confidence calibration on a disjoint split.

Run locally against disposable Qdrant/Redis with cached embedding model:

    python -m bench.calibrate_reranker --output bench/calibration/pre_rerank_calibration.json

The pre-rerank gate uses retrieval confidence features (not raw cross-encoder
logits). Labels indicate whether the top fused candidate is annotated relevant;
calibration metrics are computed on a held-out split and copied into the runtime
artifact consumed by ``retrieval.calibration.default_pre_rerank_calibrator``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from bench.ablation import _cleanup_client_collections, build_instrumented_client
from bench.compare_memory import normalize
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.calibration import PreRerankCalibrator
from hippocampai.retrieval.identifiers import extract_identifiers
from hippocampai.retrieval.retriever import HybridRetriever


class _CapturingReranker:
    def __init__(self) -> None:
        self.captured: list[tuple[str, list[tuple[str, str, float]]]] = []

    def rerank(self, query, candidates, top_k=20):
        self.captured.append((query, list(candidates)))
        return [
            (doc_id, text, orig_score, float(orig_score)) for doc_id, text, orig_score in candidates
        ][:top_k]


def _calibration_queries() -> tuple[list[tuple[str, str]], list[tuple[str, set[str], str]]]:
    rng = random.Random(73021)
    first = [
        "Amara Okafor",
        "Benoit Laurent",
        "Chiara Ricci",
        "Daisuke Tanaka",
        "Elif Yilmaz",
        "Farhana Rahman",
        "Gideon Mensah",
        "Hana Novakova",
        "Ibrahim Alves",
        "Jocelyn Park",
        "Kwame Asante",
        "Linh Nguyen",
        "Mateo Silva",
        "Nadia Petrova",
        "Omar Haddad",
        "Priya Deshmukh",
        "Quentin Dubois",
        "Rina Sato",
        "Soren Lindqvist",
        "Tariq Aziz",
        "Amina Hassan",
        "Boris Ivanov",
        "Camila Rojas",
        "Dmitri Volkov",
        "Esther Mensah",
        "Felix Wagner",
        "Grace Kimani",
        "Hugo Martins",
        "Isabel Navarro",
        "Jonas Berg",
        "Keiko Matsuda",
        "Lucas Pereira",
        "Mina Choi",
        "Nabil Farouk",
        "Olga Sokolova",
        "Pablo Herrera",
        "Qi Zhang",
        "Rosa Delgado",
        "Stefan Novak",
        "Thandi Dlamini",
    ]
    towns = ["Uppsala", "Valparaiso", "Windhoek", "Xalapa", "Yerevan", "Zagreb"]
    editors = ["Lapce", "Micro", "Nano", "Pico", "AcmeEdit", "Bluefish"]
    rows: list[tuple[str, str]] = []
    queries: list[tuple[str, set[str], str]] = []
    for i, person in enumerate(first):
        town = rng.choice(towns)
        editor = rng.choice(editors)
        order = f"ORD-{55000 + i}-{rng.choice(['ALPHA', 'BETA', 'GAMMA'])}"
        rows.extend(
            [
                (f"cal-loc-{i}", f"{person} works in {town}."),
                (f"cal-pref-{i}", f"{person} prefers using {editor} for programming."),
                (f"cal-order-{i}", f"{person}'s order reference is {order}."),
                (
                    f"cal-noise-{i}",
                    f"{person} wrote a note about {rng.choice(['ledger', 'canvas', 'kernel', 'garden'])}.",
                ),
            ]
        )
        queries.extend(
            [
                (f"Where is {person}'s job located?", {f"cal-loc-{i}"}, "fact"),
                (f"Which code editor does {person} like best?", {f"cal-pref-{i}"}, "preference"),
                (f"What is {person}'s order reference?", {f"cal-order-{i}"}, "identifier"),
            ]
        )
    # Add ambiguous/no-exact-identifier queries so the calibrator observes both
    # confident and uncertain top-1 pre-rerank candidates.
    generic = [
        "Which code editor is preferred for programming at work?",
        "Where does someone work in a city?",
        "What order reference was assigned?",
        "Which programming editor do people like best?",
        "Find a note about the ledger and garden.",
        "Which person prefers using an editor for programming?",
        "What status note exists about the canvas?",
        "Where is a job located?",
    ]
    all_gold = [gold for _, gold, _ in queries]
    for idx, question in enumerate(generic * 3):
        gold = all_gold[(idx * 7) % len(all_gold)]
        queries.append((question, gold, "generic"))
    rng.shuffle(rows)
    rng.shuffle(queries)
    return rows, queries


def _split_key(query: str, category: str) -> float:
    digest = hashlib.sha256(f"{category}:{query}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    token = uuid.uuid4().hex[:10]
    state_dir = Path(
        "/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/phaseB-calibration"
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    client, _counters = build_instrumented_client(
        qdrant_url="http://127.0.0.1:6333",
        qdrant_api_key="local-test-key",
        embed_model="BAAI/bge-small-en-v1.5",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        sqlite_path=state_dir / f"{token}.sqlite",
        token=token,
        enable_telemetry=False,
    )
    rows, queries = _calibration_queries()
    user_id = f"calibration-{token}"
    capture = _CapturingReranker()
    client.retriever.reranker = capture
    client.retriever.rerank_gating = False
    text_to_id = {normalize(text): doc_id for doc_id, text in rows}
    samples: list[tuple[dict[str, float], float, str, str]] = []
    try:
        for _doc_id, text in rows:
            client.remember(text, user_id=user_id)
        # Warm lexical index once so all feature collection runs are steady-state.
        client.recall(queries[0][0], user_id=user_id, k=5)
        for query, gold, category in queries:
            capture.captured.clear()
            client.retriever.retrieve(
                query,
                user_id,
                k=5,
                search_mode=SearchMode.HYBRID,
                enable_reranking=True,
                enable_score_breakdown=False,
                profile="deep",
            )
            if not capture.captured:
                continue
            _captured_query, ordered = capture.captured[-1]
            identifiers = extract_identifiers(query)
            features = HybridRetriever._pre_rerank_features(query, identifiers, ordered)
            top_text = ordered[0][1]
            top_id = text_to_id.get(normalize(top_text))
            label = 1.0 if top_id in gold else 0.0
            samples.append((features, label, category, query))
    finally:
        _cleanup_client_collections(client)

    train = [
        (features, label) for features, label, _cat, _q in samples if _split_key(_q, _cat) < 0.7
    ]
    test = [
        (features, label) for features, label, _cat, _q in samples if _split_key(_q, _cat) >= 0.7
    ]
    # Fit on train only; select threshold on validation split by maximizing skip
    # coverage subject to high top-1 precision for skipped samples.
    artifact = PreRerankCalibrator.fit(
        train,
        l2=0.02,
        iterations=1200,
        learning_rate=0.5,
        threshold=0.9,
        provenance={
            "dataset": "synthetic calibration split (disjoint from quality_eval held-out)",
            "seed": 73021,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "train_samples": len(train),
            "validation_samples": len(test),
            "label": "top-1 pre-rerank fused candidate is annotated relevant",
            "note": "Retrieval confidence features calibrated before reranking; raw reranker logits are not used for the gate.",
        },
    )
    validation_metrics = PreRerankCalibrator.metrics(artifact, test)
    best_threshold = 0.9
    best_skipped = 0.0
    for index in range(50, 99):
        threshold = index / 100.0
        skipped = [
            label
            for features, label in test
            if (PreRerankCalibrator(artifact).predict(features) or 0.0) >= threshold
        ]
        if len(skipped) < max(1, len(test) // 10):
            continue
        precision = sum(skipped) / len(skipped)
        if precision >= 0.97 and len(skipped) / max(1, len(test)) >= best_skipped:
            best_threshold = threshold
            best_skipped = len(skipped) / max(1, len(test))
    artifact = CalibrationArtifact_with_threshold(artifact, best_threshold, validation_metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "samples": len(samples),
                "train": len(train),
                "validation": len(test),
                "validation_metrics": validation_metrics,
                "threshold": best_threshold,
                "skip_fraction_validation": best_skipped,
                "coefficients": artifact.coefficients,
                "intercept": artifact.intercept,
            },
            indent=2,
        )
    )
    return 0


def CalibrationArtifact_with_threshold(artifact, threshold, validation_metrics):
    from hippocampai.retrieval.calibration import CalibrationArtifact

    return CalibrationArtifact(
        feature_names=artifact.feature_names,
        coefficients=artifact.coefficients,
        intercept=artifact.intercept,
        threshold=threshold,
        validation=validation_metrics,
        provenance=artifact.provenance,
    )


if __name__ == "__main__":
    raise SystemExit(main())

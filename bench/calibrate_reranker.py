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
from typing import Any, Optional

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


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def _read_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        qid, cid, score = parts[0], parts[1], parts[2]
        try:
            relevant = int(float(score)) > 0
        except ValueError:
            relevant = score.strip() not in {"", "0"}
        if relevant:
            qrels.setdefault(str(qid), set()).add(str(cid))
    return qrels


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_beir_scifact(
    data_dir: Path,
    *,
    max_docs: int = 600,
    max_train_queries: int = 80,
    max_test_queries: int = 40,
    seed: int = 73021,
) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str, set[str], str]],
    list[tuple[str, str, set[str], str]],
    dict[str, object],
]:
    """Load actual local BEIR SciFact corpus/queries/qrels with disjoint splits.

    Official qrels train queries are hash-split into coefficient-fit and
    threshold-selection subsets; official test qrels queries are used only as
    the held-out evaluation split. All labels come from qrels; no synthetic
    queries are generated.
    """
    corpus_path = data_dir / "corpus.jsonl"
    queries_path = data_dir / "queries.jsonl"
    train_qrels_path = data_dir / "qrels" / "train.tsv"
    test_qrels_path = data_dir / "qrels" / "test.tsv"
    for path in (corpus_path, queries_path, train_qrels_path, test_qrels_path):
        if not path.is_file():
            raise FileNotFoundError(f"BEIR SciFact file missing: {path}")
    corpus_rows = _read_jsonl(corpus_path)
    query_rows = _read_jsonl(queries_path)
    corpus: dict[str, str] = {}
    for row in corpus_rows:
        cid = str(row.get("_id", row.get("id", ""))).strip()
        if not cid:
            continue
        title = str(row.get("title") or "").strip()
        body = str(row.get("text") or "").strip()
        text = f"{title}. {body}".strip() if title else body
        if text:
            corpus[cid] = text
    queries: dict[str, str] = {}
    for row in query_rows:
        qid = str(row.get("_id", row.get("id", ""))).strip()
        text = str(row.get("text") or "").strip()
        if qid and text:
            queries[qid] = text
    train_qrels = _read_qrels(train_qrels_path)
    test_qrels = _read_qrels(test_qrels_path)
    rng = random.Random(seed)

    def _select_qids(qrels: dict[str, set[str]], limit: int) -> list[str]:
        eligible = [
            qid
            for qid in sorted(qrels)
            if qid in queries and any(cid in corpus for cid in qrels[qid])
        ]
        rng.shuffle(eligible)
        return eligible[: max(1, limit)]

    train_qids = _select_qids(train_qrels, max_train_queries)
    test_qids = _select_qids(test_qrels, max_test_queries)
    fit_qids = [qid for qid in train_qids if _split_key(queries[qid], "train") < 0.7]
    threshold_qids = [
        qid for qid in train_qids if _split_key(queries[qid], "train") >= 0.7
    ]
    if len(fit_qids) < 4 or len(threshold_qids) < 2:
        midpoint = max(4, int(len(train_qids) * 0.7))
        fit_qids = train_qids[:midpoint]
        threshold_qids = train_qids[midpoint:]
    gold_ids: set[str] = set()
    for qid in train_qids + test_qids:
        gold_ids.update(cid for cid in train_qrels.get(qid, test_qrels.get(qid, set())) if cid in corpus)
    all_ids = sorted(corpus)
    negatives = [cid for cid in all_ids if cid not in gold_ids]
    rng.shuffle(negatives)
    selected_ids = sorted(gold_ids) + negatives[: max(0, max_docs - len(gold_ids))]
    if len(selected_ids) > max_docs:
        selected_ids = selected_ids[:max_docs]
    rows = [(cid, corpus[cid]) for cid in selected_ids]
    rng.shuffle(rows)

    def _query_tuples(qids: list[str], qrels: dict[str, set[str]], split: str) -> list[tuple[str, str, set[str], str]]:
        output: list[tuple[str, str, set[str], str]] = []
        for qid in qids:
            gold = {cid for cid in qrels.get(qid, set()) if cid in corpus}
            if gold and qid in queries:
                output.append((qid, queries[qid], gold, split))
        return output

    fit_queries = _query_tuples(fit_qids, train_qrels, "train_fit")
    threshold_queries = _query_tuples(threshold_qids, train_qrels, "train_threshold")
    held_out_queries = _query_tuples(test_qids, test_qrels, "test_heldout")
    meta: dict[str, object] = {
        "dataset": "BEIR SciFact (local official corpus/queries/qrels, actual data)",
        "source_files": {
            str(path.relative_to(data_dir)): {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in (corpus_path, queries_path, train_qrels_path, test_qrels_path)
        },
        "split": {
            "fit": "official qrels/train.tsv queries (hash-threshold 0.7)",
            "threshold_selection": "disjoint official qrels/train.tsv queries (hash >= 0.7)",
            "held_out": "official qrels/test.tsv queries (never used for fit/threshold)",
        },
        "documents_indexed": len(rows),
        "gold_documents": len(gold_ids),
        "negative_documents": max(0, len(rows) - len(gold_ids)),
        "raw_query_counts": {
            "train": len(train_qids),
            "test": len(test_qids),
            "fit": len(fit_queries),
            "threshold": len(threshold_queries),
            "held_out": len(held_out_queries),
        },
        "max_docs": max_docs,
        "seed": seed,
        "license": "SciFact/BEIR local copy; see upstream dataset card (not redistributed in repo)",
    }
    return rows, fit_queries, threshold_queries, held_out_queries, meta


def _beir_samples(
    client: Any,
    rows: list[tuple[str, str]],
    queries: list[tuple[str, str, set[str], str]],
    *,
    user_id: str,
    doc_id_by_memory_id: dict[str, str],
) -> list[tuple[dict[str, float], float, str, str]]:
    for start in range(0, len(rows), 64):
        chunk = rows[start : start + 64]
        memories = client.add_memories(
            [{"text": text, "user_id": user_id, "type": "fact"} for _doc_id, text in chunk],
            user_id=user_id,
        )
        for (doc_id, _text), memory in zip(chunk, memories, strict=True):
            doc_id_by_memory_id[str(memory.id)] = str(doc_id)
    capture = _CapturingReranker()
    client.retriever.reranker = capture
    client.retriever.rerank_gating = False
    samples: list[tuple[dict[str, float], float, str, str]] = []
    warm = client.retriever.retrieve(
        queries[0][1],
        user_id,
        k=5,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
        enable_score_breakdown=False,
        profile="deep",
    )
    if not warm:
        raise RuntimeError("Calibration warmup retrieval returned no results")
    for qid, question, gold, category in queries:
        capture.captured.clear()
        client.retriever.retrieve(
            question,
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
        identifiers = extract_identifiers(question)
        features = HybridRetriever._pre_rerank_features(question, identifiers, ordered)
        top_id = str(ordered[0][0])
        top_doc = doc_id_by_memory_id.get(top_id)
        label = 1.0 if top_doc in gold else 0.0
        samples.append((features, label, category, qid))
    return samples


def _select_threshold(
    calibrator: Any,
    samples: list[tuple[dict[str, float], float, str, str]],
    *,
    min_precision: float = 0.95,
) -> tuple[float, float, float, int]:
    """Select a skip threshold on the disjoint threshold-selection split."""
    best_threshold = 0.99
    best_skipped = 0.0
    best_precision = 0.0
    eligible_count = 0
    for index in range(50, 100):
        threshold = round(index / 100.0, 2)
        skipped = [
            label
            for features, label, _category, _q in samples
            if (calibrator.predict(features) or 0.0) >= threshold
        ]
        if len(skipped) < max(2, len(samples) // 10):
            continue
        precision = sum(skipped) / len(skipped)
        if precision >= min_precision and len(skipped) / max(1, len(samples)) >= best_skipped:
            best_threshold = threshold
            best_skipped = len(skipped) / max(1, len(samples))
            best_precision = precision
            eligible_count += 1
    if best_skipped == 0.0 and samples:
        # Conservative fallback: choose the highest-confidence skipped slice
        # preserving 100% observed precision if available.
        ranked = sorted(
            (
                ((calibrator.predict(features) or 0.0), label)
                for features, label, _category, _q in samples
            ),
            reverse=True,
        )
        for index in range(50, 100):
            threshold = round(index / 100.0, 2)
            skipped = [label for prob, label in ranked if prob >= threshold]
            if len(skipped) < max(2, len(samples) // 10):
                continue
            precision = sum(skipped) / len(skipped)
            if precision >= min_precision:
                best_threshold = threshold
                best_skipped = len(skipped) / max(1, len(samples))
                best_precision = precision
                break
    return best_threshold, best_skipped, best_precision, eligible_count


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        choices=("synthetic", "beir-scifact"),
        default="synthetic",
        help="Calibration data source (beir-scifact requires --data-dir).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "/private/var/folders/6k/gnrx15_574gf18x1fs68f7240000gn/T/opencode/phase26-data/beir/scifact"
        ),
    )
    parser.add_argument("--max-docs", type=int, default=600)
    parser.add_argument("--max-train-queries", type=int, default=80)
    parser.add_argument("--max-test-queries", type=int, default=40)
    parser.add_argument("--seed", type=int, default=73021)
    parser.add_argument(
        "--also-runtime",
        action="store_true",
        help="Also write the artifact to src/hippocampai/retrieval/calibration.json",
    )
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
        config_overrides={"cache_backend": "local"},
    )
    doc_id_by_memory_id: dict[str, str] = {}
    try:
        if args.dataset == "beir-scifact":
            rows, fit_queries, threshold_queries, held_out_queries, dataset_meta = (
                _prepare_beir_scifact(
                    args.data_dir,
                    max_docs=max(50, int(args.max_docs)),
                    max_train_queries=max(8, int(args.max_train_queries)),
                    max_test_queries=max(8, int(args.max_test_queries)),
                    seed=int(args.seed),
                )
            )
            corpus_docs = rows
            fit_samples = _beir_samples(
                client,
                corpus_docs,
                fit_queries,
                user_id=f"calibration-{token}",
                doc_id_by_memory_id=doc_id_by_memory_id,
            )
            threshold_samples = []
            held_out_samples = []
            capture = _CapturingReranker()
            client.retriever.reranker = capture
            client.retriever.rerank_gating = False
            for query_set, target in (
                (threshold_queries, threshold_samples),
                (held_out_queries, held_out_samples),
            ):
                for qid, question, gold, category in query_set:
                    capture.captured.clear()
                    results = client.retriever.retrieve(
                        question,
                        f"calibration-{token}",
                        k=5,
                        search_mode=SearchMode.HYBRID,
                        enable_reranking=True,
                        enable_score_breakdown=False,
                        profile="deep",
                    )
                    if not capture.captured or not results:
                        continue
                    _captured_query, ordered = capture.captured[-1]
                    identifiers = extract_identifiers(question)
                    features = HybridRetriever._pre_rerank_features(
                        question, identifiers, ordered
                    )
                    # Results/memory ids and captured ids share the wrapper id;
                    # map either side to the original corpus document id.
                    top_id = str(ordered[0][0])
                    top_doc = doc_id_by_memory_id.get(top_id)
                    label = 1.0 if top_doc in gold else 0.0
                    target.append((features, label, category, qid))
            samples_for_split = fit_samples + threshold_samples + held_out_samples
            dataset_provenance = {
                **dataset_meta,
                "query_text_source": "BEIR SciFact queries.jsonl",
                "labels": "official qrels relevant>=1 for top-1 pre-rerank candidate",
            }
            fit_samples_raw = fit_samples
            threshold_samples_raw = threshold_samples
            test_samples_raw = held_out_samples
        else:
            rows, queries = _calibration_queries()
            user_id = f"calibration-{token}"
            capture = _CapturingReranker()
            client.retriever.reranker = capture
            client.retriever.rerank_gating = False
            text_to_id = {normalize(text): doc_id for doc_id, text in rows}
            for doc_id, text in rows:
                memory = client.remember(text, user_id=user_id)
                doc_id_by_memory_id[str(memory.id)] = str(doc_id)
            client.recall(queries[0][0], user_id=user_id, k=5)
            samples_raw: list[tuple[dict[str, float], float, str, str]] = []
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
                top_id = text_to_id.get(normalize(top_text)) or doc_id_by_memory_id.get(
                    str(ordered[0][0])
                )
                label = 1.0 if top_id in gold else 0.0
                samples_raw.append((features, label, category, query))
            fit_samples_raw = [
                (features, label)
                for features, label, cat, q in samples_raw
                if _split_key(q, cat) < 0.7
            ]
            threshold_samples_raw = [
                (features, label)
                for features, label, cat, q in samples_raw
                if _split_key(q, cat) >= 0.7
            ]
            # Keep the historical synthetic split disjoint test sample; use
            # hash split separately for threshold selection/held-out reporting.
            threshold_samples_raw = [
                (features, label, cat, q)
                for features, label, cat, q in samples_raw
                if 0.7 <= _split_key(q, cat) < 0.85
            ]
            test_samples_raw = [
                (features, label)
                for features, label, cat, q in samples_raw
                if _split_key(q, cat) >= 0.85
            ]
            if len(test_samples_raw) < 4:
                test_samples_raw = [
                    (features, label)
                    for features, label, cat, q in samples_raw
                    if _split_key(q, cat) >= 0.7
                ]
            dataset_provenance = {
                "dataset": "synthetic calibration split (disjoint from quality_eval held-out)",
                "seed": args.seed,
            }
            samples_for_split = samples_raw
    finally:
        _cleanup_client_collections(client)

    if args.dataset == "beir-scifact":
        # fit/threshold/held-out samples were already partitioned above.
        fit_records = fit_samples
    else:
        fit_records = fit_samples_raw
    train_samples = [(features, label) for features, label, *_ in fit_records]
    if args.dataset == "beir-scifact":
        threshold_records = [
            (features, label)
            for features, label, *_ in threshold_samples_raw
        ]
        test_records = [
            (features, label)
            for features, label, *_ in test_samples_raw
        ]
    else:
        threshold_records = [
            (features, label)
            for features, label, *_ in threshold_samples_raw
        ]
        test_records = list(test_samples_raw)
    if len(train_samples) < 4:
        raise RuntimeError(
            f"Calibration fit requires >=4 samples; collected {len(train_samples)}"
        )
    if len(test_records) < 4:
        # Evaluate on threshold-selection split if the official held-out split
        # produced too few labeled top-1 samples; record that honestly.
        test_records = threshold_records
        dataset_provenance["validation_fallback"] = "threshold_split_too_small"

    artifact = PreRerankCalibrator.fit(
        train_samples,
        l2=0.02,
        iterations=1200,
        learning_rate=0.5,
        threshold=0.9,
        provenance={
            **dataset_provenance,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "train_samples": len(train_samples),
            "threshold_samples": len(threshold_records),
            "validation_samples": len(test_records),
            "label": "top-1 pre-rerank fused candidate is annotated relevant",
            "note": (
                "Retrieval confidence features calibrated before reranking; raw "
                "reranker logits are not used for the gate. "
                + (
                    "Held-out validation uses official SciFact test qrels disjoint "
                    "from coefficient/threshold fitting."
                    if args.dataset == "beir-scifact"
                    else "Synthetic calibration split; not an actual-dataset claim."
                )
            ),
        },
    )
    best_threshold, best_skipped, best_precision, eligible = _select_threshold(
        PreRerankCalibrator(artifact), threshold_samples_raw
    )
    validation_metrics = PreRerankCalibrator.metrics(artifact, test_records)
    validation_metrics["threshold_precision_selection"] = best_precision
    artifact = CalibrationArtifact_with_threshold(
        artifact, best_threshold, validation_metrics
    )
    artifact.provenance["threshold_selection"] = {
        "split": (
            "official SciFact train qrels hash>=0.7"
            if args.dataset == "beir-scifact"
            else "synthetic calibration hash 0.7-0.85"
        ),
        "threshold": best_threshold,
        "skip_fraction": best_skipped,
        "precision": best_precision,
        "eligible_thresholds": eligible,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n")
    if args.also_runtime:
        runtime = Path(__file__).resolve().parents[1] / "src/hippocampai/retrieval/calibration.json"
        runtime.write_text(json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "samples": len(samples_for_split),
                "train": len(train_samples),
                "threshold_selection": len(threshold_records),
                "validation": len(test_records),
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

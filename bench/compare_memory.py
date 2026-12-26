"""Reproducible evidence retrieval comparison; no answer-generating LLM."""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import time
import uuid
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"
K = 5
SEED = 24012
BACKENDS = ("hippocampai", "mem0", "langgraph", "graphiti", "zep")
URL = "http://127.0.0.1:6333"
KEY = "ci-local-only-not-a-secret"


def normalize(text):
    return " ".join(text.split())


def score(gold, ranked):
    """Score unique evidence ids. Repeated chunks occupy retrieval slots."""
    gold = set(gold)
    if not gold:
        raise ValueError("Question has no annotated evidence")
    matched = gold.intersection(ranked[:K])
    rank = next((i for i, item in enumerate(ranked[:K], 1) if item in gold), 0)
    return {
        "hit_at_5": float(bool(matched)),
        "recall_at_5": len(matched) / len(gold),
        "mrr_at_5": 1 / rank if rank else 0.0,
    }


def percentile(values, fraction):
    if not values:
        raise ValueError("No timing samples")
    values = sorted(values)
    index = (len(values) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (index - low) * (values[high] - values[low])


def synthetic(profile):
    """Same diverse corpus for every backend; questions omit the answers."""
    rng = random.Random(SEED)
    towns = ["Raleigh", "Tokyo", "Lisbon", "Oslo", "Chennai", "Nairobi", "Dublin", "Austin"]
    editors = ["Neovim", "VS Code", "Emacs", "Kate", "Sublime Text", "Zed", "Vim", "Helix"]
    count = 24 if profile == "smoke" else 96
    rows, queries = [], []
    for i in range(count):
        person = f"Person-{i:03d}"
        location = rng.choice(towns)
        editor = rng.choice(editors)
        rows.extend(
            [
                (f"loc-{i}", f"{person} works in {location}."),
                (f"pref-{i}", f"{person} prefers using {editor} for programming."),
                (f"hobby-{i}", f"{person} enjoys hiking during weekends."),
            ]
        )
        queries.extend(
            [
                (f"Where is {person}'s job located?", {f"loc-{i}"}, "fact"),
                (f"Which code editor does {person} like best?", {f"pref-{i}"}, "preference"),
            ]
        )
    rng.shuffle(rows)
    rng.shuffle(queries)
    return [("synthetic", rows, queries[: 48 if profile == "smoke" else 96])]


def locomo(data):
    """Two complete conversations; 20 deterministic eligible QA questions each."""
    groups = []
    for sample in sorted(data, key=lambda item: str(item["sample_id"]))[:2]:
        convo = sample["conversation"]
        rows = []
        sessions = sorted(
            (key for key in convo if re.fullmatch(r"session_\d+", key)),
            key=lambda key: int(key.split("_")[1]),
        )
        for session in sessions:
            date = convo.get(session + "_date_time", "")
            for turn in convo[session]:
                text = f"{date} | {turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    text += f" | Image caption: {turn['blip_caption']}"
                rows.append((str(turn["dia_id"]), text))
        ids = {key for key, _ in rows}
        questions = []
        for item in sample["qa"]:
            evidence = set(item.get("evidence") or [])
            if evidence and evidence <= ids and str(item.get("category")) != "5":
                questions.append((item["question"], evidence, str(item.get("category"))))
        random.Random(SEED).shuffle(questions)
        if len(questions) < 20:
            raise ValueError("LoCoMo conversation has fewer than 20 valid questions")
        groups.append((str(sample["sample_id"]), rows, questions[:20]))
    if len(groups) != 2:
        raise ValueError("Expected two LoCoMo conversations")
    return groups


def longmemeval(data):
    """Six answerable histories, one per available question type, then seeded fill."""
    valid = [
        item
        for item in data
        if item.get("answer_session_ids") and not str(item["question_id"]).endswith("_abs")
    ]
    random.Random(SEED).shuffle(valid)
    chosen, categories = [], set()
    for item in valid:
        category = str(item["question_type"])
        if category not in categories and len(chosen) < 6:
            chosen.append(item)
            categories.add(category)
    for item in valid:
        if len(chosen) == 6:
            break
        if item not in chosen:
            chosen.append(item)
    if len(chosen) != 6:
        raise ValueError("Expected six answerable LongMemEval-S histories")
    groups = []
    for item in chosen:
        rows = []
        ids = item["haystack_session_ids"]
        sessions = item["haystack_sessions"]
        dates = item["haystack_dates"]
        if not len(ids) == len(sessions) == len(dates):
            raise ValueError("Malformed LongMemEval history")
        for sid, turns, date in zip(ids, sessions, dates):
            # Fixed 120-word chunks, with visible role and date; no answer metadata.
            content = " ".join(f"{turn['role']}: {turn['content']}" for turn in turns)
            words = content.split()
            for start in range(0, len(words), 120):
                rows.append((str(sid), f"{date} | " + " ".join(words[start : start + 120])))
        gold = set(map(str, item["answer_session_ids"]))
        if not gold <= {key for key, _ in rows}:
            raise ValueError("Missing LongMemEval evidence session")
        groups.append(
            (
                str(item["question_id"]),
                rows,
                [(item["question"], gold, str(item["question_type"]))],
            )
        )
    return groups


class Hippocamp:
    def __init__(self):
        from hippocampai import MemoryClient

        self.client = MemoryClient()

    def add(self, user, text):
        self.client.remember(text, user_id=user)

    def stored_texts(self, user, limit):
        return [memory.text for memory in self.client.get_memories(user_id=user, limit=limit)]

    def search(self, user, query, k):
        results = self.client.recall(query, user_id=user, k=k)
        texts = []
        for item in results:
            memory = getattr(item, "memory", item)
            if isinstance(memory, dict):
                text = memory["text"]
            else:
                text = memory.text
            if not isinstance(text, str):
                raise TypeError("Expected retrieved memory text")
            texts.append(text)
        return texts


class Mem0:
    def __init__(self, root):
        from mem0 import Memory

        self.client = Memory.from_config(
            {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "url": URL,
                        "api_key": KEY,
                        "collection_name": "comparison_" + uuid.uuid4().hex,
                        "embedding_model_dims": 384,
                    },
                },
                "embedder": {
                    "provider": "huggingface",
                    "config": {
                        "model": os.environ["BENCH_MODEL_PATH"],
                        "embedding_dims": 384,
                        "model_kwargs": {"device": "cpu"},
                    },
                },
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": "disabled",
                        "api_key": "unused-local",
                        "openai_base_url": "http://127.0.0.1:9/v1",
                    },
                },
                "history_db_path": str(root / "mem0-history.sqlite"),
            }
        )

    def add(self, user, text):
        self.client.add(text, user_id=user, infer=False)

    def search(self, user, query, k):
        results = self.client.search(
            query,
            filters={"user_id": user},
            top_k=k,
            threshold=0.0,
            rerank=False,
        )
        return [item["memory"] for item in results["results"]]


class LangGraph:
    def __init__(self):
        from langgraph.store.memory import InMemoryStore
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(os.environ["BENCH_MODEL_PATH"], device="cpu")

        def embed(texts):
            return model.encode(texts, normalize_embeddings=True).tolist()

        self.client = InMemoryStore(index={"dims": 384, "embed": embed, "fields": ["text"]})

    def add(self, user, text):
        self.client.put((user,), uuid.uuid4().hex, {"text": text})

    def search(self, user, query, k):
        return [item.value["text"] for item in self.client.search((user,), query=query, limit=k)]


def _graphiti():
    from bench.compare_graphiti import GraphitiBackend

    return GraphitiBackend()


def _zep():
    from bench.compare_zep import ZepBackend

    return ZepBackend()


def evaluate(backend, suites):
    result = {}
    # Unique scopes and explicit warmup, excluded from timing.
    warm = "warmup-" + uuid.uuid4().hex
    backend.add(warm, "Warmup user prefers drinking herbal tea.")
    warm_result = backend.search(warm, "What tea does the warmup user prefer?", K)
    if not warm_result:
        raise RuntimeError("Warmup retrieval returned no records")

    # Positive control and cross-user isolation: no result is not treated as success alone.
    user_a, user_b = "isolation-a-" + uuid.uuid4().hex, "isolation-b-" + uuid.uuid4().hex
    secret_a = "The account owner's private hobby is collecting antique telescopes."
    secret_b = "The account owner's private hobby is restoring vintage bicycles."
    backend.add(user_a, secret_a)
    backend.add(user_b, secret_b)
    for owner, expected, forbidden in [(user_a, secret_a, secret_b), (user_b, secret_b, secret_a)]:
        hits = [normalize(text) for text in backend.search(owner, "What is my private hobby?", K)]
        if normalize(expected) not in hits or any(text != normalize(expected) for text in hits):
            raise RuntimeError(f"User isolation positive/negative control failed: {owner}")
        if normalize(forbidden) in hits:
            raise RuntimeError("Cross-user evidence leakage")

    for suite_name, groups in suites.items():
        stats, timings, ingest, unmapped, returned = [], [], [], 0, 0
        evidence_details = []
        storage_audits = []
        for group_id, rows, queries in groups:
            user = f"cmp-{uuid.uuid4().hex}"
            index = defaultdict(set)
            print(
                f"{suite_name} / {group_id}: {len(rows)} records, {len(queries)} queries",
                flush=True,
            )
            for doc_id, content in rows:
                index[normalize(content)].add(doc_id)
                start = time.perf_counter()
                backend.add(user, content)
                ingest.append(time.perf_counter() - start)
            if isinstance(backend, Hippocamp) and suite_name == "synthetic":
                expected = {normalize(content) for _, content in rows}
                actual = {
                    normalize(content) for content in backend.stored_texts(user, len(rows) + 1)
                }
                audit = {
                    "group": group_id,
                    "submitted_records": len(rows),
                    "expected_unique_texts": len(expected),
                    "stored_unique_texts": len(actual),
                    "missing_unique_texts": len(expected - actual),
                    "unexpected_unique_texts": len(actual - expected),
                }
                storage_audits.append(audit)
                print("STORAGE AUDIT:", json.dumps(audit, sort_keys=True), flush=True)
                if actual != expected:
                    raise RuntimeError(f"Native memory retention regression: {audit}")
            for query, gold, category in queries:
                start = time.perf_counter()
                texts = backend.search(user, query, K)
                timings.append(time.perf_counter() - start)
                ranked = []
                for content in texts[:K]:
                    candidates = index.get(normalize(content), set())
                    ranked.append(next(iter(candidates)) if len(candidates) == 1 else None)
                unmapped += ranked.count(None)
                returned += len(ranked)
                scores = score(gold, ranked)
                stats.append(scores)
                evidence_details.append(
                    {
                        "group": group_id,
                        "category": category,
                        "gold": sorted(gold),
                        "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                        "ranked": ranked,
                        **scores,
                    }
                )
        count = len(stats)
        result[suite_name] = {
            "queries": count,
            "records": len(ingest),
            **{key: sum(item[key] for item in stats) / count for key in stats[0]},
            "latency_p50_ms": percentile(timings, 0.50) * 1000,
            "latency_p95_ms": percentile(timings, 0.95) * 1000,
            "ingest_ops_sec": len(ingest) / sum(ingest),
            "unmapped_hits": unmapped,
            "returned_hits": returned,
            "evidence": evidence_details,
            "storage_audits": storage_audits,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument(
        "--profile", choices=("smoke", "research", "research-locomo"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CI") != "true" or os.environ.get("QDRANT_URL") != URL:
        raise SystemExit("Only run in isolated GitHub Actions benchmark containers")
    if os.environ.get("REDIS_URL") != "redis://127.0.0.1:6379/0":
        raise SystemExit("Expected isolated loopback Redis")
    args.output.mkdir(parents=True, exist_ok=True)
    suites = {"synthetic": synthetic(args.profile)}
    provenance = {}
    if args.profile != "smoke":
        loaders = [("longmemeval", longmemeval)]
        if args.profile == "research-locomo":
            loaders.append(("locomo", locomo))
        for name, loader in loaders:
            data_file = args.data / f"{name}.json"
            provenance[name] = hashlib.sha256(data_file.read_bytes()).hexdigest()
            suites[name] = loader(json.loads(data_file.read_text()))
    constructors = {
        "hippocampai": Hippocamp,
        "mem0": lambda: Mem0(args.data),
        "langgraph": LangGraph,
        "graphiti": _graphiti,
        "zep": _zep,
    }
    distributions = {
        "hippocampai": "hippocampai",
        "mem0": "mem0ai",
        "langgraph": "langgraph-checkpoint",
        "graphiti": "graphiti-core",
        "zep": "zep-cloud",
    }
    backend = constructors[args.backend]()
    results = evaluate(backend, suites)
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    report = {
        "backend": args.backend,
        "version": version(distributions[args.backend]),
        "profile": args.profile,
        "embedding": MODEL,
        "embedding_revision": os.environ["BENCH_MODEL_REV"],
        "sentence_transformers": version("sentence-transformers"),
        "python": platform.python_version(),
        "cpu": cpu,
        "platform": platform.platform(),
        "commit": os.environ["GITHUB_SHA"],
        "run_id": os.environ["GITHUB_RUN_ID"],
        "dataset_sha256": provenance,
        "isolation_passed": True,
        "suites": results,
    }
    (args.output / f"{args.backend}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

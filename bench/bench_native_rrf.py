"""Compare independent RRF prototypes; not an engine or framework benchmark."""

import argparse
import ctypes
import heapq
import json
import math
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def score_rankings(rankings, constant, per_list_k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking[:per_list_k], 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (constant + rank)
    return scores


def full_sort(rankings, constant, limit, per_list_k=60):
    scores = score_rankings(rankings, constant, per_list_k)
    ids = sorted(scores, key=lambda doc: -scores[doc])[:limit]
    return [(doc, scores[doc]) for doc in ids]


def python_heap(rankings, constant, limit, per_list_k=60):
    scores = score_rankings(rankings, constant, per_list_k)
    ids = heapq.nsmallest(limit, scores, key=lambda doc: -scores[doc])
    return [(doc, scores[doc]) for doc in ids]


class NativeRRF:
    """Compile a Rust shared library only in a temporary benchmark directory."""

    def __init__(self, directory):
        extension = ".dylib" if platform.system() == "Darwin" else ".so"
        library = directory / ("libnative_rrf" + extension)
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--crate-type=cdylib",
                "-C",
                "opt-level=3",
                "-C",
                "panic=abort",
                str(Path(__file__).with_name("native_rrf.rs")),
                "-o",
                str(library),
            ],
            check=True,
        )
        self.library = ctypes.CDLL(str(library))
        self.kernel = self.library.hippo_rrf_top_k
        self.kernel.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.kernel.restype = ctypes.c_int64

    def __call__(self, rankings, constant, limit, per_list_k=60):
        if limit <= 0:
            return []
        by_doc = {}
        docs = []
        ids = []
        offsets = [0]
        for ranking in rankings:
            for doc in ranking[:per_list_k]:
                if doc not in by_doc:
                    by_doc[doc] = len(docs)
                    docs.append(doc)
                ids.append(by_doc[doc])
            offsets.append(len(ids))
        if not docs:
            return []
        if len(docs) > 2**32 - 1:
            raise ValueError("Too many identifiers for benchmark ABI")
        limit = min(limit, len(docs))
        encoded = (ctypes.c_uint32 * len(ids))(*ids)
        encoded_offsets = (ctypes.c_size_t * len(offsets))(*offsets)
        output_ids = (ctypes.c_uint32 * limit)()
        output_scores = (ctypes.c_double * limit)()
        count = self.kernel(
            encoded,
            len(ids),
            encoded_offsets,
            len(offsets),
            len(docs),
            constant,
            limit,
            output_ids,
            output_scores,
        )
        if not 0 <= count <= limit:
            raise RuntimeError(f"Native rank fusion failed: {count}")
        return [(docs[output_ids[i]], output_scores[i]) for i in range(count)]


def assert_parity(expected, actual):
    if [doc for doc, _ in expected] != [doc for doc, _ in actual]:
        raise AssertionError("Ranking IDs or tie ordering changed")
    if not all(
        math.isclose(a, b, rel_tol=1e-14, abs_tol=1e-15) for (_, a), (_, b) in zip(expected, actual)
    ):
        raise AssertionError("RRF scores changed")


def parity_tests(backends):
    rng = random.Random(1138)
    fixtures = [
        [],
        [[], []],
        [["a"]],
        [["a", "b"], ["b", "a"]],
        [["a", "a", "b"], ["c", "b", "a"]],
        [[str(i) for i in range(100)], [str(i) for i in range(100, 200)]],
        [[], ["a", "z"]],
    ]
    for _ in range(160):
        fixtures.append(
            [
                [str(rng.randrange(40)) for _ in range(rng.randrange(100))]
                for _ in range(rng.randrange(1, 6))
            ]
        )
    for fixture in fixtures:
        for limit in (0, 1, 5, 40):
            for per_list_k in (1, 10, 60, 100):
                # The engine truncates each input list before fusion.
                from hippocampai.retrieval.rrf import reciprocal_rank_fusion

                expected = reciprocal_rank_fusion(
                    [[(doc, 0.0) for doc in ranking] for ranking in fixture],
                    k=per_list_k,
                    c=60,
                )[:limit]
                for backend in backends.values():
                    assert_parity(expected, backend(fixture, 60.0, limit, per_list_k))
    print("PASS: deterministic and randomized rank/score parity", flush=True)


def percentile(values, quantile):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def benchmark(backends, repeats, quick):
    rng = random.Random(991)
    rows = []
    for size in (100, 1000) if quick else (1000, 10000, 100000):
        docs = [f"memory-{i}" for i in range(size)]
        rankings = []
        for _ in range(3):
            ranking = docs.copy()
            rng.shuffle(ranking)
            rankings.append(ranking)
        for top in (5, 50):
            # Explicit full-list stress case; production defaults to a 60-entry cutoff.
            expected = full_sort(rankings, 60.0, top, size)
            for backend in backends.values():
                assert_parity(expected, backend(rankings, 60.0, top, size))
            timings = {name: [] for name in backends}
            for repeat in range(repeats):
                names = list(backends)
                if repeat % 2:
                    names.reverse()
                for name in names:
                    started = time.perf_counter_ns()
                    actual = backends[name](rankings, 60.0, top, size)
                    elapsed = (time.perf_counter_ns() - started) / 1_000_000
                    assert_parity(expected, actual)
                    timings[name].append(elapsed)
            for name, values in timings.items():
                row = {
                    "backend": name,
                    "unique_candidates": size,
                    "rank_lists": 3,
                    "per_list_k": size,
                    "top_k": top,
                    "samples": repeats,
                    "p50_ms": statistics.median(values),
                    "p95_ms": percentile(values, 0.95),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def render(rows, directory):
    lines = [
        "# Experimental rank-fusion performance",
        "",
        "Full-list stress workloads with explicit per-list cutoff equal to input size.",
        "Production cutoff parity checked independently; complete conversion/FFI overhead included.",
        "This measures a standalone algorithm, not HippocampAI engine latency or competitor accuracy.",
        "",
        "| Candidates | Top K | Backend | P50 ms | P95 ms | Samples |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['unique_candidates']:,} | {r['top_k']} | {r['backend']} | "
            f"{r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['samples']} |"
        )
    (directory / "native-rrf.md").write_text("\n".join(lines) + "\n")
    (directory / "native-rrf.json").write_text(
        json.dumps(
            {
                "kind": "independent-experimental-rrf",
                "parity_passed": True,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    # An explicitly experimental SVG, not the public framework leaderboard.
    colors = {"python-full-sort": "#64748b", "python-heap": "#22c55e", "rust-ffi": "#f59e0b"}
    height = 100 + 30 * len(rows)
    maximum = max((r["p95_ms"] for r in rows), default=1) or 1
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
        f'viewBox="0 0 1000 {height}">',
        '<rect width="100%" height="100%" fill="#101827" rx="10"/>',
        '<text x="20" y="35" font-family="sans-serif" font-size="22" fill="#fff">'
        "Experimental rank fusion • P95 latency (ms, lower is better)</text>",
        '<text x="20" y="62" font-family="sans-serif" font-size="14" fill="#cbd5e1">'
        "Includes Python ID encoding and FFI; not end-to-end framework performance.</text>",
    ]
    for i, r in enumerate(rows):
        y = 84 + i * 30
        label = f"{r['unique_candidates']:,} / k={r['top_k']} / {r['backend']}"
        width = 475 * r["p95_ms"] / maximum
        svg.extend(
            [
                f'<text x="20" y="{y + 15}" font-family="sans-serif" font-size="13" fill="#e2e8f0">{label}</text>',
                f'<rect x="320" y="{y}" width="{width:.2f}" height="20" rx="3" fill="{colors[r["backend"]]}"/>',
                f'<text x="{330 + width:.2f}" y="{y + 15}" font-family="sans-serif" font-size="13" fill="#fff">{r["p95_ms"]:.3f}</text>',
            ]
        )
    svg.append("</svg>")
    (directory / "native-rrf.svg").write_text("\n".join(svg) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2:
        raise SystemExit("At least two repetitions required")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hippo-native-rrf-") as temporary:
        backends = {"python-full-sort": full_sort, "python-heap": python_heap}
        if not args.reference_only:
            subprocess.run(["rustc", "--version"], check=True)
            backends["rust-ffi"] = NativeRRF(Path(temporary))
        parity_tests(backends)
        render(benchmark(backends, args.repeats, args.quick), args.output)


if __name__ == "__main__":
    main()

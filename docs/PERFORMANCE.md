# Performance engineering

HippocampAI's goal is superior memory quality and practical retrieval latency, not
winning a selectively configured microbenchmark.

## Current public evaluation

The [measured comparison](https://github.com/rexdivakar/HippocampAI/tree/comparison-results)
is produced by the existing GitHub Actions Memory framework comparison workflow.
Mem0 OSS, LangGraph InMemoryStore, Zep/Graphiti OSS (Neo4j) and optional Zep Cloud
(when `ZEP_API_KEY` is configured) have different storage semantics; the chart is an
evidence-retrieval comparison, not an official question-answering leaderboard.
The public report includes the commit, run URL, dataset/model revisions, raw
measurements, question counts, Recall@5, Hit@5, MRR@5, latency, and ingestion rate.
The category chart shows where retrieval fails. Smaller subsets are not definitive.
The research profile does not include LoCoMo; the opt-in non-commercial LoCoMo
profile is not automatically published.

## Profiling and the optional Rust experiment

On pull requests and manual smoke runs, a separate job with fresh local Qdrant
and Redis containers profiles the real HippocampAI adapter. Download the
`performance-experiment-*` artifact from the workflow run:
- `ingest.prof`, `recall.prof`: cProfile data; inspect with pstats or a profiler.
- `ingest.txt`, `recall.txt`: cumulative and self-time hotspots (includes waiting).
- `native-rrf.json`, `native-rrf.md`, `native-rrf.svg`: independent algorithm
  comparison between Python full sort, Python heap selection and a Rust FFI
  selection prototype, including Python conversion overhead.

Rust is not currently in the SDK or wheels; the prototype has no third-party
crates and is never invoked by the application. It uses a private benchmark ABI.
A ranking change or compile failure fails the experiment. This must not be
claimed as an engine speedup. The separate profile uses instrumentation and
its timings are **not** used in the public framework comparison.

## Promotion criteria for engine changes

1. Fix missing/lost evidence before changing ranking: exact identity, user
   isolation, time/version constraints, tombstones and retention are invariants.
2. Use category and per-question diagnostics; inspect routing, candidate recall,
   reranking and thresholds without tuning on held-out evaluation questions.
3. Profile actual production-like workloads. Optimize Qdrant round trips,
   embedding batching/caching, and ranking candidates only where measured.
4. Compare main and a candidate on matched hardware, model, input and storage;
   warm and cold runs, realistic corpus scales, concurrency, repeated seeds.
   Report distributions, not just fastest runs. Require no correctness
   regressions and no material latency or resource regressions.
5. Only consider integrating a Rust or Python optimization into the real
   retriever after the actual scoring/tie/filter contract matches and
   end-to-end performance improves, including serialization overhead.
   Retain a Python fallback and test platform wheels before release.

Further evaluation targets: full hosted Zep Cloud validation when a repository
`ZEP_API_KEY` is configured (Zep/Graphiti OSS is included in the pipeline);
full held-out long-memory evaluation; temporal updates and
contradictions; multi-hop recall; deletion/tenant isolation; batches and
concurrent reads/writes. Add licensed datasets and comparable adapters rather
than mixing published vendor claims with local measurements.

## Reproduce after merge

```bash
gh workflow run memory-comparison.yml --repo rexdivakar/HippocampAI --ref main -f profile=smoke
gh workflow run memory-comparison.yml --repo rexdivakar/HippocampAI --ref main -f profile=research
```

The scheduled and successful main research runs publish the public README graphs
and JSON via the existing `comparison-results` branch. The smoke profile is not
published as the research leaderboard. For isolated external-service baselines
using the same deterministic smoke protocol, see
[Phase 2 isolated baseline and profile](PHASE2_BASELINE.md).

# Continuous integration

The CI surface is intentionally reduced to workflows that protect main,
releases or actual benchmark certification. Removed workflows can be run
locally from their maintained scripts if ever needed.

## Active workflows

| Workflow | Trigger | What it validates | Why it is kept |
| --- | --- | --- | --- |
| [`ci.yml`](../../../.github/workflows/ci.yml) | PRs to `main`, pushes to `main`, manual, reusable (`workflow_call`) | Frontend lint/unit/a11y/Playwright/build and `npm audit`; backend ruff + mypy; Python 3.11/3.12 unit matrix with Qdrant/Redis; integration suite with Qdrant/Redis/PostgreSQL; wheel/sdist build and clean-venv install smoke | Core correctness, compatibility, security and packaging gate; reusable by the PyPI release workflow |
| [`security.yml`](../../../.github/workflows/security.yml) | PRs, pushes to `main`, weekly schedule, manual | Gitleaks history scan, actionlint, Zizmor workflow audit, pip-audit with narrow documented allowlist, CycloneDX SBOM on main, Trivy filesystem/misconfig scan; optional root container scan (`workflow_dispatch` `scan_image=true`) | Blocking security/workflow hygiene gate |
| [`core-compose.yml`](../../../.github/workflows/core-compose.yml) | PRs/pushes limited to compose/Dockerfile/core-readiness/API/config/client/services packaging paths, manual | Docker Compose core stack build/start, real HTTP remember/recall and tenant isolation, Redis outage readiness failure, disposable volume cleanup | Validates the shipped container stack/runtime wiring; narrowed paths avoid running for unrelated internals |
| [`benchmark-gates.yml`](../../../.github/workflows/benchmark-gates.yml) | PRs limited to `bench/eval/**`, retrieval/vector/services/models/client paths or the workflow file, manual | Pinned actual BEIR SciFact controlled BM25 sanity gate + actual BEIR SciFact slice through native HippocampAI (Qdrant service, pinned model) with separate gates + dashboard generation | Protects retrieval/memory/storage changes and the actual benchmark harness without running on unrelated PRs |
| [`publish-pypi.yml`](../../../.github/workflows/publish-pypi.yml) | Published stable GitHub release, manual | Tag/version validation, reusable CI validation, distribution validation, trusted PyPI publish | Release workflow |
| [`nightly-benchmarks.yml`](../../../.github/workflows/nightly-benchmarks.yml) | Nightly schedule + manual | Full actual LongMemEval-S (500), LoCoMo (1,986 QA) and BEIR SciFact (BM25 controlled + native HippocampAI) retrieval benchmarks with pinned model/dataset checksums and uploaded artifacts; gate failures write explicit `gate_status.json` / step summary and fail the job while artifacts still upload | Scheduled full actual-dataset evidence off the PR hot path |
| [`qdrant-cloud.yml`](../../../.github/workflows/qdrant-cloud.yml) | Weekly schedule + manual | Strict-mode Qdrant Cloud compatibility tests and run-scoped collection cleanup | Validates cloud strict-mode distributed write-lock info/indices/fencing and full unit suite |
| [`memory-comparison.yml`](../../../.github/workflows/memory-comparison.yml) | Weekly schedule + manual `workflow_dispatch` | Internal multi-backend comparison (`research` on schedule, `smoke` manual default) with report artifacts | Real competitor adapter comparison evidence off PRs; not published as an industry leaderboard |
| [`sonar_scan.yml`](../../../.github/workflows/sonar_scan.yml) | After successful main CI + manual | Follows main CI via `workflow_run`, selects the exact trusted main commit/CI run, downloads and merges unit+integration coverage artifacts, and runs SonarQube scan with `sonar.qualitygate.wait=true` | Coverage/quality visibility and quality-gate reporting tied to exact main commit; not a branch-protection required context (CI/security contexts gate merges) |
| [`large-scale.yml`](../../../.github/workflows/large-scale.yml) | Manual `workflow_dispatch` only | Scale tiers 1K/10K/100K/1M/10M and concurrency 1/8/32/64/128/256 benchmark runs with artifacts | Dedicated manual capacity planning; hosted runners may time out for 1M/10M |

CodeQL and Dependabot are repository-managed dynamic workflows; they remain
enabled. No pull-request or scheduled copy exists in this repository.

## Removed and restored

- **`publish-test-pypi.yml`** — disabled manual TestPyPI workflow duplicated
  release validation logic; production publishing remains in
  `publish-pypi.yml`.
- **`sonar_scan.yml`**, **`qdrant-cloud.yml`**, **`memory-comparison.yml`**
  schedule and **`large-scale.yml`** — restored as scheduled/manual workflows
  outside the PR merge hot path after Phase 28 fixed the Qdrant Cloud strict-mode
  lock index failure and added exact provenance gates. Sonar is a post-main-CI
  workflow (`workflow_run`) that scans the exact trusted main commit/CI run with
  merged unit+integration coverage and `sonar.qualitygate.wait=true`, but is not
  listed in `main` branch-protection required contexts. External cloud/Sonar jobs require
  configured repository secrets; nightly full runs download pinned datasets
  and may fail/skip gracefully when credentials or hosted-runner capacity are
  unavailable. These jobs were syntax-validated and their underlying actual
  benchmark commands were run locally, but the scheduled cloud/Sonar external
  services were not executed from this local environment.
- **Memory-comparison PR trigger and profiling job** — removed from automatic
  CI. The manual comparison workflow keeps only the optional comparison and
  report jobs.
- **Warn-only ruff-format step** — removed from CI; blocking ruff lint and mypy
  remain.
- **Extra frontend audit Docker build** — replaced by `npm audit` on the
  installed frontend dependencies; the production frontend image build remains.

## Phase 58 benchmark-gate behavior

- Harness query timeouts use a shared bounded worker pool; timed-out workers
  are accounted as abandoned/inflight and subsequent queries continue safely.
- Reports/provenance/dashboard label `shared_depth` ranking explicitly with
  `requested_k` and `cutoffs` so sliced lower-cutoff metrics are not presented
  as independent k-specific retrieval configurations.
- `bench/eval/check_gates.py` performs finite-metric/artifact-completeness and
  provenance/failure-accounting checks; strict extras (exact counts, answer
  model identity for QA, actual token budgets) are enabled through gate config.
- Benchmark and nightly gate steps never swallow failures with shell `|| echo`.
  They capture the gate exit code, write `gate_status.json` with
  `threshold-not-met` vs `failed-quality`, append the summary, always upload
  evidence, and exit with the original non-zero code.

## Local validation equivalent

```bash
# Backend quality
ruff check .
mypy src --ignore-missing-imports
pytest tests/ -m "not integration and not benchmark" -q --timeout=60

# Actual BEIR SciFact BM25 sanity gate (needs full local SciFact export)
python -m bench.generate_readme_charts --check  # manifest-driven charts/tables stale check
python -m bench.eval.run_beir --path /data/scifact --engine bm25_sparse \
  --cutoffs 1,5,10 --stats-samples 50 --result-label adapted \
  --fairness-track A_controlled_retrieval --output /tmp/beir_scifact
python -m bench.eval.check_gates --input /tmp/beir_scifact.json \
  --config bench/eval/quality_gates.json --gate beir-scifact-bm25 \
  --output /tmp/beir_gate

# Native HippocampAI actual-dataset slice gate (Qdrant + pinned embedding model)
python -m bench.eval.run_beir \
  --path bench/eval/fixtures/beir_scifact_slice --engine hippocampai \
  --cutoffs 1,5 --k 5 --stats-samples 20 --result-label preliminary \
  --fairness-track B_native_memory_engine --output /tmp/beir_slice_engine
python -m bench.eval.check_gates --input /tmp/beir_slice_engine.json \
  --config bench/eval/quality_gates.json --gate beir-scifact-slice-hippocampai \
  --output /tmp/beir_slice_gate

# Frontend
cd frontend && npm ci && npm run lint && npm test && npm run build \
  && npm audit --audit-level=high
```

Tests enforcing the streamlined workflow surface live in
[`tests/test_ci_streamlining.py`](../../../tests/test_ci_streamlining.py).

# Continuous Integration and Release Validation

HippocampAI keeps CI focused on changes that protect `main`, releases,
documentation, the public benchmark publication and security. External or
scheduled jobs that require cloud credentials remain separate from the PR hot
path.

## Active workflows

| Workflow | Trigger | What it validates | Why it is kept |
| --- | --- | --- | --- |
| [`ci.yml`](../.github/workflows/ci.yml) | PRs to `main`, pushes to `main`, manual, reusable (`workflow_call`) | Frontend lint/unit/a11y/Playwright/build, Chromium SVG render validation and `npm audit`; backend Ruff + mypy; Python 3.11/3.12 unit matrix with Qdrant/Redis; integration suite with Qdrant/Redis/PostgreSQL; documentation/chart/staleness checks, SVG/publication validation, README quickstart execution, wheel/sdist build, clean-venv install smoke and README/SDK quickstart against the built wheel + disposable Qdrant | Core correctness, compatibility, security, docs/publication integrity and packaging gate; reusable by the PyPI release workflow |
| [`security.yml`](../.github/workflows/security.yml) | PRs, pushes to `main`, weekly schedule, manual | Gitleaks history scan, actionlint, Zizmor workflow audit, pip-audit with narrow documented allowlist, CycloneDX SBOM on main, Trivy filesystem/misconfig scan; optional root container scan (`workflow_dispatch` `scan_image=true`) | Blocking security/workflow hygiene gate |
| [`core-compose.yml`](../.github/workflows/core-compose.yml) | PRs/pushes limited to compose/Dockerfile/core-readiness/API/config/client/services packaging paths, manual | Docker Compose core stack validation of `compose.core.yml` (distributed PostgreSQL + Redis + Qdrant), build/start, real HTTP remember/recall and tenant isolation, Redis outage readiness failure, disposable volume cleanup | Validates shipped container wiring; narrowed paths avoid running for unrelated internals |
| [`benchmark-gates.yml`](../.github/workflows/benchmark-gates.yml) | PRs limited to `bench/eval/**`, retrieval/vector/services/models/client paths or workflow, manual | Pinned actual BEIR SciFact controlled BM25 sanity gate + actual BEIR SciFact slice through native HippocampAI (Qdrant service, pinned model) with separate gates + dashboard generation | Protects retrieval/memory/storage changes and the actual benchmark harness without running on unrelated PRs |
| [`pr-branch-sync.yml`](../.github/workflows/pr-branch-sync.yml) | Pushes to `main`, hourly schedule, manual (dry-run default) | Updates eligible same-repository PR head branches from a revalidated main commit; skips forks, drafts, changed metadata and conflicts | Keeps strict PR checks current using a dedicated scoped App; no merge into `main` or automatic approval |
| [`publish-pypi.yml`](../.github/workflows/publish-pypi.yml) | Published stable GitHub release, manual | Tag/version validation, reusable CI validation, distribution validation, trusted PyPI publish | Release workflow |
| [`nightly-benchmarks.yml`](../.github/workflows/nightly-benchmarks.yml) | Nightly schedule + manual | Full actual LongMemEval-S (500), LoCoMo (1,986 QA) and BEIR SciFact (BM25 controlled + native HippocampAI) retrieval benchmarks with pinned model/dataset checksums and uploaded artifacts; gate failures write explicit `gate_status.json` / step summary and fail the job while artifacts upload | Scheduled full actual-dataset evidence off the PR hot path |
| [`qdrant-cloud.yml`](../.github/workflows/qdrant-cloud.yml) | Weekly schedule + manual | Strict-mode Qdrant Cloud compatibility tests and run-scoped collection cleanup | Validates cloud strict-mode distributed write-lock info/indices/fencing and full unit suite |
| [`memory-comparison.yml`](../.github/workflows/memory-comparison.yml) | Weekly schedule + manual `workflow_dispatch` | Internal multi-backend comparison (`research` on schedule, `smoke` manual default) with report artifacts | Real optional-adapter comparison evidence off PRs; not published as an industry leaderboard and unavailable engines never fabricate scores |
| [`sonar_scan.yml`](../.github/workflows/sonar_scan.yml) | After successful main CI + manual | Follows main CI via `workflow_run`, selects the exact trusted main commit/CI run, downloads/merges unit+integration coverage and runs SonarQube scan with `sonar.qualitygate.wait=true` | Coverage/quality visibility tied to exact main commit |
| [`large-scale.yml`](../.github/workflows/large-scale.yml) | Manual `workflow_dispatch` only | Scale tiers 1K/10K/100K/1M/10M and concurrency 1/8/32/64/128/256 benchmark runs with artifacts | Dedicated manual capacity planning; hosted runners may time out for 1M/10M |

CodeQL and Dependabot are repository-managed dynamic workflows and remain
enabled. No pull-request or scheduled copy exists in this repository.

## Documentation and publication validation gates

The `docs` job in `ci.yml` runs against a local Qdrant service with `LLM_PROVIDER=none`:

```bash
python scripts/check_docs.py                     # local Markdown links + heading anchors
python scripts/generate_config_reference.py --check
python -m bench.generate_readme_charts --check   # deterministic charts, CSV and marked tables
python scripts/validate_showcase.py              # README/publication/SVG/asset invariants
python scripts/verify_quickstart.py              # README + SDK + REST quickstarts, disposable state
```

`scripts/validate_showcase.py` plus the unit-test suite enforce:

- charts, CSV data and marked Markdown tables match machine-readable artifacts
  and deterministic generation (no wall-clock fields, stale output fails);
- manifest provenance is valid (clean commits, expected engine version, dataset
  pins/checksums, hardware/models/database versions, token budgets, failures,
  repeated runs and confidence intervals) and finite metrics are enforced;
- every referenced artifact/source/dataset pin exists and output paths are
  repository-relative with no absolute local paths in publication assets;
- SVGs are well-formed, carry accessible `role`/`title`/`desc`, flat colors,
  light/dark variants and readable mobile typography/contrast;
- `README.md` follows the required layout/limits, contains zero numbered phase
  terminology and no fabricated/blocked claims; public indexes resolve;
- blocked/unmet outcomes (gate FAILs, unevaluated evidence, unavailable
  competitors/1M/10M tiers, missing QA) remain discoverable and are not
  misrepresented as passes or zeros;
- archived reports/artifacts are preserved behind the engineering history index
  and compatibility redirects remain valid.

The `test` job runs the same publication/provenance/SVG/README tests in the
Python 3.11/3.12 unit matrix. The frontend job runs lint, unit/accessibility
tests, Playwright E2E smoke tests, bundle build and `npm audit --audit-level=high`.
Security workflows stay blocking; benchmark gate failures never get swallowed by
shell fallbacks.

## Benchmark gate behavior

- Harness query timeouts use a bounded worker pool; timed-out workers are
  accounted as abandoned/inflight and subsequent queries continue safely.
- Reports and provenance label `shared_depth` ranking explicitly with
  `requested_k` and `cutoffs` so sliced lower-cutoff metrics are not presented as
  independent k-specific retrieval configurations.
- `bench/eval/check_gates.py` performs finite-metric/artifact-completeness and
  provenance/failure-accounting checks; strict extras (exact counts, answer
  model identity for QA, actual token budgets) are enabled through gate config.
- Benchmark and nightly gate steps never swallow failures with shell `|| echo`.
  They capture the gate exit code, write `gate_status.json` with
  `threshold-not-met` vs `failed-quality`, append the summary, always upload
  evidence, and exit with the original non-zero code.
- Scheduled cloud/Sonar jobs require configured repository secrets; nightly
  full runs download pinned datasets and may fail/skip gracefully when
  credentials or hosted-runner capacity are unavailable.

## Local validation equivalent

```bash
# Backend quality
ruff check .
mypy src --ignore-missing-imports
pytest tests/ -m "not integration and not benchmark" -q --timeout=60

# Documentation, publication invariants and quickstart (needs local Qdrant)
python scripts/check_docs.py
python scripts/generate_config_reference.py --check
python scripts/generate_showcase_assets.py --check
python -m bench.generate_readme_charts --check
python scripts/validate_showcase.py
python scripts/verify_quickstart.py
node scripts/check_svg_render.cjs   # after Playwright Chromium install (frontend job)

# Actual BEIR SciFact BM25 sanity gate (needs full local SciFact export)
python -m bench.eval.run_beir --path "$DATA_DIR/scifact" --engine bm25_sparse \
  --cutoffs 1,5,10 --stats-samples 50 --result-label adapted \
  --fairness-track A_controlled_retrieval --output "$OUT_DIR/beir_scifact"
python -m bench.eval.check_gates --input "$OUT_DIR/beir_scifact.json" \
  --config bench/eval/quality_gates.json --gate beir-scifact-bm25 \
  --output "$OUT_DIR/beir_gate"

# Native HippocampAI actual-dataset slice gate (Qdrant + pinned embedding model)
python -m bench.eval.run_beir \
  --path bench/eval/fixtures/beir_scifact_slice --engine hippocampai \
  --cutoffs 1,5 --k 5 --stats-samples 20 --result-label preliminary \
  --fairness-track B_native_memory_engine --output "$OUT_DIR/beir_slice_engine"
python -m bench.eval.check_gates --input "$OUT_DIR/beir_slice_engine.json" \
  --config bench/eval/quality_gates.json --gate beir-scifact-slice-hippocampai \
  --output "$OUT_DIR/beir_slice_gate"

# Frontend
cd frontend && npm ci && npm run lint && npm test && npm run build \
  && npm audit --audit-level=high
```

Workflow-surface tests live in
[`tests/test_ci_streamlining.py`](../tests/test_ci_streamlining.py); publication
and showcase tests live in
[`tests/test_showcase_documentation.py`](../tests/test_showcase_documentation.py).

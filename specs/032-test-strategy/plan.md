# Implementation Plan: Test Strategy for v1.7.0: Journeys and Release Criteria

**Branch**: work lands on `1.7-dev` (no feature branch) | **Date**: 2026-12-10 |
**Spec**: [spec.md](spec.md)
**Input**: Feature specification from `specs/032-test-strategy/spec.md`

## Summary

Add the test layer v1.7.0 lacks, and make the existing layers prove what they claim, in the order
the overdue release needs them:

1. **Journeys and release checks (US1, US2, P1)**: Playwright drives the built viewer, served by a
   real VideoAnnotator server started for the run (`tests/e2e/serve.py`), with Ask AI's model
   replaced by the existing fake (`tests/fixtures/fake_vlm.py`, and `fake_openai_server.py` for
   the hosted backend). The same server process refuses and records any connection to a
   non-local address (the egress check). Each journey scans every page it visits for the four
   words, and the first-answer journey times itself. A reviewed parity table maps viewer actions
   to CLI commands with `--json`.
2. **The seam (US3)**: CI regenerates `viewer/src/api/schema.d.ts` and fails on any difference;
   hand-written copies of server answers in `viewer/src/types/` become aliases of the generated
   schema, so stand-ins in viewer tests are type-checked against it.
3. **Robustness (US4)**: Schemathesis generates requests from the server's OpenAPI description,
   in-process against the ASGI app, and fails on any 5xx.
4. **Measures (US5)**: CI's coverage gate rises from 45% to the measured figure; the two survivors
   the audit named get tests; a weekly mutmut run reports per module, with a reviewed list of
   harmless survivors.
5. **Docs and chores (US6)**: `tests/README.md` and `docs/testing/testing_overview.md` rewritten;
   the recovery tests merged.

All of the viewer's pages now exist (specs 027, 028, 029 and 033 are built), so every journey can
be written now; none waits for a spec.

## Technical Context

**Language/Version**: Python 3.12/3.13 (server, pytest); TypeScript (viewer, Playwright)
**Primary Dependencies**: existing: FastAPI, pytest, Playwright (`@playwright/test` 1.64 in
`viewer/package.json`), openapi-typescript. New dev-only: `schemathesis` (API fuzzing),
`mutmut` (mutation report). No new runtime dependency.
**Storage**: each journey run gets a temporary data folder (database, storage, shared folder,
results folder); nothing outside it is written
**Testing**: pytest (server, release checks, fuzzing), Vitest (viewer units), Playwright
(journeys, Chromium in CI)
**Target Platform**: CI on ubuntu-latest for the new layers; journeys also run in the dev
container; Windows contributors run them in CI only (spec edge case)
**Project Type**: web application (server in `src/videoannotator/`, viewer in `viewer/`)
**Performance Goals**: journeys plus release checks under 10 minutes in CI (FR-007); fuzzing
within the same budget or beside it (FR-019); first Ask AI answer under 60 s (FR-012)
**Constraints**: no model downloads and no network in journeys (FR-002); no change to any output
format or API contract (test-only work, apart from fixes the new checks find)
**Scale/Scope**: 6 journeys, 4 release checks, ~110 routes fuzzed, 3 module groups mutated

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.*

| Principle | Check | Result |
|---|---|---|
| I. Local-First Execution, No Telemetry | The journeys need no network and the egress check enforces the principle on every merge (FR-009). New dev tools run offline; Schemathesis and mutmut send nothing anywhere (Schemathesis' optional report upload stays off). | Pass |
| II. Stable Pipeline Contract and Open Formats | No output format changes. The export journey reads the exported table as a researcher would. | Pass |
| III. Provenance & Reproducibility | Strengthened: the weights-hash survivor gets a test (FR-022); the export journey checks a run's provenance is in the download. | Pass |
| IV. Modular by Construction | Test-only code lives under `tests/` and `viewer/e2e/`; the server gains no test hooks. Fakes are swapped in by `tests/e2e/serve.py` before the app starts, the same patch points the existing integration tests use. | Pass |
| V. Backward Compatibility by Default | Nothing user-facing changes. Converting hand-written viewer types to schema aliases changes no behaviour; any mismatch it exposes is fixed as a bug. | Pass |
| VI. Faithful Annotation Display | The review journey checks answers appear on the timeline at the moments they describe. | Pass |
| Engineering Standards: coverage ≥ 80% | Not met today (76%, gate at 45%). This spec raises the gate to the measured figure and names the route to 80% (FR-023, FR-024). | Pass, with the tracked gap below |
| Engineering Standards: CI on 3.12 and 3.13 | Unchanged; the new layers run on one Python (3.13) in CI, like `viewer` and `docs`. | Pass |

Post-design re-check: unchanged. One recorded gap (coverage below 80%) predates this spec, which
is the work that closes it; see Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/032-test-strategy/
├── plan.md              # This file
├── research.md          # Phase 0: decisions R1–R12
├── data-model.md        # Phase 1: journeys, checks, fakes, parity entries, mutation reports
├── quickstart.md        # Phase 1: run each layer
├── contracts/
│   ├── e2e-server.md    # tests/e2e/serve.py: arguments, environment, what it patches, log
│   ├── journeys.md      # the six journeys, their steps and checks
│   ├── cli-parity.md    # tests/release/cli_parity.yaml format and its check
│   └── mutation.md      # tests/mutation/harmless.toml format and the weekly report
└── tasks.md             # Phase 2 (/speckit-tasks)
```

### Source Code (repository root)

```text
tests/
├── e2e/
│   ├── serve.py              # NEW: real server + fakes + egress guard, for Playwright
│   └── egress.py             # NEW: refuse and record non-local connections
├── release/
│   ├── cli_parity.yaml       # NEW: viewer action → CLI command, or a known gap
│   └── test_cli_parity.py    # NEW: FR-013
├── fuzz/
│   └── test_api_schema.py    # NEW: Schemathesis over app.openapi() (FR-017/018)
├── mutation/
│   ├── harmless.toml         # NEW: reviewed survivors (FR-021)
│   └── report.py             # NEW: mutmut results → per-module report, minus harmless
├── unit/batch/test_recovery.py   # merged with integration/test_recovery_real.py (FR-026)
└── fixtures/                 # fake_vlm.py, fake_openai_server.py, synthetic_video.py (reused)

viewer/
├── playwright.config.ts      # CHANGED: baseURL from the e2e server; Chromium in CI
└── e2e/
    ├── fixtures.ts           # NEW: server log on failure, word scan, egress report
    ├── words.ts              # NEW: the four-word scan (FR-011)
    ├── add-video.spec.ts     # NEW: J1
    ├── ask.spec.ts           # NEW: J2 (+ first-answer time, FR-012)
    ├── run-and-stop.spec.ts  # NEW: J3
    ├── review.spec.ts        # NEW: J4
    ├── export.spec.ts        # NEW: J5
    ├── run-again.spec.ts     # NEW: J6
    ├── hosted.spec.ts        # NEW: FR-010 (warning, confirmation, then frames leave)
    └── smoke.spec.ts         # replaced by J1

viewer/src/types/*.ts         # CHANGED: server answers become aliases of api/schema.d.ts
.github/workflows/ci-cd.yml   # CHANGED: journeys job; schema check; fuzz; gate; PRs to 1.7-dev
.github/workflows/mutation.yml  # NEW: weekly mutmut report
tests/README.md, docs/testing/testing_overview.md  # REWRITTEN (FR-025)
```

**Structure Decision**: web application. Journeys live with the viewer (`viewer/e2e/`, where
Playwright already is) and drive the server through `tests/e2e/serve.py`, which belongs to the
Python test tree because it imports the server and the Python fakes.

## Order of Work

| Step | Stories / FRs | Gate for the release |
|---|---|---|
| 1 | `serve.py`, egress guard, Playwright config, J1–J6, word scan, first-answer time, hosted journey (US1, US2: FR-001–012) | Yes |
| 2 | CLI parity table and check (FR-013) | Yes |
| 3 | Schema check in CI; viewer types from the schema (US3: FR-014–016) | Yes |
| 4 | Schemathesis (US4: FR-017–019), and fixes for any 5xx it finds | Yes |
| 5 | Survivor tests (FR-022); coverage gate to the measured figure; route to 80% (FR-023/024) | Yes |
| 6 | Docs and the recovery merge (US6: FR-025–027) | Yes |
| 7 | Weekly mutation report and harmless list (FR-020/021) | No (a report) |

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Coverage gate below the constitution's 80% after this spec | Measured coverage is ~76%; the gate is set to what is measured, never lowered, and the plan to 80% names the job path then the CLI | Writing tests to 80% before the release would delay it for code (the CLI's 699 missed lines) researchers reach least; the journeys protect the paths they do reach |
| Two new dev dependencies (Schemathesis, mutmut) | Spec US4 and US5 need a generator from the OpenAPI schema and a mutation runner | Hand-written fuzz cases cover only what someone thought of; the audit's manual mutation pass doesn't repeat itself |

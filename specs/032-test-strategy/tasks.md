# Tasks: Test Strategy for v1.7.0: Journeys and Release Criteria

**Input**: Design documents from `specs/032-test-strategy/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: this spec *is* tests. Each story's "independent test" (spec.md) is a task: break the
thing on purpose, see the check fail and name it, restore.

**Organization**: by user story, in the plan's Order of Work. Work lands on `1.7-dev`; commit and
push each tested piece.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: US1–US6 from spec.md

---

## Phase 1: Setup

- [x] T001 Add `schemathesis` and `mutmut` to the `dev` dependency group in `pyproject.toml` and refresh `uv.lock` (`uv lock`); confirm `uv run python -c "import schemathesis, mutmut"`. *Done 2026-12-10: schemathesis only; mutmut needs click>=8.4.2, which would move the runtime click/rich, so the weekly workflow runs it with `uv run --with mutmut`.*
- [x] T002 [P] Rewrite `viewer/playwright.config.ts`: `baseURL` from `E2E_URL` (default `http://127.0.0.1:18999`), `webServer` runs `uv run python ../tests/e2e/serve.py --port 18999` from the repo root and waits for `/health` (reuse an existing server outside CI), projects: Chromium only unless `E2E_ALL_BROWSERS=1`, `retries: process.env.CI ? 1 : 0`, `trace`/`screenshot` on failure, `outputDir: test-results`
- [x] T003 [P] Add `viewer/test-results/` and `viewer/playwright-report/` to `.gitignore` (if missing) and an `e2e:server` script to `viewer/package.json` that runs `tests/e2e/serve.py` by hand

---

## Phase 2: Foundational (blocks every journey)

- [x] T004 Write `tests/e2e/egress.py` per contracts/e2e-server.md: `install(allow_hosts)` wraps `socket.socket.connect`, `connect_ex` and `socket.getaddrinfo`; loopback and the machine's own addresses (reuse `videoannotator.endpoint_class` rules) pass, anything else raises `ConnectionRefusedError` and is appended to `REFUSED` with address, port and a short stack; `reset()`
- [x] T005 Write `tests/unit/test_e2e_egress.py`: a connect to 127.0.0.1 passes; a connect to 203.0.113.5 is refused and recorded; `getaddrinfo("example.org")` is refused without a DNS query; `reset()` clears
- [x] T006 Write `tests/e2e/serve.py` per contracts/e2e-server.md: parse `--port/--data/--log`; set env (`AUTH_REQUIRED=false`, database and `STORAGE_ROOT` and results folder and `VIDEOANNOTATOR_INGEST_ROOTS` under `--data`, `HF_HUB_OFFLINE=1`) before importing the app; write `shared/clip.webm` with `tests/fixtures/synthetic_video.py` (10 fps, 100 frames); patch `vlm_pipeline.OllamaVLMClient` → `FakeVLM` and `ask.OllamaVLMClient` → `FakeTryVLM` (`tests/fixtures/fake_vlm.py`), and `openai_client.DEFAULT_TRANSPORT` → `FakeOpenAIServer` for host `hosted.example` only; install the egress guard; log to `--log`; run uvicorn on 127.0.0.1 with the background job manager on
- [x] T007 Add the test-only router in `tests/e2e/serve.py`: `POST/GET /__e2e__/fake-vlm`, `POST /__e2e__/fake-vlm/release`, `GET /__e2e__/egress`, `POST /__e2e__/egress/reset`, `GET /__e2e__/hosted`; extend `tests/fixtures/fake_vlm.py` with a per-call `delay_s` and canned `answers` if it lacks them, keeping its existing tests green (`tests/integration/test_ask_run_stop.py`, `tests/api/test_ask_api.py`). *Done 2026-12-10 differently: readiness and model-server checks call Ollama over HTTP, so patching the client classes was not enough; `tests/e2e/fake_ollama.py` is a small HTTP Ollama on 127.0.0.1 that `OLLAMA_BASE_URL` points at, and `fake_vlm.py` is unchanged.*
- [x] T008 Write `tests/integration/test_e2e_server.py`: start `serve.py` as a subprocess on a free port, wait for `/health`, check `/viewer` serves HTML, `clip.webm` is in the shared folder listing, `POST /__e2e__/fake-vlm` then an Ask AI try returns the canned answer, and SIGTERM removes the temporary data folder
- [x] T009 Write `viewer/e2e/fixtures.ts`: a Playwright `test` extended with (a) `fake(settings)` posting to `/__e2e__/fake-vlm`; (b) `page.route('**/*')` failing on any request to a host other than the server's; (c) after each test, `GET /__e2e__/egress` and fail naming any refused address, then reset; (d) on failure attach the server log (`<data>/server.log`, path from `/__e2e__/egress`'s `log` field or env); (e) a `page.on('framenavigated')` hook that runs the word scan (T010)
- [x] T010 [P] Write `viewer/e2e/words.ts`: `expectResearcherWords(page, allow: string[])` reading `document.body.innerText`, `document.title` and `title`/`aria-label`/`placeholder` attributes; fail on `/\b(job|batch|dataset|preset)s?\b/i` outside `allow`, naming the page URL and the sentence

**Checkpoint**: `bun run e2e` with an empty spec list starts and stops the server cleanly.

---

## Phase 3: User Story 1 - The tutorial's path works (P1) 🎯 MVP

**Goal**: six journeys from the tutorial, in a real browser against a real server.
**Independent test**: rename the "Run on whole video" button; J3 fails at its step and names it.

- [x] T011 [P] [US1] Write `viewer/e2e/add-video.spec.ts` (J1, owner 029): open Videos; add `clip.webm` by upload (file chooser on New run or the Videos page's add); see it listed; open it; the video's `currentTime` advances after play. Delete `viewer/e2e/smoke.spec.ts`
- [x] T012 [P] [US1] Write `viewer/e2e/ask.spec.ts` (J2, owner 027): Ask AI; pick `clip.webm` from the shared folder; type a question; Try on 10 moments; one answer per sampled moment
- [x] T013 [P] [US1] Write `viewer/e2e/run-and-stop.spec.ts` (J3, owner 027): fake with `delay_s` so answers arrive apart; Run on whole video; see the answer count rise in at least two steps; Stop; "Stopped after N of M"; the N answers stay after reload
- [x] T014 [P] [US1] Write `viewer/e2e/review.spec.ts` (J4, owner 028): finish a run (fake, no delay); open the video from the run; the Ask AI lane shows a marker at each answer's time; clicking one moves the playhead there
- [x] T015 [P] [US1] Write `viewer/e2e/export.spec.ts` (J5, owner 029): finish a run; export the results table from the run; read the download: one row per answer, and provenance columns (model, version) filled
- [x] T016 [P] [US1] Write `viewer/e2e/run-again.spec.ts` (J6, owner 029): finish a run; Run again… with the sampling interval changed; Runs lists both, told apart by their settings; each opens
- [x] T017 [US1] Independent test: rename "Run on whole video" in `viewer/src/components/ask/RunControls.tsx`, rebuild the bundle, run J3, confirm it fails at the "Run on the whole video" step with a screenshot and the server log attached; restore. Record the result in `specs/032-test-strategy/checks.md`
- [x] T018 [US1] Add a `journeys` job to `.github/workflows/ci-cd.yml` (ubuntu-latest, 3.13, Bun): `uv sync --dev`, `bun install --frozen-lockfile`, `bunx playwright install --with-deps chromium`, `bun run e2e`; upload `viewer/test-results` and `playwright-report` as artifacts on failure; `timeout-minutes: 15`. Add `1.7-dev` to the `push` and `pull_request` branches (FR-006). *2026-12-10: a separate workflow, `.github/workflows/journeys.yml` ("Release gate"), on pushes to `1.7-dev` and pull requests to `1.7-dev` and `master`, so the full matrix doesn't run on every push; it also runs T025's release checks.*

---

## Phase 4: User Story 2 - The release's promises are checked (P1)

**Goal**: local only, the researcher's words, first answer under a minute, CLI parity.
**Independent test**: add an outside request in a local path, or "job" to a page heading; the
matching check fails and names it.

- [x] T019 [US2] In `viewer/e2e/ask.spec.ts` time J2 from choosing the video to the first visible answer; add it to `testInfo.annotations` as `first-answer-seconds`; fail at ≥ 60 s (FR-012)
- [x] T020 [P] [US2] Write `viewer/e2e/hosted.spec.ts` (owner 033): as admin, Settings → Ask AI → switch remote on (confirm the warning); add `https://hosted.example` as OpenAI-compatible; Ask AI with that server; before confirming, `GET /__e2e__/hosted` shows no chat request; confirm; the try's answer appears and the fake shows one authorized chat request; switch remote off (FR-010)
- [x] T021 [P] [US2] Write `tests/release/cli_parity.yaml` per contracts/cli-parity.md: every viewer action on Home, Videos, New run, Runs, Video page, Ask AI, Pipelines, Settings, Help, each with `command` (and `--json`) or `gap` with a reason, and the `routes` it uses
- [x] T022 [US2] Write `tests/release/test_cli_parity.py`: entry shape (exactly one of `command`/`gap`, non-empty reason); each `command`'s `--help` via Typer's `CliRunner` exits 0 and lists `--json`; every API path called in `viewer/src/api/client.ts` (regex over its `this.request`/`fetch` paths, normalised `{id}`) appears in some entry's `routes`
- [x] T023 [US2] Fix what T022 finds: add `--json` to commands that lack it where the viewer action is real, or record a reviewed gap in `cli_parity.yaml`
- [x] T024 [US2] Independent tests: (a) add an `httpx.get("https://example.org")` to the Ask AI try path, run J2, confirm it fails naming `example.org`; (b) put "job" in the Videos heading, run J1, confirm the scan names the page and sentence; restore both. Record in `specs/032-test-strategy/checks.md`
- [x] T025 [US2] Run `tests/release` in the CI `test` job (ubuntu/3.13 only is enough) in `.github/workflows/ci-cd.yml`

**Checkpoint (MVP)**: journeys and release checks green in CI on `1.7-dev` in under 10 minutes.

---

## Phase 5: User Story 3 - The viewer and the server agree (P2)

**Independent test**: rename a field in one response model; the schema check fails naming it.

- [x] T026 [US3] (In the Release gate's `release-checks` job, `.github/workflows/journeys.yml`: `ci-cd.yml` doesn't run on `1.7-dev`.) Add a step to the `viewer` job in `.github/workflows/ci-cd.yml`: set up uv and Python, `bash scripts/gen_viewer_api_types.sh`, `git diff --exit-code viewer/src/api/schema.d.ts` with a message saying to regenerate and commit (FR-014)
- [x] T027 [P] [US3] Convert server-answer types in `viewer/src/types/api.ts` to aliases of `components['schemas']` from `viewer/src/api/schema.d.ts` (keep viewer-only types); fix what the type check then finds
- [x] T028 [P] [US3] Same for `viewer/src/types/pipelines.ts`, `batches.ts`, `datasets.ts`, `ingest.ts`, `presets.ts`, `prompts.ts`
- [x] T029 [US3] Type the server stand-ins in `viewer/src/test/fixtures/` with those aliases so `bun run typecheck` rejects a stand-in the server couldn't return (FR-016); fix the stand-ins it rejects
- [x] T030 [US3] Independent test: rename a field in one response model, confirm the schema step fails; regenerate, confirm the type check names the viewer code that used it; restore. Record in `checks.md`

---

## Phase 6: User Story 4 - The server never crashes on what it's sent (P2)

**Independent test**: make one endpoint raise on an empty field; the fuzz test finds it and prints a reproducing request.

- [x] T031 [US4] Write `tests/fuzz/test_api_schema.py`: Schemathesis from `app.openapi()` in-process (ASGI), check `not_a_server_error`, `derandomize=True`, `max_examples` tuned to finish in about 4 minutes; temporary database and storage like `tests/api` fixtures; the background job manager not started; an `EXCLUDED` dict of routes that start real work (extras install, restart, model pulls, outside model servers) with a reason each (FR-017, FR-018); mark `fuzz`, registered in `pyproject.toml` and excluded from the default run
- [x] T032 [US4] Fix each 5xx it finds in the server (a 4xx with the error envelope instead), each with a regression test in the matching `tests/api/` file
- [x] T033 [US4] (A `fuzz` job in the Release gate, `.github/workflows/journeys.yml`: `ci-cd.yml` doesn't run on `1.7-dev`.) Add `uv run pytest -m fuzz tests/fuzz` to CI beside the journeys (FR-019) in `.github/workflows/ci-cd.yml`
- [x] T034 [US4] Independent test: make one endpoint raise on an empty field, confirm the fuzz test fails with a `curl` reproduction; restore. Record in `checks.md`

---

## Phase 7: User Story 5 - Know whether the tests would notice (P3)

**Independent test**: the provenance report lists the weights-hash survivor; the new test removes it.

- [ ] T035 [US5] Run mutmut on `src/videoannotator/provenance.py` and Ask AI's answer-table code (`src/videoannotator/api/v1/ask.py` summary/skipped counting) to re-find the two survivors the audit named (R11); note their lines in `checks.md`
- [ ] T036 [P] [US5] Test that a model's weights are recorded with their sha256 in `tests/unit/test_provenance.py`; confirm it kills the survivor (FR-022)
- [ ] T037 [P] [US5] Test that Ask AI's answer table doesn't count skipped samples as answers and labels model errors as errors in `tests/api/test_ask_api.py`; confirm it kills the survivor (FR-022)
- [ ] T038 [US5] Measure coverage with CI's command on 3.13; set `--cov-fail-under` in `.github/workflows/ci-cd.yml` to its floor, with a comment that it may only go up (FR-023)
- [ ] T039 [US5] Record the route to 80% (job path modules, then `cli.py`, then pipelines) with today's figures in `docs/development/test_audit_v1.7.0.md` (FR-024)
- [ ] T040 [P] [US5] Write `tests/mutation/report.py` and `tests/mutation/harmless.toml` per contracts/mutation.md; `--group provenance|exporters|jobpath`; mutmut config for paths and tests in `pyproject.toml` `[tool.mutmut]`
- [ ] T041 [US5] Write `.github/workflows/mutation.yml`: Mondays and on demand, one job per group, step summary and artifact, `continue-on-error`
- [ ] T042 [US5] Independent test: run the provenance group before and after T036, confirm the survivor disappears. Record in `checks.md`

---

## Phase 8: User Story 6 - The testing docs describe the suite as it is (P3)

- [ ] T043 [P] [US6] Merge `tests/integration/test_recovery_real.py` into `tests/unit/batch/test_recovery.py`, keeping the stronger assertions of each; delete the former (FR-026)
- [ ] T044 [P] [US6] Rewrite `tests/README.md` from quickstart.md: the layers, how to run each, their times, which gate a merge
- [ ] T045 [P] [US6] Rewrite `docs/testing/testing_overview.md` likewise; remove `TEST_INTEGRATION` and other variables nothing reads
- [ ] T046 [US6] Follow both docs from a fresh clone in the dev container; fix every command that doesn't work as written

---

## Phase 9: Polish

- [ ] T047 Record each story's outcome in `docs/development/test_audit_v1.7.0.md` and tick Phase 7 in `docs/development/roadmap_v1.7.0.md` (FR-027)
- [ ] T048 Measure the journeys + release checks time in CI over five runs; if over 10 minutes, shard or trim (SC-003); record in `checks.md`
- [ ] T049 Update CLAUDE.md's Current Plan: 032 built, what's left for the release

---

## Dependencies

- Setup (T001–T003) → Foundational (T004–T010) → US1 (T011–T018) → US2 (T019–T025).
- US3, US4, US5, US6 depend only on Setup (T001) and can run beside US1/US2; the plan orders them
  after the MVP for the release.
- Within US1, the six journeys (T011–T016) are independent of each other.
- T017 needs T013; T024 needs T011 and T012; T042 needs T036 and T040.

## Parallel examples

- After T010: T011, T012, T013, T014, T015, T016 together (one file each).
- US2: T020 and T021 together, then T022.
- US3: T027 and T028 together, then T029.
- US5: T036, T037 and T040 together.
- US6: T043, T044, T045 together.

## Implementation strategy

1. **MVP (release gate)**: Phases 1–4. Stop and check: journeys and release checks green in CI,
   under 10 minutes, each independent test recorded.
2. Then US3 and US4 (the seam and fuzzing, also release gates per the plan).
3. Then US5 (survivors and gate are release items; the weekly report is not) and US6.

# Checks: spec 032 (test strategy)

What was run to show each part works, and what it found. Newest last.

## Step 1: the journeys and the release checks (2026-12-10)

`cd viewer && bun run e2e` starts `tests/e2e/serve.py` (a real server on a temporary folder,
fake Ollama over HTTP, OpenAI-compatible servers through a transport, an egress guard) and runs
J1–J6 and H (the hosted server) in Chromium: **7 passed in 1.3 min** locally. J2 reports the
first answer (SC-002): 0.2 s against the fake. In CI (`.github/workflows/journeys.yml`, run
48671990652, J1–J6): journeys 1 min 45 s with only core and the `llm` extra installed, release
checks 35 s.

H: as admin (the connect link), Settings → Ask AI → remote on (warning, "ethics approval") → add
`https://hosted.example/v1` with a key → Ask AI → Try: "Send frames to hosted.example?" and no
chat request at the fake; after "Send", one chat request, with the key, answered; then the server
is removed and remote switched off.

### Independent tests

| Task | Broke | Expected | Seen |
|---|---|---|---|
| T017 | "Run on whole video" renamed "Run on all of it" (`RunControls.tsx`), bundle rebuilt | J3 fails at its step, with screenshot and server log | J3 failed in step "Run on the whole video and watch the answers arrive", `waiting for getByRole('button', { name: 'Run on whole video' })`; screenshot, server.log, video and trace attached. It waited for the whole 60 s test timeout, so the config now has a 15 s action timeout |
| T024a | `httpx.get("https://example.org")` at the start of the Ask AI try, its error swallowed | J2 fails naming example.org | J2 failed: "the server tried to reach outside the machine", `example.org:443` and the line that made the call |
| T024b | "Pick some jobs, then Run or Export" on Videos | J1 fails naming the page and sentence | First run: **J1 passed** — the scan ran 800 ms after each navigation and J1 had already left Videos. The scan is now a watcher in the page (MutationObserver) that reports every text, title, label and placeholder as it appears. Second run: J1 failed, `http://127.0.0.1:18999/viewer/videos (text): ", with the results each has. Pick some jobs, then"` |

### Release checks

`pytest tests/release`: 59 passed. `cli_parity.yaml` lists 40 viewer actions: 17 with a command
that prints JSON, 23 with a reason they have none. Every route the viewer's client calls is under
an action, and every listed route is one the server has (checked against its OpenAPI).

Writing it found:

- `--json` was missing from `job submit/status/results/list/rerun`, `dataset list`,
  `prompts list/show`, `vlm models/preview`, `pipelines install-status` and `model-servers add`:
  added (`tests/unit/test_cli_json.py`).
- The viewer asked `/api/v1/pipelines/schema/{name}`, a route the server doesn't have, whenever
  the real one failed: removed.

### What the journeys found in the product

Fixed, in `docs/development/uat_v1.7.0.md`:

- #87 New run: a pipeline ticked in the moment after choosing videos was unticked again when the
  starting settings arrived.
- #88 New run: two alerts saying "choose something", in different words.
- #89 Every run looked up one.one.one.one and dns.google (importing Ultralytics): found by the
  egress guard.
- #90 Ask AI: the grid's last moment, at the very end of the video, was skipped as "No readable
  frame".
- #91 Run again ignored the name typed for the new run.

Also found by `serve.py`'s first version, before any journey: the repository's `.env` names the
developer's database, and the server reads `.env` from the working directory up, so the journey
server opened the developer's database. `serve.py` now works from its data folder, sets
`DATABASE_URL`, and refuses to start if a database is anywhere else (checked by
`tests/integration/test_e2e_server.py` with a developer's settings in the environment).

Not fixed yet:

- A run's **Settings** on the Video page's Runs tab, and **What changed?**, show raw keys
  ("Ask AI · frame_interval_sec: 2") where New run says "Sample every".

Checked, not a problem: an AVI the browser can't play sat at 0:00 in an early look, but that was
before pressing Play; the player shows a notice on a decode error, with **Make a copy this browser can play**
(`PlaybackProblemNotice`, `PlayableCopyOffer`). No journey covers it yet.

## Step 3: the viewer and the server agree (US3, 2026-12-10)

The Release gate's `release-checks` job regenerates `viewer/src/api/schema.d.ts` from the
server and fails if it differs (FR-014), then runs the viewer's type check (FR-015, FR-016).

- `types/batches.ts`, `datasets.ts`, `ingest.ts`, `presets.ts`, `prompts.ts`: aliases of the
  schema now; helpers and viewer-only types stay. `types/api.ts`: the unused `Job`, cancel and
  validation copies are gone; validation is the schema's answer plus a viewer-side
  `ValidationIssue`.
- `types/pipelines.ts` stays camelCase (the client maps it), but the mappers in `api/client.ts`
  read answers by their schema names (`Raw<Schemas[...]>`), and the inline answer shapes in the
  client (`request<{...}>`) are schema types.
- `gen_viewer_api_types.sh` now passes `--default-non-nullable false`: a field with a default is
  optional, as the schema says. Before, every request had to send `tags`, `server_selection` and
  the like.
- The only answers left without a schema are the server's own untyped ones (`/api/v1/health`,
  `/api/v1/system/health` and the debug routes), so `types/system.ts` and the health types stay
  hand-written.

What the type check found when the copies went:

- **Validation errors on New run showed as warnings.** The server sends errors and warnings in
  two lists of `{field, message, code, hint}` / `{field, message, suggestion}`; the viewer
  coloured and counted by a `severity` the server never sends, and read `error_code` and
  `suggested_value`, which don't exist. The server now declares those lists
  (`PipelineFieldError`, `PipelineFieldWarning`, `FieldError`, `FieldWarning` instead of
  `dict`), and the panel takes severity from the list (`validationIssues`). A test fails without
  the fix ("counts an error as an error...").
- `cancelJob` was typed as `{message, cancelled_at}`; the server returns the job. Nothing read
  it.
- The catalog mapper read `slug`, `category`, `version`, `model_name`, `output_formats`,
  `default_enabled` and `appliesWhen`, none of which the server sends: removed.
- `/api/v1/vlm/models` said `class` and `kind` were any string; they are `Literal`s now.
- Stand-ins the server couldn't return: a workflow without `tags`, validation answers with
  `severity` and without `message`/`pipelines_validated`, a cancel answer, a catalog with `slug`.
  Fixed to the server's shapes.

Viewer unit tests: 1157 passed. Server validation tests: 77 passed.

### Independent test (T030)

Renamed `VlmModelsResponse.base_url` to `server_url` in `api/v1/vlm.py`:

- Schema step: `git diff --exit-code viewer/src/api/schema.d.ts` exited 1, showing
  `-base_url: string; +server_url: string;`.
- Type check: `src/api/client.ts(1040,25): Property 'base_url' does not exist on type
  '{ server_url: string; ...'` and the same at 1042: the two lines of `getVlmModels` that read it.

Restored; the regenerated schema matched the committed one byte for byte.

## Step 4: the server never crashes on what it's sent (US4, 2026-12-16)

`uv run pytest -m fuzz tests/fuzz`: Schemathesis over `app.openapi()`, in-process, 150 examples
per operation, derandomized. **120 operations passed in 2 min 46 s** (100 examples: 2 min
15 s; 200: 3 min 37 s, also all passing). Excluded, each with its reason in `EXCLUDED`: extras
install, restart, open a results folder, and the two event streams. The test runs as an admin
on a temporary database with background processing off (submitted jobs only queue), the
egress guard installed, and nothing listening at the default Ollama address. In CI: the
Release gate's `fuzz` job.

What counts as a failure: any 5xx, except a 502 or 503 that carries an error code (the server
saying, on purpose, that a model server or the health of a part is down).

Found and fixed, each with a regression test that fails without the fix:

| Request | Was | Now | Test |
|---|---|---|---|
| `POST /jobs/` with `config` a JSON number, list or string | 500 (`'float' object is not iterable`) | 400, "must be a JSON object" | `test_api_server.py` |
| `GET /jobs/{id}/video`, `POST /jobs/{id}/rerun`, `GET /debug/jobs/{id}` for an unknown id | 500 (storage raises `FileNotFoundError`, as its contract says; the routes expected `None`) | 404 `JOB_NOT_FOUND` (`load_job_or_404`) | `test_api_server.py` |
| `GET /vlm/models?base_url=null` (or `api.main:app`, a control character) | 500 (`httpx.InvalidURL`), after **looking `null` up in DNS** | 422 `INVALID_BASE_URL`; `check_base_url` now also asks httpx | `test_vlm_endpoints.py` |
| `GET /ask/endpoint`, `POST /ask/endpoints/confirm` with such an address | 500 (port or IPv6 parsing) | 422 `INVALID_BASE_URL` | `test_ask_remote_switch.py` |
| A path with a NUL character: stream token, playable copy, notes, run, Ask AI draft | 500 (`embedded null character`) | 4xx | `test_videos_api.py` |
| A project with such a path saved in it | every Videos request a 500 | refused when saved (422); one already stored reads as a missing video | `test_datasets_project_fields.py` |
| `GET /health?detailed=true` before the first job | 503 "unhealthy": the jobs folder isn't made until the first job | ok, measured on the disk it will be on | `test_health.py` |

`POST /vlm/preview` against a stopped Ollama took about 30 s to say so, and an Ask AI try
about 30 s per moment, because both used a run's retries and backoff (3 tries, from 10 s apart).
Fixed 2026-12-17: previews and tries make one attempt (`INTERACTIVE_RETRIES`); runs keep their
retries, which help when a model server restarts mid-run. A try whose model server stops
answering partway ends there (`VLMCallResult.unreachable`, from a refused connection), rather
than failing each remaining moment. Tests: `test_preview_against_a_stopped_server_fails_at_once`,
`test_a_try_makes_one_attempt_per_moment`, `test_a_try_stops_when_the_model_server_goes_away`,
`test_nothing_answering_is_unreachable_but_an_error_reply_is_not`.

### Independent test (T034)

`POST /api/v1/videos/notes` made to raise `RuntimeError` when `text` is empty. The fuzz test
failed in 14 s and printed:

```
curl -X POST -H 'Authorization: [Filtered]' -H 'Content-Type: application/json' -d '{"path": "", "start_sec": 0, "end_sec": null, "text": ""}' http://testserver/api/v1/videos/notes
```

Restored. API, release and index tests: 635 passed.

## Step 5: the two survivors, and the coverage floor (US5, 2026-12-17)

mutmut 3.10 (a dev dependency now; `[tool.mutmut]` in `pyproject.toml`).

**(1) A model's weights recorded without their sha256.** `mutmut run` on `provenance.py` with
`tests/unit/test_provenance.py`, `tests/unit/batch/test_job_provenance.py` and
`tests/unit/pipelines/test_vlm_provenance.py`: 315 mutants, 163 caught, 67 survived, 83 in code
those tests never reach (`hub_ref`, `clip_ref`). All 19 mutants of `weights_ref` (lines 60–64)
survived, among them `ModelRef(name, source, None, "sha256")`, the weights recorded with no hash,
and `revision_kind` changed or dropped: nothing checked what `weights_ref` returns.
`test_a_models_weights_are_recorded_with_their_sha256` and
`test_weights_that_cant_be_found_are_recorded_as_unknown`: **all 19 caught** on a second run.

**(2) Ask AI's answer table.** `mutmut run` on `api/v1/ask.py`, mutating `_answer_from_annotation`
and `run_answers`, with `tests/api/test_ask_api.py` and `tests/integration/test_ask_run_stop.py`:
77 survivors, among them every run answer marked an error (`... or True`), every label blanked
(`label=None`), the error's reason dropped, and the frame numbers, reasoning and timing passed
through unchecked. `test_a_runs_answers_keep_skipped_samples_and_model_errors_apart` (an answer
at 0 s, a model error, a skipped sample): 37 survive, none of them those. What's left:

- `fields`, `fit`, `fit_problem` and `clip_*` passed through: checked by the shapes and clips tests
  (`test_ask_shapes_api.py`, `test_ask_clips_api.py`), outside this selection.
- Working out `status` from the label when an annotation has none: the pipeline has written
  `status` since 2026-10-19 (d2530b9), so only VLM results from before then reach it. A candidate
  for the harmless list (step 7).

**(3) The coverage floor (T038).** CI's command on 3.13: **80.78%** line + branch (2561 passed).
The audit said 76.2% at the end of its pass. CI's last green run (2026-12-10) gave 80.46–80.49% on
all six OS/Python pairs. `--cov-fail-under` goes from 45 to **80**, with a comment that it may only
go up. The run found five VLM pipeline tests (`test_vlm_pipeline_progressive.py`,
`test_vlm_pipeline_shapes.py`) failing since the end-of-video fix (958a1fb, UAT #90): they
expected the moment at a video's end to be skipped. ci-cd doesn't run on 1.7-dev pushes, so
nothing caught them. They now expect that moment's last frame. The skipped-frame test fakes a frame
that won't decode instead.

**(4) The route onward (T039)** is in `docs/development/test_audit_v1.7.0.md` ("Measured again"):
the job path, then `cli.py`, then the pipelines through fake models.

## Step 6: the testing docs, and one recovery file (US6, 2026-12-17/18)

**T043.** `tests/integration/test_recovery_real.py` merged into `tests/unit/batch/test_recovery.py`:
37 tests. Each value is checked exactly: the delay for each strategy, the cap, the permanent
messages, which failures stop a job, what a retry clears. The checkpoint and the recovery report
had no tests before; now they do.

**T044/T045.** `tests/README.md` (how to run each layer, where a test goes, the rules) and
`docs/testing/testing_overview.md` (what each layer guards, which workflow runs it, coverage) were
rewritten. `TEST_INTEGRATION` and `TEST_DEEPFACE` are gone: nothing reads them. The testing
standards and coverage documents described a flat `tests/` folder and per-module coverage
thresholds that nothing enforces; they moved to `docs/archive/testing/`. The links in `mkdocs.yml`,
`docs/README.md` and `CONTRIBUTING.md` (whose test section still named Python 3.8–3.11) were
updated. `make test` now runs CI's command.

**T046.** Both docs were followed from a fresh clone (`git clone`, `uv sync --dev --all-extras`,
`bun install`) in the dev container:

| Command | Result | Time |
|---|---|---|
| `uv sync --dev --all-extras` | ok | ~20 min, cold, with the dependency downloads |
| Release checks | 65 passed | 1 min |
| Viewer types match the server | no difference | 21 s |
| Viewer lint, typecheck | ok | 1 min, 34 s |
| Viewer unit tests | 1157 passed | 1 min 20 s |
| Journeys (`bunx playwright install chromium && bun run e2e`) | 7 passed | 1.4 min |
| API fuzzing, `VA_FUZZ_EXAMPLES=20` | 120 passed | 1 min |
| `mutmut run "videoannotator.provenance*"`, `results`, `show` | ok | 36 s |
| Server suite (CI's command) | not repeated: CI/CD ran it on all six OS/Python pairs the same day, 80.71–80.76% | ~5 min |

The viewer unit tests failed 20–67 times when run beside the cold `uv sync`: they timed out at
5 s, and one timing check failed. They passed once the machine was quiet. Running CI/CD on
1.7-dev for the coverage floor found four more failures, fixed in e0a86c5 and 4a6006c. The journey
server inherited a Hugging Face token and called huggingface.co. CLI parity read a file in Windows'
encoding. The thousand-file scan timed its cold first request. The journey server's clean-up was
checked on Windows, where nothing can run it.

## Step 7: the weekly mutation report (US5, 2026-12-18)

`tests/mutation/report.py --group provenance|exporters|jobpath` runs mutmut on one group, then
writes the report: per module, mutants, caught, survived, unreached and the share caught; then each
survivor not in `tests/mutation/harmless.toml`, with its file, line (from mutmut's spans), the
line's text and the change. `--no-run` reports on the last run. `[tool.mutmut]` now uses mutmut's
current keys (`source_paths`, `pytest_add_cli_args_test_selection`) and lists every group's files
and tests. The report picks a group by mutant name, so one config serves all three. Its own tests
are in `tests/mutation/test_report.py`: the counts, a harmless survivor hidden, a stale entry
flagged, an entry with no reason refused.

`.github/workflows/mutation.yml` runs Mondays and by hand, one job per group, and never fails the
workflow. The report goes in the job summary and in a `mutation-<group>` artifact. GitHub only
dispatches a workflow that exists on the default branch, so its first run follows the merge into
`master`.

**T042, the provenance group.** 315 mutants before step 5's tests: 163 caught, 67 survived, all 19
`weights_ref` mutants among them. After step 5 (`3b3fba3`), the `weights_ref` mutants were all
caught. With the report: 47 survived. Five provenance tests were added or tightened. They cover a
non-object JSON getting a companion, reading one back, paths in settings, a bare record's empty
determinism, and two files of the same size and time. The JSON round trip now checks that the
record is inside the file. Those tests caught 6 more. Then 24 changes no researcher could notice
were recorded as harmless: codec-name case, JSON indentation and separators, `\u003E` for
`\u003e`, and the hash's read-chunk size. **320 mutants: 198 caught, 37 survived, 24 of them
harmless, 83 unreached** (`hub_ref` and `clip_ref`, which these tests don't run). The 13 left in
the report all drop `encoding="utf-8"`. That matters only where the default encoding isn't UTF-8
(Windows), so they stay listed. The tests found one real bug: a non-object JSON's companion was
written without `encoding="utf-8"`. Fixed.

A group takes 10 minutes or more on the dev container. Most of that is mutmut's first pass over
every group's tests.

## Polish (2026-12-18)

**T048, the gate's time.** Six successful `journeys.yml` runs (5d8f247 to 4777e6e): 137–212 s from
start to end. Its jobs run side by side: journeys 85–123 s, release checks 35–48 s, fuzzing
130–206 s. The budget is 10 minutes (SC-003), so there is no need to shard or trim.

**T047.** Each story's outcome is in `docs/development/test_audit_v1.7.0.md` ("Spec 032"). Phase 7
of `docs/development/roadmap_v1.7.0.md` is ticked.

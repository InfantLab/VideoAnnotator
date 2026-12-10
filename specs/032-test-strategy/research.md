# Research: Test Strategy for v1.7.0 (spec 032)

Decisions taken while planning, 2026-12-10. Each says what was chosen, why, and what else was
considered. No question from the plan's Technical Context is left open.

## R1. How the journeys get a real server with fake models

**Decision**: a launcher, `tests/e2e/serve.py`, starts the real FastAPI app under uvicorn in one
process after swapping in the fakes at the same patch points the integration tests use:
`vlm_pipeline.OllamaVLMClient` and `ask.OllamaVLMClient` → `tests/fixtures/fake_vlm.py`
(`FakeVLM`, `FakeTryVLM`), and `openai_client.DEFAULT_TRANSPORT` →
`tests/fixtures/fake_openai_server.py` for the hosted backend. It points `STORAGE_ROOT`, the
database, the results folder and `VIDEOANNOTATOR_INGEST_ROOTS` at a fresh temporary folder,
writes a synthetic video into the shared folder (`tests/fixtures/synthetic_video.py`), sets
`AUTH_REQUIRED=false`, and serves the committed viewer bundle at `/viewer`. Playwright's
`webServer` starts it and waits for `/health`.

**Rationale**: the fakes are Python classes; patching them needs the server's own process.
`tests/integration/test_ask_run_stop.py` already proves the patch points. Serving the viewer from
the server (not Vite's preview) is how researchers get it, needs no CORS or API address, and the
`viewer` CI job already fails when `viewer_static/` doesn't match the source, so the journeys never
test a mismatched pair (spec edge case).

**Alternatives considered**: a fake Ollama HTTP server on a port (a second process; the fake's
"hold this call" switches would need an HTTP control channel); Vite preview plus a separate
server (two origins, an API address to configure, and not what users run); Playwright's request
interception of the API (that is a stand-in server again, which is the gap US1 closes).

## R2. Steering the fakes from a journey

**Decision**: `serve.py` adds a test-only router, mounted only by the launcher, at
`/__e2e__/fake-vlm` (POST `{hold_run_call, delay_s, answers}`, GET the call log) and
`/__e2e__/egress` (GET the refused connections). The server itself gains no hook: the router is
defined in `tests/e2e/serve.py` and included on the app object there.

**Rationale**: J3 needs "answers as they come" to be observable (the spec's edge case: a fake too
fast to show it), which needs a delay or a hold; the egress report must reach the journey.

**Alternatives considered**: environment variables read at start (can't change mid-journey);
files in the temp folder (racy, and the journey would need the path).

## R3. The egress check (FR-009)

**Decision**: `tests/e2e/egress.py` wraps `socket.socket.connect`/`connect_ex` and
`socket.getaddrinfo` in the server process. Loopback and the machine's own addresses pass (the
same rule as `endpoint_policy`/`endpoint_class`, so "local" means what spec 027 says). Anything
else raises `ConnectionRefusedError` and is recorded with the address and a stack summary.
Each journey's fixture reads `/__e2e__/egress` after the journey and fails, naming the address,
if anything was recorded while only local backends were configured. The browser side is covered
by Playwright's `page.route('**/*')`: any request whose host isn't the server's fails the journey.

**Rationale**: refusing (not just recording) means a leak can't succeed in CI even once;
recording names it. Name resolution counts as egress (a DNS query leaves the machine), so the
hosted journey resolves its fake host through the fake transport, never the network.

**Alternatives considered**: a network namespace or firewall in CI (Linux-only, can't name the
step); pytest-socket (per-test, not for a server process driven by a browser).

## R4. The hosted-backend journey (FR-010)

**Decision**: `hosted.spec.ts` switches remote model servers on as admin, adds
`https://hosted.example` as an OpenAI-compatible server (served by the fake transport, which
`serve.py` installs for that host only), and checks in order: the warning and confirmation appear
before any frame is sent (the fake's request log is empty until then), then the try's request
reaches the fake. The egress guard allows `hosted.example` only through the fake transport, which
never opens a socket.

**Rationale**: proves the order the spec requires without any real outside request.

## R5. The four-word scan (FR-011)

**Decision**: `viewer/e2e/words.ts` exports `expectResearcherWords(page, allow)`: it reads
`document.body.innerText` plus `title`, `aria-label` and `placeholder` attributes, and fails on
`\b(job|batch|dataset|preset)s?\b` (any case), naming the page and the sentence. The allow list
holds only user content the journey itself created (file names, a question's text). A fixture
calls it after every navigation and after each step that opens a dialog.

**Rationale**: the Vitest vocabulary test (`viewer/src/test/vocabulary.test.tsx`) scans source
strings; this scans what the user actually sees, including text that comes from the server.

## R6. First answer in under a minute (FR-012)

**Decision**: J2 starts a clock when it chooses the video file and stops it when the first answer
is visible; it attaches the time to the report (`testInfo.annotations`) and fails at ≥ 60 s.
The fake answers at once, so the time is VideoAnnotator's own.

## R7. CLI parity (FR-013)

**Decision**: `tests/release/cli_parity.yaml` lists each viewer action (by page) with either a
`command` (e.g. `videoannotator job submit`) or a `gap` with a reason. `test_cli_parity.py` runs
each command's `--help` through Typer's `CliRunner` and fails if the command doesn't exist or has
no `--json` option, or if an entry has neither. A second test lists the API routes the viewer calls
(`viewer/src/api/client.ts` paths) and fails on a route no entry mentions, so a new viewer
action can't skip the table.

**Rationale**: the action list must be reviewed by a person (what counts as an action is a
judgement); tying it to the client's routes keeps it from going stale.

**Alternatives considered**: deriving actions from the viewer's buttons (brittle, and many
buttons aren't actions).

## R8. Viewer and server agreement (FR-014–016)

**Decision**: a CI step in the `viewer` job runs `scripts/gen_viewer_api_types.sh` and
`git diff --exit-code viewer/src/api/schema.d.ts`. Types in `viewer/src/types/*.ts` that describe
server answers become aliases of `components['schemas'][...]`, as `videos.ts` and `ask.ts`
already do; viewer-only types stay. Test stand-ins (`viewer/src/test/fixtures/*`) are typed with
those aliases, so `bun run typecheck` fails on a stand-in the server couldn't return.

**Rationale**: the pattern exists in two files; extending it is mechanical. The diff check is the
cheapest guard (SC-005).

**Alternatives considered**: runtime validation of responses (zod): costs bundle size and only
fails when a page runs.

## R9. Fuzzing (FR-017–019)

**Decision**: Schemathesis (MIT), in pytest, against the ASGI app in-process
(`schemathesis.openapi.from_asgi`), checks `not_a_server_error`, `max_examples` set so the whole
run stays under ~4 minutes, `derandomize=True` for repeatable CI runs. Routes that start real work
(extras install, server restart, job processing, model pulls, outside model servers) are excluded
by a list in the test file, each with its reason; the background job manager isn't started, so
submitted jobs only queue. Failures print Schemathesis' reproduction (a `curl` line).

**Rationale**: in-process is fast and needs no port; the library generates from the same
`app.openapi()` the viewer's types come from.

**Alternatives considered**: hypothesis-jsonschema by hand (rebuilds Schemathesis); RESTler
(heavier, .NET).

## R10. Coverage gate (FR-023, FR-024)

**Decision**: measure with the CI command (`-m "not real_models and not performance"`) on
ubuntu/3.13; set `--cov-fail-under` to the floor of the result in `ci-cd.yml`, with a comment
saying it may only go up. The route to 80%, in order: the job path (`api/background_tasks.py`,
`worker/job_processor.py`, `storage/sqlite_backend.py`, `batch/batch_orchestrator.py`), then
`cli.py`, then the pipelines' untested branches; recorded in the audit document.

## R11. The two survivors (FR-022)

**Decision**: re-find them with mutmut on `provenance.py` and Ask AI's answer table (the code that
counts answered, skipped and error samples) before writing the tests, so each test is shown to
kill its mutant: (1) a model's weights recorded without their `sha256` (`model_ref` /
`file_sha256` path), (2) the answer table counting skipped samples and labelling model errors
as answers. Each test states the behaviour, not the mutant.

## R12. Mutation report (FR-020, FR-021)

**Decision**: mutmut 3 in a weekly workflow (`.github/workflows/mutation.yml`, Mondays, beside
the existing schedule), one job per module group (provenance; exporters; job path) so a slow group
doesn't hold others. `tests/mutation/report.py` turns mutmut's results into a Markdown summary
(share killed per module, each survivor with file, line and diff), minus entries in
`tests/mutation/harmless.toml`, which are keyed by file, the line's text (hash) and the mutation,
so an entry lapses when its line changes. The summary is the job's step summary and an artifact;
it never fails the workflow.

**Alternatives considered**: cosmic-ray (needs a session database and more setup); a gate on
mutation score (the spec says report, not gate).

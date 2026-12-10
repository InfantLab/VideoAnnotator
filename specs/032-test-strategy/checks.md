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

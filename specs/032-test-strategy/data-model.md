# Data Model: Test Strategy for v1.7.0 (spec 032)

None of these are database tables or API models: they are the test layer's own files and
records. Each says where it lives and what makes it valid.

## Journey

A Playwright test file in `viewer/e2e/`, one per path through the viewer.

| Field | Where | Rule |
|---|---|---|
| id | file name, `J1`–`J6` in the title | unique |
| steps | `test.step('…')` blocks | each named in the researcher's words, so a failure names the step (FR-005) |
| pages | the addresses it visits | every page is scanned for the four words (FR-011) |
| fakes | the `/__e2e__/fake-vlm` settings it sends | set at the start; journeys share no state (FR-004) |
| owner spec | a comment at the top (027, 028, 029, 033) | the spec whose pages it walks |

States of a run: passed, failed (with screenshot, trace and server log attached), quarantined
(`test.fixme` with an issue number; reported on every run, never silently skipped).

## Release check

| Check | Implemented by | Evidence on failure |
|---|---|---|
| Local only (FR-009) | `tests/e2e/egress.py` + the journey fixture + `page.route` | the address, the journey and step |
| Confirmed before sending (FR-010) | `hosted.spec.ts` | the fake's request log against the confirmation time |
| The researcher's words (FR-011) | `viewer/e2e/words.ts` | the page and the sentence |
| First answer < 60 s (FR-012) | `ask.spec.ts` | the measured time (always reported) |
| CLI parity (FR-013) | `tests/release/test_cli_parity.py` | the action, and the missing command or `--json` |

Result: pass, fail, or not applicable (never used now: all pages exist).

## Fake backend

| Fake | File | Switches | Records |
|---|---|---|---|
| Ask AI model (Ollama shape) | `tests/fixtures/fake_vlm.py` | `hold_run_call`, delay, canned answers | every call, in order |
| Hosted model (OpenAI shape) | `tests/fixtures/fake_openai_server.py` | refuse key, reject schema/images/video, down | every request, key presence only |
| Video | `tests/fixtures/synthetic_video.py` | fps, frames, size | n/a |

## Parity entry

One item in `tests/release/cli_parity.yaml`:

```yaml
- action: Export the results table
  page: Videos (a run)
  command: videoannotator export table   # must exist and take --json
- action: Report a problem
  page: footer
  gap: Opens a GitHub issue or email from the browser; nothing to automate
```

Valid when it has `action` and exactly one of `command` or `gap`; a `gap` needs a reason.

## Mutation report and harmless entry

Report (per weekly run, per module group): module, mutants, killed, survived, share killed, and
each survivor not marked harmless (file, line, the line's text, the mutation).

Harmless entry, in `tests/mutation/harmless.toml`:

```toml
[[harmless]]
file = "src/videoannotator/provenance.py"
line_sha = "3f2a…"        # sha1 of the stripped line's text
mutation = "== → !="
reason = "Both branches give the same record when the cache is cold"
```

An entry applies while a line with that text exists in the file; when the line changes, the
survivor is reported again (FR-021).

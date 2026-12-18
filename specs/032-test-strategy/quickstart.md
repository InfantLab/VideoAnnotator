# Quickstart: run each test layer (spec 032)

From the repository root, in the dev container. Times are on the dev container; CI's are similar.

| Layer | Command | Time | Gates a merge |
|---|---|---|---|
| Server unit and API tests | `uv run pytest` | ~90 s | yes |
| Viewer unit tests | `cd viewer && bun run test:run` | ~60 s | yes |
| Viewer types match the server | `bash scripts/gen_viewer_api_types.sh && git diff --exit-code viewer/src/api/schema.d.ts` | ~15 s | yes |
| Journeys and release checks | `cd viewer && bunx playwright install chromium && bun run e2e` | < 10 min | yes |
| CLI parity | `uv run pytest tests/release` | < 10 s | yes |
| API fuzzing | `uv run pytest tests/fuzz` | ~4 min | yes |
| Mutation report (one group) | `uv run python tests/mutation/report.py --group provenance` | 5–20 min | no (weekly) |
| Real models | `uv run pytest -m real_models` | minutes, downloads | no (before a release) |

## A journey by hand

```bash
uv run python tests/e2e/serve.py --port 18999 --data /tmp/e2e   # in one terminal
cd viewer && E2E_URL=http://127.0.0.1:18999 bunx playwright test e2e/ask.spec.ts --headed
```

A failed journey's screenshot, trace and server log are in `viewer/test-results/`;
`bunx playwright show-report` opens them.

## Checks that each layer can fail (the spec's independent tests)

- Rename "Run on whole video" in `viewer/src/components/ask/RunControls.tsx`: J3 fails at its
  "Run on the whole video" step.
- Add `httpx.get("https://example.org")` to an Ask AI try: every Ask AI journey fails, naming
  `example.org`.
- Put the word "job" in a page heading: the scan fails, naming the page and the sentence.
- Rename a field in an endpoint's response model: the schema check fails before any journey.
- Make an endpoint raise on an empty field: `tests/fuzz` fails with a `curl` line that repeats it.

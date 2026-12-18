# VideoAnnotator's tests

How to run each layer of the suite, where a new test goes, and which checks must pass before a
merge. Why each check exists is in [the testing overview](../docs/testing/testing_overview.md).

Run everything from the repository root, in the dev container or after `uv sync --dev --all-extras`.
For the viewer's layers, also run `cd viewer && bun install` once.

## The layers

| Layer | Command | Time | Must pass before a merge |
|---|---|---|---|
| Server: unit, API, integration | `uv run pytest -m "not real_models and not performance"` | ~5 min | yes (CI/CD, coverage ≥ 80%) |
| One area while you work | `uv run pytest tests/api/test_ask_api.py` | seconds | |
| Viewer unit tests | `cd viewer && bun run test:run` | ~1 min | yes |
| Viewer lint and types | `cd viewer && bun run lint && bun run typecheck` | ~30 s | yes |
| Viewer types match the server | `bash scripts/gen_viewer_api_types.sh && git diff --exit-code viewer/src/api/schema.d.ts` | ~15 s | yes |
| Journeys (the viewer in a browser) | `cd viewer && bunx playwright install chromium && bun run e2e` | ~2 min | yes |
| Release checks (CLI parity, the e2e server) | `uv run pytest tests/release tests/integration/test_e2e_server.py tests/unit/test_e2e_egress.py` | < 1 min | yes |
| API fuzzing | `uv run pytest -m fuzz tests/fuzz` | ~3 min | yes |
| Launcher scripts | `bats tests/launcher/*.bats` (bats isn't in the dev container) | ~1 min | yes, on PRs into `master` |
| Mutation report | `uv run python tests/mutation/report.py --group provenance` | 10 min or more per group | no; Mondays in CI |
| Real models | `uv run pytest -m real_models` | minutes, downloads models | no; run before a release |

`pre-commit run --all-files` runs ruff, ruff format, mypy and the file checks. Every commit runs it.

Set `VA_FUZZ_EXAMPLES` to change how many requests the fuzzer tries per operation. The default is
150. Use 20 for a quick look.

## Where a test goes

| Folder | What it tests |
|---|---|
| `tests/unit/` | One module alone. Most new tests belong here. |
| `tests/api/` | The HTTP routes, through FastAPI's `TestClient`. |
| `tests/integration/` | Several parts together: a run from submission to results, storage on a real SQLite file. |
| `tests/pipelines/` | A pipeline's own logic, with its model faked. |
| `tests/contract/` | Promises to outside readers: output formats, what the viewer reads, error messages. |
| `tests/release/` | Every viewer action has a CLI command (`cli_parity.yaml`). |
| `tests/fuzz/` | Every operation in the API's schema, with generated requests. No 5xx allowed. |
| `tests/e2e/` | The server the journeys run against: fake models, no network (`serve.py`). |
| `tests/fixtures/` | Shared fakes: synthetic videos, a fake OpenAI-compatible model server. |
| `tests/launcher/` | The install and launch scripts (bats, and Pester for Windows). |
| `tests/manual/` | Checklists for what still needs a person. |
| `viewer/src/test/` | The viewer's components and pages (Vitest). |
| `viewer/e2e/` | The journeys (Playwright): a researcher's path through the viewer. |

## Rules every test follows

- **Never the real database.** `tests/conftest.py` points the server at a temporary database before
  anything imports it. Don't set `DATABASE_URL` or `VIDEOANNOTATOR_DB_PATH` yourself.
- **No network.** A model server is a fake: `tests/fixtures/fake_openai_server.py` (patch
  `openai_client.DEFAULT_TRANSPORT`) or `tests/e2e/fake_ollama.py`. The journeys and the fuzzer
  fail on any request that leaves the machine.
- **Fake at our boundary, not inside it.** Replace the model's client or the HTTP transport, and
  let our code around it run.
- **Check the value.** `assert result == 4.0`, not `assert isinstance(result, float)`. The weekly
  mutation report finds checks that would pass whatever the code did.
- **Real models are marked.** A test that downloads or runs a real model gets
  `@pytest.mark.real_models`. CI never runs these.

## When something fails

- A journey: the screenshot, trace and server log are in `viewer/test-results/`.
  `cd viewer && bunx playwright show-report` opens them.
- One journey by hand, watching it:

  ```bash
  uv run python tests/e2e/serve.py --port 18999 --data /tmp/e2e    # terminal 1
  cd viewer && E2E_URL=http://127.0.0.1:18999 bunx playwright test e2e/ask.spec.ts --headed
  ```

- The fuzzer: the failure prints a `curl` line that repeats the request.
- Viewer types out of date: run `bash scripts/gen_viewer_api_types.sh` and commit
  `viewer/src/api/schema.d.ts`.

## Mutation testing

mutmut changes the code one small step at a time and runs the tests. A change the tests don't
notice is a "survivor". The report runs one group (`provenance`, `exporters` or `jobpath`) and
lists its survivors:

```bash
uv run python tests/mutation/report.py --group provenance   # 10 min or more
uv run python tests/mutation/report.py --group provenance --no-run   # the last run again
uv run mutmut show <mutant>                                  # one change in full
```

For each survivor, add a test that would notice the change. If no researcher could tell the
difference (`"UTF-8"` for `"utf-8"`, JSON indentation), record it in
`tests/mutation/harmless.toml` with the reason. The files and tests mutmut uses are in
`[tool.mutmut]` in `pyproject.toml`. Its working copy goes in `mutants/`, which git ignores.

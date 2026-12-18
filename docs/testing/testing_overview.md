# Testing overview

What VideoAnnotator's tests check, which checks run when, and why. How to run each layer and where
to put a new test is in [`tests/README.md`](../../tests/README.md).

## What each layer is for

A researcher meets VideoAnnotator through the viewer, the CLI and the files a run writes. Each
layer guards one of the ways those can break.

| Layer | Guards against | How |
|---|---|---|
| Server tests (`tests/unit`, `api`, `integration`, `pipelines`, `contract`) | A module, route or output format that stops doing what it says | pytest; models and model servers are faked |
| Viewer unit tests (`viewer/src/test`) | A component that shows the wrong thing, or a word the viewer must not use (job, batch, dataset, preset) | Vitest |
| Viewer types match the server | The viewer reading a field the server renamed or dropped | The viewer's API types are generated from the server's OpenAPI schema; CI regenerates them and fails on any difference |
| Journeys (`viewer/e2e`) | A researcher's path through the viewer breaking: add a video, ask the AI, run and stop, review, export, run again | Playwright against a real server with fake models (`tests/e2e/serve.py`); any request leaving the machine fails the journey |
| CLI parity (`tests/release`) | A viewer action with no CLI command | Every action in `cli_parity.yaml` names a command that exists and prints JSON, or a reviewed reason it has none; every route the viewer calls belongs to an action |
| API fuzzing (`tests/fuzz`) | A request the schema allows that makes the server fail (5xx) | Schemathesis generates requests for every operation |
| Mutation report | Tests that would still pass if the code were wrong | mutmut on the provenance code, the exporters and the job path |
| Real models (`-m real_models`) | A model or library update that changes what a pipeline outputs | The demo clip's outputs compared with a stored baseline |

## When each check runs

| Workflow | Runs on | Checks |
|---|---|---|
| Release gate (`.github/workflows/journeys.yml`) | every push to `1.7-dev`, every PR into `master` or `1.7-dev` | journeys, CLI parity, the e2e server, viewer types and type check, API fuzzing |
| CI/CD (`.github/workflows/ci-cd.yml`) | every push to and PR into `master`; Mondays; by hand | lint, format, mypy, the server tests with coverage on Linux, macOS and Windows with Python 3.12 and 3.13, the viewer, the launcher scripts |
| Mutation report (`.github/workflows/mutation.yml`) | Mondays; by hand | each group's survivors, in the job summary and as an artifact; never fails |
| pre-commit | every commit | ruff, ruff format, mypy, file checks |
| By hand, before a release | | real models (`pytest tests/integration/test_output_baseline.py`) |

CI/CD doesn't run on `1.7-dev` pushes. To run it there, use "Run workflow" on its page in GitHub
Actions, or `gh workflow run ci-cd.yml --ref 1.7-dev`.

## Coverage

CI/CD fails below **80%** line and branch coverage (`--cov-fail-under` in `ci-cd.yml`). That was
the measured figure on 2026-12-17. The floor may only go up: when coverage rises, raise it.

A coverage figure shows which lines ran, not whether anything checked what they did. The gaps that
matter, and the order to close them, are in
[the test audit](../development/test_audit_v1.7.0.md) ("Measured again"). That order is the job
path, then `cli.py`, then the pipelines through fake models.

## What a good test here looks like

- It checks a value someone relies on: a delay of 4.0 s, a 404 for an unknown video, a label in
  the results file. A check that something "is a bool" or "is not None" passes whatever the code
  does.
- It fakes only what we don't own: the model, the model server's HTTP transport, the clock. Our
  own code runs as it would for a researcher.
- It runs without a network, a GPU or a model download, unless it is marked `real_models`.
- It uses a temporary database and temporary folders. `tests/conftest.py` sets both before the
  server is imported.
- Its name says what should happen: `test_a_catastrophic_failure_stops_the_job`.

## History

The design behind this is spec 032 (`specs/032-test-strategy/`). The audit that started it, with
its per-file inventory, is in `docs/development/test_audit_v1.7.0.md`. Older testing documents
are in [the archive](../archive/testing/).

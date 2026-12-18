# Contract: the weekly mutation report

Workflow `.github/workflows/mutation.yml`, Mondays and on demand, never on pull requests and
never failing the workflow.

| Group | Paths mutated | Tests run |
|---|---|---|
| provenance | `src/videoannotator/provenance.py` | `tests/unit/test_provenance.py` and tests that stamp provenance |
| exporters | `src/videoannotator/exporters/` | `tests/unit/exporters/`, `tests/api/test_export*` |
| job path | `api/background_tasks.py`, `worker/job_processor.py`, `storage/sqlite_backend.py`, `batch/batch_orchestrator.py` | `tests/unit/batch/`, `tests/unit/worker/`, `tests/integration/test_background_processing.py` |

Output: the job's step summary and an artifact `mutation-<group>.md`: per module, mutants,
killed, survived, share killed; then each survivor not in `tests/mutation/harmless.toml`, with
file, line, the line's text and the mutation.

`harmless.toml` entries: `file`, `line_sha` (sha1 of the stripped line), `mutation`, `reason`
(required). An entry stops applying when no line in the file has that text.

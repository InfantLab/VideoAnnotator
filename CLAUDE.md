# VideoAnnotator Development Guidelines

Auto-generated from feature plans by `.specify/scripts/bash/update-agent-context.sh`. Last updated: 2026-08-26

## Active Technologies
- Python 3.12 and 3.13 (`requires-python = ">=3.12,<3.14"`; `.python-version` = 3.13, the dev/Docker default), FastAPI, SQLAlchemy, Pydantic, Typer/Click (core — stays required with no extras installed)
- Per-pipeline extras (torch, ultralytics, pyannote.audio, transformers, deepface, open-clip-torch, openai-whisper, etc.) — being moved from required dependencies to `[project.optional-dependencies]` groups (`face`, `face-laion`, `face-openface3`, `audio`, `audio-laion`, `scene`, `person`, `all`) as of 004-extras-based-install
- SQLite/SQLAlchemy for job/pipeline state; local filesystem model cache (HF/torch cache dirs)
- New `extras_install_jobs` table (005-pipeline-extras-install) tracks admin-triggered, in-app
  installs of a named extras group (`pending`/`running`/`completed`/`failed`); no new dependency —
  reuses FastAPI/SQLAlchemy already listed above
- 029-videos-and-projects adds, additively: `saved_datasets.current_settings`, manifest entries'
  optional `path`, `saved_pipeline_presets.export_choices`/`.source`, and a `user_preferences`
  table (last-used run settings per user); no new dependency
- 033-model-connectors adds, additively: an `openai_compatible` VLM backend on httpx (no new
  dependency), `model_servers` and `server_settings` tables, keys in `model_server_keys.json`
  beside the database (or a named env var), `endpoint_confirmations.before_switch`, and
  `answer_shape`/`backend` columns on `ask_entries` (and `answer_shape` on `prompts`)
- 032-test-strategy adds dev-only test tools: Playwright journeys against a real server with fake
  models (`tests/e2e/serve.py`, `viewer/e2e/`), Schemathesis (API fuzzing, `tests/fuzz/`) and
  mutmut (weekly mutation report, `tests/mutation/`); no runtime dependency

## Project Structure
```
src/videoannotator/
├── api/            # FastAPI app, job submission/status endpoints
├── batch/          # batch_orchestrator — CLI batch job execution path
├── cli.py          # videoannotator CLI entry point
├── pipelines/      # face_analysis/, audio_processing/, scene_detection/, person_tracking/
├── registry/       # pipeline_registry.py, pipeline_loader.py, metadata/*.yaml
├── storage/        # job/annotation storage backends
└── exporters/      # COCO/RTTM/WebVTT/native-format writers
viewer/             # Video Annotation Viewer (React/Vite, Bun); built into src/videoannotator/viewer_static/
                    # viewer conventions, where things go, pitfalls: AGENTS.md §23
                    # how it should look and behave (P1–P9, decisions): docs/development/viewer_design.md
tests/
├── unit/ integration/ pipelines/ api/ contract/
specs/<NNN>-<slug>/  # spec-kit feature specs (spec.md, plan.md, tasks.md, ...)
docs/development/roadmap_v1.{5,6,7,8}.0.md, roadmap_v1.8_to_v2.0.md  # release roadmap (v1.6.0 = quiet consolidation, v1.7.0 = public release with the new viewer, v1.8.0 = plugins)
```

## Commands
```bash
pytest tests/                 # full suite
pytest tests/integration/test_output_baseline.py  # demo-clip outputs vs baseline (real models, ~1 min)
ruff check .                  # lint (see pyproject.toml [tool.ruff])
mypy src/videoannotator        # type check
pre-commit run --all-files    # full pre-commit gate (used on every commit)
videoannotator pipelines list # CLI: list available pipelines
videoannotator job submit <video> --pipelines <name>
bash scripts/dev.sh           # API (auto-reload) + viewer dev server (hot reload) at http://127.0.0.1:19011
bash scripts/build_viewer.sh  # rebuild viewer/ into viewer_static/ (commit the result; CI checks it)
cd viewer && bun run e2e      # journeys: the viewer in Chromium against tests/e2e/serve.py (fake models)
pytest -m fuzz tests/fuzz     # API fuzzing; every test layer and its command: tests/README.md
cd viewer && bun run lint && bun run test:run  # viewer lint + unit tests
```

## Code Style
Python 3.12+ syntax (ruff/mypy target 3.12, the oldest supported), ruff-enforced (line-length 88, see `[tool.ruff]` in `pyproject.toml` for the
per-file-ignore exceptions). Follow standard conventions; no comments explaining *what* code does,
only non-obvious *why*.

## Constitution
`.specify/memory/constitution.md` (v1.0.0) is binding — five core principles (Local-First
Execution, Stable Pipeline Contract, Provenance & Reproducibility, Modular by Construction,
Backward Compatibility by Default). `/speckit-plan`'s Constitution Check gate evaluates every plan
against it.

## Current Plan
v1.7.3, a launcher fix with the app unchanged, released 2026-12-31 (PR #19 → `de8a560`, tag `v1.7.3`,
Zenodo 10.5281/zenodo.25844075, image
`ghcr.io/infantlab/videoannotator:1.7.3`). v1.7.2, fixes from filming the tutorial, released 2026-12-31 (PR #18 → `357cfa6`, tag `v1.7.2`,
Zenodo 10.5281/zenodo.25841208, image `ghcr.io/infantlab/videoannotator:1.7.2`). v1.7.1, security and
review fixes, released 2026-12-30 (PRs #15 and #17 → `3e12302`, tag `v1.7.1`,
Zenodo 10.5281/zenodo.25792752, image `ghcr.io/infantlab/videoannotator:1.7.1`). v1.7.0, the public
release, released 2026-12-18 (PR #14 → `58f88e5`, tag `v1.7.0`, Zenodo
10.5281/zenodo.25384839, image `ghcr.io/infantlab/videoannotator:1.7.0`). **PyPI refused the name
`videoannotator`** ("too similar" to the unrelated `video-annotator`); until that is settled,
install from GitHub (`pip install "videoannotator[all] @ git+https://github.com/InfantLab/VideoAnnotator@v1.7.3"`),
and docs that say `pip install videoannotator[...]` are wrong. Work continues on `1.7-dev`
(`docs/development/roadmap_v1.7.0.md`): announce; the screencast; the pilot (3–5 outside labs,
after the release); first-time-user checks (027 SC-001/SC-005, 029 SC-001); llama.cpp, a hosted
key and vLLM against real servers (033 T055); react-router 7 (a Trivy alert). Movement metrics
go in a v1.7.x point release. Spec 010's rest (label distribution, ELAN agreement) is deferred to
v1.8.0. Spec 032 (tests) built 2026-12-11 to 2026-12-18 (`specs/032-test-strategy/checks.md`):
the release gate (`journeys.yml`) runs on every push to `1.7-dev`; CI/CD's coverage floor is 80%
and may only go up; the weekly mutation report is `mutation.yml`.
## Recent Changes
- 033-model-connectors: `backend: openai_compatible` (`pipelines/vlm_annotation/clients.py`,
  `openai_client.py`); answer shapes (`answer_shape.py`; `fields`/`fit`/`fit_problem`, wide CSV);
  `sampling_mode: clip`; model servers (`model_servers.py`, `/api/v1/model-servers`, keys in
  `model_server_keys.json`); remote switch (`endpoint_policy.py`, off by default); CLI
  `videoannotator model-servers`. Tests fake servers through `tests/fixtures/fake_openai_server.py`
  (patch `openai_client.DEFAULT_TRANSPORT`).
- 029-videos-and-projects: a video is a group of paths (`video_index.py`: same path, inode, rerun
  of a stored upload, or a content hash through an upload); project membership from saved
  datasets (`projects.py`, manifest entries may carry `path`); remembered settings
  (`run_settings.py`, `user_preferences`); new routes in `api/v1/video_list.py` and
  `/videos/export/*`; without sign-in, projects and workflows belong to a local anonymous user
  (`api/owner.py`).
- 012-python-313-support: `requires-python` widens to `>=3.12,<3.14`; CI tests both;
  `.python-version` makes 3.13 the dev/Docker default; ruff/mypy targets stay at 3.12 (oldest
  supported).
- Post-005 follow-up: added `GET /api/v1/auth/me` (any authenticated caller can check its own
  `is_admin` — closes the gap where a 403 from an admin-only endpoint was undiagnosable from the
  frontend) and made `generate-token` grant admin by default to a brand-new user while the
  deployment is still single-user (0-1 existing users), with an explicit `--admin`/`--no-admin`
  override. Root cause: `generate-token` had no admin concept at all, so re-issuing a viewer key
  under a slightly different email silently produced a non-admin identity with no way to tell.
- 005-pipeline-extras-install: self-service, admin-only install of an extras group triggered via the
  API (`POST /api/v1/pipelines/extras/{extra}/install`), tracked as a background job, plus a
  `restart_required` signal — the write-side counterpart to 004's read-only `available`/
  `install_hint` fields. Backend-only; viewer UI is a separate spec in `video-annotation-viewer`.
- 004-extras-based-install: extras-based modular install + metadata-driven registry loading
  (removes `LEGACY_MAPPINGS`, adds `requires_extras` to `PipelineMetadata`), scoped to leave room
  for the Ollama backend (shipped in v1.5.0) and v1.8+'s remote/HPC dispatch without another schema migration.

<!-- MANUAL ADDITIONS START -->
<!-- MANUAL ADDITIONS END -->

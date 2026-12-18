# Contributing a pipeline

For developers who want to add a model or measure to VideoAnnotator. In v1.7, a new pipeline
goes into the core package by pull request. Installable plugins come in v1.8.0
([roadmap](roadmap_v1.8.0.md)).

You start from a working template: [`examples/pipeline_template/`](../../examples/pipeline_template/).
It measures how bright each sampled frame is, and it already does everything a pipeline must do.
The second half of this page walks through a real pipeline, Ask AI (`vlm_annotation`), for the
parts the template is too small to show.

## Before you start

Open an issue saying what the pipeline measures, which model it uses, and that model's licence.
We'll agree the name, the output format and the extras group before you write much code.

Every pipeline follows the [constitution](../../.specify/memory/constitution.md):

- **Local first.** It runs on the user's computer. Downloading weights on first use is the only
  network traffic allowed. If a library sends usage statistics, switch them off for our process
  (see `src/videoannotator/__init__.py`). Sending frames to a remote service needs the user's
  explicit choice, as Ask AI does ([data protection](../usage/data_protection.md)).
- **A stable contract.** Once released, the output file's name and fields only grow. Nothing is
  renamed or removed.
- **Provenance.** Each run records the exact model weights and settings it used.
- **Modular.** The pipeline's dependencies go in their own extras group, so a core install stays
  small.
- **Honest about quality.** The metadata quotes published benchmarks as published, says when
  there are none, and has a model card listing known failures.

**Licences.** VideoAnnotator is MIT. A model may have its own licence (AGPL-3.0, non-commercial,
gated). That's acceptable if the model card says so plainly. A model whose licence forbids
research use, or whose weights can't be downloaded by the user themselves, isn't.

## What a pipeline is

Four pieces, plus a reader:

| Piece | Where | Template |
|---|---|---|
| A class that subclasses `BasePipeline` | `src/videoannotator/pipelines/<name>/` | `frame_brightness.py` |
| Its metadata | `src/videoannotator/registry/metadata/<name>.yaml` | `frame_brightness.yaml` |
| An extras group with its dependencies | `pyproject.toml`, `[project.optional-dependencies]` | uses `scene` |
| Tests | `tests/pipelines/`, `tests/unit/` | `tests/unit/test_pipeline_template.py` |
| A reader for the results table | `src/videoannotator/exporters/readers.py` | (step 6) |

What a run does with them (`src/videoannotator/batch/job_execution.py`):

1. Builds the class with the user's settings: `Pipeline(config)`.
2. Calls `initialize()`, which loads models, then records provenance.
3. Calls `process(video_path, start_time=0, end_time=None, pps=..., output_dir=...)`. The
   pipeline writes `<video stem>_<outputs[].file>` into `output_dir` and returns its annotations
   as a list.
4. Calls `cleanup()`, which frees models and GPU memory.
5. Stamps the provenance record into each output file: a `provenance` key in a JSON object, a
   NOTE in WebVTT, a companion file for any other format.

The registry finds the class from `module_path` in the metadata. Nothing else lists pipelines.

## Step by step

### 1. Copy the template

```bash
mkdir src/videoannotator/pipelines/my_pipeline
cp examples/pipeline_template/frame_brightness.py src/videoannotator/pipelines/my_pipeline/my_pipeline.py
cp examples/pipeline_template/frame_brightness.yaml src/videoannotator/registry/metadata/my_pipeline.yaml
echo 'from .my_pipeline import MyPipeline

__all__ = ["MyPipeline"]' > src/videoannotator/pipelines/my_pipeline/__init__.py
```

Rename the class, `OUTPUT_FILE`, and the metadata's `name`, `module_path` and `outputs[].file`.
`videoannotator pipelines list` should now show your pipeline, and
`videoannotator pipelines describe my_pipeline` its guide.

### 2. Name it and describe it

The metadata is what researchers see: on the Pipelines page, in New run, from
`pipelines describe`, and in the generated [pipeline guide](../pipelines_spec.md).

- `name`: the stable slug, in lowercase. It appears in configs, file names and the results table,
  and never changes after release.
- `display_name`: the model or method, as a researcher would cite it ("YOLO26 pose", "OpenFace
  3").
- `title`: what it tells you, in the field's words ("People: where they are and how they move").
- `summary`: one or two sentences about what it finds, not how.
- `homepage`, `benchmarks`, `quality_note`: published figures, quoted with their source. If none
  is published, write `benchmarks: []` and say why in `quality_note`. Say what the figures don't
  cover, such as infants or home video.
- `citations`: BibTeX for the method and the software. The methods paragraph cites these.
- `model_card`: `model`, `trained_on`, `licence`, `known_failures`. Write it for a researcher and
  an ethics board, from the model's own pages and from what you saw on real data.

### 3. Settings

Each entry of `config_schema` is a setting the code reads, with its default. The rules, enforced
by `tests/unit/registry/test_pipeline_guide.py`:

- Each setting has a `group` and a `label`. `behavioural` settings change *what* is measured
  (at most five, shown first). `technical` ones change *how* it runs.
- Behavioural settings give a `unit`, and `min`/`max` where they apply.
- Every setting is read somewhere in the pipeline's package, and no setting is left unused.
- A setting that applies only with another setting says so: `applies_when: {sampling_mode: [clip]}`.
- The class's defaults equal the metadata's.

The viewer builds New run's settings from this schema, and job submission checks configs against
it. You write no form code.

### 4. Models, weights and provenance

- Load models in `initialize()`, not `__init__`: the registry builds pipelines just to describe
  them.
- For each model loaded, append a `ModelRef` (`videoannotator.provenance`) to
  `self._model_refs`, with the exact revision: a Hugging Face commit, a file's sha256, or an
  Ollama digest. Without one, the methods paragraph says "model version not recorded".
- List the downloads under `weights:` in the metadata (`id`, `approx_mb`, `cache`), so the
  viewer can say how much a first run downloads.
- Keep weights in the models folder: `videoannotator.models_dir` points Hugging Face, torch and
  the other caches there.
- A token, a licence to accept, or a service to run goes under `requires_setup:`. See
  `speaker_diarization.yaml` (a Hugging Face token) and `vlm_annotation.yaml` (a model server).

### 5. Dependencies

Add an extras group to `pyproject.toml`, and list it in `requires_extras`. Then run `uv lock`.
Until the group is installed, the pipeline is listed as unavailable, with an install button for
administrators. Import heavy libraries inside methods, or in a `try` at module level, so the
module imports without them.

Pin narrowly where a library has broken us before: see the comments in `pyproject.toml`. If the
library needs a particular torch build, ask in the issue. torch is shared by most groups.

### 6. Output

Use a standard format when the result fits one. The results table and the viewer can then
already read it:

| Result | Format | Example |
|---|---|---|
| Things in frames (boxes, points, labels) | COCO JSON | `person_tracking`, `vlm_annotation` |
| Who spoke when | RTTM | `speaker_diarization` |
| Text with times | WebVTT | `speech_recognition` |
| Anything else | A JSON object with `metadata` and `annotations` | the template |

Write times in seconds from the start of the video, with the frame number where there is one.
Return the same annotations from `process()`.

**The results table.** It reads result files by their suffix. Add a `FileKind` and a reader to
`src/videoannotator/exporters/readers.py`: the reader turns your file into `Event`s, each with one
or more `Measure`s (a `measure` name, and a `label`, `value` or `confidence`). See `read_scene`
for a short one. Name measures in lowercase and document them in
[exporting_results.md](../usage/exporting_results.md#measures-by-pipeline). Add your pipeline's
sentence to `PHRASES` in `src/videoannotator/exporters/methods.py`.

**The viewer.** Rows with a new measure appear on the Video page in a lane of their own,
automatically: a numeric lane if they have values, otherwise labels. For a better lane (a name,
an icon, a row per person, boxes on the video), add a kind to `viewer/src/lib/laneKinds.ts` and
`viewer/src/lib/resultKinds.ts`. Say in the pull request if you'd like us to do the viewer part.

### 7. Tests

- Copy the template's test. It loads the metadata through the real registry, checks the
  defaults match, and runs the pipeline on a video made in the test.
- Mock at our boundary, meaning what the pipeline sends a model and what it does with the
  answer, not a library's internals. Then a library update changes the mock, not the test's
  meaning.
- Tests that load real models carry `@pytest.mark.real_models`, which keeps them out of the
  default run.
- Your metadata is checked automatically by `tests/unit/registry/test_pipeline_guide.py`.

Run what you changed, then the gate:

```bash
pytest tests/unit/registry tests/unit/test_pipeline_template.py tests/pipelines/test_my_pipeline.py
ruff check . && ruff format . && mypy src/videoannotator
python scripts/generate_pipeline_specs.py   # regenerates docs/pipelines_spec.md; commit it
pre-commit run --all-files
```

### 8. The pull request

- [ ] The issue it closes, and the model's licence
- [ ] `videoannotator pipelines describe my_pipeline` reads well to a researcher
- [ ] A run on the demo clip (`viewer/demo-assets/`) in the viewer: the lane appears, and the
      results table and methods paragraph include it
- [ ] The model card's known failures, from what you saw on real data
- [ ] Nothing sent over the network except weight downloads
- [ ] `docs/pipelines_spec.md` regenerated

## Worked example: Ask AI (`vlm_annotation`)

Ask AI is the most complete pipeline. It samples frames, sends them to a vision model on a model
server, and records each answer. Here's where each piece above lives in it.

**Metadata** ([`vlm_annotation.yaml`](../../src/videoannotator/registry/metadata/vlm_annotation.yaml))
- `display_name: Ask AI`, `title: "Ask AI: your question about each moment"`.
- The behavioural settings are the question (`prompt`), the answer shape, and sampling
  (`frame_interval_sec`, `start_sec`, `end_sec`). The server, model and backend are technical.
- `clip_length_sec` and `clip_fps` use `applies_when: {sampling_mode: [clip]}`, so New run shows
  them only for clip sampling.
- `requires_setup` names a service (a model server), with a link to install Ollama.
- `quality_note` says no figure applies, because quality depends on the model and the question.
  The model card says the same and lists how answers go wrong.

**The class** ([`vlm_pipeline.py`](../../src/videoannotator/pipelines/vlm_annotation/vlm_pipeline.py))
- `check_config()` refuses a config that holds an API key, at job submission and again in
  `initialize()`. Keys never go into settings, results or provenance.
- `initialize()` checks the model server is allowed (`_require_sendable`: remote servers are off
  unless an administrator switches them on), then appends a `ModelRef` with the model's digest,
  or `revision_kind: unknown` and a reason when the server gives none.
- `process()` plans the sample points (`sampling.py`), reads frames (`frames.py`), asks the model
  through a client (`clients.py`: Ollama or OpenAI-compatible), and writes COCO
  (`<stem>_vlm_annotation.json`) as answers arrive, so a stopped run keeps what it has.
- Optional hooks the job calls when they exist:
  - `set_stop_check(check)`: stop between samples when the user presses Stop.
  - `provenance_vlm()`: the prompt, the sampling and where the model ran.
  - `run_summary()`: counts at the end.
  A pipeline that can't stop part-way doesn't need them.
- `FrameFailures` (in `base_pipeline.py`) lets one unreadable frame be skipped, but fails the run
  if every frame fails.

**Results out**
- `read_vlm` in `exporters/readers.py` turns each answer into the measures `vlm_label`,
  `vlm_reasoning`, `vlm.<field>` and `vlm_fit`.
- `PHRASES["vlm_annotation"]` and the citations make the methods sentence. The Ollama citation is
  left out when another backend ran.
- In the viewer, `laneKinds.ts` gives it the "Ask AI" lane. Ask AI's own window
  (`viewer/src/pages/AskAI.tsx`) is beyond what a pipeline needs.

**Tests**: `tests/unit/pipelines/test_vlm_*.py` (sampling, clips, answer shapes, backends,
answers as they come) and `tests/pipelines/test_vlm_provenance.py`. A fake model server (`tests/fixtures/fake_openai_server.py`) stands in for a real
one, so the tests run anywhere with no model.

More on its design: [`vlm_annotation_pipeline.md`](vlm_annotation_pipeline.md).

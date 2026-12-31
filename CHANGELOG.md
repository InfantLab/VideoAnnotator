# Changelog

All notable changes to VideoAnnotator will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.7.3] - 2026-12-31

Nothing in the app itself has changed since 1.7.2.

### Fixed

- **The launcher runs its own version and updates itself.** Every released launcher took itself for
  a development copy: it said "development launcher" when starting, ran whatever image was newest,
  and `videoannotator-start update` updated the app but never the launcher. Its download of a newer
  launcher didn't work either. **If you installed the launcher before 1.7.3, run the one-line
  installer once more**; your folders, results, models and settings are kept, and from then on
  `update` does it all.

## [1.7.2] - 2026-12-31

### Changed

- **The emotion timeline can be read at a glance.** Each person has a row, and each emotion is a
  labelled block in its own colour, with a legend; the label on the video uses the same colour.
  A row is empty where that person's face wasn't analysed.
- **Ask AI keeps the video and its answers together.** The answer sits beside the video and follows
  it, with the timeline and the table straight below, instead of under the settings. The table has
  a column per field. Only answers that repeat are counted and coloured, not short-text
  descriptions, and the thumbnail is gone where it only repeated the player's picture.
- **An Ask AI answer that doesn't fit its fields shows what the model said first**, then why it
  didn't fit. When the model gives several parts for one field, it says to make a field for each.

### Fixed

- **A finished install is recorded even when the database is busy.** Its record could stay
  "running", then read "failed" after a restart, and the pipelines weren't put back after an update.
  Pipelines whose record 1.7.1 lost this way are put back when you update.
- **A run where only a pipeline failed says so.** It counted as plain "done", with a green tick.
  Runs now shows how many videos had a pipeline that failed, with a way to what failed and to
  running just that pipeline again.
- **Opening results from your computer names any file it leaves out**, instead of "1 warnings
  occurred". The people summary in a results folder no longer sets it off.
- **PyAV is 19.0.2**, not 19.0.1, which its makers withdrew for a memory bug when reading some
  sound. VideoAnnotator reads sound another way, so its results aren't affected.
- **Ask AI's examples fill in the fields**, not only the question. The previous question's fields
  used to stay, and the new answers were checked against them.
- **Speaker turns work straight after installing them from the viewer.** They failed on every video
  with "pyannote.core required for RTTM export" until the server was restarted.
- **DeepFace's emotion labels show on the video again.** With Emotion switched on they were never
  drawn, though the results, the Data tab and the timeline had them.
- **Starting a run on a large folder is faster**, most of all on Windows. The run's `run.json` is
  written once for the whole run, not once for every video. If it can't be written (a full disk,
  say), the run is refused with the reason, instead of being created with no videos.

## [1.7.1] - 2026-12-30

Fixes to v1.7.0, four of them to do with security. Labs that share one server between several
people should update.

### Security

- **A model server's saved key goes only to that server's own address.** Checking a model server
  (`POST /api/v1/model-servers/check`) with a listed server's `id` and a different `base_url` sent
  the listed server's key to that other address, so anyone who could sign in could have it sent
  to a server of their choosing. The key is now looked up by the address being checked. `id` is
  still accepted and no longer affects which key is used.
- **Only an administrator can have a model server's key come from an environment variable.** Anyone
  who could use the server could name any variable in its environment, such as `HF_TOKEN`, and
  have its value sent to an address of their choosing. Without sign-in, use
  `videoannotator model-servers add … --key-env` on the server's computer. Servers already set up
  this way keep working: check in Settings → Model servers that you recognise each one.
- **A model server can be changed or removed only by whoever added it or an administrator.** Anyone
  signed in could replace its key or remove it. Anyone signed in can still add a local one.
- **A key from an environment variable is kept out of the logs after a restart too**, not only
  until the server that added it stopped.

### Fixed

- **A model server refusing its key no longer looks like VideoAnnotator refusing yours.** The API
  answers 502 `KEY_REFUSED` instead of 401, which the viewer took to mean you had to sign in again.
- **A key saved for an Ollama server is sent to it**, for Ollama behind a proxy that asks for one.
  It was stored, shown as set, and never used.
- **One malformed reply from an OpenAI-compatible server no longer ends the run**: it counts as one
  failed sample, or as an answer if only its token counts were odd.
- **Checking a server that lists its models but refuses the key for one** says so, instead of
  failing with an internal error.
- **"Answer: TOUCH" is the label TOUCH again**, as is a one-word answer after "Classification:",
  "Label:" or "Final answer:". Since 1.7.0 only a bare one-word first line became the label, so that
  "No people are visible" isn't read as NO; that hasn't changed. Runs made with 1.7.0 whose
  model answers this way kept the whole reply as text: run them again to get labels.
- **`OLLAMA_BASE_URL` without `http://`**, such as `localhost:11434`, works in the viewer again.
- **An endless loop on some sampling numbers.** An infinite or vanishingly small "sample every", or a
  "from" that isn't a number, kept Ask AI or a `vlm_annotation` run adding sample points until
  memory ran out. An infinite `clip_fps` did the same to a run that sends clips. Such numbers are
  now refused, and Ask AI names the field. The shortest "sample every" is 0.001 seconds, which is
  what times are rounded to; a run's "from" can't be below 0, and its `clip_fps` can't be above
  1,000. An infinite "seconds apart" is refused too.
- **The same loop in the viewer's own copy of the sampling code**, which draws the sample ticks.
- **On Windows without Docker, a shared folder's count left out the videos in its subfolders**, and
  its list left out any whose file has since gone. The check looked for `/` between folder names.
  The root of a drive or file system had the same problem on every platform.
- **The citation DOI is the one for all versions** (10.5281/zenodo.16961750), which leads to the
  newest release. The README, `CITATION.cff` and the viewer's footer gave the DOI of one release
  from 2025.
- **A note missing from 1.7.0: a remote `OLLAMA_BASE_URL` needs the remote-servers switch too.** If
  the default Ollama server is outside this computer and the local network (Tailscale's 100.x
  addresses count as outside), runs are refused until an administrator switches remote servers
  on in Settings → Model servers and the address is confirmed in Ask AI. This is deliberate:
  frames of participants shouldn't leave without someone deciding so.
- Questions go to GitHub Issues: the README linked to GitHub Discussions, which isn't switched on.

## [1.7.0] - 2026-12-18

The public release: the new viewer, organised around videos, with Ask AI and the Video page;
model servers; and the tests that gate a release.

### Added

- **Model servers** (spec 033): Ask AI and `vlm_annotation` can use an OpenAI-compatible server
  — llama.cpp's `llama-server`, vLLM, LM Studio, SGLang, Ollama's own `/v1` or a hosted API — as
  well as Ollama (`backend: openai_compatible`; no `backend` is Ollama, as before). Settings →
  Model servers lists, checks, adds and removes servers; Ask AI and New run choose one. Keys are
  typed in Settings (kept in `model_server_keys.json` beside the database, never shown again) or
  named as an environment variable; never in a run's settings, results, provenance, exports or
  logs. `/api/v1/model-servers`, `videoannotator model-servers list|add|check|remove`.
- **Answer shapes**: a question can name its answer's fields (one of a list, yes/no, a number,
  short text). The server is asked for that shape and every answer is checked against it; answers
  carry `fields`, `fit` and `fit_problem`, and one that doesn't fit is shown as such, never as a
  value. Ask AI suggests fields from the question, or by asking the model. The table gains
  `vlm.<field>`, `vlm_fit` and `vlm_fit_problem` measures (format unchanged); a new answers file
  has one column per field (`/ask/entries/{id}/export/wide`, `/jobs/{id}/export/wide`).
- **A short clip per sample** (`sampling_mode: clip`) for servers and models that take video
  (vLLM with Qwen-VL), offered only where a check with a synthetic clip says the model takes it.
- **A remote-servers switch**, off on a fresh install: an administrator switches it on in Settings
  (with a warning), `VIDEOANNOTATOR_REMOTE_MODEL_SERVERS=on|off` fixes it. Enforced for Ask AI,
  previews, job submission and the pipeline itself.
- `job submit --config` reads YAML as well as JSON.

### Changed

- **Faces are linked to people** (UAT #75): in a run with person tracking, each face (face
  analysis and OpenFace 3) is linked to the person track whose head points (nose, eyes, ears) fall
  inside it, and its rows in the table and ELAN share that person's `track`. Person tracking now
  runs first in a job so its tracks are there. Before, the link was on by default but never made:
  the face pipelines looked for a file name person tracking doesn't write, face analysis's frame
  lookup was a stub, and matching by box overlap couldn't link a face to its much larger body box.
  Faces with no person to link to keep an empty `track`, as before.
- **Person tracking no longer labels people "parent" or "infant" by default**. That guess from box
  height suits one kind of study and is often wrong (in a BabyJokes clip it called both people
  "parent"). `guess_roles_by_size: true` turns it back on; tracks are numbered either way.
- **The Docker image builds on Ubuntu 26.04 LTS** (was 24.04). Python stays 3.13 from uv; the
  system packages (ffmpeg, OpenCV's libraries) are unchanged.
- **Speech recognition gives the same transcript every run, with loops shortened** (UAT #66,
  #76). Whisper can write one word over and over on repetitive child-directed speech, laughter or
  noise (a 7 s clip of "om nom nom" came out as "nom" 223 times). A word or phrase (up to six
  words) repeated more than 8 times in a row now keeps 8, followed by `[…]`, and so do runs of
  identical lines; the segment is marked `repeats_shortened`. `shorten_repeats: 0` keeps the
  transcript as decoded. Decoding stays at one temperature: Whisper's temperature fallback
  (`temperature_fallback: true`, off by default) removes some loops but samples at random, so the
  same video gave a different transcript each run. The demo clip's transcript is unchanged.
  Comparison of Whisper sizes, Qwen3-ASR and Parakeet: `docs/development/speech_models_v1.7.0.md`.

- **A remote model server needs the switch** (spec 033): a remote address confirmed since this
  version needs remote servers switched on as well; addresses confirmed before it keep working
  without the switch. `GET /ask/endpoint` adds `sendable` and `before_switch`.
- `vlm_annotation` annotations from an OpenAI-compatible server have `load_time` and
  `tokens_per_sec` `null` where the server doesn't report them; the viewer reads either.

- **The viewer is organised around videos** (spec 029). The nav is **Home · Videos · Ask AI ·
  Pipelines**, with the runs going on, **Help** and **Settings**. Jobs, Job detail, Batch detail,
  Results, Datasets, New job and Getting started are gone; every old address redirects (`/jobs` and
  `/batches` to Videos, `/jobs/<id>` and `/view/<id>` to the Video page on that run,
  `/batches/<id>` to the run on Videos, `/jobs/new` to New run, `/getting-started` to Help). The
  viewer opens on Videos once the server has results, else on Home.
- **Words**: the viewer says video, folder, run, project, workflow and track; it no longer shows
  job, batch, dataset or preset anywhere (a test renders every page to check). The API, its docs
  and the CLI keep their words. Server errors are shown in the viewer's words.
- **New run** replaces New job: opened on what it runs on (a folder, a project, a selection, a
  video, a run to repeat), it has two parts, **What to find** and **Start**, and pressing **Start
  run on N videos** is the only confirmation. It says where its settings came from: the chosen
  workflow, the project's settings, your last run, or the defaults.
- **Saved datasets are projects** and **presets are workflows**, with everything saved before
  still there. Any signed-in user may now edit a saved dataset (name, videos, settings) through
  the API; deleting one is still for its owner or an administrator. On a server without sign-in,
  projects and workflows can now be saved (they belong to a local anonymous user).
- **One video, many copies**: an upload and the copies its reruns make are one video, so the Video
  page of an uploaded video now lists its reruns (and its notes follow it); `GET /videos/runs`
  returns the runs of every path of the video, with a new `paths` field.
- The standalone viewer (`/viewer`) opens files and demos on the Video page; the local results
  library and the old player are gone.

- The version is `1.7.0.dev0` on `1.7-dev` (viewer `1.7.0-dev.0`), so a development build no
  longer shows as v1.6.0.
- **The Video page**: play, time, a seek bar, event stepping and speed are under the video again,
  not in the header; the page has the footer (with the version) like every other page. A pipeline
  that finished but whose result files are gone from its results folder now has a track saying
  so, instead of disappearing.
- **Run again…** (run and job pages) opens the settings to check or change before it starts;
  running it again exactly as before is **Run again unchanged**.
- **New job, Choose videos**: a video under "A video you ran before" picks that video (with its
  pipelines and settings to change), not just its settings; presets are on their own row. On
  Upload, **Choose files** and **Choose a folder** are side by side, files first.
- Viewer theme: cards and panels have a quiet edge and buttons and inputs a stronger one, so
  controls no longer look like the boxes around them; a run's figures are filled tiles and its
  pipelines filled tags.
- **New job, Configure**: each pipeline is a section headed by its name, and each setting a row:
  its name and explanation on the left, a control sized to its value on the right (a number box
  with its unit, a switch, a dropdown); only prompts and JSON take the full width. The JSON editor
  ("All settings as JSON") matches the dark theme and no longer shows an example with pipeline
  names that don't exist.
- Dev container: the results folder (`/root/VideoAnnotator`) is on a volume, so a rebuild no
  longer deletes runs' results while the job database still lists them.
- Dev container: Chromium for Playwright is installed on create, so the viewer can be checked in a
  real browser (`bun run e2e`, or screenshots) without a manual step.

- Ask AI replaces the Workbench and Prompts pages and the wizard's prompt test panel, which
  becomes a link to Ask AI. `/workbench` and `/prompts` still open, in Ask AI.
- `POST /api/v1/vlm/preview` no longer holds up the server while the model answers, and accepts
  `burst_spacing_sec`.
- `GET /api/v1/vlm/models` says whether the model server is local or remote (`endpoint`).

### Added

- **Videos** (spec 029): every video the server knows, by **All videos**, **Not in a project**,
  **Projects** and **Folders**, with a column per pipeline (✓ ● ◌ ✕ –, the reason on hover);
  **Run…** and **Export** for what's shown or selected; filter by name; keys `/`, `Enter`,
  `Space`. A run is a filter of it, with progress, Cancel, Retry failed videos, Run again…,
  Delete run and, once finished, **N videos → results table** with ELAN and Methods.
- **Projects after the fact**: **Add to project** (or a new one) from any selection, across
  folders; a video can be in several; **Remove from project**, **Rename**, **Remove project**
  (videos and results stay); a project that is a selection of a folder offers the folder's new
  videos. A project remembers its settings: set by each run, editable without running, compared
  between runs with **What changed?**.
- **Workflows**: **Save as workflow** from a project or run (with the table format, ELAN and
  methods it offers), **Apply workflow** to a project (a copy), and **Pipelines → Workflows** to
  use, export, import, rename and delete them.
- The Video page's **Runs** tab: each run's status, place in the queue, pipelines and errors,
  settings, results folder, Download all files, Cancel, Delete, Run again…, Compare answers.
- The nav's **activity indicator** ("2 runs · 31/48") and a message when a run starts, finishes,
  fails or stops, each with its next step; messages for project and workflow actions too.
- **Help** (`/help`) and a line of help with a link into the docs on every page; tooltips for the
  vocabulary and for every setting (with its default); pages that need a server say so and offer
  files and demos. New how-to: [Videos and projects](docs/usage/videos_and_projects.md).
- API: `GET /videos` (videos per scope, with results and counts), `POST /videos/run` (one run on
  any readable videos), `GET /videos/run-settings`, `GET /videos/activity`,
  `POST /videos/export/{table,elan,methods}` (any videos, latest results or every run),
  `POST`/`DELETE /datasets/{id}/videos`; datasets gain `current_settings` and manifest entries
  `path`; presets gain `export_choices` and `source`; a `user_preferences` table keeps each user's
  last run settings. Every route that starts runs records the settings.

- **The Video page** (spec 028): one video, every run's results on labelled lanes that are also
  their controls (called **tracks** on screen, as in the old viewer), the results table beside it,
  and your own notes. `/video?path=…`; `/view/<job>`
  opens it on that run. The video streams from the server (no zip download, no folder question)
  and only the shown runs' files are fetched. Lanes are made from the results (one per kind
  present, a row per speaker, person or face track, the same colours as on the video), with zoom,
  pan, a visible-range bar, density when crowded, numeric charts with their scale, hover and
  click to seek, `[` / `]` through the selected lane, and the frame number in the readout. Click
  a lane's name to fold it, its eye to hide its overlay; **Layers** does all at once; choices are
  remembered. Each lane names its run; its menu shows another run or compares two, and **About**
  lists the settings that differ. The **Data** tab follows playback and links both ways with the
  timeline. **Notes**: `N` at a moment, `Shift+N` twice for a span, kept on the server with the
  video. Opened from a run, project or folder, ‹ › move through it. Standalone `/viewer` uses the
  same page. How-to: [The Video page](docs/usage/video_page.md).
- **`GET /api/v1/videos/runs`**: every run on a video with its files, and the projects holding it.
- **`/api/v1/videos/notes`**: researchers' notes on a video (list, add, change, delete).
- **Results table format version 2**: a last column, `author`, and a `note` measure (pipeline
  `notes`) for researchers' notes, once per video per export. Columns 1–19 are unchanged. The
  export summary gains `researcher_notes`, and says when notes couldn't be included (an export
  without the server's database). **ELAN**: a `Notes (researcher)` tier with its author as
  `ANNOTATOR` (one per author when several).

- **Ask AI** (spec 027): one window to ask a vision model about your video. Drop a video (stored
  once on the server), pick one in a shared folder, or reopen a recent one; write a question or
  start from an example; **Try on this frame** or **Try on 10 moments**, and see the answer, the
  model's reasoning and the frames it was sent beside the video, with a marker on a timeline below
  it. Sampling (every N seconds, from/to, listed moments, several frames per sample and how far
  apart) is drawn as ticks as you change it, with the sample count and how long a run would take.
  Every try and run is kept in a history on the server, shared by everyone using it: restore,
  name, star, and show up to four side by side as lanes and table columns. A badge says where the
  model runs (on this computer, on the local network, or remote); frames go to a remote model
  server only after someone has agreed to it. **Run on whole video** shows answers as they come,
  **Stop** keeps them, **Run on more videos** opens run setup filled in, and **Export table**
  gives the answers as the spec 025 table. How-to: [Ask AI](docs/usage/ask_ai.md).
- **`vlm_annotation` sampling settings**: `start_sec`, `end_sec`, `moments_sec` and
  `burst_spacing_sec` (seconds between a burst's frames). All default to what a config meant
  before (burst frames one interval apart).
- **Runs show answers as they come and can be stopped keeping them**: the `vlm_annotation` file is
  rewritten after each answer (atomically, at most once a second) with `vlm_progress` and
  `vlm_skipped`; each annotation gains `frame_times` and `status`. Cancelling such a job writes
  the answers so far and records `stopped_early`; the job is `cancelled`, its result `completed`,
  and it exports like any other. Provenance records whether the model was local or remote.
- **`/api/v1/videos`**: upload a video once by content, and play it in the browser through a
  short-lived token with range requests (no whole-file download first).
- **`/api/v1/ask`**: tries, history entries, runs and their answers, sample frames, and where the
  model server is.

### Fixed

- **Runs over many videos load the slowest models once** (UAT #72): speaker diarization, speech
  recognition and scene detection keep their models loaded between videos, taking turns when two
  videos run at once, and release them after `VIDEOANNOTATOR_MODEL_IDLE_SECONDS` (300) unused.
  All six default pipelines on a 16 s clip: 29.5 s → 24.7 s, with the same results. The wait
  before each pipeline, checking for earlier results, is gone too (an index, with #74).
- **OpenFace 3's action units, expression and gaze were misread** (UAT #78), since the pipeline was
  added. Its model returns (expression, gaze, action units); the pipeline read them as (action
  units, head pose, expression). So the "action units" were the expression scores under guessed AU
  names, "expression" was a softmax of the AU scores, and "head pose" was gaze. Now: the 8 AUs the
  model predicts, in its order (AU01, AU02, AU04, AU06, AU09, **AU12**, AU25, AU26), each as
  `score`, its chance of being present (0–1), and present above 0.5 as the model was trained;
  expressions in the model's order; gaze as `yaw` and `pitch` (radians) and a direction made as
  OpenFace's own demo makes it. No head pose: the model estimates none, so the option and the
  overlay are gone. OpenFace 3 results made before this are wrong; run it again.
- **The Videos page took 20 s to minutes on a large server** (UAT #73): every request rebuilt the
  index of videos, resolving each job's paths folder by folder, and requests arriving together each
  built their own. Folders are now resolved once, an unchanged index answers at once and is rebuilt
  behind the request, builds are shared, the server builds it at start, and the check for changed
  jobs reads indexes. With ~1,200 jobs: 0.1 s, about 1.5 s while the index refreshes.
- **The results table of a large run took minutes** (UAT #74): loading each job scanned all
  pipeline results, as `pipeline_results.job_id` had no index (nor `annotations.job_id`). Indexed,
  and an existing database gains both at start: a 390-video run's table in 21 s, not 2 min 49 s.
  The export panel says it's working, with the seconds, and the Export button reads Exporting… if
  the panel is closed.

## [1.6.0] - 2026-10-18

The consolidation release: one repository, current dependencies, a clean first contact, results
out in formats researchers use (a tidy table, ELAN files, a methods paragraph), a guide for every
pipeline, and new default models. Released quietly: the viewer is being redesigned for v1.7.0,
the public release, so expect its pages to change. Results from v1.6.0 differ from v1.5's because
the default models changed (see Changed); v1.6.0-rc1 was the last version with openai-whisper.
v1.6.0-rc1 (2026-10-14) was a release candidate for testing the install from GitHub.

### Added

- **Add the Hugging Face token from the viewer, no restart** (spec 031). Speaker turns needs a
  Hugging Face token to download its models. Its card now walks through it: make a Read token,
  accept each model's licence (each shown as accepted or not), paste the token and press **Save
  and check**. The server checks it with Hugging Face, names the account, saves it next to the
  database (readable only by the server's user, so it survives container recreation), and uses
  it from the next job, with no file to edit and no restart. Admin only; anyone else is told who to
  ask. **Settings → Hugging Face token** shows, changes or removes it, and
  `videoannotator settings huggingface-token [--status|--remove]` does the same from a terminal.
  The token is never sent back to the viewer, logged or exported. A token in the server's
  environment (`HUGGINGFACE_TOKEN`, `HF_AUTH_TOKEN`, `HF_TOKEN`) still takes priority.

- **A guide for every pipeline** (spec 026, roadmap v1.6.0 Phase 3b). Each pipeline now says what
  it finds in plain words ("People: where they are and how they move"), splits its settings into the few
  about *what* is measured (shown first, with units) and the technical ones (collapsed, with how
  many differ from the defaults), hides settings that don't apply (the OpenCV-only face
  thresholds, burst offsets outside burst mode) unless they've been changed, and gives its
  homepage, its published benchmarks quoted from their sources, and what to cite. The figures
  say what they measure: none of the face figures is for infants, and Whisper's are for English
  read aloud by adults. Written once in each pipeline's metadata, so the viewer (Pipelines page,
  the job wizard, Copy BibTeX), the API (new fields on `/pipelines`, `/pipelines/{name}` and
  `/schema`, nothing renamed) and the CLI agree; `docs/pipelines_spec.md` has a section per
  pipeline.
- **`videoannotator pipelines describe <name> [--json]`** prints a pipeline's guide, settings and
  sources without a server. `pipelines list` shows each pipeline's title.

- **Results out: one table, ELAN files and a methods paragraph** (spec 025, roadmap Phase 3). An
  outside lab can now take results into R or Python without writing a parser per pipeline.
  - **The results table**: every pipeline's results in one CSV (or Parquet), one row per event
    and measure, the same 19 columns for every pipeline (`run`, `video`, `pipeline`, `event`,
    `track`, `start`, `end`, `measure`, `label`, `value`, `confidence`, a box, `model`,
    `videoannotator_version`, `file`, …). Times are seconds from the start of the video for
    every pipeline. Keypoints, landmarks and embeddings stay in the native files. Format version
    1; later versions only add columns or measures.
  - **ELAN files** (`.eaf`, EAF 3.0, validated against ELAN's schema): one per video, one tier per
    pipeline track (scenes, speech, each speaker, each tracked person, faces, VLM labels), linked
    to the video. Frame detections become "in view" spans; per-detection measures stay in the
    table. The viewer still opens a file after a coder adds tiers in ELAN.
  - **A methods paragraph** with BibTeX: each pipeline, its models with exact weight revisions,
    settings that differ from the defaults, deterministic mode, VideoAnnotator's version, and
    citations. A run's videos processed the same way are described once; differences are counted.
    Anything not recorded says so. No video names, paths or ids. Pipeline metadata gains an
    optional `citations` key (filled in for all eight shipped pipelines).
  - **Everywhere**: the viewer's **Export** menu on job and run pages (and a table button on
    saved datasets); `videoannotator export table|elan|methods <folder>`, which works on any
    results folder with no server; and `GET /api/v1/{jobs,batches,datasets}/{id}/export/table`,
    `.../export/elan`, `GET /api/v1/{jobs,batches}/{id}/methods`. All three read the same files
    the same way, so they give the same result. Results from before provenance (v1.5.0) export
    too, marked `not recorded`.
  - **Parquet** is an optional extra, `pip install videoannotator[parquet]` (in `all`), so the core
    install stays slim; an admin can install it from the viewer when it's first asked for.
  - **Two worked notebooks** in `examples/notebooks/`, R Markdown and Jupyter, reading the demo
    clip's table: speaking time per speaker, the transcript, who is in view when, facial
    expression over time, going wide, and who is in view while someone speaks. The Python one
    runs in CI; the R one before each release (`tests/manual/results_out_r_notebook.md`).
  - Docs: [`docs/usage/exporting_results.md`](docs/usage/exporting_results.md).

- **Start VideoAnnotator: a container that feels local** (spec 024). For researchers on their
  own computer, with Docker Desktop or Podman Desktop and no Python.
  - **`videoannotator-start`** (sh for Linux and macOS, PowerShell for Windows, with a one-line
    installer and a "Start VideoAnnotator" shortcut) finds Docker or Podman, asks once which
    folder the videos are in (a folder picker), confirms in plain words, and shares it read-only
    at its real path, so job pages, datasets and `run.json` name videos as the computer does.
    It starts VideoAnnotator on 127.0.0.1 and opens the viewer already connected. Later starts
    ask nothing. `share`, `unshare`, `list`, `restart`, `stop`, `update` and `logs`; broad shares (a home
    folder, a whole drive) ask first; a missing share (an unplugged drive) is skipped with a
    note; every failure is one plain line with the next step.
  - **Ollama on the same computer just works.** The launcher points the container at the
    host's Ollama (`host.docker.internal`, or `host.containers.internal` under Podman), and when
    Ollama can't be found the message says to start the Ollama app, with no container jargon.
  - **Finishing a pipeline install is one click.** A card whose pipeline needs a restart has
    its own "Restart now" button, and the wording is "Restart VideoAnnotator", not "the server".
  - **The slim image on GHCR**, `ghcr.io/infantlab/videoannotator:<version>`, which the
    launcher pins to its own version. Docker Hub stays a mirror.
  - **Installed pipelines survive updates and restarts.** Pipelines installed from the viewer
    live in the container, which is replaced on every update and every change of shared
    folders: completed installs are now remembered and restored at start (the card says
    "Restoring..."), from a new `videoannotator-cache` volume so nothing downloads again.
    Jobs that need one wait for it. Compose gets this too.
  - **Settings lists the shared folders**, read-only, and those not found at the last start,
    with Stop sharing (`POST /api/v1/ingest/shares/stop`), applied at the next start. A request
    can only make sharing narrower.
  - **Results belong to the researcher** under Docker Engine on Linux too:
    `VIDEOANNOTATOR_RESULTS_OWNER=uid:gid` makes the server give every results folder and file
    to that user.
  - Windows paths are shown with backslashes (`C:\Users\...`), and jobs report their video's
    path as the computer shows it (`video_display_path`).
  - **Podman Desktop on Windows works across WSL releases.** The launcher starts the usual way
    and falls back only on the specific failure: on WSL 2's kernel, which can't publish a port,
    it runs on the machine's own network; on WSL 3.0, which gives the machine's containers no
    cgroup controllers, it runs them without cgroups. It also finds a machine Podman Desktop
    named `podman-machine-1`.

- **Videos are read where they are, and results go to one folder you can find** (spec 022).
  - **My folders.** On the server's own computer, the new-job wizard opens on "My folders": open
    a folder, tick videos (or Select all, with or without subfolders) and the run starts at once.
    Nothing is uploaded or copied. "Upload videos" is the tab beside it, for videos in folders
    that aren't shared, and the main route when the server is on another machine. The server decides which applies
    (`GET /api/v1/ingest/access`), and `POST /api/v1/ingest` takes the ticked videos as `files`.
  - **Results folder.** Every run's results go to `~/VideoAnnotator/<run> (<date>)/<video>/`,
    with a `run.json` listing pipelines, settings, versions and each video's source. Result
    file names are unchanged. Folders are never overwritten, and hold results only, never a
    video. Set `VIDEOANNOTATOR_RESULTS_DIR` to put them elsewhere. Jobs from before stay where
    they are.
  - **From the viewer.** Run and job pages show the results folder with Open folder (when the
    server has a desktop to open it on), Copy location and, for a run, Download results: one zip
    of every video's results without videos (`GET /api/v1/batches/{id}/results.zip`). A whole
    run can be deleted (`DELETE /api/v1/batches/{id}`); confirmations name the folder, and the
    original videos are never touched. Settings shows both folders.
  - **Moved videos.** A queued job whose video has gone fails naming it, and the run goes on.
    Its results stay viewable, with the player saying where the video was. "Run again" lists
    missing videos first (`rerun?check=true`), then runs the rest, or finds them in a folder you
    choose by name and size (`relocate_folder`).
  - **Datasets of chosen videos** (`server_selection`) rerun exactly those videos, with no
    prompts while they are where they were.
  - **Docker.** Compose takes `VIDEOS_DIR` (read-only) and `RESULTS_DIR` (on your computer)
    and shows host paths in the viewer; see the installation guide.

- **Python 3.13 support** (spec 012). VideoAnnotator now installs and runs on Python 3.12 and 3.13;
  3.13 is the default for the dev container and the Docker images. No library version changed:
  on 3.13 the install adds only backports of standard-library audio modules that 3.13 removed.
  Every pipeline was checked on a real video: identical results on both versions, except
  OpenFace 3, whose GPU results vary slightly from run to run on either version (3.13 stayed
  within that variation). Python
  3.12 stays supported through v1.6.x and is planned to be dropped in v1.7.0. Python 3.14 waits
  for TensorFlow, which the planned replacement of `face_analysis` removes.
- The CLI and server log a warning when started on an unsupported Python. pip and `uv sync`
  refuse unsupported versions, but `uv pip install .` from a checkout doesn't check.
- **`videoannotator process <video> --pipelines a,b`** runs pipelines on one video without a
  server. It was a stub that printed "not yet implemented". It goes through the same job path as
  the server, records the job in the same database (so it shows in the viewer), prints each
  pipeline's result files or error, and exits 1 if any pipeline failed. `--config` takes the
  bundled YAML/JSON configs; `--output` also copies the result files to a folder. An unknown
  pipeline name is rejected at once with the valid names. The video is read where it is, and
  results go to the results folder (spec 022).
- **Queue position in the viewer**: a pending job says where it is in the queue ("Next in queue",
  "3rd in queue") under its status in the job and batch lists and on its page, so a queued job no
  longer looks the same as a stuck one. The server already reported `queue_position`; the viewer
  didn't show it.
- **Deterministic mode**: `"deterministic": true` in a job's config (or in a `--config` file for
  `videoannotator process`) asks cuDNN and torch for deterministic algorithms in every pipeline.
  It is recorded with the job's config and in the job log. On the demo clip, normal mode also
  reproduces exactly now (see Fixed), so this is for runs that must match on other GPUs and
  drivers too.
- The viewer type-checks cleanly (`bun run typecheck`, 24 errors before), and CI now runs it. Its
  API types are generated from the server's OpenAPI schema by `scripts/gen_viewer_api_types.sh`.
  They were months stale, and looked up paths without the trailing slash the server uses.
- The viewer loads faster on first visit: each page is downloaded when first opened, so the
  initial download fell from about 315 KB to 180 KB gzipped (the constitution's budget is 300 KB).
- **Every output records what made it** (spec 017). Each file a job writes now carries a
  provenance record: the pipeline, VideoAnnotator's version, every model with the exact weights
  used (sha256 of the weights file, the Hugging Face commit, or the Ollama digest), the effective
  settings (secrets redacted), the numerical settings in force (deterministic mode, cuDNN), when
  it was made, the job, and the input video's name and sha256. For VLM output it also holds the
  prompt's sha256 and the model's quantisation. Where it goes:
  - JSON outputs: a top-level `provenance` key.
  - WebVTT transcripts: a `NOTE` block that subtitle readers skip.
  - RTTM: a companion `<file>.provenance.json`, shipped wherever the RTTM goes.

  Standard readers (pycocotools, WebVTT parsers, pyannote's RTTM loader) read the files exactly
  as before. Each pipeline's record is also on the job: in `GET /api/v1/jobs/{id}/results` and in
  `videoannotator job results`.
- **The viewer names the source of every overlay**: "person_tracking · VideoAnnotator 1.6.0"
  under each annotation control, and on the OpenFace 3 and VLM panels; the info button shows the
  full record as recorded. Older files open as before and say "version not recorded" (or only the
  version, for COCO files that carried it). ELAN tiers are labelled as ground truth from their
  file.
- **Saved datasets in the viewer** (spec 018). The server has kept named lists of videos since
  v1.5.0; the viewer now uses them:
  - **In the job wizard**: "Save as dataset" for the videos you chose, and a "Saved dataset" tab
    to choose them again. Uploaded videos are found in the folder this browser remembers, or one
    you pick. A server folder is scanned. Missing, new or resized videos are listed before
    anything runs, and you choose whether to continue or update the dataset. "Choose a folder"
    on the upload tab keeps subfolder paths.
  - **On the new Datasets page**: every dataset on the server, with who saved it, its videos and
    when it was last used. Rename, edit, remove videos, delete (yours only), start a job, and
    export or import.
  - **Presets** can be exported and imported too.
  - **From the terminal**: `videoannotator dataset list|show|export|import|delete`.

  Datasets can now record a server folder, and paths within it. `GET /api/v1/ingest/scan` lists
  a server folder's videos without starting anything.
- **Run it again** (spec 019). From a finished job's or run's page:
  - **Run again**: same videos and settings, as a new job (or run) linked to the original, which
    is kept with its results so the two can be compared.
  - **Edit and run again**: the wizard opens with the same videos, nothing to upload; change
    pipelines or settings, then start. A failed job offers it as "Fix settings and run again".
  - **Use these settings on other videos**, and **Save as preset**.
  - The wizard's first step offers your recent jobs' settings and presets, and a completed run
    suggests running on more videos.

  API: `POST /api/v1/jobs/{id}/rerun` and `POST /api/v1/batches/{id}/rerun`; jobs carry
  `rerun_of` and `reruns`. CLI: `videoannotator job rerun`.
- **Prompt library and workbench** (spec 020).
  - **The library**: every VLM prompt that runs, in a job or a preview, is kept once per exact
    text. It's identified by the same SHA-256 the output's provenance records, with the models,
    jobs and times it was used. The **Prompts** page searches them (starred first), names, stars,
    tags and hides them, compares two word by word, and starts a job or a workbench session from
    one.
  - **The workbench**: tries several prompts × models × moments of a video side by side, showing
    the frames the model saw. Earlier rounds stay on screen to compare, and any result can be sent
    to a job or saved as a preset. The wizard's "Test this prompt" panel opens it in a new tab.
  - **Under the hood**: previews now return the frames they used. A note says when the model
    server isn't on this machine.
  - **From the terminal**: `videoannotator prompts list|show|diff`, `vlm preview` and
    `vlm models`.
- **Compare two VLM jobs** (spec 021): "Compare with…" on a VLM job's page (and "Compare with
  original" on a rerun) opens both runs' labels on one timeline. It lists the moments where they
  disagree, summarises the agreement and which label each run gave, and seeks the video to any
  moment to show both runs' reasoning.
  - Runs with different sampling intervals are paired by time, and every sample is counted:
    compared, unpaired or error.
  - Labels are compared exactly as recorded, unless you choose to ignore case.
  - An ELAN `.eaf` adds a ground-truth row and each run's agreement with it.
  - The comparison exports as CSV, and has its own link to share.
  - Jobs of different videos are refused, using the input hash from provenance.
  - New endpoint: `GET /api/v1/jobs/{id}/video` streams a job's video (with seeking).
- **A working start page in the viewer.** Home was a product page; it now shows what you need to
  carry on:
  - Whether the server is connected, its version, and how many pipelines are ready (with a link to
    set up the rest).
  - Three actions: run pipelines on videos, open the latest results, view files from this computer.
  - Recent runs with their next step: view, run again, or fix and rerun a failed job (its error
    shown).
  - A first-run checklist on a new install (connect, install a pipeline, run a job, open its
    results), which can be hidden.
  - Recent datasets (run one in a click), starred prompts, and the results kept on this computer.
- **A documentation site** built from `docs/` with mkdocs-material, published to GitHub Pages from
  master. `docs/README.md` is the one entry page, arranged by task: install, use, run it for a
  group, contribute. CI checks every relative link in the README, CONTRIBUTING and `docs/`
  (`scripts/validate_docs_links.py`) and builds the site in strict mode, so moving a file can't
  leave a dead link. Preview locally with `uv sync --inexact --group docs` then `mkdocs serve`.
- `scripts/compare_pipeline_outputs.py`: run pipelines on a video in one environment and compare
  the outputs with another (for Python and library upgrades).

### Removed

- **openai-whisper** (spec 030): speech recognition runs on faster-whisper. The `audio` extra no
  longer builds a package from source at install. The unused Whisper embedding helpers and the
  Hugging Face transformers branch of `WhisperBasePipeline` (its transcription was never
  implemented) went with it.

- **Two settings that did nothing** (spec 026): `scene_detection`'s `enable_clip_labels` and
  `audio_processing`'s `enable_diarization` were never read by the code. A config that still sets
  them runs as before; the validator says the field will be ignored.
- Internal working documents moved out of the public docs into `docs/archive/`: the 2025
  client/server team handoffs and QA reports from `docs/testing/`, `docs/Figure 1.docx`, dated
  fix notes, the coding-agent setup guide and the v1.3 scripts audit.

- **The LAION pipelines** (spec 014, from the v1.6.0 pipeline review): `laion_voice` (16–32 GB of
  models, unmaintained upstream, trained on adult acted speech) and `face_laion_clip`
  (unmaintained upstream, unvalidated on infants), with the `audio-laion` and `face-laion`
  extras. `transformers` is no longer installed by any extra. A job naming either pipeline is
  rejected with the reason and an alternative (HTTP 422, `PIPELINE_REMOVED`). They can return as
  v1.7.0 plugins.
- `configs/laion_pipelines.yaml` and `examples/test_laion_voice_pipeline.py`.

### Deprecated

- **`audio_processing`**: it duplicates `speech_recognition` + `speaker_diarization`. It still runs
  and gives the same output, but it's no longer listed, job submissions using it get a
  `warnings` entry, and it will be removed in v1.7.0. The `audio_processing:` sections of the
  bundled configs had no effect and are gone.

### Changed

- **Security updates for known advisories in dependencies** (Trivy and `bun audit` before the
  release). Server: FastAPI 0.146 with Starlette 1.9 (was 0.47), anyio 4.14, urllib3 2.8, aiohttp
  3.14, fsspec, mako, msgpack, soupsieve; lightning 2.6 for pyannote. Viewer: React Router's
  router 1.23.4 (open-redirect fixes) in the shipped page; development tools (Lighthouse CI 0.15,
  Playwright 1.64, and pinned fixes for tmp, basic-ftp and path-to-regexp). The demo-clip outputs
  are identical before and after. Two high advisories have no fixed release yet, both in
  development tools that never ship or run in CI: `braces` (Tailwind's build) and `extract-zip`
  (Lighthouse's browser download).

- **New default models** (spec 030, roadmap Phase 5c), so the public release's results come from
  the defaults it keeps. Each changed on its upstream's published evaluation, after a run of the
  demo clip compared with the same machine's previous run, one change at a time (library upgrades
  first, with the old model). `videoannotator pipelines describe <name>` and the Pipelines page
  give each default's reason and source ("Why this default"). Output formats are unchanged; their
  content is not, so results from v1.5 and v1.6 differ. The comparisons are in
  `specs/030-model-defaults/checks.md`.
  - **Speech: Whisper `large-v3-turbo` on faster-whisper** (was `base` on openai-whisper). OpenAI's
    card: large-v3 with its decoder cut from 32 layers to 4, "way faster, at the expense of a minor
    quality degradation"; base is a tenth of its size. The new runtime alone gave the identical
    transcript with `base`. With turbo, the demo clip keeps its 4 cues at the same moments and 3 are
    reworded; it hears "Peek-a-boo!" in a peekaboo game where base heard "Take a move!". First use
    downloads 1.6 GB, and it needs about 3 GB of GPU memory; on a CPU, `whisper_model: small` is
    much faster. turbo can't translate, so `task: translate` with it now fails with a message
    naming `large-v3` or `medium` (it used to return untranslated text). New setting
    `compute_type`; the precision used is recorded in provenance and the methods paragraph ("at
    float32"). To get the old model: `{"speech_recognition": {"whisper_model": "base"}}` (same
    model on the new runtime; **v1.6.0rc1 is the last version with openai-whisper**, so v1.5
    transcripts can't be reproduced bit for bit).
  - **Speaker turns: `pyannote/speaker-diarization-community-1`** (was `speaker-diarization-3.1`).
    pyannote's benchmark gives it a lower diarization error rate on 10 of 12 sets (AMI headset
    18.8 → 17.0 %, DIHARD 3 21.4 → 20.2 %), equal on VoxConverse, worse on REPERE (broadcast TV);
    it counts speakers better, and setup asks for one model licence instead of three. Demo clip:
    3 turns from one speaker where 3.1 gave 4 from two; 3.1 had split the mother's "Gotta smile,
    huh?" and given its last half-second to a second speaker (checked by listening). To get the
    old model: `{"speaker_diarization": {"model": "pyannote/speaker-diarization-3.1"}}`, with its
    licences accepted.
  - **People and pose: `yolo26n-pose`** (was `yolo11n-pose`), on ultralytics 8.4. COCO pose mAP
    50-95 57.2 vs 50.0 at the same size (Ultralytics). ultralytics 8.4 alone gave the same output.
    Demo clip: the same people, tracks and labels; boxes overlap the old ones by a median IoU of
    0.92, keypoints moved a median 19 px. `iou_threshold` has no effect with YOLO26 (it has no
    suppression step), and says so. To get the old model:
    `{"person_tracking": {"model": "yolo11n-pose.pt"}}`.
  - **Faces: age and gender are off by default**, and when off their models are no longer
    downloaded or run (they used to run whenever any attribute was on, and were only left out of
    the file). Trained on adult faces, they say nothing useful about infants. A first face run
    downloads 125 MB instead of 1.2 GB. Demo clip: the same 19 faces in 11 frames with identical
    boxes and expressions. Face analysis is now part of the demo-clip output check. To get them
    back: `{"face_analysis": {"detect_age": true, "detect_gender": true}}`.
  - The deprecated `audio_processing` pipeline follows the speech and speaker-turn defaults.

- **The server's terminal says only what matters.** It used to print two lines for every request
  (including every viewer asset and the health check every two minutes) and a page of startup
  internals. Now it shows a ready line, each job started, finished (with how long it took and
  where the results are) or failed (with the reason), pipeline installs, warnings and errors, as
  `15:12:03 Finished clip.mp4 [1a2b3c4d] in 1m 12s; results in ~/VideoAnnotator/…`. Everything
  still goes to the log files in `logs/`. If the viewer is calling the server without a working
  API key, the terminal says so once (and how to connect it) instead of a stream of 401s.
  `videoannotator server --verbose` brings back every line, including uvicorn's per-request log.

- **The docs say which version they document.** Every page's header and browser tab read
  "VideoAnnotator 1.6.0", and the footer says how to check yours. The version comes from
  `pyproject.toml` when the site is built, so it can't drift, and a version bump now rebuilds the
  site. `videoannotator --version` works too (before, only `videoannotator version` did).

- **The viewer's docs links go to the documentation site.** The footer's "Docs" and Getting
  started's "Documentation" pointed at a DeepWiki of the archived `video-annotation-viewer` repo;
  they now open https://infantlab.github.io/VideoAnnotator/. Getting started no longer calls the
  viewer "VAV".

- **A container never shows its own folders** (spec 024). In a container with no folder shared,
  My folders lists nothing (it used to list the container's home, `/root`) and says how to share
  a folder; upload still works. Plain installs keep the home-folder default.
- **Compose shares `/videos` only when `VIDEOS_DIR` is set** (spec 024). Before, an empty
  `./videos` was shared when it wasn't. If you kept videos in `./videos` without setting
  `VIDEOS_DIR`, set `VIDEOS_DIR=./videos`.
- **"Isn't shared any more", not "moved or deleted"** (spec 024): a job whose video is in a folder
  that is no longer shared says so, at job start, on the job page, in "Run again" and in dataset
  runs (`video_unavailable_reason` on jobs).

- **A job's results download leaves the video out** (spec 022). The zip from "Download Results"
  and `GET /api/v1/jobs/{id}/artifacts` was one more copy of sensitive video each time; it now
  holds the results only. Tick "Include the video" in the viewer, or add `include_video=true`,
  to get the old contents; the response's `X-VideoAnnotator-Notice` header says so.
- **Docker compose publishes on `127.0.0.1` only** (spec 022). `videoannotator-prod` and
  `videoannotator-gpu` published no port before; they now publish `127.0.0.1:18011` and set
  `VIDEOANNOTATOR_PUBLISHED_LOCALLY=1`, so the browser on your computer counts as local. If you
  publish the port more widely, remove that variable (the server warns at startup while it is
  set).
- **A saved dataset of uploaded videos runs without asking where they are.** Uploaded videos
  stay in the folders of the jobs that ran on them, so "Use" on such a dataset now runs from
  those copies: no folder to choose, nothing to upload again. If some were deleted along with
  their jobs, the viewer says how many and offers to run the rest or choose the folder. New
  endpoints: `GET /api/v1/datasets/{id}/stored-videos` and `POST /api/v1/datasets/{id}/run`.
- **Viewer after an upgrade**: a tab opened before VideoAnnotator was upgraded reloads itself
  instead of crashing with "Failed to fetch dynamically imported module". The error screen's
  "Go Home" now opens the viewer (`/viewer/`) instead of the server root.

- **`face_analysis` detects faces with RetinaFace** instead of OpenCV's Haar cascade, which marked
  ceiling lamps and bottles as faces and missed infants. On the sample clips it now finds parent
  and infant in every sampled frame, with no false positives. First use downloads 119 MB of
  weights. Its `confidence_threshold` is now applied (it was ignored), and each face's `score` is
  the detector's confidence instead of a fixed 1.0. Set `deepface.detector_backend: opencv` for
  the old detector.
- **Batch page built for large runs**: one compact line per video; the pipelines are listed
  once for the whole run, not on every row; filters for failed, with errors, running, queued and
  done; a search box for runs of 10 or more videos. Deleting one video moves to its job page.
  Runs of more than 50 videos now list every video (only the first 50 showed before).

- **Job folders move to the per-user data folder**, beside the database: `jobs` in
  `~/.local/share/videoannotator/` (Linux), `~/Library/Application Support/videoannotator/`
  (macOS) or `%LOCALAPPDATA%\videoannotator\` (Windows). They were in `./storage/jobs` under the
  folder the server started in, so starting it from somewhere else lost every earlier job's video
  and results. `STORAGE_ROOT` still overrides it, and the server prints it at start
  (`[INFO] Jobs: ...`). Jobs made before keep working from where they are: each recorded its
  folder, which viewing, the results zip and deleting now use. When old job folders are found,
  the server says so at start.
- **Docker: job folders get a volume.** The images set `STORAGE_ROOT=/app/storage/jobs`, and
  `docker-compose.yml` and the documented `docker run` mount `videoannotator-storage` there.
  Before, job folders were inside the container, lost when it was recreated while the database
  still listed the jobs.

- **README rewritten for researchers**: what VideoAnnotator does and for whom, a screenshot, the
  pipelines and their file formats, installing in three steps on Windows, macOS and Linux, and
  opening the viewer. Developer and API detail moved to the docs.

- **Dev-container docs rewritten** (`docs/installation/INSTALLATION.md` and troubleshooting): they
  lead with the container volume clone on Windows and the 12 GB cap the container sets itself,
  give measured memory use (about 2 GB idle, 5.4 GB for the full test suite, 6.5 GB for a
  six-pipeline job), say what a 16 GB machine should expect and what running out of memory looks
  like (`Killed`, exit 137). Capping WSL with `.wslconfig` is now a fallback, not the first step.
  `docs/deployment/Docker.md` gives the measured image sizes.

- **The viewer's Library is now Results**, so it isn't confused with Datasets. Datasets are lists
  of videos to run jobs on, kept on the server; Results are what jobs produced, kept on this
  computer, plus the demos. Old `/library` links redirect. The nav follows the work: New job, Jobs,
  Results, Datasets, Prompts (opening local files is on Home and Results).

- **One directory for model weights** (spec 016): `VIDEOANNOTATOR_MODELS_DIR`, by default the
  per-user data directory (`~/.local/share/videoannotator/models` on Linux,
  `~/Library/Application Support/videoannotator/models` on macOS,
  `%LOCALAPPDATA%\videoannotator\models` on Windows), with one folder per source. Whisper and YOLO
  used to download relative to wherever the server was started, so starting it elsewhere meant
  downloading again. **Upgrading installs download their models once more**; the server says so
  on start if it finds weights in the old places, and `videoannotator diagnose models` lists them
  with sizes. `HF_HOME` (and your Hugging Face login) is left alone. The dev container uses
  `<repo>/models` as before (no re-download); the Docker images use `/app/models`, a named volume in
  docker-compose.
- **The database moves to the per-user data folder** instead of `./videoannotator.db` under
  wherever the server was started (so starting it elsewhere showed an empty job list):
  `videoannotator.db` next to the models folder's default (`~/.local/share/videoannotator/` on
  Linux), or `VIDEOANNOTATOR_DB_PATH`; `DATABASE_URL` still overrides both. The server prints it at
  start (`[INFO] Database: ...`). Both database layers now use the same setting: before,
  `VIDEOANNOTATOR_DB_PATH` moved job storage but users, API keys, datasets and presets stayed in
  `./videoannotator.db`. **An existing `./videoannotator.db` is not moved**: copy it to the new
  location (or point `VIDEOANNOTATOR_DB_PATH` at it) to keep its jobs and API keys. The Docker
  images use `/app/database/videoannotator.db`, a named volume (`videoannotator-database`) in
  docker-compose, so jobs and keys now survive a rebuild; the dev container keeps
  `<repo>/videoannotator.db`.
- **One Dockerfile for CPU and GPU** replaces `Dockerfile.cpu`, `Dockerfile.gpu` and
  `Dockerfile.dev`: `docker build -t videoannotator .` (slim) or `--build-arg EXTRAS=all`, run with
  `--gpus all` to use a GPU. It builds on `ubuntu:24.04` instead of a 2024 `nvidia/cuda` snapshot
  (torch's wheels bring their own CUDA). Fixed on the way: the CPU image replaced torch with 2.6.0
  after installing extras, which broke pyannote.audio 4; the GPU image didn't install
  VideoAnnotator itself; both shipped the dev tools and uv's download cache. The image now starts
  `videoannotator server` on 0.0.0.0. `Dockerfile.dev` (copied local models into the image) and
  compose's `videoannotator-dev-gpu` service are gone: use the dev container, or a models volume.
  Sizes (2026-10-02): slim 1.35 GB (347 MB compressed), every pipeline 14.9 GB (4.78 GB), against
  26.1 GB (8.89 GB) for v1.4.3. A `.dockerignore` keeps the build context to what the image needs
  (and `.env`, which can hold tokens, out of it).
- **Logs go to one per-user folder** instead of `./logs` under wherever the server was started:
  `VIDEOANNOTATOR_LOG_DIR`, by default `~/.local/state/videoannotator/logs` on Linux,
  `~/Library/Logs/videoannotator` on macOS and `%LOCALAPPDATA%\videoannotator\logs` on Windows.
  The server prints the folder at start (`[INFO] Logs: ...`). The Docker images keep `/app/logs`
  (docker-compose's `./logs` mount still works) and the dev container keeps `<repo>/logs`. Old
  `./logs` folders are left where they are. The documented `LOG_DIR` setting never did anything
  and is gone.
- **OpenFace 3 works outside a source checkout.** Its face detector loaded a backbone file from
  `./weights/`, relative to the working directory, which only a source checkout has (it's committed
  to this repository). That load is skipped: the detector's full checkpoint replaces those weights
  anyway (outputs unchanged).
- **torch 2.6 → 2.11, pyannote.audio 3 → 4, CUDA 12.4 → 12.6 wheels** (spec 015). torch 2.11 is
  as far as it can go for now: pyannote.audio 4 imports torchaudio, which was discontinued at 2.11
  and won't load on a newer torch. **GPU users need NVIDIA driver 560+** (Linux 560.28.03, Windows
  560.76; 525+ usually works through CUDA's minor-version compatibility). On the demo video every
  pipeline gives the same results: identical transcript text and speaker turns; person-tracking
  boxes within 0.08 px and scene scores within 0.003 (numerical differences of the new torch);
  OpenFace within its known run-to-run sensitivity.
- **Diarization now also needs `pyannote/speaker-diarization-community-1`'s licence accepted on
  Hugging Face**, even with the default `speaker-diarization-3.1` model: pyannote.audio 4 loads part
  of every diarization pipeline from it. The pipeline's setup checklist lists it.
- **pyannote.audio's telemetry is off by default.** pyannote.audio 4 sends anonymous usage data
  (pipeline, file durations, speaker counts) to `otel.pyannote.ai` unless told not to; VideoAnnotator
  sets `PYANNOTE_METRICS_ENABLED=0` unless you set it yourself (constitution principle I,
  local-first).
- Diarization hands pyannote the audio in memory, so it doesn't need FFmpeg's shared libraries
  (pyannote.audio 4's own file decoding does).
- **Short family names are predictable** (spec 014): `audio` and `face` resolve to the family's
  declared default (`family_default` in pipeline metadata), not to whichever "stable" pipeline
  sorted first. Before, `audio` meant the 16–32 GB LAION voice model whenever its extra was
  installed, and `speaker_diarization` otherwise; it now means `audio_processing` (speech +
  diarization) until v1.7.0. `face` means `face_analysis`.
- Job responses have a `warnings` list (empty unless something deprecated was used).
- **Core install is 82% smaller** (spec 013): 40 packages and 135 MB instead of 73 and 746 MB.
  Removed from core because nothing in VideoAnnotator imports them: `moviepy`, `matplotlib`,
  `tqdm`, `openpyxl`, `pandas`, `imageio`, `imageio-ffmpeg`, `av`, `alembic`, `rich`,
  `click` (still installed, via `typer`), `scikit-image`, `cryptography`. `numba` moved to the
  `audio` extra, its only user. **If your own scripts used one of these because it arrived with
  VideoAnnotator, install it yourself.** Removed from extras: `imutils` (`face`) and
  `supervision` (`person`), both unused; the empty `annotation` extra is gone.
- **Each extra now works on its own** (checked by installing core plus one extra in a clean
  environment and running its pipelines on the demo video). `face-openface3` didn't:
  `openface-test` imports torch, torchvision, timm, scikit-image, pandas, huggingface-hub, tqdm,
  matplotlib, seaborn and tensorboardX without declaring them, and they used to arrive with core
  or with another extra. They're now declared in `face-openface3`.
- Removed two modules that couldn't be imported: `videoannotator.main` and
  `videoannotator.visualization` (both still imported `src.*` paths from before the package
  moved to `src/videoannotator/`).
- Core libraries upgraded: FastAPI 0.142, SQLAlchemy 2.1, Pydantic 2.13, NumPy 2.5, Pillow 12,
  and others. Pipeline outputs on the demo video are unchanged.
- **Development tools**: declared once, in the `dev` dependency group (installed by `uv sync` by
  default; `pip install -e . --group dev` with pip ≥ 25.1). The `dev` extra is gone, and
  `uv sync --extra dev` no longer works: use `uv sync`. Jupyter moved to its own `notebooks` group.
- **Type checking covers the whole package**: mypy used to exclude the pipelines and several
  storage, utility and exporter modules, and the pre-commit hook used an older mypy than CI on an
  even smaller subset. Both now run the same check on all 117 modules.
- Pre-commit hooks upgraded; `pydocstyle` (it pointed at a directory that no longer exists) and
  `mirrors-prettier` (no stable release since v3) removed. GitHub Actions moved to current
  versions (Node 20 is deprecated on Actions).
- **Pipeline outputs are unchanged by this release's upgrades** (Python 3.13, torch 2.11,
  pyannote.audio 4, the core dependency clean-up). The demo clip was run through v1.5.0 and this
  release with the same six pipelines on the same GPU (2026-10-02):
  - Identical: scene detection, person tracks, speaker diarization (every turn, to the
    millisecond), and the speech transcript with its timings.
  - Within run-to-run GPU noise: person-tracking scores (up to 0.12% apart; two runs of the same
    version differ by up to 0.07%) and OpenFace 3 action-unit intensities (up to 1.4%, median
    0.0004%; two runs of the same version differ by up to 1.6%).
  - Face analysis (DeepFace) finds no faces in the demo clip in either version.
  These outputs are now the committed baseline: `tests/integration/test_output_baseline.py` runs
  the demo clip through a real server and compares every file with
  `tests/fixtures/viewer_contract/` (real models, about a minute on a GPU; not run in CI).

### Fixed

- **API keys were written into the log files** (security). Every request's headers, including
  `Authorization: Bearer va_…`, went into `logs/api_server.log`, and rejected or expired keys were
  logged with their first 10–16 characters. Logs now identify a key only by a short fingerprint
  (`key:1a2b3c4d`) and never record headers. **If you ran an earlier version, delete the files in
  `logs/` and make new API keys** (`videoannotator generate-token`); the old files may contain
  your keys.

- **The results player's timeline no longer misleads** (found 2026-10-16 in spec 023's
  inventory). Every speaker had the same colour on the timeline and the overlay, because the
  colour came from the ID's first letter and every diarization ID starts with "S"; VLM labels and
  ELAN tiers could collide the same way. Each value now gets its own colour. The faces and
  emotions rows had timeline switches with no lane behind them; they now say "overlay only". The
  lane labelled as person tracking's timeline plots the largest person box's area, and now says
  so ("size, not movement") instead of passing for motion.

- **Person tracking's first run records its weights** (found 2026-10-16 with spec 025's methods
  paragraph). The weights were hashed for provenance before ultralytics downloaded them, so a
  first run recorded "weights file not found" and the methods said "revision not recorded". They
  are now hashed after loading, from where ultralytics loaded them.

- **A new install couldn't install pipelines from the viewer** (found in the first-time-user run,
  2026-10-05). Two faults, each enough on its own:
  - The API key the server makes on first start asked for admin rights, but they were never
    given: the user it created wasn't an admin, so the viewer said "requires an administrator API
    key" on every pipeline. Keys asking for `admin` now make their user one. On an install made
    before this fix, run `uv run videoannotator generate-token --user admin@localhost --admin` once.
  - On Linux, every pipeline needing torch failed to install in about a second ("No solution
    found when resolving dependencies"). The lock takes torch from the CUDA 12.6 index, but the
    install looked only on PyPI, whose Linux torch 2.11 is a CUDA 13 build. The install now adds
    the project's index when the locked versions need it.
- The one-click viewer link the server prints on first start named port 18011 even when the
  server was started with `--port`, so it failed, or logged into a different server.
- A job's results zip left out the video when it wasn't MP4, AVI, MOV or MKV (a WebM upload,
  for instance). The job page no longer promises a job log in the zip; none is written.
- The pipeline list showed the method variant twice, once as a version ("vpyscenedetect-clip").
- Starting the server without the audio extra no longer warns that `pyannote.core` is missing
  and suggests `pip install`.

- **A pipeline that fails now says so.** Several pipelines caught their own errors and returned
  nothing, so the job showed them as completed with empty results. Each now raises, and the job
  lists the pipeline as failed with its error:
  - `speech_recognition`: any transcription error (found through a Triton cache error), or a
    missing input file.
  - `speaker_diarization`: a missing input file, or a video with no audio track.
  - `scene_detection`: a detection failure used to produce one invented scene spanning the whole
    video; a scene classification failure used to drop the labels silently.
  - `face_analysis` and `face_openface3_embedding`: when every sampled frame fails. A few bad
    frames are still skipped, now with a warning counting them. An OpenFace 3 frame that fails
    partway is dropped whole instead of keeping the faces it had reached.
  - `person_tracking`: a YOLO model that couldn't be reloaded after corruption.
  - `vlm_annotation`: a run that stops after repeated model failures, or where no sample point
    got an answer. What it did get is still written to the job folder.
  - `audio_processing` (deprecated): a sub-pipeline that fails to load or run. Before, it was
    dropped silently.
- **Result downloads work.** `GET /api/v1/jobs/{id}/results/files/{pipeline}`, the
  `download_url` every job's results listed, returned `OUTPUT_FILE_MISSING` (HTTP 500) for every
  job (also in v1.5.0): it looked for the database's internal annotation reference as if it were a
  file. It now serves the file the pipeline wrote to the job folder (`clip_speech_recognition.vtt`,
  `clip_person_tracking.json`, …). Each pipeline's results also list `files`, every file it wrote,
  each downloadable with `?name=`. A URL is listed only when its file exists, and a missing file
  is a 404 pointing at the job's ZIP (`/artifacts`). The file names come from a new optional
  `file` on each pipeline's registry `outputs` entry.
- **Results no longer depend on run or pipeline order.** OpenFace 3's landmark code turned on
  cuDNN's benchmark mode, which picks convolution algorithms by timing them, for the rest of the
  process. OpenFace's own results varied between runs (one face's action-unit intensities by up
  to 2.4), and scene detection's scores differed depending on whether OpenFace ran first in the
  job. It also turned on autograd anomaly detection and denormal flushing. Each pipeline now
  starts from the same torch settings and can't leave its own behind; on the demo clip, repeated
  runs and any pipeline order give identical files. **OpenFace 3 and scene detection results
  shift slightly once** (OpenFace values by a median of 0.001; scene scores in the third
  decimal); the output baseline was re-captured.
- **The viewer's job page updates by itself again** while a job runs. Its polling read the job's
  status from the wrong argument (React Query 5 passes the query, not its data), so it never
  polled and a running job's page looked frozen until reloaded. Found by turning on type checking.
- **The viewer's upload screen agrees with its loader about what each file is.** It had its own
  detector, which called every JSON result "unknown". So every set of JSON results warned "No
  annotation files detected" and "N file(s) could not be identified", and a video with only an
  ELAN `.eaf` file couldn't be opened. One detector (`viewer/src/lib/fileDetection.ts`) now
  classifies every file: by extension, then by the fields in the whole JSON, then by
  VideoAnnotator's file name when the JSON is empty. JSON results are no longer subject to a
  10 MB upload cap they were never meant to have.
- COCO outputs' `info.date_created` was always `2025-01-01T00:00:00Z`; it is now the real UTC
  time (and `info.year` the real year).
- **`videoannotator job submit|status|results|list|download-annotations` work with
  authentication on**: they sent no API key, so on a default install every call got 401. They
  take `--api-key` (or `VIDEOANNOTATOR_API_KEY`), and default to `127.0.0.1`.
- The job wizard's "Retry Job" for a failed job asked for the video to be uploaded again. It is
  now "Fix settings and run again" and reuses the stored video.
- **A prompt tested in the viewer reached the model with Windows line endings**: browsers send
  multipart form newlines as CRLF, so a preview ran slightly different text from the job using
  the same prompt. The server now restores plain newlines.
- **A core install (`pip install videoannotator`, the slim Docker image) failed to start** with
  `No module named 'httpx'`: the server imports the Ollama client at start, and the v1.6.0 core
  clean-up dropped `httpx` as unused (every test environment had it through the dev tools). It is
  a core dependency again, and CI now installs core alone and starts the server.
- **A brand-new install started with no API key.** The first key was generated before the
  database tables existed (`no such table: users`), so with authentication on by default a fresh
  install couldn't be used until it was restarted. Security setup now runs after the tables are
  created.
- **`person_tracking` failed on a fresh install** with `No module named 'lap'`: ByteTrack needs
  `lap`, which ultralytics doesn't declare (it installs it at runtime, which fails offline or in a
  locked environment). `lap` is now a declared dependency of the `person` extra.
- **The standalone `speech_recognition` and `speaker_diarization` pipelines wrote no files.**
  Their results went to the database only, so the viewer, which loads a job from its files, showed
  no transcript or speaker turns. They now write `<video>_speech_recognition.vtt` and
  `<video>_speaker_diarization.rttm` like the deprecated `audio_processing` did.
- **Speech recognition could return an empty transcript after another Python version had run on
  the same machine.** Triton, which Whisper uses for word timestamps on GPU, caches compiled
  launchers in `~/.triton/cache` without keying them on the Python version; a launcher built by
  3.13 then fails under 3.12 (`PY_SSIZE_T_CLEAN macro must be defined`), and the pipeline
  reported "completed" with no transcript. VideoAnnotator now uses one Triton cache per Python
  version (`~/.triton/cache/py3.12`, `py3.13`) unless `TRITON_CACHE_DIR` is set.
- **The Windows dev container was slow, and was running when a Windows machine froze.** Opened
  from a Windows folder ("Reopen in Container"), every file the container touched crossed the
  Windows–WSL file bridge and was scanned by Defender. The Python environment and model weights
  now live in Docker named volumes (`videoannotator-venv`, `videoannotator-models`), the
  container warns at start when its workspace is on a Windows drive, and the install guide steers
  Windows users to "Clone Repository in Container Volume", a WSL memory cap, and stopping the
  container before the machine sleeps (troubleshooting: "Windows freezes or crawls while the dev
  container is running"). The freeze examined was memory exhaustion, not a test run: the WSL VM,
  uncapped, can grow by several GB of page cache (installing the extras alone fills ~10 GB), on
  a machine already near its limit. The dev container is now capped at 12 GB (`--memory=12g` in
  `devcontainer.json`); under that cap the full test suite peaks at 5.4 GB and a job running every
  pipeline on the demo clip at 6.5 GB. The dev container's models move from `./models` to
  `/app/models`, as in the Docker images; the server lists the old folder at start so existing
  weights can be copied over. `docker-compose.yml` names its models volume
  `videoannotator-models`, so the dev container and Compose share one copy of the weights.

### Planned

- Queue position display for pending jobs
- Deterministic test fixtures with synthetic video generation
- Research workflow examples for JOSS paper
- Benchmark results and performance validation
- Additional contributor documentation improvements

## [1.5.0] - 2026-09-30

### Added

- **Create jobs from videos already on the server — `POST /api/v1/ingest`**: one request turns a
  server-side folder into a whole batch of jobs, with no upload. `POST /api/v1/jobs` takes one
  video per multipart request, which for a forty-video corpus means forty uploads streaming
  gigabytes through a browser to land somewhere else on the same disk. Ingested jobs *reference*
  the videos where they already are — nothing is copied — and are ordinary jobs in every other
  respect: they queue, report progress, cancel, retry, and share a `batch_id`. Deleting one
  removes its results and never the original video. Unusable files (empty, unreadable) are
  reported per file rather than failing the batch. `GET /api/v1/ingest/browse` lists the folders
  the server will read, so a client can offer a folder picker — a browser cannot discover a real
  filesystem path on its own. Gated three independent ways: admin-only (matching the
  extras-install precedent), loopback callers only, and confined to `VIDEOANNOTATOR_INGEST_ROOTS`
  (default: the server user's home directory), with paths fully resolved before the check so
  neither `..` nor a symlink can escape.

- **Batches are addressable as a unit**: `GET /api/v1/batches` lists every batch the server knows
  about (newest first, paginated) with the same aggregate `GET /api/v1/batches/{id}` returns for
  one, `GET /api/v1/jobs?batch_id=...` drills into a batch's member jobs, and
  `POST /api/v1/batches/{id}/cancel` cancels a whole batch in one call (reporting already-finished
  jobs as skipped rather than failing, mirroring batch-retry). Job submission also accepts a
  `batch_name`, surfaced on the job and on every batch summary. Together these mean a client no
  longer has to remember client-side which jobs it submitted together to show them as one thing:
  submitting 12 videos is one batch that survives a reload, a different browser, and a different
  machine — where before it was 12 unrelated job rows and no way to ask the server which of them
  belonged together. `GET /api/v1/jobs?unbatched_only=true` completes the picture by returning
  only jobs that belong to no batch (CLI submissions, and anything predating batch tagging), so a
  client showing "batches, plus anything ungrouped" doesn't have to filter a paginated list
  client-side — which silently hid ungrouped jobs whenever batched ones filled the page.
  Extends `specs/008-batch-group-workflow/`.

- **`GET /api/v1/auth/me`**: any authenticated caller can now check its own identity, including
  `is_admin` — the direct explanation for a `403 Administrator privileges required` from an
  admin-only endpoint (e.g. the extras-install API below), which previously had no way to be
  self-diagnosed from the frontend.
- **Self-service extras install API**: admins can now install a named pipeline extras group
  (`face`, `audio`, `scene`, `person`, `all`, ...) directly through the API —
  `POST /api/v1/pipelines/extras/{extra}/install` triggers it as a trackable background job
  (`GET /api/v1/pipelines/extras/install-jobs/{job_id}`), no terminal access required. A completed
  install needs a server restart to activate its pipeline(s); `GET /api/v1/pipelines` gained a
  top-level `restart_required` flag so a client can tell "installed, pending restart" apart from
  "still unavailable." Admin-only (`require_admin`, new — surfaces the `User.is_admin` column
  through the API auth layer for the first time), and the extras-group name is always validated
  against the running install's actual declared groups before anything runs. This is the write-side
  counterpart to `004-extras-based-install`'s existing read-only `available`/`install_hint` fields.
  See `specs/005-pipeline-extras-install/`. Backend-only — a `video-annotation-viewer` UI for this
  (locked pipeline cards, an Install action, a restart banner) is a separate, future spec in that
  project.

- **`vlm_annotation` pipeline**: per-frame classification/captioning via a locally-hosted
  vision-language model served by Ollama, driven by a user-supplied prompt. Every sample point is one
  independent, stateless model call. Supports `single_frame` and `frame_burst` (multi-image window)
  sampling modes. Gated behind a new `llm` extras group (`pip install videoannotator[llm]`). See
  `docs/development/vlm_annotation_pipeline.md` for the full writeup, config reference, and a
  step-by-step testing guide. Implements the `roadmap_v1.6.0.md` Phase 2 "Local LLM/VLM Backend" item.

### Changed

- `src/videoannotator/viewer_static/` (the vendored Video Annotation Viewer build served at
  `/viewer`) refreshed from the July 2026 v0.6.3 build to v0.7.0, picking up `vlm_annotation`
  pipeline display support, ELAN ground-truth comparison, and job-config form fixes. Also fixed a
  previously-unverified deep-linking bug this surfaced: direct navigation to any `/viewer/*` SPA
  route (not just the root) now correctly returns 200 and renders the app, via a proper
  `SPAStaticFiles` fallback (`api/main.py`) rather than a 404-with-app-shell-content workaround.

### Fixed

- **Face analysis saved frames with no face as full-frame faces**: DeepFace, run with
  `enforce_detection=False`, reports a frame with no face as one face covering the whole image,
  with confidence 0, and still assigns it an emotion, age and gender. The pipeline saved these as
  real detections with `score: 1.0`. They made up 143 of 255 face boxes in the v1.5.0
  end-to-end run. They're now dropped. The fallback path (used when analysis fails) also records
  each face's real detected box instead of a fixed `[0, 0, 100, 100]` placeholder.

- **First-run API key banner**: it now prints a one-click viewer-connect link and
  `videoannotator generate-token` for new keys. Before, it pointed at `localhost:8000` and at
  `python -m scripts.manage_tokens`, which pip installs don't include.

- `api/job_processor.py` (the job-execution path used by the API server's automatic background
  processor) instantiated pipeline classes with no config at all, silently ignoring any per-pipeline
  `config` submitted with a job — unlike `batch/batch_orchestrator.py`, which already passed it
  correctly. Any pipeline relying on non-default config submitted through the API (not just
  `vlm_annotation`) was affected.
- `scripts/start_server.sh` asked for an admin email/username on every restart, even when a
  database (and its admin account) already existed from a previous run — it now only prompts on a
  genuine first-time setup (no `videoannotator.db` yet), matching `setup-db`'s own idempotency.
- `scripts/start_server.sh`'s dependency sync used a bare `uv sync`, which defaults to an *exact*
  sync — every restart silently uninstalled any extras group (e.g. `face`, `audio`) that hadn't
  been named in that exact invocation's `--extra`/`SYNC_EXTRAS`, including one installed via the
  new self-service extras-install API above. Now runs with `--inexact` (additive-only), matching
  what a "restart to activate a newly-installed pipeline" workflow actually needs.
- `videoannotator generate-token` had no concept of admin at all — a brand-new user it created
  (e.g. re-issuing a viewer key with an email that didn't exactly match the original `setup-db`
  admin) was always non-admin, with no flag to change that and no way for the resulting client to
  find out why admin-only actions then failed. It now grants admin by default to a new user while
  the deployment is still single-user (0 or 1 existing users before this one — the common case of
  one person re-connecting the viewer to their own server), accepts an explicit `--admin`/
  `--no-admin` override in either direction (including promoting/demoting an existing user), and
  always prints the resulting admin status.
- Every server log line was printed twice (once formatted, once as `INFO:name:message`). A bare
  `logging.info()` at import time in `api/main.py` (and module-level `logging.warning()` calls in
  four pipeline modules) made Python install a default root handler, so `videoannotator.*`
  records were emitted by both it and our own handler. They now log through named loggers.
- `HUGGINGFACE_TOKEN` set in `.env` was ignored in the dev container: the container forwards
  host variables it doesn't have as empty strings, and `.env` never overrides an existing
  variable. `.env` values now fill variables that are set but blank (`config_env.load_env_file`).
- `OLLAMA_BASE_URL` in the dev container was the literal `http`: the devcontainer
  `${localEnv:NAME:default}` syntax cuts the default at its first colon. It is now set directly.
- `face_openface3_embedding` always failed inside the server with "OpenFace 3.0 not installed",
  although it was: OpenFace's modules run `argparse` on import, which rejected the server's own
  command-line arguments and exited. The import now runs with those arguments hidden, and the
  error states the real reason.

### Extras-Based Modular Install & Registry Refactor

Implements `specs/004-extras-based-install/` — moves heavy ML pipeline dependencies out of the
core install and into opt-in `pip` extras, and replaces the registry's hardcoded pipeline↔module
mapping with metadata-driven resolution.

#### Added

- **Per-pipeline-family extras**: `pip install videoannotator[scene]` (or `face`, `person`,
  `audio`, `face-laion`, `face-openface3`, `audio-laion`) now pulls in only that family's
  dependencies; a plain `pip install videoannotator` installs no torch, no ML pipelines at all.
  `videoannotator[all]` reproduces the pre-v1.5.0 "everything installed" behaviour.
- **`PipelineMetadata.requires_extras`**: new field (`list[str]`, default `[]`) read from each
  pipeline's YAML metadata; `module_path` is now a required field with no hardcoded fallback.
- **Graceful degradation**: pipelines whose extras aren't installed are omitted from
  `GET /api/v1/pipelines`/`videoannotator pipelines` by default (`?include_unavailable=true` /
  `--all` shows them with an `install_hint`); submitting a job for an unavailable pipeline returns
  `422` with the exact `pip install videoannotator[...]` command instead of a crash.
- **Migration message**: a v1.4.x config referencing a pipeline demoted out of the default install
  (`face_laion_clip`, `laion_voice`, `face_openface3_embedding`) gets a message naming the extras
  group and explaining it's "no longer installed by default as of v1.5.0", distinct from the
  generic unavailable-pipeline error.
- Install-matrix documentation in `docs/installation/INSTALLATION.md` covering per-use-case
  installs ("I want only scene labelling", "I want everything", "I want a slim API server").

#### Changed

- `registry/pipeline_loader.py`: removed `LEGACY_MAPPINGS`/`_infer_module_path`; pipeline classes
  now resolve purely from metadata (`module_path`), gated by a cheap
  `importlib.metadata`-based extras-availability check (no heavy imports at registry-load time).
- `Dockerfile.cpu`/`Dockerfile.gpu`/`Dockerfile.dev`: CPU/GPU production images build slim (no
  extras) by default; pass `--build-arg EXTRAS=<group[,group...]>` (or `EXTRAS=all`) for a
  pipeline-enabled image. The dev image installs `--extra all` by default (unchanged behaviour).
- Dropped the `numpy<2.0` pin; `numpy` now resolves per `numba`'s own declared ceiling (currently
  numpy 2.2.x) instead of a hand-maintained upper bound. Retired the now-redundant `numpy2-test`
  CI job — the default `test` job exercises numpy 2.x directly now that the pin is gone.

#### Fixed

- `face` extras group was missing `tf-keras`, which `deepface`'s `retinaface` backend requires
  alongside Keras-3-era `tensorflow`; without it, importing `face_pipeline` raised `ValueError`
  before any face-analysis code could run. Added `tf-keras>=2.15.0` to the `face` extras group.
- `videoannotator/utils/audio.py` did a module-level `import librosa`, and `librosa` is an
  `audio`/`audio-laion` extra, not a core dependency. Because `utils/__init__.py` re-exports
  `find_f0` from that module, and `cli.py`/`version.py` import `utils` at startup, **the entire
  CLI crashed with `ModuleNotFoundError: No module named 'librosa'` on any install without audio
  extras** — including `[scene]`-only installs, defeating the whole point of this feature. Caught
  via a real `pip install videoannotator[scene]` + `videoannotator pipelines list` run (quickstart
  §1). Made the `librosa` import lazy (moved inside `find_f0`, the only caller) since `find_f0`
  itself is unused elsewhere in the codebase.
- **`[tool.setuptools.package-data]` never declared `registry/metadata/*.yaml`** — only
  `viewer_static/**/*` was listed. Every pipeline's YAML metadata (`module_path`,
  `requires_extras`, etc.) was silently absent from any real (non-editable) install; the registry
  found **zero pipelines regardless of which extras were installed**. This was likely always true,
  but harmless before this phase because `LEGACY_MAPPINGS` gave the loader a hardcoded fallback
  `module_path` to fall back on. T013 removed that fallback, making the YAMLs a hard runtime
  dependency — so this became a full-outage regression the moment the registry went
  metadata-only. Caught via a real `pip install .[scene]` + `videoannotator pipelines` run
  reporting `[OK] Pipelines: 0 found`. Added `"registry/metadata/*.yaml"` to `package-data`;
  verified with `uv build --wheel` that all 9 metadata YAMLs are now present in the built wheel.
- `scene` extras group declared `scenedetect[opencv]`, pulling in `opencv-python` (the full/GUI
  build) redundantly alongside the `opencv-python-headless` already required at core — the exact
  duplicate-`cv2`-distribution problem the `face` extras group's own comment says to avoid. Also
  version-fragile: scenedetect 0.7 dropped the `opencv` extra name entirely, producing `WARNING:
  scenedetect 0.7 does not provide the extra 'opencv'` on install. scenedetect has no unconditional
  cv2 dependency of its own (only via that extra), so dropped it — core's `opencv-python-headless`
  already satisfies it at runtime. Caught during a real `pip install videoannotator[scene]` run.
- **The single biggest bug of this phase**: `videoannotator/pipelines/__init__.py` unconditionally
  imported every pipeline family at package-init time (`AudioPipeline`, `FaceAnalysisPipeline`,
  `LAIONFacePipeline`, `PersonTrackingPipeline`, `SceneDetectionPipeline`). Since Python always
  runs a parent package's `__init__.py` before any of its submodules, loading *any single*
  pipeline through the registry (`importlib.import_module("videoannotator.pipelines.scene_detection")`,
  etc.) forced every other family's heavy deps to import too — regardless of which extras were
  actually installed. In practice this meant **no pipeline could ever load successfully unless
  every extras group was installed simultaneously**, silently defeating this entire phase's reason
  for existing. `audio_processing/__init__.py` and `face_analysis/__init__.py` had the same bug one
  level down: eagerly importing `LAIONVoicePipeline` (needs `audio-laion`, not a subset of `audio`'s
  deps) and `LAIONFacePipeline` (needs `face-laion`'s torch/transformers, absent from plain `face`)
  alongside their same-extras-group siblings. Caught live: a real `[scene]` install's `job submit
  --pipelines scene_detection` failed server-side with `No module named 'librosa'` — from
  `scene_detection`, which has nothing to do with audio. Fixed all three `__init__.py` files with
  PEP 562 lazy (`__getattr__`-based) attribute resolution instead of eager imports, so importing one
  pipeline no longer drags in siblings from other extras groups. Also surfaced a genuine (not just
  packaging-level) coupling while fixing this: `LAIONFacePipeline` composes `FaceAnalysisPipeline`
  as its internal face-detector backend, so `face-laion` alone was never actually functional without
  `face`'s deepface stack — `pyproject.toml`'s `face-laion` group now depends on
  `videoannotator[face]`. Verified with a mocked-import harness simulating five slim-install
  scenarios (`scene`, `person`, `face`, `audio`, `face-openface3` — each with every *other* family's
  heavy deps blocked at `__import__` level) — all five now import cleanly. Full suite still green
  post-fix (1065 passed, 33 skipped) and noticeably faster (~4 min vs ~13 min) since test collection
  no longer forces every pipeline family's imports for every test file.
- Core declared `opencv-python-headless` unconditionally, while `face` (deepface/retina-face) and
  `person` (ultralytics/supervision) transitively force plain `opencv-python`, uncapped, from their
  own dependency declarations — so any `face`/`person` install ended up with both variants sharing
  the same `cv2` install path, a documented upstream footgun
  (github.com/opencv/opencv-python#note-1) that corrupts the compiled module. A real
  `face_laion_clip` job hit it live: `AttributeError: module 'cv2' has no attribute
  'CascadeClassifier'`. Worse, **removing one variant afterwards doesn't repair an
  already-corrupted venv** — the leftover `cv2/` directory stays broken (confirmed hitting the same
  corruption in this project's own dev venv mid-fix) until manually removed and reinstalled clean.
  Fixed by never declaring `opencv-python-headless` anywhere and standardizing on plain
  `opencv-python` project-wide. A second, independent bug surfaced immediately after: `opencv-python`
  5.0 (newer than this project's original unbounded `>=4.11.0.86` pin) **removed
  `cv2.CascadeClassifier` and all Haar-cascade data entirely**, replaced by the DNN-based
  `FaceDetectorYN` — `face_pipeline.py`'s "opencv" backend still uses the legacy API. Pinned
  `opencv-python<5.0` everywhere it's declared (`face`, `person`, `scene`, `face-openface3`);
  migrating to `FaceDetectorYN` is real follow-up work, not a dependency-pin fix.
- `scene_detection`'s CLIP-based scene classification failed with `too many values to unpack
  (expected 2)`: `scene_pipeline.py` called `open_clip`'s `model(image, text)` expecting the legacy
  2-tuple `(logits_per_image, logits_per_text)`; `open-clip-torch` 3.1.0 (unpinned upper bound)
  returns `(image_features, text_features, logit_scale)` instead — a real open_clip API drift, not
  a packaging issue. Fixed by computing the similarity logits directly
  (`logit_scale * image_features @ text_features.T`), matching open_clip's current usage pattern.
- `face_analysis`'s DeepFace "emotion" action logged repeated `No DNN in stream executor` warnings
  on GPU installs. Root cause: torch hard-pins `nvidia-cudnn-cu12==9.1.0.70` (no version range);
  `tensorflow` (deepface's transitive dependency) wants cuDNN `>=9.3.0.75` for GPU use via its own
  `[and-cuda]` extra — which nothing here installs, so it just borrows torch's older cuDNN instead
  and fails at runtime. These two pins can never both be satisfied in one venv (confirmed: no
  tensorflow release targets the exact patch torch pins), so "find a compatible tensorflow build"
  wasn't actually viable. Fixed by forcing TensorFlow onto CPU before `deepface` touches the GPU
  (`tf.config.set_visible_devices([], "GPU")`, called from `face_pipeline.py` before importing
  `deepface`) — this uses TensorFlow's own device-visibility API, not the `CUDA_VISIBLE_DEVICES` env
  var, so torch's own GPU usage (scene/person/face-laion's CLIP/YOLO models) is untouched. Verified:
  `torch.cuda.is_available()` still `True` post-fix; `DeepFace.analyze(..., actions=["emotion"])`
  completes cleanly with zero cuDNN warnings. Escape hatch:
  `VIDEOANNOTATOR_DEEPFACE_GPU=1` skips the forced-CPU behavior for anyone who's resolved the
  mismatch themselves (e.g. a matching system-wide CUDA/cuDNN install).

## [1.4.4] - 2026-07-08

### Modularity, Viewer Integration, and JOSS Resubmission

This release responds to JOSS pre-review feedback (openjournals/joss-reviews#10182, #10183) on install footprint and the relationship between VideoAnnotator and Video Annotation Viewer.

#### Added

- **Bundled viewer**: The FastAPI service now serves Video Annotation Viewer's static build at `/viewer`, same-origin and zero-config (`VIDEOANNOTATOR_ENABLE_VIEWER` to disable). VAV remains fully usable standalone.
- **Contract test**: Added `tests/contract/test_viewer_contract.py`, which validates VideoAnnotator's exporter output against VAV's actual Zod schemas.
- **Roadmap docs**: Added `docs/development/roadmap_v1.6.0.md` (plugin ecosystem, local LLM/Ollama backend) and rewrote `roadmap_v1.5.0.md` around the modularity spec (`specs/003-modular-pipeline-architecture`).

#### Fixed

- **Person-tracking contract gap**: COCO output was missing `person_id`/`person_label`/`label_confidence`/`labeling_method` when identity labeling was disabled, which VAV requires as non-optional; added sensible fallback defaults and corrected the pipeline's self-declared schema for `image_id`.
- **`setup-db` DetachedInstanceError**: `create_admin_user()` returned a detached SQLAlchemy ORM object after closing its session, raising `DetachedInstanceError` on the first command in the README quickstart; fixed with an explicit `db.refresh()`.
- **Hidden CLI commands**: The `if __name__ == "__main__"` guard sat before `validate-emotion`, `generate-token`, and `setup-db` were registered, hiding them from `python -m videoannotator.cli --help`; moved the guard to the end of the file.
- **First-run friction**: Torch/CUDA warmup ran lazily on the first `/api/v1/system/health` request (charging its ~20-40s cost to whichever client asked first, typically the viewer right after a fresh install); moved to a startup background task. Added a `/viewer-connect` bridge route so `setup-db`/`generate-token` can hand out a one-click login link instead of asking users to paste an API key into the viewer's Settings page.
- **Silent face-pipeline fallback**: `PipelineLoader.load_all_pipelines()` assigned the `face` alias to whichever variant imported successfully first, ignoring the stability field — if the stable DeepFace-based pipeline failed to load, `face` silently fell through to an experimental one instead of erroring. Candidates are now ranked stable > beta > experimental before the alias is assigned. `OpenFace3Pipeline.process()` also now fails fast with one clear error when `initialize()` has already failed, instead of one "not initialized" error per frame.

#### Documentation

- Fixed several stale version pins (`INSTALLATION.md` still titled "v1.2.0", `Docker.md`, `output_naming_conventions.md`).
- Added the interface figure to the combined JOSS paper and documented the `/viewer` integration and contract test as evidence of coordinated maintenance between VideoAnnotator and VAV.
- Corrected `CITATION.cff`, which was still stale at 1.4.2.

## [1.4.3] - 2026-05-27

### Installability and CI Green (JOSS #10182)

#### Fixed

- **Missing storage modules**: An unanchored `storage/` rule in `.gitignore` silently excluded `manager.py` and the `providers/` subpackage from the published package, breaking fresh-clone installs with `No module named videoannotator.storage.manager`.
- **CI matrix**: Restricted the CUDA torch index to Linux so `uv sync` succeeds on macOS/Windows; pinned torch/torchvision/torchaudio to the matched 2.6.0 release; fixed macOS storage-path test assertions (symlink resolution); marked the Windows CI leg non-blocking pending a known SQLite teardown locking issue.
- **Security scan**: Repaired the CI security-scan job (updated Trivy action, added SARIF write permission).
- **Tests**: Cleared pre-existing storage and audio-diarization test failures — `delete_job` now returns a bool found/not-found signal, and diarization tests updated to pyannote's current `token=` kwarg.

#### Changed

- Bumped `openai-whisper` to `>=20250625` (sdist-only).
- Repointed reviewer docs from the removed `scripts/verify_installation.py` to `videoannotator diagnose`.

#### Documentation

- Fixed ORCID format (bare 16-digit IDs) and added ByteTrack/CLIP DOIs for JOSS metadata checks.

## [1.4.2] - 2026-03-04

### JOSS Review Version

This release accompanies the JOSS submission of VideoAnnotator and its companion project Video Annotation Viewer.

#### Changed

- **CLIP migration**: Migrated scene-classification pipeline from `clip` to `open_clip`, using the LAION-2B pretrained `ViT-B-32` model for improved availability and reproducibility.
- **HuggingFace auth**: Updated diarization and Whisper pipelines to use the current `token` parameter instead of the deprecated `use_auth_token`.
- **Devcontainer**: Simplified forwarded-port list to the single default API port (18011).

#### Fixed

- **Database GUID handling**: Added defensive `try/except` in the `GUID` type decorator to gracefully handle malformed UUID values.
- **Diarization init**: Wrapped model loading in explicit error handling with a clear log message on failure.

#### Removed

- **Voice emotion baseline**: Removed `voice_emotion_baseline` pipeline metadata and associated tests (superseded by LAION EmoNet voice pipeline).

#### Documentation

- Added JOSS cover letter (`paper/cover_letter.md`).
- Updated paper bibliography version to v1.4.2.

## [1.4.1] - 2025-12-26

### Release Quality, Docs, and Developer Experience

#### Added
- **Container/Devcontainer**: Baked `hadolint` into Docker images and devcontainer so pre-commit hooks work reliably.
- **Dockerfiles**: Added `git-lfs` to CPU/GPU Dockerfiles for smoother model/asset workflows.

#### Changed
- **Documentation**: Consolidated the JOSS manuscript into `paper/paper.md` and replaced `docs/joss.md` with a pointer to avoid divergence.
- **Repository Hygiene**: Moved top-level helper scripts into organized subfolders under `scripts/` and updated imports to the `videoannotator.*` package namespace.
- **Entrypoints**: Updated `api_server.py` to act as a compatibility wrapper; documentation now recommends using the `videoannotator` CLI.
- **README**: Rationalized repeated setup/install instructions, fixed broken/non-links, and replaced hard-coded test/coverage claims with CI status.

#### Fixed
- **Docs**: Standardized examples on the canonical API port `18011` and corrected Docker run port mappings.
- **Docs**: Replaced placeholder `docs/usage/accessing_results.md` with a real results retrieval guide.

## [1.4.0] - 2025-12-15

### 🚀 Major Features - Flexible Storage & Enhanced Security

This release introduces a flexible storage system allowing artifact downloads and a robust database-backed authentication system.

#### Added
- **Flexible Storage**: New artifact download capabilities, including source video retrieval.
- **Authentication**: Migrated from file-based to database-backed authentication for improved security and scalability.
- **Artifacts API**: New endpoint `GET /api/v1/jobs/{id}/artifacts` to download job results as a ZIP archive.

#### Fixed
- **Artifact Downloads**: Ensured source video files are included in the downloaded artifact ZIP.

## [1.3.1] - 2025-12-07

### ⚡ Performance & Developer Experience

This patch release focuses on critical performance fixes for the API and improving the developer experience in cloud environments (Codespaces).

#### Fixed
- **Critical Performance**: Reduced `GET /api/v1/pipelines` response time from ~160s to <100ms by removing heavy module imports during listing.
- **Critical Performance**: Removed 1-second blocking delay in `GET /api/v1/system/health` by optimizing CPU usage checks.
- **CORS**: Fixed Cross-Origin Resource Sharing for development environments by correctly supporting wildcard origins with credentials.
- **API Routing**: Resolved timeouts and 307 Redirect loops caused by trailing slash inconsistencies in API routes.
- **Pipeline Discovery**: Fixed discovery issues for `face_laion_clip` and reduced log spam.
- **Dev Container**: Fixed build issues and normalized line endings for cross-platform compatibility.
- **Storage**: Fixed critical issues with video storage paths and cleanup logic.

#### Added
- **Documentation**: Added `docs/development/CORS_AND_AUTH_PROTOCOL.md` for frontend integration guidance.
- **CLI**: Added `setup-db` command for streamlined database initialization.

## [1.3.0] - 2025-10-31

### 🚀 Major Features - Production Reliability & Critical Fixes

This release addresses critical production blockers identified during client integration testing and establishes a solid foundation for JOSS publication.

#### Added

**🔧 Job Management & Concurrency Control**
- Job cancellation API endpoint (`POST /api/v1/jobs/{id}/cancel`) with `CancellationManager` for async task tracking
- `CANCELLED` job status with proper state machine transitions
- `MAX_CONCURRENT_JOBS` environment variable (default: 2) with worker queue enforcement
- Worker retry logic with exponential backoff
- Enhanced worker signal handling for graceful cancellation
- 24 comprehensive tests for cancellation (15 unit + 9 integration)

**💾 Persistent Storage System**
- Persistent storage implementation with `STORAGE_DIR` environment variable (default: `./storage`)
- Automatic directory structure creation (`uploads/`, `results/`, `temp/`, `logs/`)
- Storage cleanup module with configurable retention policies (`STORAGE_RETENTION_DAYS`)
- Dry-run mode and multiple safety checks to prevent data loss
- Audit logging for all storage operations
- 15 tests for storage paths and cleanup logic

**✅ Configuration Validation**
- Schema-based config validation using pipeline metadata
- Validation API endpoint (`POST /api/v1/pipelines/{name}/validate`)
- Field-level error messages with specific paths, types, and valid values
- Pre-flight validation integrated into job submission workflow
- `ConfigValidator` with comprehensive validation logic
- 49 tests (26 unit + 14 API + 9 job submission)

**🔒 Security Hardening**
- Secure-by-default configuration with `AUTH_REQUIRED=true`
- Automatic API key generation on first startup with database-backed token storage
- `videoannotator generate-token` CLI command for additional API keys
- CORS restrictions defaulting to `http://localhost:19011` (configurable via `ALLOWED_ORIGINS`)
- Frictionless CORS configuration for web client developers
- Security warnings logged on startup for insecure configurations
- Comprehensive security documentation suite (`docs/security/`)
- 15 tests (7 startup + 8 CORS)

**📦 Package Namespace Migration**
- Restructured to standard src layout (`src/videoannotator/`)
- Modern Python package structure following PEP 517/518 best practices
- All imports updated to `videoannotator.*` namespace
- Better test isolation and cleaner package boundaries
- Migration guide with automated migration script (`docs/UPGRADING_TO_v1.3.0.md`)
- 20 namespace tests (11 passing core functionality)

**🏥 Enhanced Diagnostics & Health Monitoring**
- Comprehensive diagnostic CLI commands:
  - `videoannotator diagnose system` (Python, FFmpeg, OS info)
  - `videoannotator diagnose gpu` (CUDA, device info, memory)
  - `videoannotator diagnose storage` (free space, write permissions)
  - `videoannotator diagnose database` (connectivity, schema version)
  - `videoannotator diagnose all` (combined report)
- Enhanced health endpoint (`/api/v1/system/health?detailed=true`) with:
  - GPU compute capability detection and compatibility warnings
  - Worker status and active job count
  - Storage diagnostics with disk space warnings
  - Database health checks
  - Pipeline registry status
- ASCII-safe output with `--json` flag for scripting
- Exit codes: 0=pass, 1=errors, 2=warnings
- 15 diagnostic tests + 22 health endpoint tests

**⚙️ Environment Configuration System**
- Comprehensive environment variable configuration module (`src/videoannotator/config_env.py`)
- 19 configurable options including:
  - `STORAGE_DIR`, `STORAGE_RETENTION_DAYS`
  - `MAX_CONCURRENT_JOBS`
  - `AUTH_REQUIRED`, `ALLOWED_ORIGINS`
  - `RETRY_BASE_DELAY`, `RETRY_MAX_DELAY`, `RETRY_JITTER`
  - Database, logging, and pipeline configuration
- Complete documentation at `docs/usage/environment_variables.md`
- Updated `.env.example` with all options
- 19 passing configuration tests

**🐛 Critical Bug Fixes**
- Fixed broken import paths causing "No pipeline classes available" errors
- Added missing pipeline metadata (speaker_diarization, speech_recognition, face_analysis, LAION voice)
- Fixed unit test and integration test imports to use videoannotator package paths
- Resolved pipeline name resolution failures

**📊 API Enhancements**
- Video metadata in job responses (filename, size, duration)
- Disabled trailing slash redirects for better API compatibility
- Job error messages exposed in API responses
- Standardized `ErrorEnvelope` with consistent structure across all endpoints:
  - Fields: `code`, `message`, `detail`, `hint`, `field`, `timestamp`
  - Unified exception handlers (VideoAnnotatorException, APIError)
  - 6 integration tests for error format consistency

**📚 JOSS Publication Requirements**
- Installation verification script (`scripts/verify_installation.py`) with 30 tests
  - Progressive environment validation (Python, FFmpeg, imports, database, GPU, video processing)
  - Platform detection (Linux, macOS, Windows, WSL2)
  - ASCII-safe output with exit codes
- Test coverage validation system (`scripts/validate_coverage.py`)
  - Module-specific thresholds: API (90%), pipelines (80%), database (85%), storage (85%)
  - HTML and XML report generation
  - Comprehensive documentation (`docs/testing/coverage_report.md`)
- Enhanced API endpoint documentation
  - Comprehensive docstrings with curl examples for all major endpoints
  - Detailed request/response examples in Swagger UI
  - Success and error response examples
- JOSS reviewer documentation
  - Quick start guide (`docs/GETTING_STARTED_REVIEWERS.md`) with <15 minute evaluation
  - Comprehensive troubleshooting guide (`docs/installation/troubleshooting.md`)
  - Security configuration guide (`docs/security/`)
- Made `scripts/` a proper Python package for cleaner imports

**📖 Documentation Improvements**
- `docs/UPGRADING_TO_v1.3.0.md` - Complete migration guide
- `docs/archive/v1.3.0/V1.3.0_CLIENT_UPDATE.md` - Client team integration notes (archived)
- `docs/archive/2025/API_IMPROVEMENTS_2025-10-30.md` - API enhancement details (archived)
- `docs/archive/2025/CORS_IMPROVEMENTS_OCT2025.md` - CORS configuration guide (archived)
- `docs/archive/2025/CLIENT_TEAM_UPDATE.md` - Updated client integration info (archived)
- `docs/development/PRE_COMMIT_GUIDE.md` - Pre-commit hook guidance
- `docs/development/scripts_inventory.md` - Scripts audit and documentation
- Enhanced `README.md` and getting started guides

### Changed

- **BREAKING**: Package namespace changed to `videoannotator.*` (migration guide provided)
- **BREAKING**: Authentication now required by default (`AUTH_REQUIRED=true`)
- **BREAKING**: CORS restricted to localhost by default (`ALLOWED_ORIGINS=http://localhost:19011`)
- Default storage moved from `/tmp` to `./storage` for persistence
- All curl examples in documentation updated with Authorization headers
- API version updated to 1.3.0-dev during development

### Fixed

- Pipeline registry validation and name resolution failures
- Import path issues preventing pipeline loading
- Data loss risk from ephemeral `/tmp` storage
- Runaway jobs continuing after delete request
- Invalid configurations passing validation
- Inconsistent error formats across endpoints
- Test import errors across unit and integration tests

### Migration Guide

See `docs/UPGRADING_TO_v1.3.0.md` for detailed migration instructions including:
- Import path updates for `videoannotator.*` namespace
- Environment variable configuration
- API authentication setup
- Storage migration from temp to persistent directories

### Testing

- **Total**: 234 tests passing across all modules
- **Coverage**: Meeting module-specific thresholds (80-90%)
- **New Tests**:
  - 24 cancellation tests
  - 49 validation tests
  - 15 security tests
  - 20 namespace tests
  - 15 diagnostic tests
  - 22 health endpoint tests
  - 30 installation verification tests
  - 19 configuration tests

### Documentation

- 10+ new documentation files
- Complete API documentation with examples
- Security configuration guide
- JOSS reviewer quick start
- Troubleshooting guide
- Migration guide
- Environment variables reference

### 🧪 Test Suite Improvements

**Major Testing Infrastructure Enhancements**
- Improved test suite from 607 passing (79.6%) to 720 passing (94.4%) - **+113 tests fixed**
- Created comprehensive test fixtures infrastructure:
  - Real test media: `tests/fixtures/audio/test.wav` (1.4MB speech audio)
  - Real test video: `tests/fixtures/video/test.mp4` (825KB)
  - Fixtures documentation and recording guidelines
- Fixed integration tests to use real audio instead of synthetic sine waves
- Installed ffmpeg system-wide and added to all Dockerfiles
- Updated conftest.py to prefer real media when available, fall back to synthetic for unit tests

**Test Fixes**
- Fixed 5 database permission tests (removed unnecessary skip decorators)
- Fixed 4 size_analysis config tests (updated to match actual implementation structure)
- Fixed 6 enhanced logging tests (removed emoji for Windows compatibility)
- Fixed 1 pipeline spec documentation test (namespace + regeneration)
- All integration tests now work with real media files

**Test Infrastructure**
- 18 legitimate skipped tests (external dependencies, future features)
- 25 remaining failures (complex integration tests, non-blocking)
- Exceeds 95% passing target (697) by 23 tests

### Acknowledgments

Special thanks to the Video Annotation Viewer team for extensive integration testing that identified critical production issues addressed in this release.

## [1.2.2] - 2025-09-18

### Changed

- Uniform absolute import normalization across API, pipelines, storage, auth, exporters, and CLI to eliminate fragile `src.` and relative (`..`) paths after previous layout adjustments.
- CLI server invocation now targets `api.main:app` directly (removing stale `src.` reference) improving reliability of `videoannotator server`.
- Restored and merged accidentally truncated `docs/archive/development/roadmap_v1.3.0.md` content; added explicit "Package Layout Normalization" technical debt section without loss of prior feature timeline, risks, or metrics.
- Updated Windows console output in version/dependency reporting to ASCII-safe tags only (reinforcing earlier 1.2.1 patch policy) – ensured no reintroduction of emojis in modified modules.

### Added

- Status annotations in the v1.2.1 roadmap marking tasks as COMPLETED / DEFERRED / PARTIAL to synchronize roadmap with actual delivered scope.
- Explicit release date + version bump in `src/version.py` for 1.2.2.
- Technical debt narrative enumerating upcoming packaging namespace migration (planned for v1.3.0) and associated deprecation shim strategy.

### Fixed

- Server startup failure (`ModuleNotFoundError: No module named 'src'`) caused by inconsistent import paths after flattening; all runtime imports now resolvable when installed in editable or built form.
- Documentation integrity regression where large sections of v1.3.0 roadmap were temporarily overwritten; fully restored from history.

### Migration / Guidance

- No API surface changes. Downstream code referencing `src.` prefixes should be updated to plain absolute module imports (e.g. `from api.main import app`).
- Future v1.3.0 namespace migration will introduce `videoannotator.*` package paths; current absolute imports chosen to minimize churn (deprecation shims will map old paths temporarily).

### Internal / Tooling Notes

- Consolidated import approach reduces risk of duplicate module objects under mixed relative/absolute resolution, aiding forthcoming plugin/registry enhancements.
- Roadmap adjustments documented to prevent silent scope shrinkage in strategic planning artifacts.

### Testing / Validation

- Smoke import test: `import api.main, pipelines.base_pipeline, exporters.native_formats` succeeds post-normalization.
- API key optional validation behavior unchanged; 401 still returned only for explicitly invalid provided keys.

### Backward Compatibility

- Fully backward compatible at API & CLI command level; only internal import paths refactored. Any third-party code using undocumented relative imports must adjust.

### Rationale

- Establishes a clean, predictable import baseline before larger v1.3.0 restructuring (namespaced package, extras, plugin hooks) to reduce compounded technical debt.

## [1.2.1] - 2025-09-17

### Added

- Pipeline Registry: YAML-driven pipeline metadata under `src/registry/metadata/` dynamically exposed via `/api/v1/pipelines` (single source of truth).
- Extended Taxonomy Fields: `pipeline_family`, `variant`, `tasks`, `modalities`, `capabilities`, `backends`, optional `stability` replacing the former coarse `category` concept.
- Auto-generated Pipeline Specification: `docs/pipelines_spec.md` produced by `scripts/generate_pipeline_specs.py` (regenerate to update docs; diffs signal drift).
- Emotion Output Format Specification: Standard segment-based JSON schema at `docs/specs/emotion_output_format.md` for emotion-recognition task outputs.
- New Pipelines Registered: `face_openface3_embedding`, `face_laion_clip`, `voice_emotion_baseline` (with combined speech-transcription + emotion-recognition tasks).
- CLI Enhancements: `videoannotator pipelines` now supports `--json`, `--detailed`, and markdown table output.
- API Enhancements: `/api/v1/pipelines` and `/api/v1/pipelines/{name}` now return full metadata including `display_name` and all taxonomy arrays.
- Standard Error Envelope: Introduced `APIError` with consistent JSON structure (`error.code`, `error.message`, `error.hint`) across pipeline + job endpoints.
- Health Enrichment: `/api/v1/system/health` now includes pipeline count, capped name list, uptime_seconds, and explicit embedded job queue status.
- Error Handling Tests: Added unit test ensuring 404 pipeline detail uses standardized envelope.
- CLI Emotion Validation: Added `videoannotator validate-emotion` command for schema checking `.emotion.json` outputs.
- Output Naming Conventions Spec: Canonical file naming patterns documented at `docs/specs/output_naming_conventions.md` (frozen for v1.2.x).
- Emotion Validator Utility: Lightweight schema validator in `src/validation/emotion_validator.py` with tests ensuring emotion JSON conformance.

### Changed

- Deprecated Single `category` Field: Replaced by multi-dimensional taxonomy (no longer emitted in API; remove any downstream reliance on it).
- Documentation Alignment: README and release notes now direct users to `/api/v1/pipelines` and `docs/pipelines_spec.md` instead of hard-coded lists.
- Canonical Discovery: All pipeline listings and attributes should be consumed from the API or generated spec, not ad hoc YAML enumeration in user code.
- CLI Versioning: CLI now derives version from single source `src/version.py` (removed hardcoded API version strings).
- OpenFace 3.0 Import Safety: Converted eager OpenFace imports to lazy loading in `openface3_pipeline` to prevent argparse side-effects and enable test collection without OpenFace installed.

### Migration / Guidance

- If prior tooling referenced `category`, map logic to one or more of: `tasks`, `modalities`, or `pipeline_family` depending on intent.
- Update any scripts that enumerated pipelines manually to call: `videoannotator pipelines --json` for stable machine parsing.
- To regenerate the pipeline spec after adding/editing metadata: run the provided generation script (see header comments in `scripts/generate_pipeline_specs.py`).
- Emotion analysis consumers should validate outputs against the documented schema instead of reverse-engineering per-pipeline fields.

### Notes

- These changes prepare the groundwork for richer capability/resource descriptors planned for v1.3.0 without introducing breaking runtime behaviors in existing pipelines.
- All additions are backward compatible except for removal of the legacy `category` field; no other API contracts changed.

#### Patch Update (Light Stabilization - Auth & Logging)

Date: 2025-09-17 (post initial 1.2.1 feature merge)

Added:

- Optional legacy API key validation helper (`validate_optional_api_key`) enforcing 401 on explicitly invalid `va_` style keys while preserving anonymous access for endpoints that allowed it.

Changed:

- Replaced runtime and test console emojis with ASCII tags (`[OK]`, `[WARNING]`, `[ERROR]`) in `version.py`, `coco_validator.py`, person tracking pipeline logging, and integration test prints for Windows console compatibility.
- Injected conditional auth dependency into job endpoints (no behavior change for anonymous requests unless an invalid key is supplied).

Documentation:

- Appended "Technical Debt & Deferred Stabilization Items" section to `docs/archive/development/roadmap_v1.3.0.md` enumerating deferred heavier tasks (BatchStatus semantics, retry backoff policy, pipeline config defaults, synthetic video fixtures, storage lifecycle cleanup, Whisper CUDA fallback test adjustments, error envelope taxonomy, registry extensions, residual emoji cleanup, auth follow-up tests).

Testing / Validation:

- Targeted integration tests confirm: invalid API key now returns 401; anonymous job submission paths unaffected; no remaining emoji assumptions in modified tests.

Backward Compatibility:

- No breaking API changes; only invalid provided API keys now correctly rejected. Anonymous behavior unchanged where previously permitted.

Rationale:

- Scope intentionally limited to low-risk hardening and Windows-safe output formatting ahead of broader v1.3.0 feature work.

## [1.2.0] - 2025-08-26

### 🚀 Major Features - Production-Ready API System

#### Added

- **🎯 Modern FastAPI Server**: Complete REST API with interactive documentation at `/docs`
- **⚡ Integrated Background Processing**: Built-in job processing system - no separate worker processes needed
- **🛠️ Modern CLI Interface**: Comprehensive `uv run videoannotator` command-line tools for server and job management
- **📊 Real-time Job Status**: Live job tracking with detailed progress updates and results retrieval
- **🔄 Async Job Processing**: Handle multiple video processing jobs simultaneously
- **🌐 Cross-platform API**: RESTful endpoints compatible with Python, JavaScript, R, and any HTTP client

#### Enhanced Architecture

- **🏗️ API-First Design**: All pipelines accessible through standardized HTTP endpoints
- **📋 Job Management System**: Complete job lifecycle with submit → status → results workflow
- **🔧 Configuration API**: Validate and manage pipeline configurations via API
- **📁 File Management**: Secure video upload, processing, and result file downloads
- **🔐 Authentication Ready**: JWT token infrastructure for secure API access

#### Modern Development Stack

- **📦 uv Package Manager**: Migrated from pip to uv for 10x faster dependency management
- **🧹 Ruff Integration**: Modern linting and formatting with Ruff (replaces Black, isort, flake8)
- **🐳 Fixed Docker Support**: Resolved build issues with proper file copying and modern license formats
- **📖 DeepWiki Integration**: Interactive documentation available at deepwiki.com/InfantLab/VideoAnnotator

### 🛠️ API Endpoints & Usage

#### Core Job Management

```bash
# Submit video processing job
POST /api/v1/jobs/
# Monitor job status
GET /api/v1/jobs/{job_id}
# Retrieve detailed results
GET /api/v1/jobs/{job_id}/results
# Download specific pipeline outputs
GET /api/v1/jobs/{job_id}/results/files/{pipeline}
```

#### System Management

```bash
# Health check and server info
GET /health
GET /api/v1/debug/server-info
# List available pipelines
GET /api/v1/pipelines
# Configuration validation
POST /api/v1/config/validate
```

#### Modern CLI Commands

```bash
# Start integrated API server
uv run videoannotator server --port 8000

# Job management via CLI
uv run videoannotator job submit video.mp4 --pipelines scene,person,face
uv run videoannotator job status <job_id>
uv run videoannotator job results <job_id>
uv run videoannotator job list --status completed

# System information
uv run videoannotator info
uv run videoannotator pipelines --detailed
```

### 📚 Documentation & User Experience

#### Updated Documentation

- **📖 Complete Documentation Refresh**: Updated all docs for v1.2.0 with modern API patterns
- **🧭 Navigation System**: Added consistent navigation bars across all documentation files
- **🎮 Interactive Examples**: Updated demo_commands.md with modern CLI and API usage patterns
- **🔗 Cross-references**: Fixed all internal documentation links with proper relative paths
- **📋 API Reference**: Complete API documentation with request/response examples

#### Migration from Legacy Patterns

- **Replaced**: Old `python demo.py` patterns → Modern `uv run videoannotator` CLI
- **Updated**: Direct pipeline usage → API-first architecture examples
- **Enhanced**: Configuration examples with modern YAML structure
- **Improved**: Getting started guide with 30-second setup process

### 🔧 Technical Improvements

#### Development Workflow

- **⚡ Fast Package Management**: uv provides 10-100x faster dependency resolution
- **🧹 Unified Tooling**: Single Ruff command replaces multiple linting/formatting tools
- **🏗️ Modern Build System**: Updated pyproject.toml with modern license format and dependency groups
- **🐳 Container Optimization**: Fixed Docker builds with proper source file copying

#### Infrastructure

- **🔄 Integrated Processing**: Background job processing runs within API server process
- **📊 Status Tracking**: Real-time job status updates with detailed pipeline progress
- **🗄️ Database Integration**: SQLite-based job storage with full CRUD operations
- **🔐 Security Framework**: JWT authentication ready for production deployment

### 🛡️ Compatibility & Migration

#### Breaking Changes

- **CLI Interface**: Legacy `python demo.py` replaced with `uv run videoannotator` commands
- **Configuration**: Updated to API-first workflow - direct pipeline usage now for development only
- **Dependencies**: Requires uv package manager for optimal performance

#### Migration Path

```bash
# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh  # Linux/Mac
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows

# Update existing installation
uv sync  # Fast dependency installation
uv sync --extra dev  # Include development dependencies

# Start using modern API server
uv run videoannotator server  # Replaces old direct processing
```

#### Backward Compatibility

- **✅ Pipeline Architecture**: All pipelines remain fully functional with same output formats
- **✅ Configuration Files**: Existing YAML configs work with new API system
- **✅ Output Formats**: JSON schemas unchanged - existing analysis code continues working
- **✅ Docker Support**: Updated containers with same functionality

### 🎯 Production Readiness

#### Deployment Features

- **🚀 Single Command Startup**: `uv run videoannotator server` starts complete system
- **📊 Health Monitoring**: Built-in health endpoints for system monitoring
- **🔄 Graceful Shutdowns**: Proper cleanup of background processes and resources
- **📱 API Documentation**: Auto-generated OpenAPI/Swagger documentation
- **🐳 Container Support**: Fixed Docker builds for both CPU and GPU deployment

#### Performance & Reliability

- **⚡ Fast Startup**: Models load on-demand, reducing initial startup time
- **🔄 Concurrent Processing**: Handle multiple video jobs simultaneously
- **💾 Resource Management**: Proper cleanup prevents memory leaks
- **🛡️ Error Recovery**: Robust error handling with detailed status reporting

### 🧪 Quality Assurance

#### Testing & Validation

- **✅ Comprehensive API Testing**: Full test coverage for job management and processing workflows
- **✅ Integration Testing**: End-to-end tests with real video processing
- **✅ Docker Validation**: Verified container builds and deployments
- **✅ Documentation Accuracy**: All examples tested and validated for v1.2.0

#### Development Standards

- **🧹 Modern Code Quality**: Ruff-based linting and formatting with consistent style
- **📋 Type Safety**: Maintained mypy type checking across codebase
- **📊 Test Coverage**: High test coverage maintained across API and processing layers

## [1.1.1] - 2025-08-04

### Fixed

- **PyTorch Meta Tensor Errors**: Fixed "Cannot copy out of meta tensor" errors in face analysis and audio pipelines by implementing proper `to_empty()` fallback handling
- **Person Pipeline Model Corruption**: Added robust error recovery for "'Conv' object has no attribute 'bn'" errors with automatic model reinitialization
- **Batch Processing Stability**: Enhanced error handling and recovery mechanisms across all pipelines

### Improved

- **Logging System**: Suppressed verbose debug output from ByteTracker, YOLO, and numba for cleaner batch processing logs
- **Performance Optimization**: Pre-initialize all pipelines during setup instead of lazy loading for each video, significantly improving batch processing speed
- **GPU Memory Management**: Added proper cleanup methods with CUDA cache clearing and resource management
- **Error Recovery**: Implemented automatic model reinitialization when corruption is detected during processing

### Changed

- **Pipeline Initialization**: Models now load once during VideoAnnotator initialization rather than per-video for better batch performance
- **Memory Management**: Added destructor and cleanup methods to prevent GPU memory leaks during batch processing

## [1.1.0] - 2025-08-04

### Added - PersonID System

- **PersonIdentityManager** for consistent person identification across pipelines
- **Automatic labeling system** with size-based and spatial heuristics for person role detection
- **Face-to-person linking** across all face analysis pipelines using IoU matching
- **Person identity configuration** via `configs/person_identity.yaml`
- **Comprehensive test suite** for person identity functionality in `tests/test_phase2_integration.py`
- **Command-line tools** for person labeling and validation in `scripts/` directory

### Added - OpenFace 3.0 Integration

- **OpenFace 3.0 pipeline** with comprehensive facial behavior analysis
- **98-point facial landmarks** (2D and 3D coordinates)
- **Facial Action Units (AUs)** intensity and presence detection
- **Head pose estimation** with rotation and translation parameters
- **Gaze direction tracking** and eye movement analysis
- **COCO format output** for annotation tool compatibility
- **Demo scripts** showcasing full OpenFace 3.0 capabilities

### Added - LAION Face & Voice Pipelines

- **LAION Face pipeline** with CLIP-based face analysis and emotion detection
- **LAION Voice pipeline** with advanced voice emotion recognition
- **40+ emotion categories** for comprehensive emotional analysis
- **Multimodal emotion analysis** combining face and voice modalities
- **High-precision embeddings** for research applications

### Enhanced

- **All face analysis pipelines** now support person identity linking
- **Person tracking pipeline** exports consistent person IDs in COCO format
- **Cross-pipeline data sharing** through standardized person tracks files
- **COCO format compliance** with industry-standard annotation fields
- **Configuration system** extended with person identity settings
- **Testing framework** enhanced with integration and performance tests

### Changed

- **Documentation consolidation**: PersonID phase completion files merged into main documentation
- **File organization**: Legacy backup files and duplicates removed
- **Test structure**: All tests properly organized in `tests/` directory with pytest framework

### Fixed

- **Legacy file cleanup**: Removed backup files and duplicates (`speech_pipeline_backup.py`, etc.)
- **Documentation consistency**: Updated all docs to reflect current implementation status
- **Test organization**: Moved standalone test files to proper test directory structure

## [1.0.0] - 2025-01-09

### Added

- Initial release of modernized VideoAnnotator
- Complete pipeline architecture implementation
- Comprehensive documentation and examples
- Full testing suite with unit, integration, and performance tests
- Docker support for development and production
- CI/CD pipeline with automated testing and deployment

## [0.3.0] - 2024-12-01 (Legacy)

### Added

- Basic video annotation capabilities
- Jupyter notebook examples
- Initial audio processing features

### Changed

- Improved video processing performance
- Updated dependencies

### Fixed

- Various bug fixes and stability improvements

## [0.2.0] - 2024-10-01 (Legacy)

### Added

- Face detection and analysis
- Person tracking capabilities
- Data visualization tools

### Changed

- Refactored code organization
- Updated documentation

### Fixed

- Memory usage optimization
- Cross-platform compatibility

## [0.1.0] - 2024-08-01 (Legacy)

### Added

- Initial project structure
- Basic video processing
- Scene detection capabilities
- Audio extraction
- Data annotation framework

---

## Migration Guide

### From v0.x to v1.0.0

The v1.0.0 release introduces significant architectural changes. Here's how to migrate:

#### Configuration Changes

**Old (v0.x):**

```python
# Direct pipeline initialization
from src.processors.video_processor import VideoProcessor

processor = VideoProcessor(config_dict)
```

**New (v1.0.0):**

```python
# Modern pipeline architecture
from src.pipelines import SceneDetectionPipeline

pipeline = SceneDetectionPipeline(config)
```

#### API Changes

**Old:**

```python
# Direct method calls
results = processor.process_video(video_path)
```

**New:**

```python
# Standardized pipeline interface
results = pipeline.process(video_path, start_time=0, end_time=None)
```

#### Configuration Format

**Old:**

```python
# Python dictionary configuration
config = {"video_settings": {"fps": 30}, "audio_settings": {"sample_rate": 16000}}
```

**New:**

```yaml
# YAML configuration
video:
  fps: 30
audio:
  sample_rate: 16000
```

#### CLI Changes

**Old:**

```bash
python process_video.py --video video.mp4 --output output/
```

**New:**

```bash
python main.py --input video.mp4 --output output/ --config configs/default.yaml
```

### Breaking Changes

1. **Pipeline Architecture**: Complete rewrite of processing pipelines
2. **Configuration System**: Moved from Python dictionaries to YAML files
3. **CLI Interface**: New unified command-line interface
4. **Output Formats**: Standardized output schemas
5. **Dependencies**: Updated to modern ML libraries

### Deprecation Notices

- Legacy processor classes will be removed in v2.0.0
- Python dictionary configuration deprecated in favor of YAML
- Old CLI scripts will be removed in v2.0.0

### Upgrade Path

1. **Update Dependencies**: `pip install -r requirements.txt`
2. **Convert Configuration**: Use new YAML format
3. **Update Code**: Migrate to new pipeline architecture
4. **Test Integration**: Run comprehensive tests
5. **Update Documentation**: Review API changes

For technical specifications, see the [Pipeline Specs](docs/usage/pipeline_specs.md).

---

## Contributors

Special thanks to all contributors who helped shape VideoAnnotator:

### Core Team

- Development Team - Core architecture and implementation
- Research Team - Algorithm development and optimization
- Documentation Team - Comprehensive documentation and examples

### Community Contributors

- Bug reports and feature requests
- Code contributions and improvements
- Documentation improvements
- Testing and validation

### Acknowledgments

This project builds upon the excellent work of:

- [BabyJokes](https://github.com/InfantLab/babyjokes) - Original research foundation
- Open source computer vision and machine learning communities
- Contributors to the libraries and tools we depend on

---

For more information about releases and changes, see the [GitHub Releases](https://github.com/your-org/VideoAnnotator/releases) page.

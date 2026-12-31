# 🚀 VideoAnnotator v1.7.0 Development Roadmap

> **New 2026-10-17.** The public release moved here from v1.6.0 (Caspar): the viewer is redesigned
> first, so what is announced and piloted is what stays. v1.6.0 is now a quiet consolidation
> release ([`roadmap_v1.6.0.md`](roadmap_v1.6.0.md)). The plugin plan that was v1.7.0 is now
> [`roadmap_v1.8.0.md`](roadmap_v1.8.0.md). Phases moved from v1.6.0 keep their text and history.

## Release Overview

VideoAnnotator v1.7.0 is the **Public Release**: the first version we announce to the developmental
research community, with a tutorial, mailing-list posts and a webinar, and the first with the
redesigned viewer.

**Main Goal**: an outside lab can go from install to results in R or Python, on its own videos,
without help, and a researcher new to AI video analysis can ask questions of a video and get
systematic answers without help.
**Target Release**: week of 2026-11-23. The pilot follows the public release (Caspar,
2026-11-23): its feedback sets v1.7.x, it is not a gate on v1.7.0.
**Current Status**: **Released 2026-12-18** (tag `v1.7.0`). Developed on `1.7-dev` from 2026-10-18. Phase 1: viewer design done
(spec 023); specs 027–029 built 2026-10-19 to 2026-10-21, each with a walk-through or check by a
person still to do (see Phase 1); movement metrics moved to a v1.7.x point release (2026-12-10). Phase 2 (connectors) built
2026-10-24 (spec 033), checked against fake servers built from the servers' docs; walk-through with
real servers still to do (`specs/033-model-connectors/checks.md`). UAT and refinement of the
built viewer started 2026-10-26 ([`uat_v1.7.0.md`](uat_v1.7.0.md)). Phase 7 done 2026-12-18: the audit's chores, then spec 032
(journeys, release checks, API fuzzing, the coverage floor at 80%, the weekly mutation report).
**Prerequisites**: v1.6.0 tagged. Done 2026-10-18.

---

## 🎯 Core Principles

v1.6.0's principles, plus:

- ✅ **Call things what they are** (spec 023 Decision 1): a video is a video, a folder a folder; the
  viewer doesn't show the API's words.
- ✅ **Nothing to set up before the first result.** Projects and workflows are offered after the
  fact, never required (spec 023 Decisions 2 and 5).
- ✅ **Pilot on what was announced**: the released v1.7.0, after launch.

---

## 📋 v1.7.0 Deliverables

### Phase 1: Viewer Overhaul

Design: [`specs/023-viewer-overhaul`](../../specs/023-viewer-overhaul/spec.md) (inventory, comparable
tools, decisions, journeys). Built by, in order:

- [x] [`specs/027-ask-ai`](../../specs/027-ask-ai/spec.md): the VLM window. First answer in under a
      minute, prompt history never lost, sampling shown on the timeline, a live local/remote
      badge; the pipeline gains frame spacing, ranges and answers as they come. Built 2026-10-19
      ([checks](../../specs/027-ask-ai/checks.md)); walk-through with a vision model done
      2026-12-10 (rounds 1–2); SC-001 and SC-005 with first-time users go to the pilot.
- [x] [`specs/028-video-page`](../../specs/028-video-page/spec.md): lanes as controls, one row per
      person or speaker, zoom, the data table beside the video, the run per lane, notes;
      streamed, with no folder question. Built 2026-10-20
      ([checks](../../specs/028-video-page/checks.md)); the browser walk-through done
      2026-12-10 (rounds 1–2). The old player is gone (029 finished its T056).
- [x] [`specs/029-videos-and-projects`](../../specs/029-videos-and-projects/spec.md): one Videos page
      with folders and projects (from saved datasets), settings projects remember, workflows
      (from presets), the new nav, help in context. Takes over v1.6.0's Phase 6 (corpus
      overview). [`specs/010-corpus-analysis-foundations`](../../specs/010-corpus-analysis-foundations/spec.md)'s
      rest (label distribution, ELAN agreement) is deferred to v1.8.0 (2026-10-28). Built 2026-10-21
      ([checks](../../specs/029-videos-and-projects/checks.md): walk-through done in a browser;
      SC-001 with a first-time user and the pilot journeys after the release).
- [ ] Movement metrics, **in a v1.7.x point release, not v1.7.0** (decided 2026-12-10; spec to
      write; pulled forward from v1.8.0 Phase 3): simple
      per-person measures computed on the server, such as average frame-to-frame deltas of pose
      keypoints, added to the output additively and shown as numeric lanes on the Video page.
      Replaces the person-box-area lane as the movement view.
- [ ] **UAT and refinement** (from 2026-10-26): Caspar uses the built viewer end to end; what
      he finds is fixed as refinement on `1.7-dev`, not as new specs. The walk-throughs are done
      (027 T068, 028 T062, and 033 T055 with Ollama, 2026-12-10). Log: [`uat_v1.7.0.md`](uat_v1.7.0.md).
      The walk-throughs and 029 SC-001 as one checklist (2026-12-10):
      [`walkthrough_v1.7.0.md`](walkthrough_v1.7.0.md) (round 2; round 1, with its answers, in [`archive/`](archive/walkthrough_v1.7.0_round1.md)). The first-time-user check (029 SC-001) and llama.cpp, a hosted key and vLLM (033) come after the release (decided 2026-12-10).
- Researchers try the design through pilot feedback after release, not before (spec 023,
  clarified 2026-10-19).

---

### Phase 2: Connectors (was v1.6.0 Phase 5a)

Built as spec 033 (2026-10-24); the walk-through with real servers is still to do.

- [x] **OpenAI-compatible connector** alongside the Ollama one (`backends: [ollama,
      openai_compatible]`), moved here from the plugin plan (now v1.8.0). One client covers Ollama, llama.cpp, vLLM,
      LM Studio, SGLang and hosted APIs.
- [x] **Structured outputs**: the prompt carries a JSON schema, so VLM labels come back parseable
      rather than as free text.
- [x] **Video input** through vLLM (Qwen-VL models) as a third sampling mode beside single frame and
      burst. Ollama's Qwen3-VL has no video input as of September 2026.
- [x] Hosted endpoints are off by default. Enabling one shows a plain warning that frames leave the
      machine; for infant video that is an ethics-approval question.
- [x] The connector ships together with spec 027's local/remote badge and its confirmation before
      a remote send, never before them.
- [x] Structured outputs fit Ask AI's lesson that the question defines the answer (journey 1): the
      window helps build the schema.

---

### Phase 3: Docs and Tutorials, Written Against the New Viewer

- [ ] **Tutorial**: the BabyJokes public set ([10.5281/zenodo.23913806](https://doi.org/10.5281/zenodo.23913806),
      390 clips with parents' ratings) from start to finish: install, open the 5-clip demo,
      download, run, review, Ask AI, export, and in R and Python check the results against the
      parents' answers. Chapters to record and the plan: [handover_babyjokes_dataset.md](handover_babyjokes_dataset.md).
      Chapter 9 includes "compare before you trust": one clip through three speech models
      (Whisper loops, Parakeet drops it, Qwen3-ASR hears "Ah! Ah!"), and listening where they
      disagree. Written 2026-11-26 ([`tutorial_babyjokes.md`](../usage/tutorial_babyjokes.md),
      with [`examples/babyjokes/`](../../examples/babyjokes/)); chapter 9's three speech models
      added 2026-12-10. Rewritten 2026-12-18 around what VideoAnnotator does (12 chapters: demo, projects,
      pipelines, runs, Ask AI, run again, exports, analysis, CLI). Still to do: a run-through by someone new to it.
- [x] **Which pipeline for which question**, in the field's terms: caregiver speech, infant
      vocalisations, movement, faces, joint attention, touch. Written 2026-12-10:
      [`which_pipeline.md`](../usage/which_pipeline.md).
- [x] **A model card per pipeline**: the model, what it was trained on (few include infants), known
      failure modes, licence (Ultralytics is AGPL-3.0; pyannote models are gated), what to cite.
      Speech: Whisper loops on repetitive child-directed speech and laughter, so shortened
      (`[…]`) stretches are to be listened to, not trusted
      ([speech_models_v1.7.0.md](speech_models_v1.7.0.md)). Done 2026-12-10: `model_card` in each
      pipeline's metadata, generated into [`pipelines_spec.md`](../pipelines_spec.md), in
      `pipelines describe` and the API; the viewer's Pipelines page doesn't show it yet.
- [x] **Data protection**: what runs where, what never leaves the machine, what changes with a
      hosted backend or a cloud agent. Written 2026-12-10:
      [`data_protection.md`](../usage/data_protection.md).
- [x] **Contributing a pipeline**: a guide and template, with `vlm_annotation` as the worked
      example. Contributions go into core by pull request; entry-point plugins wait for v1.8.0.
      Written 2026-12-10: [`contributing_a_pipeline.md`](contributing_a_pipeline.md), template in
      [`examples/pipeline_template/`](../../examples/pipeline_template/) (tested).
- [ ] **A 10-minute screencast**, reused for the webinar and conference tutorial.

---
- [ ] Model cards and "which pipeline for which question" start from spec 026's pipeline guide
      (v1.6.0 Phase 3b), so the docs and the app say the same.

---

### Phase 4: Pilot (after the public release)

Outside testing runs on the released v1.7.0, after it is announced (Caspar, 2026-11-23; before
that it was planned on the release candidates, 2026-10-17). It is not a release gate. Spec 024's
T083 (a pilot researcher on macOS) runs here too.

- [ ] 3–5 labs outside the team (conference contacts first) run it on about ten of their own
      videos, with a concrete ask: tell us where it broke.
- [ ] Their reports go in the public issue tracker. Label starter tasks `good first issue`.
- [ ] Pilot feedback sets the order of v1.7.x and v1.8 work.
- [ ] Update `paper/paper.md` and its research impact statement with the pilot's use, and tell the
      editors on #10182.
- [ ] With permission, record who used it and for what.

---

---

### Phase 5: Agents (not a release gate)

**Problem**: researchers increasingly work alongside an agent of their own (Claude Code, Codex,
Gemini CLI and others). The REST API is complete but an agent has to discover it from scratch, and
parts of the CLI still prompt interactively.

**Solution**:
- [ ] **MCP server**: `videoannotator mcp` (stdio), and the same tools over HTTP on a running server.
      Tools: pipeline readiness, submit a folder or batch, job and batch status, annotations for a
      time window (tidy rows), the frame at time *t* as an image, comparison with an `.eaf` file,
      and the methods paragraph. With frames plus annotations an agent can audit ("look at the ten
      moments where the speaker label and the face on screen disagree").
- [ ] **Agent Skill** shipped in the repo (`SKILL.md`): installing, choosing pipelines for a
      research question, reading outputs, auditing disagreements.
- [ ] **A CLI that agents can drive**: `--json` on every command, no prompts when the flags are given
      (`generate-token` still prompts), documented exit codes.
- [ ] `llms.txt` and a "Using VideoAnnotator with your agent" docs page. It says plainly that frames
      sent to a cloud-hosted agent leave the machine.

---

---

### Phase 6: New Pipelines, Whichever the Pilot Labs Ask For

Candidates, none committed (the Phase 1 pipeline review may promote some before the pilot):
- **Speech on Qwen3-ASR** (found 2026-11-25, [speech_models_v1.7.0.md](speech_models_v1.7.0.md)):
  on the BabyJokes demo clips the only model tried that neither looped nor invented text, where
  every Whisper size did. Its own timestamps were wrong there, so: its text with times from
  Whisper's words or a better aligner. First a spike: vLLM serving it as an OpenAI-compatible
  `/v1/audio/transcriptions` server, through the model servers (spec 033), with no new dependency.
  v1.7.x.
- **Voice Type Classifier**: key child, other child, female adult, male adult. Already standard in
  child-language research. VTC 2 depends on pyannote.audio and has no stated licence (audit §8).
- **Diarization on Sortformer** (moved from v1.6.0 Phase 5c, 2026-10-17, spec 030 Q2): first a
  half-day spike. Does NVIDIA Streaming Sortformer install and run on a torch newer than 2.11
  without torchaudio? What does NeMo send over the network by default, and can it be switched off?
  Install size? Output on the demo clip next to pyannote community-1's? Findings and the decision
  go into the dependency audit §8 (spec 030 FR-028). pyannote is what holds torch at 2.11.
- **Gaze target** (Gaze-LLE), for joint attention.
- **Text-prompted segmentation and tracking** (SAM 3), e.g. "infant", "adult". Licence to check.

---

---

### Phase 7: Test Audit (before the release candidates)

The suite has grown to 1,934 tests in 159 files (2026-10-18), mostly by accretion. Spec 030 found
waste: `tests/pipelines/test_audio_speech_pipeline.py` and `test_audio_individual_components.py`
are near-copies; some tests can't fail (`test_whisper_base_pipeline_stage1.py` checks numpy
imports, `test_embedding_shape_validation` asserts only if a method that doesn't exist does, the
"integration" Whisper tests accept failure as success); about 290 lines mocked openai-whisper's
own API and had to be deleted, not updated, when the runtime changed.

Findings and progress: [`test_audit_v1.7.0.md`](test_audit_v1.7.0.md) (started 2026-10-19; it
found three real bugs hidden by tests that couldn't fail).

The remaining work is [`specs/032-test-strategy`](../../specs/032-test-strategy/spec.md)
(2026-10-19): journeys in a real browser, the success criteria as checks, the viewer/server
seam, API fuzzing, mutation reports, and the coverage gate.

- [x] Inventory: per file, what behaviour it protects, run time, and whether it can fail.
- [x] Remove duplicates and tests that can't fail; merge the two audio files. (The recovery-test
      merge moved to spec 032.)
- [x] Tests mock at our boundary (what a pipeline sends a model, what it does with the answer),
      not a library's internals, so a library swap changes the mock, not the test's meaning.
      (Already so after spec 030; the audit names two hand-built YOLO results to revisit.)
- [x] Slow or real-model tests carry their markers and stay out of the default run; record the
      default run's time before and after. (100 s before, 88 s after.)
- [x] Coverage stays at or above the constitution's 80%, measured on what's left, with the gaps
      that matter (provenance, exporters, the job path) named. (80.71–80.78%, 2026-12-17; CI fails
      below 80%; the route onward is in the audit.)
- [x] Spec 032, built 2026-12-11 to 2026-12-18: seven journeys in a real browser and the release
      checks on every push to `1.7-dev` (about 3 minutes), viewer types generated from the server's
      schema, API fuzzing, the weekly mutation report, the testing docs rewritten. Outcomes per
      story: the audit's "Spec 032" section and `specs/032-test-strategy/checks.md`.

---

### Launch

- [x] Tag `v1.7.0`, GitHub release, Zenodo DOI, `CITATION.cff` updated. Released 2026-12-18 (PR #14 →
      `58f88e5`; Zenodo 10.5281/zenodo.25384839; image `ghcr.io/infantlab/videoannotator:1.7.0`).
      PyPI refused the name `videoannotator` as too similar to `video-annotator`: still to settle.
- [x] v1.7.1, security and review fixes, released 2026-12-30 (PRs #15 and #17 → `3e12302`; Zenodo
      10.5281/zenodo.25792752).
- [x] v1.7.2, fixes from filming the tutorial, released 2026-12-31 (PR #18 → `357cfa6`; Zenodo
      10.5281/zenodo.25841208).
- [x] v1.7.3, the launcher runs its own version and updates itself, released 2026-12-31 (PR #19 →
      `de8a560`; Zenodo 10.5281/zenodo.25844075). Up to v1.7.2 the release job's
      `sed` replaced `@VERSION@` in the launcher's comparisons too, so it took itself for a
      development copy. Tested now on the stamped files (`launcher/stamp.sh`,
      `tests/launcher/stamped.bats`).
- [ ] Announce: mailing lists, webinar, conference tutorial.

---

---

## ❌ Out of Scope for v1.7.0

- Plugin ecosystem ([`roadmap_v1.8.0.md`](roadmap_v1.8.0.md)).
- Remote and HPC dispatch ([`roadmap_v1.8_to_v2.0.md`](roadmap_v1.8_to_v2.0.md)).
- A benchmark of our own (see v1.6.0, Phase 5c).
- Human review or correction of pipeline output (shelved, spec 023).

---

## ✅ Success Criteria

- [ ] Every default model has a model card citing its upstream evaluation.
- [x] The viewer shows none of the words job, batch, dataset or preset (spec 029 SC-002; a test
      renders every route).
- [ ] A first-time user gets a first Ask AI answer on their own video in under a minute (spec 027
      SC-001).
- [ ] Nothing leaves the user's machine unless they switched on a hosted backend, and the viewer
      says where the model runs.
- [ ] Everything the viewer does is available from the CLI with `--json` (MCP if Phase 5 lands).

**The pilot's measures** (after launch; not a release gate):

- [ ] A researcher outside the team installs it, works through the tutorial on their own machine,
      and gets the tidy export into R or Python without help.
- [ ] At least three labs outside the team have run it on their own videos (documented, with
      permission).
- [ ] At least one issue or pull request from outside the team has been resolved or merged.

---

**Last Updated**: 2026-11-23
**Target Release**: week of 2026-11-23; the pilot follows
**Status**: In development — Public Release

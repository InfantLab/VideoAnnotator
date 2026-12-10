# Walk-through before v1.7.0, round 1 (archived)

> Done by Caspar up to 2026-12-10, with his notes as he left them. Findings: UAT #79–#83.
> What is still open is in [`../walkthrough_v1.7.0.md`](../walkthrough_v1.7.0.md).

For Caspar: the checks by a person still open before the release. Together they cover spec 027
T068, 028 T062, 033 T055, and 029 SC-001. Tick each box as you go. Under each part, note anything
odd: a finding goes in [`uat_v1.7.0.md`](../uat_v1.7.0.md) as usual, and timings and results go in
the spec's `checks.md` (Claude can write these up from your notes).

The parts are ordered by what they need. Part A needs no model server, B needs Ollama, and C needs
other servers. Each part stands alone, so you can do them on different days.

**Gate for the release:** A1–A3, B, C1 and C2. C3 (a hosted key) and C4 (vLLM) are optional: they
can go in the release notes as "checked against recorded replies only".

## 0. Start (5 min)

```bash
export HF_HUB_OFFLINE=1        # weights are cached; skip update checks
bash scripts/dev.sh            # API on 18011, viewer on http://127.0.0.1:19011
```

- [x] http://127.0.0.1:19011 opens on **Home** and shows **Connected** at the top right. If it
      doesn't: `uv run videoannotator generate-token --port 18011` and open the link it prints
      (use 127.0.0.1, not localhost).
- [x] Have the demo clip ready: `viewer/demo-assets/2UWdXP.joke1.rep3.take1.Peekaboo_h265.mp4`.
- [x] Have a large video ready (about 2 GB, under a shared folder) for A2's start-up time.

---

## A. Without a model server

### A1. First-time user (029 SC-001; about 20 min, needs someone else)
Will do first time user testing *after* v170 release.

Someone who hasn't used VideoAnnotator: a lab member or student. Give them a folder of a few short
videos on the server and the viewer link, and no documentation. Don't help, just watch and time it.

- [>] Start the clock when they open the viewer.
- [>] They find the folder of videos (Videos → Folders, or New run → A folder on the server).
- [>] They start a run with at least one pipeline (Scenes is fastest).
- [>] They follow the run: **Runs** in the nav, or the activity indicator.
- [>] They download the results table (the activity indicator's **Results table**, or Export on
      the run).
- [>] Stop the clock. Target: **under 5 minutes** of their own time (not counting the run). Time:
      ______
- [>] Note every point where they hesitated, asked, or went back. Each is a UAT finding.

### A2. The Video page (028 T062; about 40 min)

Setup: in **New run**, run the demo clip with every installed pipeline. Then run Faces on it a
second time with a different detection threshold (open its settings under the pipeline).

**Reading the timeline**
- [x] Open the clip from **Videos**. The address becomes `/video?path=…&run=…`.
- [x] Each lane is labelled and names its run. Speakers has a row per speaker, in its overlay
      colour.
- [x] Zoom to about 10 s (`+` or Ctrl+wheel). The range bar shows where you are, and the view  follows playback.
- [x] Select Speech. `]` jumps to the next utterance, and hovering shows its text and times.
- [x] The Faces count chart has a labelled scale.

**Lanes as controls**
- [x] Clicking "Scenes" collapses it. The eye on Faces hides the boxes.
- [x] **Layers**: none, then all.
- [x] Reload, then open another video. The same lanes are collapsed and the same overlays are off.

**Data beside the video**
- [p] On the **Data** tab (it opens on the summary), play: the highlighted row follows. Scroll and
      it stops following; **Follow playback** resumes.
turning off follow playback doesn't seem to change behaviour and with follow playback gone no way to toggle it back on.

- [x] Clicking a row in the second half seeks the video there.
- [x] Filter to Speakers: "n of N rows". Search "peekaboo".
- [x] Export the table. The CSV's rows for this run match the Data tab's (order and values).

**Plays at once (SC-001)**
- [x] With dev tools' Network panel open, load the page. There is no `/artifacts` zip and no
      folder dialog, and the video is a range request to `/api/v1/videos/stream`.
- [x] The 2 GB video's page plays **within 3 s**. Time: ______
- [>] Move a video away on the server and reload. Lanes and table stay, and the page says the
      video is missing.
      - not sure how to do this.
- [x] `/viewer`: drop the demo clip and its result files (the `demo-assets` folder). It works
      without a server, and Notes says it needs one.

**Which run**
- [?] Faces names the newest run. Choose the earlier run from its menu: lane, boxes and table
      change.
Don't understand this one? Give more explanations
- [?] **Compare with…** the other run gives two Faces lanes, and About lists the threshold that
      differs.
Again - no idea what i am looking for here.

**Notes**
- [x] Play, press N, type "infant looks away", Enter. Then Shift+N, wait, Shift+N, and type a span
      note.
- [x] Reload. Both notes are in the Notes lane (last, styled as yours) and on the Notes tab.
- [x] Typing "n" in a search box doesn't create a note.
- [x] Export the table: two `note` rows with your name in `author`. Export ELAN and open it in
      ELAN: there's a "Notes (researcher)" tier.

**Where the video belongs**
- [z] Open a video from a run of several videos: "3 of N", and ‹ › move through them with the lane
      settings kept.
- [z] Open the same video from its address without `from`. The header lists its projects.

**Measurements**
- [x] SC-003: at a 1440×900 window, measure the picture (dev tools, the `<video>` element's box).
      Expected about 1080 × 607. Measured: ______
- [ ] SC-004: open the synthetic hour (`tests/fixtures/video_page/long_run/`, 50,000 events).
      Zoom and pan at full and narrow ranges, and play. Record in Chrome's Performance panel: no
      long frames over 50 ms while panning. Result: ______

### A3. Quick look at the rest (10 min)

-[x] Home, Videos, Runs, Pipelines, Help and Settings each open, and no page says job, batch,
      dataset or preset.
- [ ] **Report a problem** in the footer offers to copy the report, open a GitHub issue, or email
      it.
- [ ] Old addresses redirect: `/jobs`, `/batches/<id>`, `/datasets`, `/workbench`.

---

## B. Ask AI with Ollama (027 T068; about 45 min)

On the laptop: start Ollama and `ollama pull qwen3.5:9b` (or any vision model). Ollama must be
listening on all interfaces so the container can reach it (`OLLAMA_HOST=0.0.0.0`). Check from
the container with `curl http://host.docker.internal:11434/api/tags`.

**B1. First answer (SC-001)**
- [x] Start the clock. Go Home → **Ask AI about a video** → drop the demo clip.
- [x] Pick the first example question → **Try on this frame**.
- [x] The answer and reasoning appear beside the video, with a marker at the playhead.
- [x] The badge reads **Local · qwen3.5:9b on this computer**.
- [x] Time from opening Ask AI to the first answer, **under 1 minute**: ______
- [x] Stop Ollama and reload. The page says what's missing and how to start Ollama, not an error
      code. Start Ollama again.

**B2. History**
- [x] Make five tries with different wordings. Close the browser and reopen `/ask`.
- [x] All five are in History, newest first, with who made them. Restore the third: the question,
      model and sampling come back, and the others are still in History.
- [x] Show two entries: two lanes and two table columns, at the same moments.
- [x] `/workbench?prompt=hello` opens Ask AI with "hello" in the question.

**B3. Sampling**
- [x] Every 5 s, then every 2 s: ticks and count change at once (no network request).
- [x] 3 frames 0.5 s apart, with the playhead near a tick: three thumbnails with their times.
- [x] Before any try, the estimate says it's a rough guess. After a try, it uses the measured time.
- [x] Listed moments `0:12, 0:47, 1:30` (on a clip at least 2 min long) give three ticks only.

**B4. Local or remote**
- [x] As admin, switch remote model servers on in Settings → **Ask AI** (they're off by default).
- [ ] Add a model server with a public address, e.g. `http://8.8.8.8:11434` (it needn't answer).
      The badge reads **Remote · frames are sent to …** in the warning colour.
- [ ] The first try asks you to confirm. After confirming, a second browser doesn't ask again.
- [ ] Switch remote back off and remove that server.

**B5. Run on the whole video** (a clip of about 2 min, every 5 s)
- [ ] **Run on whole video**: answers fill the lane and table as they come.
- [ ] While it runs, **Try on this frame**: the try's answer comes after at most one of the run's
      samples.
- [ ] **Stop**: the answers so far stay, and the run says "Stopped after N of M", not failed.
- [ ] **Run on more videos** opens New run with the question and sampling filled in.
- [ ] Badge check (SC-005): ask someone watching what the badge means. Their answer: ______

**B6. Out**
- [ ] Export the table from a try and from the run. Both read in R with `readr::read_csv`, and the
      distinct answers match the tally.
- [ ] A free-text question ("describe the scene") on 10 moments shows the hint to state the
      allowed answers.

---

## C. Other model servers (033 T055)

### C1. A lab's server: llama.cpp (about 20 min)
will do this at a later time

On the laptop: `llama-server -hf ggml-org/gemma-3-4b-it-GGUF --port 8080 --host 0.0.0.0` (or
LM Studio's server).

- [>] Start the clock (SC-001: first answer from a lab's server **within 5 min**).
- [>] Settings → **Ask AI** → Model servers → Add: "workstation", OpenAI-compatible,
      `http://host.docker.internal:8080`. Check offers the `/v1` address, then says "Reachable. 1
      model." Add it.
- [>] Ask AI → server "workstation" → **Try on this frame**: answer and time shown. Stop the clock:
      ______
- [>] Stop llama-server and Check again: "Can't reach…" with a hint. Then point the
      OpenAI-compatible kind at Ollama's port without `/v1`: it says the kind is wrong and
      suggests the right one.
- [>] Run on the whole video. In the results: `backend: openai_compatible`, and provenance has
      `vlm.backend`, the model, `revision_kind: unknown` and a reason. The methods text cites no
      Ollama.
- [x] Back on Ollama: your B2 history, a workflow and a project's settings still open and run.

### C2. Answers in a fixed shape (about 20 min, Ollama)

- [x] Question: "Is the adult touching the child? Who started it? Return ONLY: TOUCH or
      NO_TOUCH". **Suggest** gives `answer`, one of TOUCH or NO_TOUCH, "suggested from your
      question".
- [x] Remove the "Return ONLY" line and **Suggest** again: "suggested by the model". Edit it to
      `touch` (yes/no) and `initiator` (adult, child, both, none). Try on 5 moments: the fields
      are shown per answer.
- [x] Run on the video. Download **Answers, one column per field**: columns `touch`,
      `initiator`, `fit`. It reads in R and pandas with no text parsing.
- [x] SC-003: at least 95% of answers fit with the default model. Measured by Claude
      2026-12-10: 21/21 both forced and with the sentence in the question
      ([033 checks](../../../specs/033-model-connectors/checks.md)). Still worth seeing the count in
      the tally yourself.
- [?] Force a misfit (a choice the model won't use): "Didn't fit: …" with the raw reply.
Don't understand this
- [>] Repeat the fields try on llama.cpp. If it refuses the schema, the note "can't enforce the
      answer shape" appears and answers are still checked.

### C3. A hosted model (optional; demo clip only, never participants)
Will do later.
- [>] With remote switched off, adding `https://api.openai.com/v1` is refused: "switched off on
      this server".
- [>] As admin, switch it on, read the warning and confirm. Add the server with the key.
- [>] Try: the confirmation names the host, and the badge reads Remote in the warning colour.
- [>] SC-006: `grep -r "<key>"` over the results folder, the server log, the database, the
      exported tables, the methods text and saved network responses finds nothing.
- [>] A wrong key gives "the server refused the key", and a run stops at once.
- [>] Revoke the key afterwards.

### C4. A short clip per sample (optional; vLLM)
will do this later.
vLLM with a Qwen-VL model (e.g. `Qwen/Qwen2.5-VL-3B-Instruct` on an 8 GB GPU).

- [>] With the vLLM server and its model chosen, **A short clip** appears. On llama.cpp it's
      disabled, with the reason.
- [>] Clip 2 s, every 5 s. Run: each answer records `clip_start_sec`, `clip_end_sec` and
      `clip_fps`.

---

## After

- [x] Send Claude your notes and timings. Claude updates the four `checks.md` files, ticks the
      tasks, and fixes the findings.

# Walk-through before v1.7.0, round 2

For Caspar: what is still open after [round 1](archive/walkthrough_v1.7.0_round1.md). About an
hour with Ollama running. Tick as you go and note anything odd under the item; Claude turns the
notes into UAT findings and `checks.md` entries.

**Gate for the release:** parts 1–3. Part 4 is after the release.

```bash
export HF_HUB_OFFLINE=1
bash scripts/dev.sh            # viewer at http://127.0.0.1:19011
```

Ollama on the laptop with `OLLAMA_HOST=0.0.0.0` and `qwen3.5:9b` pulled.

---

## 1. Recheck the fixes from round 1 (15 min)

**Follow playback (UAT #80).** Video page, demo clip, **Data** tab.
- [f] Play: the highlighted row follows. The **Follow playback** button is always there and reads
      on.
- [x] Click it: it reads off and the table stops moving. Click it again: it follows again.
It probably does that but utterly not intutitive.
- [f] Scroll the table while playing: it turns off by itself.

Redone after these notes (UAT #84): no control any more.
- [x] Play: the highlighted row keeps in view.
- [x] Scroll the table while it plays: it stays where you scrolled. A few seconds after you stop,
      it follows the video again.
- [x] Click a row: the video jumps there and the table carries on from that row.
is that sensible behaviour? feels like that is counterproductive. scrolling shouldn't change any settings.

**What failed, and what to do (#81, #82).** Make an Ask AI failure on purpose:
- [x] Stop Ollama. In **New run**, run the demo clip with **Scenes** and **Ask AI**.
- [x] When it ends, the run's page has a **What failed** panel: "Ask AI failed on 1 video: The model
      server didn't answer", what to do, and a **Model servers** link (not the Ask AI page).
- [x] The video's ✕ under Ask AI on **Videos** opens that run. On **Runs**, the run's line says
      "Ask AI: …" in red.
- [x] On the Video page, the failed Ask AI lane says why, with the same link.
- [x] Start Ollama. Press **Run Ask AI again on this video…**: New run opens with only Ask AI, that
      video, and the run's settings. Start it: it finishes, and the panel is gone from the new run.
- [x] **Details** under the panel shows the message as the pipeline gave it.

**The default question (#83).** Ask AI, a new question box (clear it, or a fresh browser).
- [x] The question is "Describe the scene… list each person… age… gender", and so is the first
      **Example**. **Try on this frame**: a short description and a list of people.

**Running videos first (#79).** Start a run on a video far down the list.
- [x] On **Videos** it is at the top while it runs. **Folder** says *Uploaded* or the folder, and
      **Added** sorts newest first. "1 video running · see Runs" opens Runs.

## 2. The Video page items left from round 1 (20 min)

**A video that has gone.** The page should keep the results when the video file is no longer on
the server.
- [x] Copy the demo clip into a shared folder (on the server's machine, e.g.
      `cp viewer/demo-assets/2UWdXP*.mp4 <shared folder>/gone-test.mp4`) and run **Scenes** on it.
- [x] Open it on the Video page, then move the file out of the shared folder
      (`mv <shared folder>/gone-test.mp4 /tmp/`) and reload.
- [x] The lanes and Data table are still there, and where the picture was, the page says the video
      is no longer on the server. On **Videos** its row says **not on the server**. Move it back
      afterwards.

**Which run a lane shows.** When a pipeline has run more than once on a video, each lane shows one
run, and you can pick which.
- [x] Setup: run **Faces** twice on the demo clip, the second time with a different detection
      threshold (New run → Faces → its settings).
- [x] On the Video page, find the small list icon at the right end of the **Faces** lane's name
      (hover: "Faces from <run>. Choose another run, or compare"). It names the newest run.
- [x] Click it and choose the other run: the Faces lane, the boxes on the video and the Data table
      change to that run's faces.
- [x] Click it again → **Compare with…** → the other run: there are now two Faces lanes, one per
      run, so you can see where the two thresholds disagree. The **About** tab lists the setting
      that differs (the threshold).

**Where the video belongs.** (Round 1 marked these [z]: say if that meant "skip".)
- [x] Open a video from a run of several videos (from the run's page). The header says "3 of N"
      and ‹ › step through the run's videos, keeping your lane settings.
- [x] Open a video by its address alone (paste `/video?path=…` in a new tab, without `&from=`).
      The header lists the projects it is in.

**Numbers not written down in round 1.**
- [x] SC-003: at a 1440×900 window, the `<video>` element's box (dev tools). Expected about
      1080 × 607. Measured: __fine__
- [x] The 2 GB video plays within 3 s. Time: ____3-ish__
- [x] Ask AI's first answer (round 1, B1) took: __fast enough____
- [x] SC-004, smooth with an hour of results. A made-up hour (a blank test-pattern video and
      50,000 events: people boxes, speech, speakers) is in the repository folder on your
      computer, under `tests/fixtures/video_page/long_run/`.
      1. Open http://127.0.0.1:19011/viewer and press **Choose files**.
      2. Go to that folder and pick all four files: `long_run.mp4`,
         `long_run_person_tracking.json`, `long_run_speech_recognition.vtt`,
         `long_run_speaker_diarization.rttm`. The Video page opens with an hour-long timeline.
      3. In Chrome, open dev tools (F12) → **Performance** → the record button (●).
      4. Zoom out to the whole hour and drag along the timeline; zoom in to about 10 s and drag
         again; press play for a few seconds. Then stop recording.
      5. In the recording, look at the **Frames** row: red or long frames mean stutter. Note
         whether any frame took over 50 ms while you were dragging, and how it felt.
      Result: ______

## 3. The rest of Ask AI, and a quick look (25 min)

**Remote servers (B4).** Remote is already switched on in Settings → Ask AI.
- [x] Add a model server with a public address, e.g. `http://8.8.8.8:11434` (it needn't answer).
      The badge reads **Remote · frames are sent to …** in the warning colour.
- [x] The first try asks you to confirm. After confirming, a second browser doesn't ask again.
- [x] Remove that server and switch remote back off.

**A run on the whole video (B5).** A clip of about 2 min, every 5 s, on Ollama.
- [x] **Run on whole video**: answers fill the lane and table as they come.
- [x] While it runs, **Try on this frame**: its answer comes after at most one of the run's
      samples.
- [x] **Stop**: the answers so far stay, and it says "Stopped after N of M", not failed.
- [x] **Run on more videos** opens New run with the question and sampling filled in.
- [>] Ask someone watching what the badge means. Their answer: ______

**Answers out (B6).**
- [x] Export the table from a try and from the run. Both read in R with `readr::read_csv`, and the
      distinct answers match the tally.
- [x] A free-text question on 10 moments shows the hint to say what answers are allowed.

**An answer that doesn't fit its shape.** With fields set, the model is told the allowed answers;
when it answers something else anyway, the answer is kept but marked.
- [x] Question "Is the adult touching the child?". Under **Answer**, choose **Fields**: one field,
      **One of a list**, with the choices `purple` and `orange` (answers the model won't give for
      this question). Leave **Make the model answer in exactly this form** off.
- [x] Try on 5 moments: at least one answer reads **Didn't fit: …** in amber, with the model's
      own reply beside it, and the tally counts it under "didn't fit".

**Quick look.**
- [x] **Report a problem** (the page footer) offers to copy the report, open a GitHub issue, or
      email it.
- [x] Old addresses redirect to their new pages: `/jobs`, `/batches/x`, `/datasets`, `/workbench`.

## 4. After the release

- First-time user, 029 SC-001 (round 1 part A1): someone new, no docs, under 5 minutes to a
  downloaded table.
- A lab's server with llama.cpp (round 1 part C1), and the fields try on it.
- A hosted model with a key (C3), and a short clip per sample on vLLM (C4).

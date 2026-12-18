# Tutorial: VideoAnnotator from start to finish, on BabyJokes

This tutorial shows what VideoAnnotator does by using all of it on one real dataset. You'll open a
demo and run pipelines on 390 videos. Then you'll look at the results video by video and ask a
vision model your own question. Next you'll change a setting and compare runs. Finally you'll
export the results and check them against what parents said, in R or Python.

The data is **BabyJokes**: 390 short webcam clips of babies at home while a parent plays five games
(Peekaboo, Nom Nom Nom, That's Not a Hat, Tearing Paper, That's Not a Cat), each three times. After
every attempt the parent said whether the baby laughed. VideoAnnotator never sees those answers,
so they let us check what the tools found.

The thread through the chapters is one question: **when the parent said the baby laughed, did the
tools see it?** No pipeline detects laughter. VideoAnnotator offers two ways at it: a facial measure
(OpenFace 3's **AU12**, the lip corners pulled up in a smile), and asking a vision model directly.
You'll try both.

Allow about two hours of your own time, plus the computer's time for the runs.

| Chapter | What you'll use |
|---|---|
| [1. The demo](#1-the-demo) | Home, the Video page: tracks, layers, the data table, provenance |
| [2. The data](#2-get-the-data) | Sharing a folder with VideoAnnotator |
| [3. Videos and a project](#3-videos-and-a-project) | The Videos page, folders, filtering, projects |
| [4. Choosing pipelines](#4-choosing-pipelines) | The Pipelines page, the pipeline guide, model cards |
| [5. A run](#5-a-run) | New run, time estimates, the runs indicator, what failed |
| [6. One family, closely](#6-one-family-closely) | Moving through a project, overlays, notes |
| [7. Ask AI](#7-ask-ai) | Trying a question, answer shapes, sampling, history, runs, comparing answers |
| [8. Change a setting, run again](#8-change-a-setting-run-again) | Run again, comparing runs, What changed?, workflows |
| [9. Results out](#9-results-out) | The results table, ELAN, a methods paragraph |
| [10. Analysis in R and Python](#10-analysis-in-r-and-python) | The table in a script |
| [11. The same from a terminal](#11-the-same-from-a-terminal) | The CLI, for scripts and agents |
| [12. What to take away](#12-what-to-take-away) | Checking before you trust |

## 1. The demo

Install and start VideoAnnotator as in
[Getting started](GETTING_STARTED.md#recommended-start-videoannotator). When it asks which folder
your videos are in, choose or make one for this tutorial, for example `Studies` in your home
folder.

The viewer opens in your browser. On **Home**, under **Try it on a demo clip**, open **BabyJokes**.
These are five clips of one family, one per game, with results already made. They come with the
viewer, so nothing is downloaded. This is the **Video page**, where you'll spend most of your time:

- **The tracks** under the video: a row per kind of result (Speech, Speakers, People, Faces, Action
  units, …), on one time axis. Hover over an event to see what it is; click it to go there.
- **Zoom** with `+` and `−` (or Ctrl/⌘ and the mouse wheel); `0` shows the whole clip again.
- **Layers** switches what each track draws on the video: boxes round people, face landmarks,
  gaze.
- **Data**, beside the video, is the results table for this clip. The row at the playhead stays in
  view as the video plays; click a row to go to that moment.
- **About** says, for each pipeline, which model and version made the results and with which
  settings. This is the provenance VideoAnnotator records for every run, and it's what the methods
  paragraph in chapter 9 is written from.

Play Peekaboo. Watch the **Speech** track: Whisper wrote "Mickey! Peek-a-boo!" Now open
Nom Nom Nom. Its transcript ends in `[…]`, VideoAnnotator's mark for a model that looped on a
repeated sound. Chapter 12 comes back to it.

[The Video page](video_page.md) explains everything on screen.

## 2. Get the data

The dataset is on Zenodo: Addyman, *BabyJokes*, version 1.1,
[10.5281/zenodo.23913806](https://doi.org/10.5281/zenodo.23913806) (CC BY 4.0). Download three
files:

| File | What it is |
|---|---|
| `babyjokes-public-v1.0.zip` | the 390 clips (447 MB) |
| `babyjokes-public-clips.csv` | one row per clip: child, session, game, repetition, take, age in days |
| `babyjokes-public-ratings.csv` | one row per clip: the parent's answers, "Did your baby laugh?" and "How funny?" |

Unzip the clips into the folder you chose in chapter 1, so you have `Studies/babyjokes/public/` with
390 `.mp4` files. Keep the two CSVs for chapter 10.

Clip names say what each clip is: `FVM73L.sess1.joke1.rep2.take1.Peekaboo.mp4` is child FVM73L,
session 1, the first game, its second repetition, first take. 22 clips are a second take of a
repetition, and the parent answered once per repetition.

## 3. Videos and a project

Open **Videos** and, on the left, **Folders**. The folder you shared is there; open
`babyjokes/public`. It holds 390 videos with a column per pipeline, all **–** (not run yet).

- **Find videos**: type `Peekaboo` in the filter box (or press `/`). The table shows the 78
  Peekaboo clips. Clear the filter.
- **Make a project**: select all the rows, then choose **Add to project ▾ → New project…** and
  call it **BabyJokes**. A project groups the videos of a study. A video can be in several
  projects, and a project can hold videos from several folders. Because this one was made from a
  whole folder, it **follows the folder**: clips added to the folder later join it.

The project is now under **Projects** on the left. Its videos show it as a chip, here and on their
Video pages. [Videos and projects](videos_and_projects.md) has the rest.

## 4. Choosing pipelines

Open **Pipelines**. Each card says what the pipeline finds; open one for its settings, where you
can set your own defaults. A pipeline whose parts aren't installed says what to install, and an
administrator can install it from the card.

To decide what to run, start from the question, not the tools.
[Which pipeline for which question](which_pipeline.md) lists the common questions in developmental
research, and for each one the pipeline that gets closest and how close it gets. For "when does the
infant smile?" it says OpenFace 3's AU12 has "some agreement with people, not enough to replace
them". This tutorial tests that claim on BabyJokes.

Each pipeline has a **model card**: the model, what it was trained on (few were trained on
infants), known failures, licence and what to cite. Model cards are in
[the pipeline guides](../pipelines_spec.md#pipeline-guides), and
`videoannotator pipelines describe face_openface3_embedding` prints one in a terminal.

## 5. A run

Open the **BabyJokes** project and choose **Run…**. **New run** opens with the 390 videos chosen.

**What to find**: choose

- **Person tracking**, which finds each person and follows them. We need it to tell the baby from
  the parent.
- **Face analysis (DeepFace)**, which gives each face's most likely expression.
- **OpenFace 3**, which gives each face's action units, including AU12.

Hover over a setting's name to see what it does and its default. Leave them as they are for now:
chapter 8 changes one. Faces are linked to the person they belong to, so a face's rows share that
person's `track` number. Which person is the baby is a decision for the study, made in chapter 10.

**Start** shows what will run and roughly how long it will take. Choose **Start run on 390
videos**. You can close the tab, because the run carries on on the server.

| Measured | Three pipelines above | All six defaults |
|---|---|---|
| Laptop with an NVIDIA RTX 4060 (8 GB) | 1 h 55 min | 3 h 34 min |

Without a GPU it takes much longer. To try it out, filter to `Peekaboo`, select the 78 rows and
choose **Run…** on just those.

While it runs:

- The **runs indicator** in the top bar (**1 run · 31/390**) shows progress. Click it to see the
  run's videos fill in.
- In the Videos table, each pipeline's column turns ◌ (waiting), ● (running), then ✓ (done) or ✕
  (failed). Hover over an ✕ to see why.
- If anything fails, the run's **What failed** panel explains it in plain words and links to where
  it's fixed. **Run *pipeline* again on these videos…** retries just that pipeline on those videos.

## 6. One family, closely

When the run has finished, open the project and click a clip from FVM73L, the demo's family.

- **‹ ›** in the header step through the project's clips in order ("12 of 390"). Your track
  settings stay the same from clip to clip. Watch the same game's three repetitions one after
  another.
- **People** has a row per tracked person; the baby is usually the smaller box. Turn on its
  overlay in **Layers** to check.
- **Faces** has a row per face and a **count** row (faces per sampled frame). Where the count
  drops, a face turned away or left the frame.
- **Action units** draws OpenFace 3's AU12 over time. Compare a clip where the parent said the baby
  laughed (Peekaboo, repetition 2) with one where they said it didn't (That's Not a Hat,
  repetition 1).
- Select a track and press `]` and `[` to jump from one event to the next.

**Add notes** where you see a laugh: press **N** for a moment, or **Shift+N** at the start and
again at the end for a span, then type and press Enter. Notes are kept with the video, not the
run, so they survive new runs. Everyone using the server sees them, and they come out in the
results table and in ELAN. Coding a few clips by hand like this gives you something of your own to
check the tools against. **?** lists every key.

## 7. Ask AI

AU12 is a facial measure that stands in for laughing. Ask AI lets you ask the parent's question
itself. You need a vision model on a model server: the simplest is [Ollama](https://ollama.com/download)
on the same computer with `ollama pull qwen3.5:9b`. [Ask AI](ask_ai.md) covers other servers.

Open a clip whose answer you know, for example `FVM73L.sess1.joke1.rep2.take1.Peekaboo` (the parent
said yes), and choose **Ask AI** in its header.

1. **Check the badge** at the top. It should say **Local**: the model runs on this computer, and
   no frame leaves it. A model server elsewhere would say **Remote**, and Ask AI asks before
   sending it anything. Remote servers are off until an administrator turns them on
   ([data protection](data_protection.md)).
2. **Write the question**: `Is the baby laughing or smiling? (yes/no)`.
3. **Answer shape**: choose **Suggest**. From "(yes/no)" it proposes one yes-or-no field. Choose
   **use**. With a shape, the model is asked to answer in exactly that form, and every answer is
   checked. One that doesn't fit is shown as **Didn't fit**, never counted as a value.
4. **Try on this frame** at a moment you think the baby laughs. The answer, the model's reasoning
   and the frame it saw appear beside the video, with a mark on the timeline.
5. **Sampling** says which moments a run asks about. The ticks on the timeline change as you edit.
   A laugh is brief, so try **Every 1 s** with **Frames per sample** 3, **0.5 s** apart: each
   question then sees a moment and its neighbours.
6. **Try on 10 moments** to see how it does across the clip. Change the question and try again
   until the answers look right. Every try is kept in **History**, where you can **star** the good
   ones.
7. **Run on whole video**. Answers fill in as they come, and you can keep trying questions
   meanwhile. **Stop** keeps what's done so far.

Try a second wording, or a second model if you have one. In **History**, choose **Show** on two
entries to see them side by side: a track and a table column each, aligned in time. A moment with
different answers is marked in the table.

When a question works on clips whose answers you know, choose **Save as workflow**. That keeps the
question, its shape and sampling under a name, to reuse or send to a colleague. Then run it on
more clips. Open the project, filter to a game (78 clips; on a laptop GPU all 390 take hours),
select the rows, choose **Run…**, and in **What to find** choose your workflow at the top. The
finished run offers **Compare answers**. The answers come out in the same results table as the
pipelines', so chapter 10's scripts can use them instead of AU12.

## 8. Change a setting, run again

Babies' faces are small in a webcam frame, and OpenFace 3 ignores faces smaller than its
**Smallest face** setting. Does lowering it find more of them?

1. Filter the project to `Peekaboo`, select the 78 rows, and choose **Run…**.
2. In **What to find**, keep only **OpenFace 3**, open its settings, and lower **Smallest face**.
   The top of New run says where its settings came from: a workflow, the project's settings, your
   last run, or the defaults.
3. Start the run, and when it's done open a Peekaboo clip. In the **Faces** track's menu choose
   **Compare with…** and the earlier run. The new run's track appears directly below the old one,
   and **About** lists the settings that differ.

**What changed?** in the run's header compares the two runs' settings in words, such as
"OpenFace 3 · smallest face: 32 → 20". A project remembers the settings its next run starts from. They
are set by each run on the project, and **Edit** beside **Settings** in the project's header
changes them without running.

To keep a set of pipelines and settings for other studies, choose **Save as workflow**. Workflows
are listed under **Pipelines → Workflows**, where **Export** writes one to a file a colleague can
**Import**.

## 9. Results out

Open the **BabyJokes** project and choose **Export ▾**:

- **Results table**: every pipeline's results for every video in one CSV, one row per thing found,
  with the same columns for every pipeline. Choose **Latest results**: for each video and
  pipeline, the newest finished result, which is what the Video page shows. For 390 clips it takes
  about a minute and the file is about 100 MB. If chapter 8's run is in it, **Every run** keeps
  both runs, told apart by the `run` column.
- **ELAN**: one `.eaf` per video, with your notes as their own tier, for coding in ELAN.
- **Methods**: a paragraph for your paper, listing each pipeline, its exact model, its settings and
  what to cite, written from the provenance (chapter 1's **About**). If you ran Ask AI, it includes
  the question and where the model ran.

The columns used in chapter 10:

| Column | For us |
|---|---|
| `video` | the clip's name, without `.mp4` |
| `pipeline` | `person_tracking`, `face_analysis`, `face_openface3_embedding`, `vlm_annotation` |
| `track` | which person a person or face row belongs to |
| `measure`, `label`, `value` | for example `action_unit_presence`, `AU12_Lip_Corner_Puller`, `1` |
| `frame`, `x`, `y`, `width`, `height` | where and when |

[Results out](exporting_results.md#the-table) describes every column.

## 10. Analysis in R and Python

The scripts are in
[`examples/babyjokes/`](https://github.com/InfantLab/VideoAnnotator/tree/master/examples/babyjokes):
`analysis.R` (base R only) and `analysis.py` (pandas only). Both do the same steps and print the
same tables. Run one with the exported table and the two CSVs:

```bash
Rscript analysis.R BabyJokes.csv babyjokes-public-ratings.csv babyjokes-public-clips.csv by_clip.csv
python analysis.py BabyJokes.csv babyjokes-public-ratings.csv babyjokes-public-clips.csv --out by_clip.csv
```

Each decision in them is a setting at the top you can change:

1. **Find the baby**: of the people tracked in at least a fifth of the frames, the smaller. A clip
   where only one person was found gets no baby, because that person is usually the parent. On 12
   random clips this rule picked the baby in 9; in the other 3 the baby hadn't been detected at
   all.
2. **Did the baby smile?**: the share of the baby's faces with AU12 present (and the share DeepFace
   calls happy). A clip counts as a smile when that share is at least `SMILE_SHARE`, 0.25.
3. **One clip per repetition**: the last take, because the parent answered once per repetition.
4. **Agreement**: the parent's answer against the tool's, as a 2 × 2 table with Cohen's kappa.

What we got on all 390 (VideoAnnotator 1.7.0):

```text
368 repetitions rated by a parent; 322 with the baby's face in the results

OpenFace 3, AU12: smiled in at least 25% of the baby's faces
tool saw     didn't  smiled
parent said
didn't          170      35
laughed          77      37
agree on 65% of 319 repetitions; kappa 0.17

DeepFace, happy: agree on 53% of 314 repetitions; kappa 0.04
```

The scripts also tabulate laughing by game, repetition and age, from the parents and from the tool.
`by_clip.csv` lists every repetition with both answers: open the clips where they disagree on the
Video page and see why. Things to try: change `SMILE_SHARE` and watch kappa (it stays between about
0.06 and 0.19), or use Ask AI's answers in place of AU12.

## 11. The same from a terminal

Everything the viewer does can also be done from the `videoannotator` command, which is how scripts,
pipelines on a cluster and AI agents use it. Most commands take `--json` and print something a
program can read. A few of the steps above:

```bash
videoannotator pipelines list                       # chapter 4
videoannotator pipelines describe face_openface3_embedding
videoannotator job submit Studies/babyjokes/public/FVM73L.sess1.joke1.rep2.take1.Peekaboo.mp4 \
    --pipelines person_tracking,face_openface3_embedding --json      # chapter 5, one clip
videoannotator job list --json
videoannotator prompts list                         # chapter 7's questions
videoannotator export table   "~/VideoAnnotator/<the run's results folder>"   # chapter 9
videoannotator export methods "~/VideoAnnotator/<the run's results folder>" -o methods.md
```

The export commands need no server: point them at any results folder.
[Results out](exporting_results.md#from-a-terminal) and [Ask AI](ask_ai.md#from-a-terminal) have
more.

## 12. What to take away

- **The tools agreed with the parents only slightly.** AU12 agreed on 65% of repetitions (kappa
  0.17): better than chance, but not good enough to stand in for the parent. DeepFace's "happy" did
  no better than chance. Wrongly choosing the baby isn't the reason: leaving out clips where the
  baby wasn't found didn't change the agreement.
- **Why.** Both face models were trained on adult faces, mostly facing the camera in good light.
  These are infants, often side-on, small in the frame, in dim rooms, on a laptop webcam. A laugh is
  also more than a smile: it is a sound, a moment.
- **Check before you trust.** Every number here rests on choices: which person is the baby, what
  counts as a smile, which take to keep, how small a face may be. VideoAnnotator records each one
  in the provenance, and the Video page is where you check them, clip by clip.

### Compare before you trust: one clip, three speech models

Speech recognition shows the same lesson. Here is what three models wrote for the demo family's
clips (VideoAnnotator runs the first; the other two were run separately, for comparison):

| Clip | Whisper large-v3 | Parakeet CTC 1.1B | Qwen3-ASR 1.7B |
|---|---|---|---|
| Peekaboo | Mickey! Peek-a-boo! ×5 | "nickyababble" | Mickey, peekaboo ×5, ah, peekaboo, ah |
| That's Not a Cat | right | right | right |
| That's Not a Hat | right | right | right |
| Nom Nom Nom | "Oh, no, no, no…", looping | (nothing) | Ah! Ah! |
| Tearing Paper | What is this? ×2 | "is" | What is this? What? Hahaha. |

Where the parent speaks clearly to the camera, all three agree. Where the game is sing-song or the
baby makes the sound, each fails in its own way. Whisper loops (VideoAnnotator shortens the loop
to `[…]` and marks it), Parakeet drops what isn't clear adult speech, and only Qwen3-ASR heard the
laugh. Open Nom Nom Nom, select the Speech track and listen. A transcript tells you where the talk
is, not what it was. More:
[speech models on infant-directed speech](../development/speech_models_v1.7.0.md).

## Cite

If you use the data, cite the dataset: Addyman, C. *BabyJokes*, version 1.1, Zenodo,
[10.5281/zenodo.23913806](https://doi.org/10.5281/zenodo.23913806). For VideoAnnotator and the
models, use the methods paragraph from chapter 9, which lists what to cite for each pipeline you
ran.

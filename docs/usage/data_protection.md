# Data protection: what runs where

For researchers, and for the ethics boards and data protection officers who review their
projects. It covers what VideoAnnotator does with participants' video and what, if anything,
leaves the computer.

## In short

- **Everything runs on the computer where you install VideoAnnotator.** Every pipeline runs
  there, and so does the database. Videos and results stay in folders on that computer.
- **No video, audio or result is sent anywhere by default.** Downloads of the models on first use
  are the only network traffic, and they don't carry your data.
- **The one way frames can leave is Ask AI with a remote model server.** Remote servers are
  switched off on a fresh install. Only an administrator can switch them on, and a lab can lock
  them off. Each remote server has to be confirmed before it gets any frames.
- **Usage statistics that the libraries would send are switched off** (pyannote, Hugging Face,
  Ultralytics).

## What runs where

| Part | Where it runs | What it sees |
|---|---|---|
| The server (`videoannotator server`) | Your computer, or a lab machine you install it on | Your videos and results |
| The pipelines (people, faces, speech, speaker turns, scenes) | Inside the server, on the same computer | The videos you run them on |
| The viewer | Your web browser, served by that server | What the server shows it; it talks to no other site |
| Ask AI's model | A model server you choose: Ollama on your computer by default | The frames you ask about |
| Database, results, logs | Folders on the server's computer (see [Where things are kept](#where-things-are-kept)) | Everything above |

If the server is on a lab machine and you use the viewer from your laptop, the video plays from
the server to your browser over your network. Nothing goes through a third party.

## What goes over the network, and when

**Model downloads, the first time a pipeline runs.** Each pipeline downloads its model's weights
once and keeps them in the models folder. These downloads send nothing about your videos:

| Pipeline | Downloaded from |
|---|---|
| People (YOLO26 pose) | Ultralytics' releases on GitHub |
| Faces (DeepFace) | DeepFace's releases on GitHub |
| Faces: action units and gaze (OpenFace 3) | Hugging Face |
| Speech (Whisper large-v3-turbo) | Hugging Face |
| Speaker turns (pyannote community-1) | Hugging Face, with your Hugging Face token, after you accept the model's terms |
| Scenes (PySceneDetect + CLIP) | Hugging Face (the CLIP model) |
| Ask AI | Ollama's library, when you `ollama pull` a model yourself |

For a machine that must stay offline: download the models once on a connected machine, copy the
models folder across, and set `HF_HUB_OFFLINE=1`.

**Usage statistics: off.** Some of the libraries the pipelines use send usage statistics unless
told not to. pyannote.audio 4 reports pipeline names, file durations and speaker counts. Hugging
Face libraries can send usage pings. Ultralytics sends an analytics event on each prediction.
VideoAnnotator switches all three off when it starts, for its own process only, so your settings
for those libraries elsewhere are left alone. You can opt back in to pyannote's with
`PYANNOTE_METRICS_ENABLED=1`.

**Ask AI.** Frames go to the model server you chose, and nowhere else. See
[Ask AI and remote model servers](#ask-ai-and-remote-model-servers).

**Report a problem.** This sends nothing on its own. It shows you a report: the viewer's
version, your browser, the page's name (not its address) and recent error messages. You can then
copy the report, open a GitHub issue, or email it. Read it first: an error message can contain a
file name.

**Nothing else.** The server doesn't check for updates or send any usage data of its own.

## Who can reach the server

- **`videoannotator server` listens on this computer only** (127.0.0.1) by default. The Docker
  services for use (`videoannotator-prod`, `videoannotator-gpu`) publish it to this computer only
  as well.
- **Running `videoannotator` with no command listens on every network interface**, so other
  machines on your network can reach it. For a lab server that's what you want. On a laptop on
  public wifi, use `videoannotator server` instead.
- **Sign-in is required by default.** Every request needs an API key (see
  [authentication](../security/authentication.md)). A key belongs to one person, and an
  administrator can revoke it. `--dev` turns sign-in off: use it only on a computer no one else
  can reach.
- Before running a server for a lab, read the [production checklist](../security/production_checklist.md).

## Where things are kept

Settings → **This server** in the viewer lists the folders below for your installation.

| What | Contains |
|---|---|
| Results folder | One folder per run, holding its results. An uploaded video is kept with its run |
| Database | Runs, projects, notes, Ask AI history, people's API keys (stored as hashes) |
| Logs | The server's log. It names video files and paths, but contains no frames or audio |
| Models folder | Downloaded model weights only |
| `model_server_keys.json` (beside the database) | Keys for model servers, if any were typed in Settings. Only the server's user can read it |

**Videos on the server's folders are read, never changed.** The server doesn't copy or move
them. Results go in the results folder.

**Deleting.** On a run's page, **Delete this run** permanently removes its results, and an
uploaded video kept with them. Removing a project removes only the grouping: its videos and
results stay. To remove everything, stop the server and delete the folders above.

**Exports** (the results table, ELAN files, the methods paragraph) are written where you save
them. They contain the video's name and what the pipelines found. The methods paragraph says
whether a model ran on this computer, the local network or a remote server, but never gives a
server's address.

## Ask AI and remote model servers

Ask AI sends the frames you ask about (a few images, or a short clip) to a model server, and gets
text back. Where that server is decides what leaves the computer. A badge at the top of Ask AI
always says which it is:

- **Local · on this computer**, or **on <server>** for a server on your local network: frames stay
  on this computer or network. The default, Ollama on this computer, is local.
- **Remote · frames are sent to <server>**, in the warning colour: frames go to a server run by
  someone else, such as a hosted API.

What protects participants' video:

- **Remote servers are switched off on a fresh install.** No remote server can be added, and no
  frame sent to one, from the viewer, the API or the command line.
- **Only an administrator can switch them on**, after reading a warning about participants' video.
- **A lab can lock the setting.** With `VIDEOANNOTATOR_REMOTE_MODEL_SERVERS=off` in the server's
  environment, no one can switch remote servers on from the viewer.
- **Each remote server is confirmed before its first frames.**
- **Runs record where the model ran**, in their provenance and the methods paragraph.
- **Keys for hosted APIs** never appear in results, provenance, exports, logs or the history.
  A run's settings can't contain one.

One limit: the server decides local or remote from the address it sends frames to. A tunnel or
proxy on this computer that forwards to a hosted API counts as "local", though frames leave the
computer. Don't set one up for participants' video.

More detail: [Ask AI](ask_ai.md#where-the-video-goes).

## Agents and AI assistants

If you use an AI coding assistant or agent (in a terminal or a chat app) to drive VideoAnnotator,
what it reads goes to the assistant's provider. That's outside VideoAnnotator's control. The
pipelines still run locally, but results, file names, logs or frames that the agent opens are
sent to the provider. For participants' data, treat an agent like a remote model server: check
it against your approvals first.

## For an ethics application

A description you can adapt:

> Video and audio recordings are analysed with VideoAnnotator (version x.y.z), installed on
> [a university-managed workstation / the lab's server]. All analysis runs on that machine; no
> recording, frame or result is sent to an external service. Third-party usage statistics are
> disabled. The installation is configured with `VIDEOANNOTATOR_REMOTE_MODEL_SERVERS=off`, which
> prevents frames being sent to externally hosted AI models. Access requires a personal API key
> issued by [the PI]. Results are stored in [location] and deleted [when].

Before you use it, check:

- [ ] The server runs on a machine your institution approves for this data.
- [ ] `VIDEOANNOTATOR_REMOTE_MODEL_SERVERS=off` is set, if your approval rules out external
      processing (Settings → Ask AI then shows the setting as fixed).
- [ ] Sign-in is on (no `--dev`), and each person has their own key.
- [ ] The results folder and database are on storage your approval covers (encrypted, backed up
      as required).
- [ ] You know how to delete a participant's data: their runs (**Delete this run**), any notes,
      and the original videos, which VideoAnnotator never moves.

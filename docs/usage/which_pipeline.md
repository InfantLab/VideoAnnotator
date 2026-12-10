# Which pipeline for which question

For developmental researchers choosing what to run. Each pipeline measures something narrower
than the behaviour you care about. This page says which pipeline gets closest to each common
question, what you get from it, and where you still need a person. Each pipeline's
[model card](../pipelines_spec.md#pipeline-guides) gives its training data, licence and known
failures.

## At a glance

| Your question | Run | What you get | How close |
|---|---|---|---|
| What did the caregiver say, and how much? | Whisper large-v3-turbo (Speech), pyannote (Speaker turns) | Words with times; who spoke when | Good on clear adult speech; loops on repetitive play talk |
| When does the infant vocalise or laugh? | No pipeline does this well | Speaker turns as candidates to listen to | Not measured: code it yourself |
| How much does each person move? | YOLO26 pose (People) | 17 body points per person per frame | Good for adults; infants are sometimes missed |
| When does the infant smile? | OpenFace 3 (Faces: action units and gaze) | AU12 and AU06 per face per frame | Some agreement with people, not enough to replace them |
| What expression is on a face? | DeepFace (Faces), or OpenFace 3 | One of 7 or 8 expressions per face | Trained on adults; at chance on infants in our test |
| Where is each person looking? Joint attention? | OpenFace 3 for gaze direction; Ask AI for "same thing?" | Gaze angles per face; answers per moment | A direction, not a target: needs checking |
| Is there touch? Who started it? | Ask AI, with an answer shape | One answer per sampled moment | Depends on the model and the question: check it |
| Where is this happening? Are there cuts? | PySceneDetect + CLIP (Scenes) | Cuts, and a setting from a list you can change | Cuts are reliable; settings need checking |
| Something else you can see | Ask AI | Your question answered at each moment | Try it on a few moments first |

Whatever you run, **check it against human coding on a sample of your own videos** before you rely
on it. The [BabyJokes tutorial](tutorial_babyjokes.md) does this for smiles, with Cohen's kappa.

## Caregiver speech

**Run:** Speech (Whisper large-v3-turbo) and Speaker turns (pyannote community-1).

**You get:** the words, with start and end times (`speech` rows in the results table), and who
spoke when (`speaker_turn` rows, labelled `SPEAKER_00`, `SPEAKER_01`, ...). From these you can
count words, turns and speaking time, or code the transcript for content.

**Watch for:**
- Whisper loops on repetitive child-directed speech, songs and laughter. On BabyJokes, it wrote
  "no" about 240 times over 17 s. Runs of more than 8 repeats are shortened to `[…]` and marked:
  listen to those stretches before counting words.
- Speaker labels are per video. Which label is the parent is for you to decide, video by video.
- Set `language` if you know it: on short clips with little speech, the detected language can be
  wrong.

## Infant vocalisations and laughter

**No pipeline measures this well yet.** Whisper mostly leaves infant sounds out of the transcript.
pyannote hasn't been checked on infant vocalisations: they may come out as a speaker of their
own, join the parent's turns, or be missed.

**What you can do:**
- Use speaker turns as candidates, and listen on the Video page. Mark what you hear with notes
  (**N**): notes go into the results table as `note` rows, so your coding sits beside the
  pipelines' output.
- For a whole corpus, use a tool built for child-centred audio, such as the Voice Type Classifier,
  alongside VideoAnnotator.

## Movement

**Run:** People (YOLO26 pose).

**You get:** a box and 17 body points (nose, eyes, ears, shoulders, elbows, wrists, hips, knees,
ankles) for each person in each sampled frame, followed through the video. Each point has a
confidence. Frame-to-frame change in the points is a simple movement measure. You can compute it
from the results table now. Movement measures computed by the server are planned.

**Watch for:**
- Infants are missed more than adults: in 3 of 12 BabyJokes clips the baby wasn't found at all.
- When people overlap, the tracker can give the same person a new number. Check people on the
  Video page.
- Which person is the infant isn't decided for you. Labelling by size (`guess_roles_by_size`) is
  off by default because the smaller person isn't always the baby.
- Points out of view still get a position, with low confidence. Filter by confidence.

## Faces: smiles and expressions

**Run:** OpenFace 3 (Faces: action units and gaze) for facial movements, DeepFace (Faces) for
expression labels.

**You get:** from OpenFace 3, for each face in each sampled frame, the chance (0 to 1) that each of
eight action units is present. AU12, lip corners pulled up, is the smile; with AU06, cheeks
raised, it's the smile that reaches the eyes. From DeepFace, the most likely of seven expressions.

**Prefer action units to expression labels.** An action unit describes what the face did. An
expression label is a guess about the emotion, from a model trained on adult faces.

**Watch for:**
- On BabyJokes, AU12 agreed with parents' reports of laughter on 65% of repetitions (kappa 0.17).
  That's better than chance but not good enough to replace a person. DeepFace's "happy" was at
  chance.
- Faces that are side-on, small or in dim light are missed or misread. Infants' faces on home
  webcams are often all three.
- Report the threshold you use: `action_unit_presence` counts a unit as present above 0.5.

## Gaze and joint attention

**Run:** OpenFace 3 for gaze direction; Ask AI for questions about what people are looking at.

**You get:** OpenFace 3 gives each face's gaze as yaw and pitch angles and a direction. That says
where a face looks relative to the camera, not *what* it looks at. Joint attention needs both
people's gaze and the object.

**What you can do:**
- For "looking at the camera, the screen, or away", gaze angles with a threshold you check on a
  sample.
- For "are they both looking at the same toy?", ask Ask AI at each moment, with a fixed set of
  answers, for example `yes` / `no` / `can't tell`. Then compare with your own coding on a sample.

## Touch

**Run:** Ask AI with an answer shape.

**You get:** an answer per sampled moment. For example, the fields `touch` (yes/no) and
`initiator` (adult, child, both, none) become columns of one table. See [Ask AI](ask_ai.md) for
answer shapes, sampling and running on many videos.

**Watch for:** the answer depends on the model and on the wording. Try a question on a few
moments, fix the wording, then run it. The model sees only the sampled frames, not what happens
between them. Count how many answers didn't fit the shape.

From People's body points you can also compute how near one person's wrist is to the other
person's box. That's proximity, not touch, but it's the same on every run.

## Setting and editing

**Run:** Scenes (PySceneDetect + CLIP).

**You get:** cuts in edited video, and for each scene the setting it looks most like, from a list.
The default list is living room, kitchen, bedroom, outdoor, clinic, nursery, office, playground.
Set `scene_prompts` to the settings in your own study.

**Watch for:** CLIP always picks one of the list, even when none fits: a home video can come out
as "clinic". An unedited recording is one scene.

## Anything else

Ask AI takes any question you can answer by looking at the video, such as "Is the baby in a high
chair?", "Is a book open?" or "How many adults are in view?". Treat each new question as a new
measure: try it on a few moments, compare with your own judgement, then run it and report the
model, the question and the sampling. The methods paragraph gives all three.

## Reporting

**Methods**, beside the other downloads of a run or a project, gives a paragraph saying which
pipelines ran, with which models and settings, and what to cite ([Results out](exporting_results.md#methods-paragraph)).
Add how you checked the output against human coding.

# Pipeline Specifications

Generated: 2026-12-10T10:54:01.409409Z

This file is auto-generated. Do not edit by hand.

| Name | Display Name | Family | Variant | Tasks | Modalities | Capabilities | Backends | Stability | Outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| face_analysis | DeepFace | face | deepface | face-detection,emotion-recognition,age-estimation,gender-prediction | video | person-linking,frame-level-analysis | tensorflow,opencv | stable | COCO:face_detections/emotions/demographics |
| face_openface3_embedding | OpenFace 3 | face | openface3-embedding | face-embedding | image,video | embedding | onnx,pytorch | experimental | JSON:embeddings;JSON:face_features |
| person_tracking | YOLO26 pose | person | yolo26n-pose-bytetrack | object-tracking,pose-estimation | video | real-time,identity-persistence | pytorch | beta | COCO:person_detection/keypoints/tracking;JSON:person_tracks |
| scene_detection | PySceneDetect + CLIP | scene | pyscenedetect-clip | scene-detection,scene-segmentation | video | batch,embedding | pytorch | beta | JSON:scene_boundary/scene_category |
| speaker_diarization | pyannote community-1 | audio | pyannote | speaker-diarization,speaker-segmentation | audio | timeline,speaker-turns | pytorch | stable | RTTM:speaker_turns |
| speech_recognition | Whisper large-v3-turbo | audio | faster-whisper | speech-transcription,automatic-speech-recognition | audio | streaming,word-timestamps,multilingual | ctranslate2 | stable | WebVTT:transcript |
| vlm_annotation | Ask AI | vlm | ollama | frame-classification,vlm-captioning | video | batch | ollama,openai_compatible | experimental | JSON:vlm_label/vlm_reasoning |

Total pipelines: 7

## Pipeline guides

### Faces: where they are and their expression (`face_analysis`)

Finds faces in each sampled frame and estimates each face's expression. Can also estimate age and gender, which are off by default.

What to measure: Smallest face (`min_face_size`, default `30` px), Most faces per frame (`max_faces`, default `10` faces), Expression (`detect_emotions`, default `True`), Age (`detect_age`, default `False`), Gender (`detect_gender`, default `False`).

Homepage: <https://github.com/serengil/deepface>

- WIDER FACE (hard): AP 91.4% (RetinaFace, the face detector used here). [Source](https://arxiv.org/abs/1905.00641)
- DeepFace age model: MAE ± 4.65 (test data not named in the README). [Source](https://github.com/serengil/deepface)
- DeepFace gender model: accuracy 97.44% (test data not named in the README). [Source](https://github.com/serengil/deepface)

None of these figures is for infants or young children. DeepFace's expression model was trained on adult faces, and DeepFace publishes no accuracy figure for it.

Cite: `serengil2026deepface`, `deng2020retinaface`.

**Model card**

- **Model**: RetinaFace finds the faces; DeepFace's expression model gives each face the most likely of seven expressions (angry, disgust, fear, happy, sad, surprise, neutral). Its age and gender models are off by default.
- **Trained on**: Expression: FER2013, small greyscale faces from web images, as DeepFace's README links. Age and gender: IMDB-WIKI, photos of actors and Wikipedia's people. RetinaFace: WIDER FACE (its paper, arXiv 1905.00641).
- **Licence**: MIT (DeepFace and RetinaFace). DeepFace asks users to check the licences of the models' training data before production use.
- **Known to go wrong**:
  - On BabyJokes infants, "happy" agreed with the parents' reports of laughter no better than chance (tutorial, chapter 9).
  - Faces side-on, small or in dim light are missed or mislabelled, and infants' faces on home webcams are often all three.
  - An expression is the likeliest of seven labels for one frame's face, not a measure of emotion: report it as what the face looked like.
  - Age and gender estimates are for adults and mean nothing for infants; they are off by default.

### Faces: action units and gaze (`face_openface3_embedding`)

Finds faces in each sampled frame and measures eight facial action units (each as its chance of being present, 0 to 1), gaze direction and, if turned on, expression, but not head pose. Also describes each face in a way that tells people apart.

What to measure: Smallest face (`min_face_size`, default `32` px).

Homepage: <https://github.com/CMU-MultiComp-Lab/OpenFace-3.0>

- DISFA: action unit F1 60 (OpenFace 3.0 (MTL) row, Table III). [Source](https://arxiv.org/abs/2506.02891)
- MPII: gaze, difference in angle 4.25 (OpenFace 3.0 (MTL) row, Table III). [Source](https://arxiv.org/abs/2506.02891)
- AffectNet: 8-emotion accuracy 0.56 (OpenFace 3.0 (MTL) row, Table III). [Source](https://arxiv.org/abs/2506.02891)
- 300W: landmark NME (inter-ocular) 2.87 (OpenFace 3.0 (MTL) row, Table III). [Source](https://arxiv.org/abs/2506.02891)

The paper reports a multitask model (these figures) and single-task ones; it does not say which the released package uses. Installed from `openface-test`, the package CMU's repository names; neither has changed since June 2025. Its licence allows non-commercial research use only.

Cite: `hu2025openface3`.

**Model card**

- **Model**: OpenFace 3.0 (CMU), one model for 98 facial landmarks, eight action units, gaze and expression, plus a description of each face used to tell people apart. Weights from Hugging Face (nutPace/openface_weights).
- **Trained on**: Landmarks: 300W and WFLW. Action units: DISFA and BP4D. Gaze: MPIIGaze and Gaze360. Expression: AffectNet. The backbone was pretrained on VGGFace2 (the paper, Table I). Mostly adult faces.
- **Licence**: Academic or non-profit, non-commercial research use only (CMU's licence). Not for commercial use.
- **Known to go wrong**:
  - AU12 (lip corners pulled up, a smile) agreed with BabyJokes parents' reports of laughter on 65% of repetitions, kappa 0.17: better than chance, not a stand-in for a human coder (tutorial, chapter 9).
  - Each action unit is the chance it is present, per face per frame, not its intensity: choose a threshold and report it.
  - Faces turned away or small in the frame are missed.

### People: where they are and how they move (`person_tracking`)

Finds each person in each sampled frame, follows them through the video, and marks 17 body points (nose, shoulders, wrists, knees and so on).

What to measure: Follow each person through the video (`track_mode`, default `True`), Label people parent or infant by size (`guess_roles_by_size`, default `False`).

Homepage: <https://docs.ultralytics.com/tasks/pose/>

- COCO Keypoints val2017: mAP pose 50-95 (e2e) 57.2 (yolo26n-pose at 640 px, end-to-end (no NMS); yolo11n-pose, the previous default, 50.0). [Source](https://docs.ultralytics.com/models/yolo26/)

Cite: `jocher2026yolo26`, `zhang2022bytetrack`.

**Model card**

- **Model**: YOLO26n-pose (Ultralytics), the smallest YOLO26 pose model, with the ByteTrack tracker to follow each person from frame to frame.
- **Trained on**: COCO Keypoints: everyday photos from the web with 17 body points marked on each person. Not chosen for infants or for home video.
- **Licence**: AGPL-3.0 for the code and the weights, or an Ultralytics Enterprise licence. Research use is fine; building it into closed software, or running it as a service for others, needs that software under AGPL-3.0 or the enterprise licence.
- **Known to go wrong**:
  - Infants are missed: on 12 BabyJokes home-webcam clips the baby wasn't detected at all in 3 (2026-11-26).
  - When people overlap or leave the frame, the tracker can give the same person a new number. Count people from what you see on the Video page, not from the numbers.
  - Which person is the parent and which the infant isn't decided: labelling by size is off by default, because the smaller person isn't always the baby.
  - Body points out of view are still given a position, with low confidence. Filter points by their confidence.

### Scenes: cuts and settings (`scene_detection`)

Finds where the video cuts from one shot to another and labels the kind of setting each scene shows.

What to measure: Shortest scene (`min_scene_length`, default `1.0` s).

Homepage: <https://www.scenedetect.com/>

No published benchmark.

Neither PySceneDetect nor CLIP publishes an accuracy figure for finding cuts or labelling scene settings.

Cite: `castellano_pyscenedetect`, `radford2021clip`, `ilharco2021openclip`, `schuhmann2022laion`.

**Model card**

- **Model**: PySceneDetect finds cuts from changes between frames (no learning). CLIP ViT-B-32 (OpenCLIP, laion2b_s34b_b79k) then picks which of a list of settings each scene looks most like: by default living room, kitchen, bedroom, outdoor, clinic, nursery, office, playground.
- **Trained on**: CLIP: LAION-2B, two billion English image-text pairs from the web, uncurated (its model card).
- **Licence**: BSD-3-Clause (PySceneDetect); MIT (the CLIP weights). LAION's card puts deployed use out of scope and English prompts only.
- **Known to go wrong**:
  - CLIP always picks one of the list, even when none fits: a home video can come out as "clinic". Check the labels, or set the list (`scene_prompts`) to the settings in your study.
  - A continuous webcam recording has no cuts, so it is one scene.
  - Gradual changes, such as fades or a camera slowly turning, can be missed as cuts.

### Speaker turns: who spoke when (`speaker_diarization`)

Splits the audio into turns and says which speaker each turn belongs to, without naming them.

What to measure: Fewest speakers (`min_speakers`, default `1` speakers), Most speakers (`max_speakers`, default `10` speakers).

Homepage: <https://huggingface.co/pyannote/speaker-diarization-community-1>

- AMI (IHM): DER % 17.0 (community-1; benchmark last updated 2025-09). [Source](https://github.com/pyannote/pyannote-audio#benchmark)
- DIHARD 3 (full): DER % 20.2 (community-1; benchmark last updated 2025-09). [Source](https://github.com/pyannote/pyannote-audio#benchmark)
- VoxConverse (v0.3): DER % 11.2 (community-1; benchmark last updated 2025-09). [Source](https://github.com/pyannote/pyannote-audio#benchmark)

These sets are meetings, broadcasts and phone calls between adults; none measures parent–infant interaction or infant vocalisations.

Cite: `plaquet2023powerset`, `pyannote2025community1`, `bredin2023pyannote`.

**Model card**

- **Model**: pyannote speaker-diarization-community-1: finds speech, splits it into turns, and groups the turns by voice (SPEAKER_00, SPEAKER_01, ...).
- **Trained on**: Not stated on the model's page. Its benchmarks are meetings, broadcasts and phone calls between adults.
- **Licence**: CC-BY-4.0: cite it. Gated: accept its conditions on Hugging Face and give a token to download it.
- **Known to go wrong**:
  - Not measured on parent-infant interaction: whether an infant's vocalisations become a speaker, join the parent's turns or are left out hasn't been checked. Listen before counting turns.
  - Speaker labels are per video: SPEAKER_00 in one video isn't the same person as SPEAKER_00 in the next.
  - Overlapping speech and laughter make turn boundaries less reliable.

### Speech: what was said (`speech_recognition`)

Transcribes speech into timed text, with the time of each word.

What to measure: Language (`language`, default `None`), Transcribe or translate (`task`, default `transcribe`), Shorten repeated text (`shorten_repeats`, default `8`), Time of each word (`word_timestamps`, default `True`), Shortest segment (`min_segment_duration`, default `1.0` s).

Homepage: <https://github.com/SYSTRAN/faster-whisper>

- Transcribing 13 minutes of audio (GPU, large-v2, beam 5): time 1m03s (openai-whisper 2m23s) (faster-whisper fp16 against openai-whisper fp16, on an RTX 3070 Ti). [Source](https://github.com/SYSTRAN/faster-whisper#benchmark)

OpenAI publishes large-v3-turbo's accuracy only as charts: "Across languages, the turbo model performs similarly to large-v2", with larger drops for some languages such as Thai and Cantonese (github.com/openai/whisper/discussions/2363). No figure measures child-directed speech, infant vocalisations or overlapping talk. On a CPU, a smaller model (whisper_model small) is much faster.

Cite: `radford2023whisper`.

**Model card**

- **Model**: Whisper large-v3-turbo (OpenAI): large-v3 pruned from 32 decoder layers to 4 and fine-tuned, run on faster-whisper (a CTranslate2 conversion).
- **Trained on**: Turbo's own training data isn't stated (its model card: "No information provided"); Whisper models were trained on more than 5 million hours of labelled audio. Nothing in particular on child-directed speech or infant vocalisations.
- **Licence**: MIT (the weights, faster-whisper and the conversion).
- **Known to go wrong**:
  - Loops on repetitive child-directed speech and laughter: on BabyJokes, "no" about 240 times over 17 s of Nom Nom Nom. More than 8 repeats are shortened to `[…]` and the segment marked `repeats_shortened`: listen to those stretches.
  - Writes text that wasn't said, especially on non-speech audio, such as "Thank you." at the end of a clip.
  - The language is detected per video unless set: a 4 s clip of an infant squealing came out as Korean. Set `language` when you know it.
  - Infant vocalisations are mostly not transcribed, so a transcript isn't a measure of infant vocal activity.
  - With `temperature_fallback` on (off by default), the same video gives a different transcript on each run.

### Ask AI: your question about each moment (`vlm_annotation`)

Asks a vision-language model your question about frames sampled every few seconds, and records its answer and reasoning for each one.

What to measure: Question (`prompt`, default `Classify as TOUCH only if:
The mother's hand or arm is actually in physical contact with the infant's body.

Classify as NO_TOUCH if:
The mother's hand or arm visually overlaps the infant in the image, but one is clearly in front of or behind the other (the apparent contact is camera perspective, not real contact).
The mother's hand or arm is near but not actually touching the infant.

Return ONLY: TOUCH or NO_TOUCH.
`), Answer shape (`answer_shape`, default `None`), Frames per sample (`sampling_mode`, default `single_frame`), Sample every (`frame_interval_sec`, default `5.0` s), Frames apart (`burst_spacing_sec`, default `None` s).

Homepage: <https://github.com/InfantLab/VideoAnnotator/blob/master/docs/development/vlm_annotation_pipeline.md>

No published benchmark.

Depends on the model you choose and on your question, so no figure applies to this pipeline as such. See your model's page, for example https://ollama.com/library/qwen3.5.

Cite: `ollama`.

**Model card**

- **Model**: The vision model you choose on your model server. The default is qwen3.5:9b, on Ollama on this computer.
- **Trained on**: Depends on the model: see its own page.
- **Licence**: The pipeline is VideoAnnotator's (MIT); the model has its own licence, on its page.
- **Known to go wrong**:
  - Answers change with the wording of the question and between models: try a question on a few moments, then keep the wording and model fixed for a run.
  - Without a stated answer format the answers are free text. Give the allowed answers, or set an answer shape, and count the answers that didn't fit.
  - The model sees only the sampled frames, or a short clip: no sound, and nothing between samples.
  - Models can describe things that aren't there. Check answers against the video.

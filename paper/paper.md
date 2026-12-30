---
title: "VideoAnnotator: local, checkable multi-modal annotation of video for behavioral research"
tags:
  - Python
  - TypeScript
  - video analysis
  - behavioral science
  - reproducibility
  - machine learning
authors:
  - name: Caspar Addyman
    orcid: 0000-0003-0001-9548
    corresponding: true
    affiliation: 1
  - name: Jeremiah Ishaya
    orcid: 0000-0002-9014-9372
    affiliation: 1
  - name: Irene Uwerikowe
    orcid: 0000-0002-1293-7349
    affiliation: 1
  - name: Daniel Stamate
    orcid: 0000-0001-8565-6890
    affiliation: 2
  - name: Jamie Lachman
    orcid: 0000-0001-9475-9218
    affiliation: 3
  - name: Mark Tomlinson
    orcid: 0000-0001-5846-3444
    affiliation: 1
affiliations:
  - name: Institute for Life Course Health Research (ILCHR), Stellenbosch University, South Africa
    index: 1
  - name: Department of Computing, Goldsmiths, University of London, United Kingdom
    index: 2
  - name: Department of Social Policy and Intervention (DISP), University of Oxford, United Kingdom
    index: 3
date: 30 December 2026
bibliography: paper.bib
---

# Summary

**VideoAnnotator** is an open-source tool for researchers who code behavior from video. It finds the people, faces, speech and scenes in a set of videos, writes the results in standard formats, and draws them back onto the video so that a person can check them. It runs on the researcher's own computer, which matters when the videos show children, patients or other people who agreed to take part in a study and not to have their image uploaded.

Six pipelines cover the main modalities: person tracking and pose with YOLO26 and ByteTrack [@yolo26; @bytetrack]; facial expression with DeepFace [@deepface]; facial action units, gaze and face embeddings with OpenFace 3 [@openface3]; scene detection with PySceneDetect and CLIP [@pyscenedetect; @clip]; speech recognition with Whisper [@whisper]; and speaker diarization with pyannote [@pyannote]. A seventh, **Ask AI**, puts the researcher's own question to a vision-language model at chosen moments of a video.

The **viewer** is part of the same program and opens in a web browser. It shows each video with every result overlaid, a table of results that follows playback, and a timeline with one lane per track. Results leave as one table for R or Python, as ELAN files to set beside human coding, or as a methods paragraph that names the models and settings used.

# Statement of need

Observational video is central to behavioral research, but human coding is costly, slow and hard to reproduce across sites [@observer]. Automated models can scale, and bring two problems of their own.

The first is integration. Each model has its own installation, input and output format, so a study that needs pose, faces and speech from the same videos starts with an engineering project. The second is trust. These models were mostly trained on adults, in good light, facing the camera. A toddler on a home webcam is none of those things. Researchers have to be able to *see* where a detector went wrong before they draw conclusions from it, and most tools hand over a file of numbers and leave it there.

VideoAnnotator is for developmental psychologists, clinicians and others who study interaction and who may not write code. It installs with one line, runs from the browser, and treats checking the output as part of the job.

# State of the field

**Manual annotation tools** such as ELAN [@elan], Datavyu [@datavyu] and BORIS [@boris] are rich coding environments built on the assumption that a person is the source of the annotation. VideoAnnotator complements them: it exports to ELAN, so automated tracks and human coding can sit side by side.

**Single-modality libraries** do one thing well. DeepLabCut [@deeplabcut] and YOLO [@yolo26] estimate pose; Py-Feat [@pyfeat] and OpenFace [@openface3] measure faces; openSMILE [@opensmile] extracts acoustic features. Each has its own output schema, and none coordinates across modalities.

**Scientific image viewers** such as napari [@napari] and Fiji [@imagej] are extensible, but built around microscopy and not around speech, speakers and people in video. **Dataset platforms** such as FiftyOne [@fiftyone] and Label Studio [@labelstudio] are designed for curating and labeling training data.

We study parent–child interaction, and needed person tracking, facial expression, speech and speaker turns from the same videos, in one place, without the videos leaving the building. We found no tool that did this, so we built one.

# Software design

**Pipelines.** Each pipeline is a Python class with a common interface and a YAML file describing its settings, outputs, models and licenses. The command line, the API and the viewer all read that file, so a new pipeline appears in all three. Pipelines install separately, so a lab that only needs speech doesn't have to download the vision models.

**Standard outputs with provenance.** Results are written as COCO JSON, WebVTT, RTTM or plain JSON, in ordinary folders. Each records the pipeline and software version, the settings, and the model with its exact revision where the source reports one. The results table, the ELAN files and the methods paragraph are all built from these files alone. They can therefore be regenerated from a results folder years later, and where something wasn't recorded they say so.

**One program, three ways in.** A FastAPI [@fastapi] server runs jobs in the background and serves the viewer. Running pipelines, asking questions and exporting results can also be done from the command line, for scripts and clusters. It is distributed as a Docker image with a one-line installer, and as a Python package for Python 3.12 and 3.13.

**A viewer organized around videos.** A React and TypeScript application lists videos, not jobs, and gathers everything known about a video on one page (\autoref{fig:viewer}). Reading modalities against each other on a shared timeline shows what a single output hides: a speaker label that disagrees with who is on screen, or a track that drops out when two people overlap. Researchers can compare runs, and add their own timed notes, which are exported with the results.

![The Video page, with a clip from the public BabyJokes dataset [@babyjokes]. Poses, faces and subtitles are drawn on the video, beside the table of results and above the timeline. The expression model has labeled a parent playing peekaboo as "sad": the kind of error the viewer is there to make visible.\label{fig:viewer}](figure1.png)

**Questions for a vision-language model.** Ask AI samples moments from a video and asks a model the same question at each, independently, so that one answer can't influence the next. The question can define the shape of its answer (yes or no, one of a list, a number). Every answer is checked against that shape, and one that doesn't fit is marked as such and never recorded as a value. The model runs on a local server by default. Remote servers are switched off until an administrator allows them, and each must then be confirmed before it receives a frame.

# Research impact statement

VideoAnnotator was developed at Stellenbosch University to analyze caregiver–child interaction videos collected at several sites in sub-Saharan Africa for the Global Parenting Initiative. It consolidates workflows the authors developed at Goldsmiths, University of London, and Stellenbosch University, which have supported published studies of toddler sensorimotor synchronisation [@rocha2022] and mother–infant synchrony [@stamate2023; @stamate2024], and an evaluation of facial emotion recognition models on caregiver–child video [@uwerikowe2026]. The software is used in ongoing parenting-intervention research within the authors' group, with pilot analyses of over 500 videos, and was presented at the International Conference on Infant Studies (Glasgow, 2024).

The documentation includes a worked study that anyone can repeat, on BabyJokes [@babyjokes], an open dataset of 390 clips of parents trying to make their babies laugh. It runs the pipelines on every clip and compares their output with what the parents reported.

# Quality control

Automated tests cover the pipelines, the API, the command line and the viewer, and run on Linux, macOS and Windows for each change. They include browser tests of complete tasks against a running server, and fuzz testing of the API. The build fails if coverage of the Python code falls below 80%. Each pipeline has a model card giving its training data, license and known failures.

# Statement of limitations

VideoAnnotator can't be more accurate than its models, and on infants they are often poor. In the BabyJokes study, a smile detected by OpenFace 3 (action unit 12) agreed with parents' reports of laughter on 65% of 319 repetitions (Cohen's $\kappa = 0.17$). DeepFace's "happy" label agreed on 53% of 314 ($\kappa = 0.04$), which is close to chance. Infants are sometimes missed by the person tracker, and no pipeline yet detects infant vocalizations well. We recommend checking any measure against human coding on a sample of a study's own videos before relying on it.

The software runs on one machine, and long videos benefit from a GPU. The viewer adds notes but doesn't correct a pipeline's output; corrections are made in ELAN. Consent, data governance and ethical approval remain the responsibility of the researchers.

# AI usage disclosure

Generative AI tools (GitHub Copilot and Claude, Anthropic) were used during development for code, tests and documentation, and Claude was used to revise this manuscript from an earlier version by the authors. The human authors made the core design decisions, which are recorded in dated design documents in the repository (`specs/` and `docs/development/`). The authors take full responsibility for the software and this paper.

# Acknowledgements

We acknowledge the open-source communities behind the upstream models integrated by VideoAnnotator, in particular OpenFace, Whisper, pyannote, Ultralytics YOLO, DeepFace, LAION, and PySceneDetect.

This project was supported by the Global Parenting Initiative and funded by The LEGO Foundation.

# References

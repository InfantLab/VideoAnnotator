# Contract: the journeys

Each runs alone (FR-004) against `serve.py`, in Chromium, with the four-word scan after every
navigation and the egress check at the end. A failure attaches a screenshot, the trace and the
server log (FR-005). Budget for all of them with the release checks: 10 minutes (FR-007).

| Id | File | Owner | Steps | Checks |
|---|---|---|---|---|
| J1 | `add-video.spec.ts` | 029 | open Videos; add `clip.webm` by upload; open it | it is listed; the Video page plays it (currentTime advances) |
| J2 | `ask.spec.ts` | 027 | Ask AI; choose the video; write a question; Try on 10 moments | one answer per sampled moment; first-answer time < 60 s, reported |
| J3 | `run-and-stop.spec.ts` | 027 | Run on whole video with the fake delaying; watch; Stop | answers appear one by one; after Stop, "Stopped after N of M" and the N answers stay |
| J4 | `review.spec.ts` | 028 | finish a run; open the video | the Ask AI lane has a marker at each answer's time; clicking one seeks there |
| J5 | `export.spec.ts` | 029 | finish a run; export the results table | the CSV has one row per answer and the run's provenance columns |
| J6 | `run-again.spec.ts` | 029 | finish a run; Run again… with the interval changed | two runs on Runs, told apart by their settings; both open |
| H | `hosted.spec.ts` | 033 | as admin switch remote on; add `https://hosted.example`; Try | warning and confirmation before any request reaches the fake; then it does |

A journey sets the fake (`POST /__e2e__/fake-vlm`) as its first step. Steps are named in the
researcher's words ("Stop the run"), never by selector.

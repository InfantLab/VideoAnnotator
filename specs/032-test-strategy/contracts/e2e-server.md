# Contract: the journey server (`tests/e2e/serve.py`)

Started by Playwright's `webServer` (or by hand) to give the journeys a real VideoAnnotator
server with fake models and an empty data folder.

## Command

```bash
uv run python tests/e2e/serve.py [--port 18999] [--data DIR] [--log FILE]
```

| Argument | Default | Meaning |
|---|---|---|
| `--port` | 18999 | port on 127.0.0.1 (never another interface) |
| `--data` | a new temporary folder | holds `db.sqlite`, `storage/`, `shared/`, `results/` |
| `--log` | `<data>/server.log` | the server's log, attached to a failed journey |

Ready when `GET /health` answers 200. Stops on SIGTERM and deletes a temporary `--data`.

## What it sets before the app starts

- `AUTH_REQUIRED=false`; database, `STORAGE_ROOT`, results folder and
  `VIDEOANNOTATOR_INGEST_ROOTS` inside `--data`; `HF_HUB_OFFLINE=1`.
- `shared/` holds `clip.webm`, a 10 s synthetic video (`synthetic_video.py`, VP8, 10 fps, 160×120): WebM because Playwright's Chromium has no H.264 and no browser plays AVI.
- Ask AI's Ollama client → `FakeVLM` (runs) and `FakeTryVLM` (tries); the OpenAI-compatible
  transport → `FakeOpenAIServer` for host `hosted.example` only.
- The egress guard (`tests/e2e/egress.py`) installed in this process.

## Test-only routes (mounted by `serve.py`, not by the server)

| Route | Body / answer |
|---|---|
| `POST /__e2e__/fake-vlm` | `{"hold_run_call": int\|null, "delay_s": float, "answers": [str]}`; resets the call log |
| `POST /__e2e__/fake-vlm/release` | lets a held call go on |
| `GET /__e2e__/fake-vlm` | `{"calls": [{"role": "try"\|"run", "prompt": str, "t": float}]}` |
| `GET /__e2e__/egress` | `{"refused": [{"address": str, "port": int, "stack": str}]}` |
| `POST /__e2e__/egress/reset` | clears the record |
| `GET /__e2e__/hosted` | the fake hosted server's request log (`method`, `path`, `authorized`) |

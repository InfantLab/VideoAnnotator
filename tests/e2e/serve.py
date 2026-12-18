"""A real VideoAnnotator server with fake models, for the journeys (spec 032).

    uv run python tests/e2e/serve.py [--port 18999] [--data DIR]

Everything it writes is under `--data` (a new temporary folder by default,
removed on exit): database, storage, shared folder (with `clip.webm`, a 10 s
synthetic video), results, logs. Ollama is `tests/e2e/fake_ollama.py`, over
HTTP on 127.0.0.1; OpenAI-compatible servers are
`tests/fixtures/fake_openai_server.py`, reached through a transport, never a
socket. Nothing may leave the machine
(`tests/e2e/egress.py`). See specs/032-test-strategy/contracts/e2e-server.md.
"""

import argparse
import os
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOSTED = "hosted.example"


def _prepare(data: Path) -> dict[str, Path]:
    paths = {name: data / name for name in ("storage", "shared", "results", "logs")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    # The server reads a .env found from the working directory up; the
    # repository's own .env names the developer's database and storage.
    os.chdir(data)
    # A real Hugging Face token makes the readiness check call huggingface.co.
    for name in ("HUGGINGFACE_TOKEN", "HF_AUTH_TOKEN", "HF_TOKEN"):
        os.environ.pop(name, None)
    os.environ.update(
        {
            "AUTH_REQUIRED": "false",
            "VIDEOANNOTATOR_DB_PATH": str(data / "videoannotator.db"),
            "DATABASE_URL": f"sqlite:///{data / 'videoannotator.db'}",
            "STORAGE_BASE_DIR": str(paths["storage"]),
            "TOKEN_DIR": str(data / "tokens"),
            "LOG_DIR": str(paths["logs"]),
            "MODEL_CACHE_DIR": str(data / "models"),
            "OPENAI_API_KEY": "not-a-key",
            "STORAGE_ROOT": str(paths["storage"]),
            "VIDEOANNOTATOR_RESULTS_DIR": str(paths["results"]),
            "VIDEOANNOTATOR_INGEST_ROOTS": str(paths["shared"]),
            "VIDEOANNOTATOR_LOG_DIR": str(paths["logs"]),
            "HF_HUB_OFFLINE": "1",
            "VIDEOANNOTATOR_BACKGROUND_PROCESSING": "true",
        }
    )
    from tests.fixtures.synthetic_video import (
        SyntheticVideoSpec,
        write_synthetic_video_avi,
    )

    # WebM: Playwright's Chromium has no H.264 and no browser plays AVI.
    write_synthetic_video_avi(
        paths["shared"] / "clip.webm",
        SyntheticVideoSpec(fps=10, num_frames=100),
        fourcc_code="VP80",
    )
    return paths


def _check_isolated(data: Path) -> None:
    """Refuse to serve unless every database the app opens is under `data`."""
    from videoannotator.api import database as storage_db
    from videoannotator.database import database as db_module

    places = {
        "database": db_module.DATABASE_URL.removeprefix("sqlite:///"),
        "storage database": str(storage_db.get_current_database_path()),
    }
    for name, place in places.items():
        if not Path(place).resolve().is_relative_to(data.resolve()):
            raise SystemExit(f"journey server: the {name} is {place}, not under {data}")


def _admin_key() -> str:
    from videoannotator.auth.token_manager import get_token_manager
    from videoannotator.database import database as db_module

    db_module.Base.metadata.create_all(bind=db_module.engine)
    key, _ = get_token_manager().generate_api_key(
        user_id="e2e",
        username="e2e-admin",
        email="e2e-admin@localhost",
        scopes=["read", "write", "admin"],
    )
    return key


def _fakes() -> Any:
    from tests.e2e import fake_ollama
    from tests.fixtures.fake_openai_server import FakeOpenAIServer
    from videoannotator.pipelines.vlm_annotation import openai_client

    ollama = fake_ollama.start()
    os.environ["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{ollama.server_address[1]}"
    hosted = FakeOpenAIServer(flavour="vllm")
    openai_client.DEFAULT_TRANSPORT = hosted.transport
    return hosted


def _router(info: dict[str, Any], hosted: Any) -> Any:
    from fastapi import APIRouter
    from pydantic import BaseModel

    from tests.e2e import egress
    from tests.e2e.fake_ollama import STATE

    router = APIRouter(prefix="/__e2e__", include_in_schema=False)

    @router.get("/info")
    def get_info() -> dict[str, Any]:
        return info

    class FakeSettings(BaseModel):
        hold_run_call: int | None = None
        delay_s: float = 0.0
        answers: list[str] = []

    @router.post("/fake-vlm")
    def set_fake(settings: FakeSettings) -> dict[str, Any]:
        STATE.configure(settings.delay_s, settings.answers, settings.hold_run_call)
        return {"ok": True}

    @router.post("/fake-vlm/release")
    def release() -> dict[str, Any]:
        STATE.release.set()
        return {"ok": True}

    @router.get("/fake-vlm")
    def fake_log() -> dict[str, Any]:
        return {"calls": list(STATE.calls)}

    @router.get("/egress")
    def refused() -> dict[str, Any]:
        return {"refused": [r.as_dict() for r in egress.REFUSED]}

    @router.post("/egress/reset")
    def reset_egress() -> dict[str, Any]:
        egress.reset()
        return {"ok": True}

    @router.get("/hosted")
    def hosted_log() -> dict[str, Any]:
        return {
            "requests": [
                {"method": r.method, "path": r.path, "authorized": r.authorized}
                for r in hosted.requests
            ]
        }

    return router


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=18999)
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args(argv)

    temporary = args.data is None
    data = Path(tempfile.mkdtemp(prefix="va-e2e-")) if temporary else args.data
    data.mkdir(parents=True, exist_ok=True)
    paths = _prepare(data)
    try:
        hosted = _fakes()
        _check_isolated(data)
        key = _admin_key()
        from videoannotator.api.main import app

        info = {
            "data": str(data),
            "shared": str(paths["shared"]),
            "log": str(paths["logs"] / "api_server.log"),
            "admin_key": key,
            "database": str(data / "videoannotator.db"),
            "hosted": f"https://{HOSTED}",
        }
        before = len(app.router.routes)
        app.include_router(_router(info, hosted))
        # Ahead of the viewer's catch-all mount, which would answer first.
        added = app.router.routes[before:]
        del app.router.routes[before:]
        app.router.routes[0:0] = added

        from tests.e2e import egress

        egress.install(fake_hosts={HOSTED})
        import uvicorn

        # Uvicorn re-raises SIGTERM after shutting down; exit normally so the
        # temporary data folder is removed.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        if temporary:
            shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    main()

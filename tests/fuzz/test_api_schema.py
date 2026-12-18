"""The server never answers 5xx to what it's sent (spec 032 US4, FR-017-019).

Schemathesis generates requests from the server's own OpenAPI description and
sends them to the app in-process. A request the server can't use must get a
4xx that says why, never an internal error. On a failure Schemathesis prints
a `curl` line that reproduces it.

The root conftest already points the server at a temporary database with
background processing off, so submitted jobs only queue. Nothing leaves the
machine: the journeys' egress guard refuses any outside connection (a model
server address in a request is looked up, by design, and refused), and the
default Ollama address has nothing listening.

Run: `uv run pytest -m fuzz tests/fuzz` (excluded from the default run).
"""

from __future__ import annotations

import os
import re
import uuid

import pytest
import schemathesis
from hypothesis import HealthCheck, settings

from tests.e2e import egress
from videoannotator.api.main import app

pytestmark = pytest.mark.fuzz

# About 3 minutes locally at 150 (VA_FUZZ_EXAMPLES=200 for a deeper look).
MAX_EXAMPLES = int(os.environ.get("VA_FUZZ_EXAMPLES", "150"))

# Routes that start real work or never end, each with why it isn't fuzzed.
EXCLUDED: dict[str, str] = {
    "POST /api/v1/pipelines/extras/{extra}/install": "runs pip install",
    "POST /api/v1/system/restart": "restarts the server",
    "POST /api/v1/results/open": "opens a folder on the desktop",
    "GET /api/v1/events/stream": "a stream that never ends",
    "GET /api/v1/debug/mock-events": "a stream that never ends",
}


def _error_code(response) -> str | None:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return None
    return error.get("code") if isinstance(error, dict) else None


@schemathesis.check
def not_an_internal_error(ctx, response, case):
    """No 5xx, except the server saying on purpose, with an error code, that
    something it depends on is down: 503 (an unhealthy health check, an
    unreachable model server) or 502 (the model server failed the call)."""
    status = response.status_code
    deliberate = status in (502, 503) and _error_code(response) not in (
        None,
        "INTERNAL_ERROR",
    )
    if status >= 500 and not deliberate:
        raise AssertionError(
            f"{status} for {case.method} {case.path}: {response.text[:500]}"
        )


ADMIN = {"id": str(uuid.uuid4()), "username": "fuzz", "is_admin": True}


def _excluded_pattern() -> str:
    paths = {key.split(" ", 1)[1] for key in EXCLUDED}
    return "^(" + "|".join(re.escape(p) for p in sorted(paths)) + ")$"


schema = schemathesis.openapi.from_asgi("/openapi.json", app).exclude(
    path_regex=_excluded_pattern()
)


@pytest.fixture(scope="module", autouse=True)
def fuzz_server(tmp_path_factory):
    from videoannotator.api.database import reset_storage_backend
    from videoannotator.api.middleware.auth import validate_api_key
    from videoannotator.api.v1 import ingest as ingest_module
    from videoannotator.pipelines.vlm_annotation import ollama_client

    root = tmp_path_factory.mktemp("fuzz")
    shared = root / "shared"
    shared.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("STORAGE_ROOT", str(root / "storage"))
        mp.setenv("VIDEOANNOTATOR_RESULTS_DIR", str(root / "results"))
        # Nothing listens here: model routes get a quick "unreachable".
        mp.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
        mp.setattr(ingest_module, "INGEST_ROOTS", str(shared))
        # A run's model calls retry with backoff; no request here should wait on it.
        mp.setattr(ollama_client.time, "sleep", lambda _s: None)
        reset_storage_backend()
        app.dependency_overrides[validate_api_key] = lambda: ADMIN
        egress.install()
        try:
            yield
        finally:
            egress.uninstall()
            app.dependency_overrides.clear()
            reset_storage_backend()


def test_excluded_routes_exist():
    paths = app.openapi()["paths"]
    for key in EXCLUDED:
        method, path = key.split(" ", 1)
        assert method.lower() in paths.get(path, {}), f"{key} is no longer a route"


@schema.parametrize()
@settings(
    max_examples=MAX_EXAMPLES,
    derandomize=True,
    deadline=None,
    suppress_health_check=list(HealthCheck),
)
def test_no_server_errors(case):
    case.call_and_validate(checks=[not_an_internal_error])

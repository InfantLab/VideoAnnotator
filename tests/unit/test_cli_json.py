"""--json prints the server's answer and nothing else (spec 032 FR-013)."""

import json
from types import SimpleNamespace

import pytest
import requests
from typer.testing import CliRunner

from videoannotator.cli import app

JOB = {"id": "j1", "status": "completed", "selected_pipelines": ["scene_detection"]}


def _response(body, status=200):
    return SimpleNamespace(
        status_code=status,
        ok=status < 400,
        json=lambda: body,
        content=b"x",
        text=json.dumps(body),
    )


@pytest.fixture
def server(monkeypatch):
    answers = {
        "/api/v1/jobs/j1": JOB,
        "/api/v1/jobs/": {"jobs": [JOB], "total": 1},
        "/api/v1/jobs/j1/rerun": {**JOB, "id": "j2", "status": "pending"},
        "/api/v1/prompts/": {"prompts": []},
        "/api/v1/vlm/models": {"base_url": "http://127.0.0.1:11434", "models": []},
    }

    def answer(url, **_):
        return _response(answers[url.split("18011", 1)[1]])

    monkeypatch.setattr(requests, "get", answer)
    monkeypatch.setattr(requests, "request", lambda method, url, **kw: answer(url))


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["job", "status", "j1"], JOB),
        (["job", "list"], {"jobs": [JOB], "total": 1}),
        (["job", "rerun", "j1"], {**JOB, "id": "j2", "status": "pending"}),
        (["prompts", "list"], {"prompts": []}),
        (["vlm", "models"], {"base_url": "http://127.0.0.1:11434", "models": []}),
    ],
)
def test_json_is_the_whole_output(server, args, expected):
    result = CliRunner().invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == expected

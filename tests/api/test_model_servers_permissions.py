"""Who may change model servers and name key variables, and what keys do
(the review of v1.7.1, PR #16)."""

import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.fake_openai_server import FakeOpenAIServer
from videoannotator import model_servers, secrets_store
from videoannotator.api.errors import APIError
from videoannotator.api.main import app
from videoannotator.api.middleware.auth import validate_api_key
from videoannotator.api.v1 import ask
from videoannotator.api.v1 import vlm as vlm_module
from videoannotator.database import database as db_module
from videoannotator.database.models import ModelServer
from videoannotator.pipelines.vlm_annotation import ollama_client, openai_client

client = TestClient(app)

URL = "/api/v1/model-servers"
LAB = "http://127.0.0.1:8000/v1"
KEY = "sk-review-0123456789"
ADMIN = {"id": "admin", "is_admin": True}
ANA = {"id": "ana", "is_admin": False}
BEN = {"id": "ben", "is_admin": False}


def _as(user):
    app.dependency_overrides[validate_api_key] = lambda: user


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    db_module.Base.metadata.create_all(bind=db_module.engine)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("AUTH_REQUIRED", "true")

    def reset():
        app.dependency_overrides.pop(validate_api_key, None)
        secrets_store.model_server_keys_path().unlink(missing_ok=True)
        secrets_store.KEY_ENV_NAMES.clear()
        with db_module.SessionLocal() as db:
            db.query(ModelServer).delete()
            db.commit()

    reset()
    yield
    reset()


@pytest.fixture
def fake(monkeypatch):
    server = FakeOpenAIServer("llama_cpp")
    monkeypatch.setattr(openai_client, "DEFAULT_TRANSPORT", server.transport)
    return server


def _add(**kwargs):
    body = {"name": "lab", "kind": "openai_compatible", "base_url": LAB, **kwargs}
    return client.post(URL, json=body)


def _code(response):
    return response.status_code, response.json()["error"]["code"]


class TestNamingAVariable:
    @pytest.mark.parametrize("auth", ["true", "false"])
    @pytest.mark.parametrize("user", [ANA, None])
    def test_only_an_administrator_can(self, monkeypatch, auth, user):
        monkeypatch.setenv("AUTH_REQUIRED", auth)
        monkeypatch.setenv("SOME_SECRET", KEY)
        _as(user)
        assert _code(_add(api_key_env="SOME_SECRET")) == (403, "ADMIN_REQUIRED")
        server = _add().json()
        patch = client.patch(
            f"{URL}/{server['id']}", json={"api_key_env": "SOME_SECRET"}
        )
        if auth == "true" and user is None:
            assert patch.status_code == 403
        else:
            assert _code(patch) == (403, "ADMIN_REQUIRED")
        with db_module.SessionLocal() as db:
            assert model_servers.key_for(db, LAB) is None

    def test_an_administrator_can(self, monkeypatch):
        monkeypatch.setenv("LAB_KEY", KEY)
        _as(ADMIN)
        assert _add(api_key_env="LAB_KEY").json()["key_source"] == "env"


class TestChangingAServer:
    def test_someone_else_cant(self):
        _as(ANA)
        server = _add(api_key=KEY).json()
        _as(BEN)
        path = f"{URL}/{server['id']}"
        for change in ({"api_key": "sk-theirs-000000"}, {"clear_key": True}):
            assert _code(client.patch(path, json=change)) == (403, "NOT_YOUR_SERVER")
        assert _code(client.delete(path)) == (403, "NOT_YOUR_SERVER")
        assert secrets_store.read_model_server_key(LAB) == KEY

    @pytest.mark.parametrize("user", [ANA, ADMIN])
    def test_whoever_added_it_or_an_administrator_can(self, user):
        _as(ANA)
        path = f"{URL}/{_add(api_key=KEY).json()['id']}"
        _as(user)
        assert client.patch(path, json={"name": "new"}).json()["name"] == "new"
        assert client.delete(path).status_code == 204

    def test_without_sign_in_anyone_can(self, monkeypatch):
        monkeypatch.setenv("AUTH_REQUIRED", "false")
        _as(None)
        path = f"{URL}/{_add(api_key=KEY).json()['id']}"
        assert client.patch(path, json={"clear_key": True}).status_code == 200
        assert client.delete(path).status_code == 204

    def test_unknown_and_default_servers_say_so(self):
        _as(ANA)
        assert _code(client.delete(f"{URL}/nothing")) == (404, "SERVER_NOT_FOUND")
        assert _code(client.delete(f"{URL}/default")) == (422, "DEFAULT_SERVER")


def test_a_variables_key_is_redacted_after_a_restart(monkeypatch):
    monkeypatch.setenv("LAB_KEY", KEY)
    _as(ADMIN)
    _add(api_key_env="LAB_KEY")
    secrets_store.KEY_ENV_NAMES.clear()  # what a new process starts with
    with db_module.SessionLocal() as db:
        assert model_servers.key_for(db, LAB) == KEY
    record = logging.LogRecord("x", 20, "", 0, "sent %s", (KEY,), None)
    secrets_store.KeyRedactingFilter().filter(record)
    assert record.getMessage() == "sent <redacted>"


def test_a_key_refused_only_for_chat(fake):
    fake.refuse_key_after = 0
    _as(ANA)
    r = client.post(
        f"{URL}/check",
        json={"kind": "openai_compatible", "base_url": LAB, "model": fake.model},
    )
    assert r.status_code == 200, r.text
    assert r.json()["outcome"] == "key_refused"
    assert fake.model in r.json()["message"]


class TestOllamaKeys:
    BASE = "http://127.0.0.1:11500"

    @pytest.fixture
    def seen(self, monkeypatch):
        seen = []

        class FakeOllama:
            def __init__(self, host, timeout, headers=None):
                seen.append((host, headers))

            def list(self):
                return {"models": [{"model": "m"}]}

        monkeypatch.setattr(ollama_client, "_ollama_client_class", lambda: FakeOllama)
        monkeypatch.setattr(vlm_module, "extras_available", lambda _extras: True)
        return seen

    def test_the_key_is_sent_to_its_own_server_only(self, seen):
        _as(ANA)
        server = _add(kind="ollama", base_url=self.BASE, api_key=KEY).json()
        for query in (f"?server={server['id']}", ""):
            assert client.get(f"/api/v1/vlm/models{query}").status_code == 200
        assert seen == [
            (self.BASE, {"Authorization": f"Bearer {KEY}"}),
            ("http://127.0.0.1:11434", None),
        ]

    def test_a_check_sends_it_and_reports_a_refusal(self, monkeypatch):
        from videoannotator.pipelines.vlm_annotation import clients

        def get(url, key):
            return (200, {"models": [{"name": "m"}]}) if key == KEY else (401, None)

        monkeypatch.setattr(clients, "_get", get)
        assert clients.check_server("ollama", self.BASE, KEY)["outcome"] == "models"
        assert clients.check_server("ollama", self.BASE)["outcome"] == "key_refused"

    def test_a_refused_key_is_said_at_once(self, monkeypatch):
        class Refused(Exception):
            status_code = 401

        calls = []

        class Refusing:
            def __init__(self, host, timeout, headers=None):
                pass

            def list(self):
                raise Refused

            def chat(self, **_kwargs):
                calls.append(1)
                raise Refused

        monkeypatch.setattr(ollama_client, "_ollama_client_class", lambda: Refusing)
        monkeypatch.setattr(vlm_module, "extras_available", lambda _extras: True)
        _as(ANA)
        assert _code(client.get("/api/v1/vlm/models")) == (502, "KEY_REFUSED")
        with pytest.raises(APIError) as e:
            ask.require_model(self.BASE, "m")
        assert (e.value.status_code, e.value.code) == (502, "KEY_REFUSED")
        with pytest.raises(ollama_client.KeyRefusedError):
            ollama_client.OllamaVLMClient(self.BASE, 5).chat(
                model="m",
                prompt="p",
                images=[],
                think=False,
                keep_alive="1h",
                options={},
                max_retries=3,
                retry_backoff_sec=0,
            )
        assert len(calls) == 1

    def test_an_address_without_a_scheme(self, seen, monkeypatch):
        monkeypatch.setenv("OLLAMA_BASE_URL", "localhost:11434")
        _as(ANA)
        r = client.get("/api/v1/vlm/models")
        assert r.status_code == 200, r.text
        assert r.json()["base_url"] == "http://localhost:11434"


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ({"choices": [{"message": None}]}, None),
        ({"choices": [{"message": "hello"}]}, None),
        ([], None),
        ({"choices": [{"message": {"content": [{"text": None}, {"text": "a"}]}}]}, "a"),
        ({"choices": [{"message": {"content": "a"}}], "usage": "none"}, "a"),
        ({"choices": [{"message": {"content": "a"}}], "timings": [1]}, "a"),
        (
            {
                "choices": [{"message": {"content": "a"}}],
                "usage": {"prompt_tokens": "many", "completion_tokens": {}},
            },
            "a",
        ),
    ],
)
def test_an_odd_reply_never_raises(body, text):
    response = SimpleNamespace(json=lambda: body)
    result = openai_client.OpenAICompatibleVLMClient(LAB, 5)._parse(response, 0.1)
    if text is None:
        assert result.error
    else:
        assert (result.error, result.raw_text) == (None, text)

"""The journeys' server starts, serves the viewer, uses its fakes and cleans up (spec 032 T008)."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def server():
    port = _free_port()
    # A developer's settings point at their own database and storage; the
    # journey server must not use them.
    env = {
        **os.environ,
        "VIDEOANNOTATOR_DB_PATH": str(ROOT / "videoannotator.db"),
        "DATABASE_URL": f"sqlite:///{ROOT / 'videoannotator.db'}",
        "STORAGE_ROOT": str(ROOT / "storage"),
    }
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "tests/e2e/serve.py"), "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"serve.py exited:\n{proc.stdout.read().decode()[-3000:]}")
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("serve.py never answered /health")
    yield url, proc
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)


def test_the_journey_server(server):
    url, proc = server
    info = httpx.get(f"{url}/__e2e__/info").json()
    data = Path(info["data"])
    assert (Path(info["shared"]) / "clip.webm").is_file()

    viewer = httpx.get(f"{url}/viewer/", follow_redirects=True)
    assert viewer.status_code == 200 and "<html" in viewer.text.lower()

    fake = httpx.post(f"{url}/__e2e__/fake-vlm", json={"answers": ["Two people."]})
    assert fake.status_code == 200, fake.text
    r = httpx.post(
        f"{url}/api/v1/ask/tries",
        json={
            "video_path": str(Path(info["shared"]) / "clip.webm"),
            "prompt": "Describe the scene.",
            "model": "qwen3.5:9b",
            "at": 1.0,
        },
        timeout=60,
    )
    assert r.status_code < 300, r.text
    entry_id = r.json()["id"]
    for _ in range(60):
        entry = httpx.get(f"{url}/api/v1/ask/entries/{entry_id}").json()
        if entry["status"] != "running":
            break
        time.sleep(0.5)
    assert entry["status"] == "done", entry
    assert (data / "videoannotator.db").exists()
    assert "Two people." in str(entry["answers"]), entry["answers"]
    assert httpx.get(f"{url}/__e2e__/egress").json() == {"refused": []}

    proc.send_signal(signal.SIGTERM)
    proc.wait(30)
    # On Windows SIGTERM is TerminateProcess: nothing runs to clean up. The
    # journeys run on Linux.
    if sys.platform != "win32":
        assert not data.exists()

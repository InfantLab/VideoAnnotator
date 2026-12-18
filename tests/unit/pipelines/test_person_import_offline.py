"""Importing the person pipeline makes no network lookup (constitution principle I)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

pytest.importorskip("ultralytics")


def test_importing_the_person_pipeline_looks_nothing_up():
    code = (
        "import os\n"
        "from tests.e2e import egress\n"
        "egress.install(set())\n"
        "import videoannotator.pipelines.person_tracking.person_pipeline as p\n"
        "assert p.YOLO_AVAILABLE\n"
        "print([r.address for r in egress.REFUSED])\n"
        "print(os.environ.get('YOLO_OFFLINE'))\n"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "YOLO_OFFLINE"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    refused, offline = out.stdout.strip().splitlines()[-2:]
    assert refused == "[]"
    assert offline == "None", "YOLO_OFFLINE is put back, so weight downloads still work"

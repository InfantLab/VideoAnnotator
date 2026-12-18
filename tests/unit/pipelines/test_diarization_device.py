"""pyannote runs on the GPU when there is one (lw009, 2026-12-10)."""

from __future__ import annotations

from typing import ClassVar

import pytest

from videoannotator.pipelines.audio_processing import diarization_pipeline as dp
from videoannotator.utils import model_cache


class FakePyannote:
    moved_to: ClassVar[list[str]] = []

    @classmethod
    def from_pretrained(cls, model, token=None):
        return cls()

    def to(self, device):
        FakePyannote.moved_to.append(str(device))
        return self


@pytest.fixture
def fake(monkeypatch):
    FakePyannote.moved_to = []
    monkeypatch.setattr(dp, "PyAnnotePipeline", FakePyannote, raising=False)
    monkeypatch.setattr(dp, "PYANNOTE_AVAILABLE", True)
    monkeypatch.setattr(dp, "huggingface_token", lambda: None)
    model_cache.clear()
    yield
    model_cache.clear()


@pytest.mark.parametrize(
    ("cuda", "requested", "moved"),
    [(True, None, ["cuda"]), (False, None, []), (True, "cpu", [])],
)
def test_the_model_goes_where_it_runs_fastest(
    fake, monkeypatch, cuda, requested, moved
):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    config = {"use_auth_token": False}
    if requested:
        config["device"] = requested
    dp.DiarizationPipeline(config).initialize()
    assert FakePyannote.moved_to == moved

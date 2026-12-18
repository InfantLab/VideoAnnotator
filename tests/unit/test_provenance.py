"""Provenance records and how they are stamped into output files (spec 017)."""

import hashlib
import json
import os

from videoannotator import provenance
from videoannotator.provenance import (
    ModelRef,
    build_record,
    companion_path,
    file_sha256,
    read_record,
    redact,
    stamp_file,
    weights_ref,
)
from videoannotator.version import __version__


def _record(**kwargs):
    return build_record("person_tracking", **kwargs)


def test_record_has_every_field():
    record = _record(
        models=[ModelRef("yolo11n-pose.pt", "file", "ab12", "sha256")],
        settings={"conf_threshold": 0.4},
        determinism={"deterministic": True},
        job_id="job-1",
        input_name="clip.mp4",
        input_sha256="ff00",
    )
    assert record["schema_version"] == 1
    assert record["pipeline"] == {"name": "person_tracking", "sub_pipeline": None}
    assert record["videoannotator_version"] == __version__
    assert record["models"] == [
        {"name": "yolo11n-pose.pt", "source": "file", "revision": "ab12",
         "revision_kind": "sha256"}
    ]  # fmt: skip
    assert record["created_at"].endswith("+00:00")
    assert record["input"] == {"name": "clip.mp4", "sha256": "ff00"}
    assert "vlm" not in record


def test_a_bare_record_has_empty_settings_and_determinism():
    record = _record()
    assert record["models"] == []
    assert record["settings"] == {}
    assert record["determinism"] == {}


def test_secrets_are_redacted_at_any_depth():
    settings = {
        "huggingface_token": "hf_x",
        "nested": {"api_key": "k", "auth": "a", "author": "Ada"},
        "list": [{"password": "p"}],
        "empty_token": "",
        "use_auth_token": True,
        "threshold": 0.5,
    }
    assert redact(settings) == {
        "huggingface_token": "<redacted>",
        "nested": {"api_key": "<redacted>", "auth": "<redacted>", "author": "Ada"},
        "list": [{"password": "<redacted>"}],
        "empty_token": "",
        "use_auth_token": True,
        "threshold": 0.5,
    }


def test_paths_in_settings_are_recorded_as_text(tmp_path):
    assert redact({"model": tmp_path / "w.pt"}) == {"model": str(tmp_path / "w.pt")}


def test_different_files_have_different_hashes(tmp_path):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    # Same size and time: only the path tells them apart.
    os.utime(a, (1_700_000_000, 1_700_000_000))
    os.utime(b, (1_700_000_000, 1_700_000_000))
    assert file_sha256(a) != file_sha256(b)
    a.write_bytes(b"changed, and longer")
    assert file_sha256(a) == hashlib.sha256(b"changed, and longer").hexdigest()


def test_weights_hash_is_cached(tmp_path, monkeypatch):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    first = file_sha256(weights)
    calls = []
    real_sha = provenance.hashlib.sha256
    monkeypatch.setattr(
        provenance.hashlib, "sha256", lambda: calls.append(1) or real_sha()
    )
    assert file_sha256(weights) == first
    assert calls == []
    assert weights_ref("w", "file", tmp_path / "missing.pt").revision_note


def test_a_models_weights_are_recorded_with_their_sha256(tmp_path):
    """Which weights exactly (spec 017): a run records the file's hash, so a
    result can be traced to the weights that made it (spec 032 FR-022)."""
    import hashlib

    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"the weights")

    ref = weights_ref("yolo11n", "ultralytics", weights)

    assert ref.to_dict() == {
        "name": "yolo11n",
        "source": "ultralytics",
        "revision": hashlib.sha256(b"the weights").hexdigest(),
        "revision_kind": "sha256",
    }


def test_weights_that_cant_be_found_are_recorded_as_unknown(tmp_path):
    for missing in (None, tmp_path / "missing.pt"):
        ref = weights_ref("yolo11n", "ultralytics", missing)

        assert ref.to_dict() == {
            "name": "yolo11n",
            "source": "ultralytics",
            "revision": None,
            "revision_kind": "unknown",
            "revision_note": "weights file not found",
        }


def test_json_round_trip_and_restamp(tmp_path):
    path = tmp_path / "clip_person_tracking.json"
    path.write_text(json.dumps({"images": [], "annotations": [{"id": 1}]}))
    stamp_file(path, _record(job_id="a"))
    stamp_file(path, _record(job_id="b"))
    data = json.loads(path.read_text())
    assert data["annotations"] == [{"id": 1}]
    assert data["provenance"]["job_id"] == "b"
    assert not companion_path(path).exists()
    assert read_record(path)["job_id"] == "b"


def test_webvtt_note_round_trip(tmp_path):
    path = tmp_path / "clip_speech_recognition.vtt"
    path.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\nHi\n\n")
    record = _record(settings={"prompt": "a --> b"})
    stamp_file(path, record)
    stamp_file(path, record)
    text = path.read_text()
    assert text.count(provenance.VTT_MARKER) == 1
    note = next(b for b in text.split("\n\n") if b.startswith("NOTE"))
    assert "-->" not in note and "\n" not in note
    assert text.startswith("WEBVTT\n\nNOTE ")
    assert "1\n00:00:00.000 --> 00:00:01.000\nHi" in text
    assert read_record(path)["settings"]["prompt"] == "a --> b"


def test_rttm_gets_a_companion(tmp_path):
    path = tmp_path / "clip_speaker_diarization.rttm"
    original = "SPEAKER clip 1 0.0 1.0 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
    path.write_text(original)
    stamp_file(path, _record())
    assert path.read_text() == original
    assert companion_path(path).name == "clip_speaker_diarization.rttm.provenance.json"
    assert read_record(path)["pipeline"]["name"] == "person_tracking"


def test_unstamped_file_has_no_record(tmp_path):
    path = tmp_path / "old.json"
    path.write_text("{}")
    assert read_record(path) is None


def test_a_json_file_that_isnt_an_object_gets_a_companion(tmp_path):
    path = tmp_path / "clip_scene_detection.JSON"
    path.write_text("[1, 2]")
    stamp_file(path, _record(job_id="a"))
    assert path.read_text() == "[1, 2]"
    assert json.loads(companion_path(path).read_text())["job_id"] == "a"
    assert read_record(path)["job_id"] == "a"


def test_a_json_file_that_isnt_an_object_has_no_record_of_its_own(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2]")
    assert read_record(path) is None

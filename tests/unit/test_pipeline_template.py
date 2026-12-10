"""The pipeline template in examples/pipeline_template/ loads and runs, so the
contributing guide's starting point doesn't rot."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from videoannotator.registry.pipeline_registry import PipelineRegistry

TEMPLATE = Path(__file__).resolve().parents[2] / "examples" / "pipeline_template"


def _pipeline_class():
    spec = importlib.util.spec_from_file_location(
        "frame_brightness_template", TEMPLATE / "frame_brightness.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FrameBrightnessPipeline, module.OUTPUT_FILE


def _metadata():
    registry = PipelineRegistry(metadata_dir=TEMPLATE)
    registry.load(force=True)
    meta = registry.get("frame_brightness")
    assert meta is not None
    return meta


def test_template_metadata_is_complete():
    meta = _metadata()
    assert meta.title and meta.summary and meta.homepage
    assert meta.benchmarks == [] and meta.quality_note
    assert meta.model_card is not None and meta.model_card.known_failures
    assert meta.citations
    for key, field in meta.config_schema.items():
        assert field.group in ("behavioural", "technical"), key
        assert field.label, key


def test_template_defaults_match_its_metadata():
    pipeline_class, output_file = _pipeline_class()
    meta = _metadata()
    pipeline = pipeline_class()
    for key, field in meta.config_schema.items():
        assert pipeline.config[key] == field.default, key
    assert [o.file for o in meta.outputs] == [output_file]


def test_template_runs_on_a_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(30):
        value = 0 if i < 10 else 255
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()

    pipeline_class, output_file = _pipeline_class()
    with pipeline_class({"frame_interval_sec": 1.0}) as pipeline:
        annotations = pipeline.process(str(video), output_dir=str(tmp_path))

    assert [a["frame"] for a in annotations] == [0, 10, 20]
    assert [a["dark"] for a in annotations] == [True, False, False]
    written = json.loads((tmp_path / f"clip_{output_file}").read_text())
    assert written["annotations"] == annotations

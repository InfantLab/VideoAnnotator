"""Frame brightness: a template for a new VideoAnnotator pipeline.

How bright each sampled frame is, from 0 (black) to 255 (white). It has no
model, so it shows only what every pipeline must do: read its settings, sample
the video, write one results file, and return its annotations. Copy it to
src/videoannotator/pipelines/<your_pipeline>/ and its YAML to
src/videoannotator/registry/metadata/; docs/development/contributing_a_pipeline.md
says what else to change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from videoannotator.pipelines.base_pipeline import BasePipeline, FrameFailures

# The `file` of the metadata's `outputs` entry. The job stamps provenance into
# `<video stem>_<this>` after the run, so the two must match.
OUTPUT_FILE = "frame_brightness.json"


class FrameBrightnessPipeline(BasePipeline):
    """Mean brightness of each sampled frame."""

    def __init__(self, config: dict[str, Any] | None = None):
        # Defaults here must match `config_schema` in the metadata: the viewer
        # and the CLI show those, and the run uses these.
        defaults = {"frame_interval_sec": 1.0, "dark_below": 40}
        super().__init__({**defaults, **(config or {})})

    def initialize(self) -> None:
        # Load models here, not in __init__: the registry builds pipelines to
        # describe them, and that must stay cheap. A model's weights go in
        # self._model_refs (videoannotator.provenance.ModelRef), so provenance
        # and the methods paragraph name the exact model.
        self.is_initialized = True

    def process(
        self,
        video_path: str,
        start_time: float = 0.0,
        end_time: float | None = None,
        pps: float = 0.0,
        output_dir: str | None = None,
    ) -> list[dict[str, Any]]:
        # Imported here: OpenCV comes with an extras group, not the core install.
        import cv2

        path = self.validate_video_path(video_path)
        info = self.get_video_info(str(path))
        fps = info["fps"] or 25.0
        end = end_time if end_time is not None else info["duration"]
        step = max(1, round(float(self.config["frame_interval_sec"]) * fps))

        annotations: list[dict[str, Any]] = []
        failures = FrameFailures(self.logger)
        capture = cv2.VideoCapture(str(path))
        try:
            frame = round(start_time * fps)
            while frame / fps <= end:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    break
                try:
                    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    brightness = float(grey.mean())
                    annotations.append(
                        {
                            "frame": frame,
                            "timestamp": round(frame / fps, 3),
                            "brightness": round(brightness, 2),
                            "dark": brightness < float(self.config["dark_below"]),
                        }
                    )
                    failures.succeeded()
                except Exception as error:  # one bad frame shouldn't end the run
                    failures.failed_on(frame, error)
                frame += step
        finally:
            capture.release()
        failures.check()

        if output_dir:
            out = Path(output_dir) / f"{path.stem}_{OUTPUT_FILE}"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "metadata": self.create_output_metadata(info),
                        "annotations": annotations,
                    },
                    indent=2,
                )
            )
        return annotations

    def cleanup(self) -> None:
        # Free models and GPU memory here.
        self.is_initialized = False

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "frame": {"type": "integer"},
                    "timestamp": {"type": "number"},
                    "brightness": {"type": "number", "minimum": 0, "maximum": 255},
                    "dark": {"type": "boolean"},
                },
                "required": ["frame", "timestamp", "brightness", "dark"],
            },
        }

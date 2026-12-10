"""Speaker diarization pipeline using PyAnnote.

Handles speaker segmentation and identification with timestamps.
"""

import tempfile
from pathlib import Path
from typing import Any

from ...config_env import huggingface_token
from ...provenance import hub_ref
from ...utils import model_cache
from ..base_pipeline import BasePipeline
from .ffmpeg_utils import extract_audio_from_video
from .native_files import write_rttm

try:
    from pyannote.audio import Pipeline as PyAnnotePipeline

    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False

_SOUNDFILE_SUFFIXES = {".wav", ".flac", ".ogg"}


def _load_waveform(audio_path: Path) -> dict[str, Any]:
    """Read audio into the in-memory form pyannote accepts."""
    import soundfile
    import torch

    data, sample_rate = soundfile.read(str(audio_path), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(data.T.copy()), "sample_rate": sample_rate}


def _device(requested: str | None) -> str:
    """`auto` is the GPU when there is one: pyannote loads on the CPU, where a
    10-minute video takes minutes rather than seconds (lw009, 2026-12-10)."""
    if requested and requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class DiarizationPipeline(BasePipeline):
    """Speaker diarization pipeline using PyAnnote.

    Outputs RTTM-compatible timestamped speaker turns.
    """

    @property
    def output_format(self) -> str:
        """Return the output format for this pipeline."""
        return "rttm"

    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize the diarization pipeline with optional configuration."""
        default_config = {
            "model": "pyannote/speaker-diarization-community-1",
            "min_speakers": 1,
            "max_speakers": 10,
            "use_auth_token": True,
            "device": "auto",
        }
        if config:
            default_config.update(config)
        super().__init__(default_config)
        self.diarization_model = None
        self._shared: model_cache.Entry | None = None

    @property
    def pipeline_name(self) -> str:
        """Return the registry name for this pipeline."""
        return "speaker_diarization"

    def initialize(self) -> None:
        """Initialize PyAnnote diarization model."""
        if getattr(self, "is_initialized", False):
            return

        if not PYANNOTE_AVAILABLE:
            raise ImportError(
                "PyAnnote not available. Install with: pip install pyannote.audio"
            )

        # Check for HuggingFace token
        hf_token = huggingface_token()
        if not hf_token and self.config["use_auth_token"]:
            raise ValueError(
                "HuggingFace token required for PyAnnote models. "
                "Set HUGGINGFACE_TOKEN (e.g. in .env) or disable with use_auth_token=False"
            )

        model = self.config["model"]
        device = _device(self.config.get("device"))

        def load() -> Any:
            import torch

            self.logger.info(f"Loading diarization model: {model} on {device}")
            try:
                if hf_token:
                    loaded = PyAnnotePipeline.from_pretrained(model, token=hf_token)
                else:
                    loaded = PyAnnotePipeline.from_pretrained(model)
            except Exception as e:
                self.logger.error(f"Failed to load diarization model: {e}")
                raise
            if device != "cpu":
                loaded.to(torch.device(device))
            return loaded

        self._shared = model_cache.get(
            ("pyannote", model, bool(hf_token), device), load
        )
        self.diarization_model = self._shared.value

        self._model_refs.append(hub_ref(self.config["model"]))
        self.is_initialized = True
        self.logger.info("DiarizationPipeline initialized")

    def process(
        self,
        video_path: str,
        start_time: float = 0.0,
        end_time: float | None = None,
        pps: float = 0.0,
        output_dir: str | None = None,
    ) -> list[dict[str, Any]]:
        """Process video for speaker diarization.

        Returns:
            List of speaker turns with timestamps
        """
        if not self.is_initialized:
            self.initialize()

        video_id = Path(video_path).stem

        if self.diarization_model is None:
            raise RuntimeError("Diarization model not initialized")

        # Decode to wav with the ffmpeg CLI, then hand pyannote the waveform in
        # memory: given a path, pyannote.audio 4 decodes it with torchcodec, which
        # needs FFmpeg's *shared* libraries (absent from static FFmpeg builds,
        # e.g. Chocolatey's on Windows).
        with tempfile.TemporaryDirectory() as temp_dir:
            if not Path(video_path).exists():
                raise FileNotFoundError(f"Input file not found: {video_path}")
            if Path(video_path).suffix.lower() in _SOUNDFILE_SUFFIXES:
                audio_path: Path | None = Path(video_path)
            else:
                audio_path = extract_audio_from_video(
                    video_path, Path(temp_dir) / "audio.wav"
                )
            if audio_path is None:
                raise RuntimeError(
                    f"No audio could be extracted from {video_path}: it has no "
                    "audio track, or ffmpeg failed (see the pipeline log)"
                )

            waveform = _load_waveform(audio_path)
            with model_cache.turn(self._shared):
                output = self.diarization_model(
                    waveform,
                    min_speakers=self.config["min_speakers"],
                    max_speakers=self.config["max_speakers"],
                )
        # pyannote.audio 4 wraps the Annotation in a DiarizeOutput.
        diarization = (
            output if hasattr(output, "itertracks") else output.speaker_diarization
        )

        # Convert to RTTM format
        turns = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turn_data = {
                "file_id": video_id,
                "start_time": turn.start,
                "duration": turn.duration,
                "end_time": turn.end,  # For convenience
                "speaker_id": speaker,
                "confidence": 1.0,  # PyAnnote doesn't provide confidence by default
                "pipeline": self.pipeline_name,
                "format": self.output_format,
            }
            turns.append(turn_data)

        self.logger.info(f"Diarization complete: {len(turns)} speaker turns")
        if output_dir and turns:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_rttm(turns, out / f"{video_id}_{self.pipeline_name}.rttm")
        return turns

    def get_schema(self) -> dict[str, Any]:
        """Return schema for diarization output."""
        return {
            "type": "array",
            "description": "Speaker diarization results in RTTM format",
            "items": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "File identifier"},
                    "start_time": {
                        "type": "number",
                        "description": "Start time in seconds",
                    },
                    "duration": {
                        "type": "number",
                        "description": "Duration in seconds",
                    },
                    "end_time": {
                        "type": "number",
                        "description": "End time in seconds",
                    },
                    "speaker_id": {
                        "type": "string",
                        "description": "Speaker identifier",
                    },
                    "confidence": {"type": "number", "description": "Confidence score"},
                    "pipeline": {
                        "type": "string",
                        "description": "Source pipeline name",
                    },
                    "format": {"type": "string", "description": "Output format"},
                },
                "required": [
                    "file_id",
                    "start_time",
                    "duration",
                    "speaker_id",
                    "pipeline",
                    "format",
                ],
            },
        }

    def cleanup(self) -> None:
        """Cleanup diarization resources."""
        # The cache keeps the model for the next video until it's idle a while.
        self.diarization_model = None
        self._shared = None
        self.is_initialized = False
        self.logger.info("DiarizationPipeline cleanup complete")

"""Pipeline Registry - Minimal v1.2.1 Implementation.

Single Source of Truth (SSOT) for pipeline metadata.

Design Goals (v1.2.1 slice):
- Lightweight YAML-backed metadata loading.
- Basic validation (required fields, type checks for simple primitives).
- Graceful degradation: missing/invalid files logged as warnings, not fatal.
- Extensibility: reserved placeholders for future (v1.3.0) capabilities & resources.

NOT in v1.2.1 scope:
- Dynamic capability inference
- Resource scheduling logic
- Plugin sandbox / loading
- Multi-modal correlation metadata

Future fields (documented only): resources, capabilities, modalities, supports_streaming.
"""

from __future__ import annotations

import builtins
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger("videoannotator.pipelines")

# Directory containing YAML metadata files (relative to project root)
DEFAULT_METADATA_DIR = Path(__file__).parent / "metadata"

REQUIRED_TOP_LEVEL_FIELDS = [
    "name",
    "display_name",
    "description",
    "outputs",
    "config_schema",
    "version",
]
VALID_OUTPUT_FORMATS = {"COCO", "RTTM", "WebVTT", "JSON"}


@dataclass
class PipelineOutputFormat:
    format: str
    types: list[str] = field(default_factory=list)
    # Suffix of the file this output is written to in the job folder, after
    # "<video stem>_" (e.g. "speech_recognition.vtt"); serves result downloads.
    file: str | None = None


@dataclass
class PipelineConfigField:
    type: str
    default: Any = None
    description: str = ""
    # Optional UI hints, both additive/backward-compatible: a bare `type:
    # string` field with neither set still renders as a plain one-line
    # input, same as before either field existed.
    widget: str | None = None  # e.g. "textarea" for a long free-text field
    enum: list[str] | None = None  # fixed set of valid string values
    # spec 033: what the form shows for each enum value, where not the value.
    enum_labels: dict[str, str] | None = None
    # spec 026: an unclassified setting is technical, so it never crowds the
    # few a researcher is shown first.
    group: str = "technical"
    label: str | None = None
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    # Shown only when every named setting has one of the listed values.
    applies_when: dict[str, list[str]] | None = None
    # spec 030: why the default is what it is, and the evaluation it rests on.
    reason: str | None = None
    reason_source: str | None = None


@dataclass
class SetupRequirement:
    """Something a pipeline needs beyond its Python packages (spec 011 FR-010).

    `kind` is `secret` (an environment variable, e.g. HUGGINGFACE_TOKEN; `aliases`
    are other variable names the pipeline also accepts), `service` (e.g.
    ollama) or `licence` (a model licence to accept; can't be checked
    locally, so only ever reported as a note).
    """

    kind: str
    name: str
    description: str = ""
    help_url: str | None = None
    aliases: list[str] = field(default_factory=list)


@dataclass
class WeightSpec:
    """Model weights a pipeline downloads on first run with its default config
    (spec 011 FR-016). `cache` says where to look: `huggingface` (the HF hub
    cache, `id` is the repo id), `whisper` (openai-whisper's cache, `id` is
    the model name) or `deepface` (`$DEEPFACE_HOME/.deepface/weights`, `id`
    is the weights filename). Sizes are hand-maintained approximations."""

    id: str
    approx_mb: int
    cache: str = "huggingface"


@dataclass
class Citation:
    """A reference users of a pipeline should cite (spec 025), as one BibTeX
    entry whose key is `key`. The methods paragraph cites these."""

    key: str
    bibtex: str


@dataclass
class Benchmark:
    """A published evaluation of a pipeline's method (spec 026). `figure` is
    quoted from `source` as published, never computed or rounded."""

    name: str
    measure: str
    figure: str
    source: str
    note: str | None = None


@dataclass
class ModelCard:
    """What a pipeline's model is, what it learnt from, its licence, and where
    it is known to go wrong, in plain words (roadmap v1.7.0, Phase 3)."""

    model: str
    trained_on: str
    licence: str
    known_failures: list[str] = field(default_factory=list)


@dataclass
class DeprecationInfo:
    """Why a pipeline is deprecated, when it goes, and what to use instead."""

    removal_version: str
    replacement: list[str] = field(default_factory=list)


@dataclass
class PipelineMetadata:
    """Structured metadata describing a single pipeline."""

    name: str
    display_name: str
    description: str
    outputs: list[PipelineOutputFormat]
    config_schema: dict[str, PipelineConfigField]
    version: int
    # Extended taxonomy fields (all optional)
    pipeline_family: str | None = None
    variant: str | None = None
    tasks: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)
    backends: list[str] = field(default_factory=list)
    stability: str | None = None
    examples: list[dict[str, Any]] = field(default_factory=list)
    # pip extras-group name(s) needed for this pipeline to import successfully;
    # [] is valid (e.g. a future non-ML/HTTP-only pipeline). See
    # specs/004-extras-based-install/contracts/pipeline-metadata-schema.md
    requires_extras: list[str] = field(default_factory=list)
    # "module.path:ClassName" — required; a file missing it is skipped with a
    # warning at load time rather than falling back to a hardcoded table.
    module_path: str | None = None
    # spec 011: preconditions beyond packages, and first-run model downloads.
    requires_setup: list[SetupRequirement] = field(default_factory=list)
    weights: list[WeightSpec] = field(default_factory=list)
    # spec 014: the pipeline its family's short name (e.g. 'audio') resolves to.
    family_default: bool = False
    # spec 014: still runs (existing configs keep working) but isn't listed.
    deprecated: DeprecationInfo | None = None
    # spec 025: what to cite for this pipeline (method and model papers).
    citations: list[Citation] = field(default_factory=list)
    # spec 026: the pipeline guide. `benchmarks` is None when the metadata
    # doesn't say, [] when it says none is published.
    title: str | None = None
    summary: str | None = None
    homepage: str | None = None
    benchmarks: list[Benchmark] | None = None
    quality_note: str | None = None
    model_card: ModelCard | None = None

    @property
    def guide_title(self) -> str:
        return self.title or self.display_name

    @property
    def guide_summary(self) -> str:
        return self.summary or self.description


class PipelineRegistry:
    """Minimal registry to load & provide pipeline metadata."""

    def __init__(self, metadata_dir: Path | None = None):
        """Initialize the registry and set the metadata directory."""
        self.metadata_dir = metadata_dir or DEFAULT_METADATA_DIR
        self._pipelines: dict[str, PipelineMetadata] = {}
        self._loaded = False

    def load(self, force: bool = False) -> None:
        """Load metadata files from disk, optionally forcing a reload."""
        if self._loaded and not force:
            return
        self._pipelines.clear()
        if not self.metadata_dir.exists():
            LOGGER.warning(
                "Pipeline metadata directory not found: %s", self.metadata_dir
            )
            self._loaded = True
            return
        for path in sorted(self.metadata_dir.glob("*.yaml")):
            try:
                with path.open("r", encoding="utf-8") as f:
                    raw = yaml.safe_load(f) or {}
                meta = self._parse_metadata(raw, source=path)
                if meta:
                    if meta.name in self._pipelines:
                        LOGGER.warning(
                            "Duplicate pipeline name '%s' in %s (ignoring)",
                            meta.name,
                            path,
                        )
                    else:
                        self._pipelines[meta.name] = meta
            except Exception as e:  # broad by design: metadata issues should not crash
                LOGGER.warning("Failed to load pipeline metadata %s: %s", path, e)
        self._loaded = True
        LOGGER.info("Loaded %d pipeline metadata file(s)", len(self._pipelines))

    def _parse_metadata(
        self, raw: dict[str, Any], source: Path
    ) -> PipelineMetadata | None:
        missing = [f for f in REQUIRED_TOP_LEVEL_FIELDS if f not in raw]
        if missing:
            LOGGER.warning(
                "Metadata %s missing required fields: %s",
                source.name,
                ", ".join(missing),
            )
            return None
        outputs: list[PipelineOutputFormat] = []
        for o in raw.get("outputs", []):
            fmt = o.get("format")
            if fmt not in VALID_OUTPUT_FORMATS:
                LOGGER.warning(
                    "Metadata %s has unsupported output format '%s'", source.name, fmt
                )
                continue
            outputs.append(
                PipelineOutputFormat(
                    format=fmt, types=o.get("types", []) or [], file=o.get("file")
                )
            )
        if not outputs:
            LOGGER.warning("Metadata %s has no valid outputs; skipping", source.name)
            return None
        config_schema: dict[str, PipelineConfigField] = {}
        raw_schema = raw.get("config_schema", {})
        if not isinstance(raw_schema, dict):
            LOGGER.warning("Metadata %s config_schema is not a dict", source.name)
            return None
        for key, val in raw_schema.items():
            if not isinstance(val, dict) or "type" not in val:
                LOGGER.warning(
                    "Metadata %s field '%s' invalid config entry", source.name, key
                )
                continue
            raw_enum = val.get("enum")
            enum_values = (
                [str(x) for x in raw_enum]
                if isinstance(raw_enum, list)
                and all(isinstance(x, str) for x in raw_enum)
                else None
            )
            config_schema[key] = PipelineConfigField(
                type=str(val.get("type")),
                default=val.get("default"),
                description=str(val.get("description", "")),
                widget=str(val.get("widget")) if val.get("widget") else None,
                enum=enum_values,
                enum_labels={str(k): str(v) for k, v in val["enum_labels"].items()}
                if isinstance(val.get("enum_labels"), dict)
                else None,
                group=_parse_group(val.get("group"), source.name, key),
                label=_optional_str(val.get("label")),
                unit=_optional_str(val.get("unit")),
                min=_optional_number(val.get("min")),
                max=_optional_number(val.get("max")),
                applies_when=_parse_applies_when(
                    val.get("applies_when"), source.name, key
                ),
                reason=_optional_str(val.get("reason")),
                reason_source=_parse_reason_source(val, source.name, key),
            )
        if not config_schema:
            LOGGER.warning("Metadata %s has empty config_schema", source.name)
        for key, cfg in config_schema.items():
            if cfg.applies_when and any(
                k not in config_schema for k in cfg.applies_when
            ):
                LOGGER.warning(
                    "Metadata %s field '%s' applies_when names an unknown setting",
                    source.name,
                    key,
                )
                cfg.applies_when = None
        examples = raw.get("examples") or []
        if not isinstance(examples, list):
            LOGGER.warning("Metadata %s examples not a list", source.name)
            examples = []

        module_path = raw.get("module_path")
        if not module_path or not isinstance(module_path, str):
            LOGGER.warning(
                "Metadata %s missing required field 'module_path'; skipping",
                source.name,
            )
            return None

        # Optional extended fields (ignored if wrong types)
        def _list_field(key: str) -> list[str]:
            val = raw.get(key)
            if isinstance(val, list) and all(isinstance(x, str) for x in val):
                return [x.strip() for x in val if x and isinstance(x, str)]
            return []

        requires_setup: list[SetupRequirement] = []
        for item in raw.get("requires_setup") or []:
            if (
                not isinstance(item, dict)
                or not item.get("kind")
                or not item.get("name")
            ):
                LOGGER.warning(
                    "Metadata %s has an invalid requires_setup entry", source.name
                )
                continue
            aliases = item.get("aliases") or []
            requires_setup.append(
                SetupRequirement(
                    kind=str(item["kind"]),
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    help_url=str(item["help_url"]) if item.get("help_url") else None,
                    aliases=[str(a) for a in aliases]
                    if isinstance(aliases, list)
                    else [],
                )
            )

        weights: list[WeightSpec] = []
        for item in raw.get("weights") or []:
            if not isinstance(item, dict) or not item.get("id"):
                LOGGER.warning("Metadata %s has an invalid weights entry", source.name)
                continue
            try:
                approx_mb = int(item.get("approx_mb", 0))
            except (TypeError, ValueError):
                approx_mb = 0
            weights.append(
                WeightSpec(
                    id=str(item["id"]),
                    approx_mb=approx_mb,
                    cache=str(item.get("cache", "huggingface")),
                )
            )

        citations: list[Citation] = []
        for item in raw.get("citations") or []:
            if (
                not isinstance(item, dict)
                or not item.get("key")
                or not item.get("bibtex")
            ):
                LOGGER.warning(
                    "Metadata %s has an invalid citations entry", source.name
                )
                continue
            citations.append(
                Citation(key=str(item["key"]), bibtex=str(item["bibtex"]).strip())
            )

        return PipelineMetadata(
            name=str(raw["name"]),
            display_name=str(raw["display_name"]),
            description=str(raw["description"]),
            outputs=outputs,
            config_schema=config_schema,
            version=int(raw["version"]),
            pipeline_family=str(raw.get("pipeline_family"))
            if raw.get("pipeline_family")
            else None,
            variant=str(raw.get("variant")) if raw.get("variant") else None,
            tasks=_list_field("tasks"),
            modalities=_list_field("modalities"),
            capabilities=_list_field("capabilities"),
            backends=_list_field("backends"),
            stability=str(raw.get("stability")) if raw.get("stability") else None,
            examples=examples,
            requires_extras=_list_field("requires_extras"),
            module_path=module_path,
            requires_setup=requires_setup,
            weights=weights,
            family_default=bool(raw.get("family_default", False)),
            deprecated=_parse_deprecated(raw.get("deprecated"), source.name),
            citations=citations,
            title=_optional_str(raw.get("title")),
            summary=_optional_str(raw.get("summary")),
            homepage=_optional_str(raw.get("homepage")),
            benchmarks=_parse_benchmarks(raw.get("benchmarks"), source.name),
            quality_note=_optional_str(raw.get("quality_note")),
            model_card=_parse_model_card(raw.get("model_card"), source.name),
        )

    def list(self, include_deprecated: bool = False) -> builtins.list[PipelineMetadata]:
        """Return loaded pipeline metadata entries.

        Deprecated pipelines are left out unless asked for: they still run (the
        loader and validator ask for them) but nothing should offer them.
        """
        if not self._loaded:
            self.load()
        return [
            m
            for m in self._pipelines.values()
            if include_deprecated or m.deprecated is None
        ]

    def get(self, name: str) -> PipelineMetadata | None:
        """Return the metadata for a pipeline by name if available."""
        if not self._loaded:
            self.load()
        return self._pipelines.get(name)


def _optional_str(raw: Any) -> str | None:
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


def _parse_reason_source(val: dict[str, Any], source: str, key: str) -> str | None:
    link = _optional_str(val.get("reason_source"))
    if link is None:
        return None
    if not _optional_str(val.get("reason")) or not link.startswith("https://"):
        LOGGER.warning(
            "Metadata %s field '%s' reason_source needs a reason and an https link",
            source,
            key,
        )
        return None
    return link


def _optional_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    return raw


def _parse_group(raw: Any, source_name: str, key: str) -> str:
    if raw is None:
        return "technical"
    if raw in ("behavioural", "technical"):
        return str(raw)
    LOGGER.warning(
        "Metadata %s field '%s' has unknown group %r; treated as technical",
        source_name,
        key,
        raw,
    )
    return "technical"


def _parse_applies_when(
    raw: Any, source_name: str, key: str
) -> dict[str, list[str]] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not all(
        isinstance(v, list) and v for v in raw.values()
    ):
        LOGGER.warning(
            "Metadata %s field '%s' has an invalid applies_when", source_name, key
        )
        return None
    return {str(k): [str(x) for x in v] for k, v in raw.items()}


def _parse_benchmarks(raw: Any, source_name: str) -> list[Benchmark] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        LOGGER.warning("Metadata %s benchmarks is not a list", source_name)
        return None
    benchmarks: list[Benchmark] = []
    for item in raw:
        fields = ("name", "measure", "figure", "source")
        if not isinstance(item, dict) or not all(item.get(f) for f in fields):
            LOGGER.warning("Metadata %s has an invalid benchmarks entry", source_name)
            continue
        benchmarks.append(
            Benchmark(
                name=str(item["name"]),
                measure=str(item["measure"]),
                figure=str(item["figure"]),
                source=str(item["source"]),
                note=_optional_str(item.get("note")),
            )
        )
    return benchmarks


def _parse_model_card(raw: Any, source_name: str) -> ModelCard | None:
    if raw is None:
        return None
    fields = ("model", "trained_on", "licence")
    if not isinstance(raw, dict) or not all(raw.get(f) for f in fields):
        LOGGER.warning(
            "Metadata %s model_card needs model, trained_on and licence", source_name
        )
        return None
    failures = raw.get("known_failures") or []
    if not isinstance(failures, list):
        LOGGER.warning(
            "Metadata %s model_card known_failures is not a list", source_name
        )
        failures = []
    return ModelCard(
        model=str(raw["model"]).strip(),
        trained_on=str(raw["trained_on"]).strip(),
        licence=str(raw["licence"]).strip(),
        known_failures=[str(f).strip() for f in failures if f],
    )


def _parse_deprecated(raw: Any, source_name: str) -> DeprecationInfo | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw.get("removal_version"):
        LOGGER.warning("Metadata %s has an invalid deprecated entry", source_name)
        return None
    replacement = raw.get("replacement") or []
    return DeprecationInfo(
        removal_version=str(raw["removal_version"]),
        replacement=[str(r) for r in replacement]
        if isinstance(replacement, list)
        else [],
    )


# Singleton-style accessor
_registry_instance: PipelineRegistry | None = None


def config_schema_dict(meta: PipelineMetadata) -> dict[str, Any]:
    """A pipeline's settings as the API and `pipelines describe --json` give them."""
    return {
        k: {
            "type": v.type,
            "default": v.default,
            "description": v.description,
            "group": v.group,
            "label": v.label,
            "unit": v.unit,
            "min": v.min,
            "max": v.max,
            "applies_when": v.applies_when,
            "reason": v.reason,
            "reason_source": v.reason_source,
        }
        for k, v in meta.config_schema.items()
    }


def guide_fields(meta: PipelineMetadata) -> dict[str, Any]:
    """The pipeline guide (spec 026) as the API and the CLI give it."""
    return {
        "title": meta.title,
        "summary": meta.summary,
        "homepage": meta.homepage,
        "benchmarks": None
        if meta.benchmarks is None
        else [asdict(b) for b in meta.benchmarks],
        "quality_note": meta.quality_note,
        "model_card": None if meta.model_card is None else asdict(meta.model_card),
        "citations": [{"key": c.key, "bibtex": c.bibtex} for c in meta.citations],
    }


def get_registry() -> PipelineRegistry:
    """Return the shared PipelineRegistry singleton instance."""
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = PipelineRegistry()
    return _registry_instance


__all__ = [
    "PipelineMetadata",
    "PipelineRegistry",
    "get_registry",
]

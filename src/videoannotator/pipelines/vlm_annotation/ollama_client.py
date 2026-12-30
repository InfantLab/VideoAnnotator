"""Thin client wrapper around the `ollama` Python package.

Ported from mother-infant-touch-detection's core/inference.py and
core/context_inference.py: every call is one fresh, stateless
`client.chat(...)` — no conversation history is carried between calls, so a
prediction for one frame (or frame burst) can never be biased by a previous
one. That "reset every time" property is the whole point of the harness, not
an implementation detail — see docs/research_roadmap.md in the touch-
detection repo for why it matters for this kind of annotation task.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


def _ollama_client_class() -> Any:
    """`ollama.Client`, or None if the `llm` extra isn't installed.

    Imported per call, not at module top: this module is imported by
    api/v1/vlm.py at server startup, so a module-level binding would stay
    None for the life of the server if `llm` was installed from the viewer
    afterwards (live activation, spec 011) -- and every reachability check
    would keep failing with a running Ollama.
    """
    try:
        from ollama import Client
    except ImportError:
        return None
    return Client


class OllamaUnavailableError(RuntimeError):
    """The configured Ollama server isn't reachable, or the model isn't pulled."""


KEY_REFUSED_MESSAGE = "The model server refused the key."


class KeyRefusedError(RuntimeError):
    """The model server refused the key (401/403). Never retried: a run stops."""


def _raise_if_key_refused(exc: Exception) -> None:
    """Ollama itself takes no key, but a proxy in front of it may."""
    if getattr(exc, "status_code", None) in (401, 403):
        raise KeyRefusedError(KEY_REFUSED_MESSAGE) from exc


@dataclass
class VLMCallResult:
    raw_text: str
    thinking: str
    total_time: float
    # None where the server doesn't report it (OpenAI-compatible servers, FR-007).
    load_time: float | None
    prompt_tokens: int
    resp_tokens: int
    tokens_per_sec: float | None
    error: str | None = None
    system_fingerprint: str | None = None
    # Shaped calls: "enforced" when the server took the schema, else "prompt_only".
    structured_output: str | None = None
    # Nothing answered at the address: a server that isn't running.
    unreachable: bool = False


class OllamaVLMClient:
    """Wraps `ollama.Client` with the preflight/retry behaviour the touch-
    detection pipeline relies on in production."""

    def __init__(self, base_url: str, timeout: int, api_key: str | None = None):
        client_class = _ollama_client_class()
        if client_class is None:
            raise OllamaUnavailableError(
                "The 'ollama' package is not installed. Install it with: "
                "pip install videoannotator[llm]"
            )
        self.base_url = base_url
        extra: dict[str, Any] = (
            {"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {}
        )
        self._client = client_class(host=base_url, timeout=timeout, **extra)

    def list_models(self) -> list[str]:
        """Return the names of models currently pulled on this server.

        Raises:
            OllamaUnavailableError: the server isn't reachable at all --
                distinct from a reachable server that simply has zero
                models pulled (which returns an empty list, not an error;
                spec 009 FR-005).
        """
        try:
            return [
                m.get("model", m.get("name", ""))
                for m in self._client.list().get("models", [])
            ]
        except Exception as exc:
            _raise_if_key_refused(exc)
            raise OllamaUnavailableError(
                f"Cannot reach ollama server at {self.base_url} ({exc}). "
                "Start it with 'ollama serve' and retry."
            ) from exc

    def model_details(self, model_name: str) -> dict[str, str | None]:
        """The model's digest and quantisation as this server reports them
        (provenance, spec 017); None for anything it doesn't report."""
        details: dict[str, str | None] = {"digest": None, "quantization": None}
        try:
            for m in self._client.list().get("models", []):
                if m.get("model", m.get("name")) == model_name:
                    details["digest"] = m.get("digest")
                    details["quantization"] = (m.get("details") or {}).get(
                        "quantization_level"
                    )
                    break
        except Exception:  # provenance must not fail a run that already preflighted
            pass
        return details

    def preflight(self, model_name: str) -> None:
        """Raise OllamaUnavailableError if the server is down or the model
        isn't pulled. Call once before processing any video."""
        names = self.list_models()
        if model_name not in names:
            raise OllamaUnavailableError(
                f"Model {model_name!r} not found in ollama. Available: {names}. "
                f"Pull it first: ollama pull {model_name}"
            )

    def chat(
        self,
        *,
        model: str,
        prompt: str,
        images: list[bytes],
        think: bool,
        keep_alive: str,
        options: dict[str, Any],
        max_retries: int,
        retry_backoff_sec: int,
        schema: dict[str, Any] | None = None,
        video: list[bytes] | None = None,
        video_fps: float | None = None,
    ) -> VLMCallResult:
        """One stateless chat call. Retries transient failures with
        exponential backoff; a read-timeout is not retried since it almost
        always repeats (matches inference.py's behaviour). `schema` is sent as
        Ollama's `format`, which Ollama enforces."""
        if video:
            raise ValueError("Ollama can't take video.")
        extra: dict[str, Any] = {"format": schema} if schema else {}
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            t0 = time.time()
            try:
                response = self._client.chat(
                    model=model,
                    options=options,
                    keep_alive=keep_alive,
                    think=think,
                    messages=[{"role": "user", "content": prompt, "images": images}],
                    **extra,
                )
            except httpx.ReadTimeout:
                dt = time.time() - t0
                return VLMCallResult(
                    raw_text="",
                    thinking="",
                    total_time=dt,
                    load_time=0.0,
                    prompt_tokens=0,
                    resp_tokens=0,
                    tokens_per_sec=0.0,
                    error=f"read timeout after {dt:.1f}s",
                )
            except Exception as exc:
                _raise_if_key_refused(exc)
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(retry_backoff_sec * (2 ** (attempt - 1)))
                    continue
                dt = time.time() - t0
                return VLMCallResult(
                    raw_text="",
                    thinking="",
                    total_time=dt,
                    load_time=0.0,
                    prompt_tokens=0,
                    resp_tokens=0,
                    tokens_per_sec=0.0,
                    error=str(exc),
                    unreachable=isinstance(exc, ConnectionError),
                )
            else:
                dt = time.time() - t0
                msg = response.get("message", {})
                raw = (
                    msg.get("content", "")
                    if isinstance(msg, dict)
                    else getattr(msg, "content", "")
                )
                thinking = (
                    msg.get("thinking")
                    if isinstance(msg, dict)
                    else getattr(msg, "thinking", "")
                ) or ""
                load_dur = response.get("load_duration", 0) / 1e9
                eval_dur = response.get("eval_duration", 0) / 1e9
                prompt_tokens = response.get("prompt_eval_count", 0)
                resp_tokens = response.get("eval_count", 0)
                tokens_per_sec = resp_tokens / eval_dur if eval_dur > 0 else 0.0
                return VLMCallResult(
                    raw_text=raw,
                    thinking=thinking,
                    total_time=dt,
                    load_time=load_dur,
                    prompt_tokens=prompt_tokens,
                    resp_tokens=resp_tokens,
                    tokens_per_sec=tokens_per_sec,
                    error=None,
                    structured_output="enforced" if schema else None,
                )
        return VLMCallResult(
            raw_text="",
            thinking="",
            total_time=0.0,
            load_time=0.0,
            prompt_tokens=0,
            resp_tokens=0,
            tokens_per_sec=0.0,
            error=str(last_exc) if last_exc else "unknown error",
        )

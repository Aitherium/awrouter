"""Proton Lumo API adapter — OpenAI-compatible privacy-tier cloud provider.

Verified against the official Proton for Developers Lumo API reference
(https://developer.proton.me/lumo-api/reference):

* **Base URL:** ``https://lumo-api.proton.me/v1``
* **Auth:** ``Authorization: Bearer $LUMO_API_KEY`` (env var ``LUMO_API_KEY``;
  raw API keys are never stored on ``Backend`` objects or serialized in
  registry snapshots).
* **Endpoints:** ``POST /v1/chat/completions`` and ``GET /v1/models``.
* **Models:**
  - ``lumo-lite`` (Lumo 2.0 Lite): fast general-purpose model
    ($0.25 / 1M input, $0.03 / 1M cached input, $1.00 / 1M output).
  - ``lumo-max`` (Lumo 2.0 Max): flagship reasoning & coding model supporting
    ``reasoning_effort`` (``none`` | ``medium`` | ``high`` | ``max``)
    ($1.50 / 1M input, $0.30 / 1M cached input, $5.00 / 1M output).
* **Capabilities:** chat completions, SSE streaming, OpenAI function calling
  (plus server-side tools such as ``web_search``), multimodal vision
  (``image_url``), structured output (``json_object`` / ``json_schema``), and
  Swiss/EU zero-training privacy posture.

Stays 100% stdlib-only and standalone, matching the rest of ``awrouter``.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from ..registry import Backend, Registry
from ..resolver import ModelSpec

LUMO_PROVIDER_ID = "lumo"
LUMO_BASE_URL = "https://lumo-api.proton.me/v1"
LUMO_API_KEY_ENV = "LUMO_API_KEY"

#: Standard Proton Lumo API context window (128k tokens; overridden dynamically
#: by `max_context_length` when discovered via `GET /v1/models`).
LUMO_DEFAULT_CONTEXT_WINDOW = 128_000
LUMO_DEFAULT_MAX_OUTPUT_TOKENS = 16_384

#: Privacy-tier capabilities declared by every Proton Lumo backend so callers
#: can enforce zero-training / Swiss-jurisdiction routing via ModelSpec.
LUMO_PRIVACY_CAPABILITIES: frozenset[str] = frozenset(
    {
        "privacy_tier",
        "zero_training",
        "zero_retention",
        "swiss_privacy",
    }
)

LUMO_BASE_CAPABILITIES: frozenset[str] = (
    frozenset({"chat", "streaming", "tools", "vision", "structured_output"})
    | LUMO_PRIVACY_CAPABILITIES
)

LUMO_PRIVACY_METADATA: dict[str, object] = {
    "provider": "proton",
    "jurisdiction": "CH/EU",
    "privacy_tier": "swiss",
    "zero_training": True,
    "zero_retention": True,
    "openai_compatible": True,
}


@dataclass(frozen=True)
class LumoModelPreset:
    """Static catalog entry for an official Proton Lumo API model."""

    id: str
    display_name: str
    description: str
    aliases: tuple[str, ...]
    capabilities: frozenset[str]
    context_window: int
    max_output_tokens: int
    #: Cost per 1,000 tokens in USD (official per-1M rates divided by 1,000).
    cost_per_1k_input: float
    cost_per_1k_output: float
    cached_input_per_1k: float
    latency_p50_ms: int
    thinking: bool = False


LUMO_MODELS: dict[str, LumoModelPreset] = {
    "lumo-lite": LumoModelPreset(
        id="lumo-lite",
        display_name="Lumo 2.0 Lite",
        description="Fast everyday Proton Lumo model with vision, tools, and structured output.",
        aliases=("lumo-lite", "lumo/lumo-lite", "proton/lumo-lite"),
        capabilities=LUMO_BASE_CAPABILITIES,
        context_window=LUMO_DEFAULT_CONTEXT_WINDOW,
        max_output_tokens=LUMO_DEFAULT_MAX_OUTPUT_TOKENS,
        cost_per_1k_input=0.00025,    # $0.25 / 1M input tokens
        cost_per_1k_output=0.001,     # $1.00 / 1M output tokens
        cached_input_per_1k=0.00003,  # $0.03 / 1M cached input tokens
        latency_p50_ms=450,
        thinking=False,
    ),
    "lumo-max": LumoModelPreset(
        id="lumo-max",
        display_name="Lumo 2.0 Max",
        description="Flagship Proton Lumo reasoning and coding model (supports reasoning_effort).",
        aliases=("lumo-max", "lumo/lumo-max", "proton/lumo-max"),
        capabilities=LUMO_BASE_CAPABILITIES | frozenset({"thinking"}),
        context_window=LUMO_DEFAULT_CONTEXT_WINDOW,
        max_output_tokens=LUMO_DEFAULT_MAX_OUTPUT_TOKENS,
        cost_per_1k_input=0.0015,     # $1.50 / 1M input tokens
        cost_per_1k_output=0.005,     # $5.00 / 1M output tokens
        cached_input_per_1k=0.0003,   # $0.30 / 1M cached input tokens
        latency_p50_ms=1200,
        thinking=True,
    ),
}


def _resolve_api_key(
    api_key: Optional[str] = None,
    api_key_env: str = LUMO_API_KEY_ENV,
) -> str:
    if api_key is not None and api_key.strip():
        return api_key.strip()
    return os.environ.get(api_key_env, "").strip()


def _models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"


def lumo_auth_headers(
    *,
    api_key: Optional[str] = None,
    api_key_env: str = LUMO_API_KEY_ENV,
) -> dict[str, str]:
    """Return Bearer authentication headers for the Proton Lumo API."""
    key = _resolve_api_key(api_key=api_key, api_key_env=api_key_env)
    if not key:
        raise ValueError(
            f"Proton Lumo API key is not configured (set environment variable {api_key_env!r})"
        )
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def lumo_health_probe(
    *,
    base_url: str = LUMO_BASE_URL,
    api_key: Optional[str] = None,
    api_key_env: str = LUMO_API_KEY_ENV,
    timeout: float = 5.0,
) -> Callable[[], bool]:
    """Build a liveness probe that calls `GET /v1/models` with Bearer auth.

    Fails closed (returns False without network I/O) when no API key is set.
    """
    url = _models_url(base_url)

    def probe() -> bool:
        key = _resolve_api_key(api_key=api_key, api_key_env=api_key_env)
        if not key:
            return False
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                return 200 <= int(resp.status) < 300
        except Exception:
            return False

    return probe


def _env_key_probe(api_key_env: str) -> Callable[[], bool]:
    """Offline fail-closed check: backend is routable iff `api_key_env` is set."""

    def probe() -> bool:
        return bool(os.environ.get(api_key_env, "").strip())

    return probe


def _preset_to_backend(
    preset: LumoModelPreset,
    *,
    base_url: str,
    api_key_env: str,
    health_check: Optional[Callable[[], bool]],
    max_concurrent: int,
) -> Backend:
    return Backend(
        id=preset.id,
        base_url=base_url,
        aliases=list(preset.aliases),
        capabilities=set(preset.capabilities),
        context_window=preset.context_window,
        max_output_tokens=preset.max_output_tokens,
        cost_per_1k_input=preset.cost_per_1k_input,
        cost_per_1k_output=preset.cost_per_1k_output,
        latency_p50_ms=preset.latency_p50_ms,
        health_check=health_check,
        max_concurrent=max_concurrent,
        provider=LUMO_PROVIDER_ID,
        api_key_env=api_key_env,
        metadata={
            **LUMO_PRIVACY_METADATA,
            "upstream_model_id": preset.id,
            "display_name": preset.display_name,
            "cached_input_per_1k": preset.cached_input_per_1k,
        },
    )


def lumo_backends(
    *,
    base_url: str = LUMO_BASE_URL,
    api_key_env: str = LUMO_API_KEY_ENV,
    models: Optional[Iterable[str]] = None,
    live_probe: bool = False,
    probe_timeout: float = 5.0,
    max_concurrent: int = 0,
) -> list[Backend]:
    """Build `Backend` objects for the official Proton Lumo API models.

    By default (`live_probe=False`), liveness checks that `api_key_env`
    (`LUMO_API_KEY`) is non-empty in the environment so resolution fails closed
    when unconfigured without making outbound network calls. Pass
    `live_probe=True` to probe `GET https://lumo-api.proton.me/v1/models`.
    """
    selected = list(models) if models is not None else list(LUMO_MODELS.keys())
    unknown = [m for m in selected if m not in LUMO_MODELS]
    if unknown:
        raise ValueError(
            f"unknown Proton Lumo model id(s): {unknown}; expected subset of {sorted(LUMO_MODELS)}"
        )

    probe = (
        lumo_health_probe(base_url=base_url, api_key_env=api_key_env, timeout=probe_timeout)
        if live_probe
        else _env_key_probe(api_key_env)
    )

    return [
        _preset_to_backend(
            LUMO_MODELS[model_id],
            base_url=base_url,
            api_key_env=api_key_env,
            health_check=probe,
            max_concurrent=max_concurrent,
        )
        for model_id in selected
    ]


def register_lumo(
    registry: Registry,
    *,
    base_url: str = LUMO_BASE_URL,
    api_key_env: str = LUMO_API_KEY_ENV,
    models: Optional[Iterable[str]] = None,
    live_probe: bool = False,
    probe_timeout: float = 5.0,
    max_concurrent: int = 0,
) -> list[Backend]:
    """Register Proton Lumo privacy-tier backends into an existing `Registry`."""
    created = lumo_backends(
        base_url=base_url,
        api_key_env=api_key_env,
        models=models,
        live_probe=live_probe,
        probe_timeout=probe_timeout,
        max_concurrent=max_concurrent,
    )
    for backend in created:
        registry.register(backend)
    return created


def from_models_response(
    payload: dict[str, Any],
    *,
    base_url: str = LUMO_BASE_URL,
    api_key_env: str = LUMO_API_KEY_ENV,
    health_check: Optional[Callable[[], bool]] = None,
    max_concurrent: int = 0,
) -> list[Backend]:
    """Convert a live `GET /v1/models` JSON response from Lumo API into `Backend`s.

    Follows the official schema documented at
    https://developer.proton.me/lumo-api/reference/models:
      - Skips entries where ``archived`` is truthy.
      - Reads ``max_context_length`` and ``capabilities``
        (``completion_chat``, ``function_calling``, ``vision``).
      - Merges official pricing, latency, and thinking flags from ``LUMO_MODELS``
        when the model id matches a known preset.
    """
    raw_data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(raw_data, list):
        return []

    probe = health_check if health_check is not None else _env_key_probe(api_key_env)
    backends: list[Backend] = []
    seen_ids: set[str] = set()

    for entry in raw_data:
        if not isinstance(entry, dict):
            continue
        if entry.get("archived"):
            continue
        model_id = str(entry.get("id") or "").strip()
        if not model_id or model_id in seen_ids:
            continue
        seen_ids.add(model_id)

        preset = LUMO_MODELS.get(model_id)
        raw_caps = entry.get("capabilities")
        caps: set[str] = set(LUMO_PRIVACY_CAPABILITIES)
        if isinstance(raw_caps, dict):
            if raw_caps.get("completion_chat", True):
                caps.update({"chat", "streaming", "structured_output"})
            if raw_caps.get("function_calling"):
                caps.add("tools")
            if raw_caps.get("vision"):
                caps.add("vision")
        elif preset is not None:
            caps.update(preset.capabilities)
        else:
            caps.update({"chat", "streaming", "structured_output"})

        if preset is not None and preset.thinking:
            caps.add("thinking")

        raw_ctx = entry.get("max_context_length")
        if isinstance(raw_ctx, int) and raw_ctx > 0:
            context_window = raw_ctx
        elif preset is not None:
            context_window = preset.context_window
        else:
            context_window = LUMO_DEFAULT_CONTEXT_WINDOW

        aliases = (
            list(preset.aliases)
            if preset is not None
            else [model_id, f"lumo/{model_id}", f"proton/{model_id}"]
        )

        metadata: dict[str, object] = {
            **LUMO_PRIVACY_METADATA,
            "upstream_model_id": model_id,
        }
        if entry.get("name"):
            metadata["display_name"] = str(entry["name"])
        elif preset is not None:
            metadata["display_name"] = preset.display_name
        if entry.get("description"):
            metadata["description"] = str(entry["description"])
        if preset is not None:
            metadata["cached_input_per_1k"] = preset.cached_input_per_1k

        backends.append(
            Backend(
                id=model_id,
                base_url=base_url,
                aliases=aliases,
                capabilities=caps,
                context_window=context_window,
                max_output_tokens=(
                    preset.max_output_tokens
                    if preset is not None
                    else LUMO_DEFAULT_MAX_OUTPUT_TOKENS
                ),
                cost_per_1k_input=preset.cost_per_1k_input if preset is not None else 0.0,
                cost_per_1k_output=preset.cost_per_1k_output if preset is not None else 0.0,
                latency_p50_ms=preset.latency_p50_ms if preset is not None else 1000,
                health_check=probe,
                max_concurrent=max_concurrent,
                provider=LUMO_PROVIDER_ID,
                api_key_env=api_key_env,
                metadata=metadata,
            )
        )
    return backends


def discover_lumo_backends(
    *,
    base_url: str = LUMO_BASE_URL,
    api_key: Optional[str] = None,
    api_key_env: str = LUMO_API_KEY_ENV,
    timeout: float = 10.0,
    max_concurrent: int = 0,
) -> list[Backend]:
    """Fetch `GET https://lumo-api.proton.me/v1/models` and return active `Backend`s."""
    headers = lumo_auth_headers(api_key=api_key, api_key_env=api_key_env)
    req = urllib.request.Request(
        _models_url(base_url),
        headers={"Authorization": headers["Authorization"]},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = resp.read().decode("utf-8", errors="replace")
    payload = json.loads(body)
    return from_models_response(
        payload,
        base_url=base_url,
        api_key_env=api_key_env,
        health_check=(lambda: True),
        max_concurrent=max_concurrent,
    )


def lumo_model_spec(
    model_id: str,
    *,
    require_privacy: bool = True,
    thinking: Optional[bool] = None,
    extra_requirements: Optional[Iterable[str]] = None,
) -> ModelSpec:
    """Build a `ModelSpec` enforcing Proton Lumo privacy-tier requirements."""
    canonical = model_id.split("/", 1)[-1] if "/" in model_id else model_id
    preset = LUMO_MODELS.get(canonical)
    reqs: set[str] = {"chat"}
    if require_privacy:
        reqs.update({"privacy_tier", "zero_training", "swiss_privacy"})
    if extra_requirements:
        reqs.update(extra_requirements)
    use_thinking = (
        thinking
        if thinking is not None
        else (preset.thinking if preset is not None else False)
    )
    return ModelSpec(
        id=model_id,
        requirements=reqs,
        context_window=preset.context_window if preset is not None else LUMO_DEFAULT_CONTEXT_WINDOW,
        max_output_tokens=(
            preset.max_output_tokens if preset is not None else LUMO_DEFAULT_MAX_OUTPUT_TOKENS
        ),
        thinking=use_thinking,
    )


__all__ = [
    "LUMO_API_KEY_ENV",
    "LUMO_BASE_CAPABILITIES",
    "LUMO_BASE_URL",
    "LUMO_DEFAULT_CONTEXT_WINDOW",
    "LUMO_DEFAULT_MAX_OUTPUT_TOKENS",
    "LUMO_MODELS",
    "LUMO_PRIVACY_CAPABILITIES",
    "LUMO_PRIVACY_METADATA",
    "LUMO_PROVIDER_ID",
    "LumoModelPreset",
    "discover_lumo_backends",
    "from_models_response",
    "lumo_auth_headers",
    "lumo_backends",
    "lumo_health_probe",
    "lumo_model_spec",
    "register_lumo",
]

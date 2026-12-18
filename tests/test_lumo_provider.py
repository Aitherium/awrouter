"""Unit tests for the Proton Lumo API privacy-tier provider in awrouter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from awrouter import (
    LUMO_API_KEY_ENV,
    LUMO_BASE_URL,
    LUMO_MODELS,
    LUMO_PROVIDER_ID,
    Backend,
    ModelSpec,
    Registry,
    ResolutionPolicy,
    Resolver,
    lumo_backends,
    lumo_model_spec,
    register_lumo,
    stream_completion,
)
from awrouter.adapters.lumo import (
    LUMO_PRIVACY_CAPABILITIES,
    discover_lumo_backends,
    from_models_response,
    lumo_auth_headers,
    lumo_health_probe,
)
from awrouter.cli import load_config
from awrouter.cli import main as cli_main
from awrouter.resolver import RefusalError
from awrouter.wire import DONE_MARKER


def _sse_bytes(events: list[dict[str, Any]]) -> bytes:
    chunks = [f"data: {json.dumps(e)}\n\n".encode("utf-8") for e in events]
    chunks.append(f"data: {DONE_MARKER}\n\n".encode("utf-8"))
    return b"".join(chunks)


# ── Official Lumo API spec verification ───────────────────────────


def test_official_lumo_constants_and_pricing() -> None:
    """Constants match developer.proton.me/lumo-api/reference verbatim."""
    assert LUMO_PROVIDER_ID == "lumo"
    assert LUMO_BASE_URL == "https://lumo-api.proton.me/v1"
    assert LUMO_API_KEY_ENV == "LUMO_API_KEY"
    assert set(LUMO_MODELS.keys()) == {"lumo-lite", "lumo-max"}

    lite = LUMO_MODELS["lumo-lite"]
    assert lite.cost_per_1k_input == pytest.approx(0.00025)   # $0.25 / 1M
    assert lite.cost_per_1k_output == pytest.approx(0.001)    # $1.00 / 1M
    assert lite.cached_input_per_1k == pytest.approx(0.00003)
    assert lite.thinking is False
    assert {"chat", "streaming", "tools", "vision", "structured_output"} <= lite.capabilities
    assert LUMO_PRIVACY_CAPABILITIES <= lite.capabilities
    assert "thinking" not in lite.capabilities

    mx = LUMO_MODELS["lumo-max"]
    assert mx.cost_per_1k_input == pytest.approx(0.0015)      # $1.50 / 1M
    assert mx.cost_per_1k_output == pytest.approx(0.005)      # $5.00 / 1M
    assert mx.cached_input_per_1k == pytest.approx(0.0003)
    assert mx.thinking is True
    assert "thinking" in mx.capabilities
    assert LUMO_PRIVACY_CAPABILITIES <= mx.capabilities


def test_lumo_backends_unknown_model_raises() -> None:
    with pytest.raises(ValueError, match="unknown Proton Lumo model"):
        lumo_backends(models=["lumo-nonexistent"])


# ── Resolution, fail-closed liveness, privacy-tier & thinking gates ──


def test_lumo_fails_closed_when_api_key_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMO_API_KEY", raising=False)
    registry = Registry()
    register_lumo(registry)
    resolver = Resolver(registry, ResolutionPolicy())

    with pytest.raises(RefusalError, match="no live backend"):
        resolver.resolve("lumo-lite")


def test_lumo_resolves_when_api_key_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUMO_API_KEY", "lumo_sk_test_value_123")
    registry = Registry()
    register_lumo(registry)
    resolver = Resolver(registry, ResolutionPolicy())

    res_lite = resolver.resolve("lumo-lite")
    assert res_lite.backend.id == "lumo-lite"
    assert res_lite.backend.base_url == "https://lumo-api.proton.me/v1"
    assert res_lite.backend.provider == "lumo"
    assert res_lite.backend.api_key_env == "LUMO_API_KEY"

    res_prefixed = resolver.resolve("proton/lumo-max", spec=lumo_model_spec("proton/lumo-max"))
    assert res_prefixed.backend.id == "lumo-max"


def test_privacy_tier_routing_prefers_lumo_and_refuses_non_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMO_API_KEY", "lumo_sk_privacy_test")
    registry = Registry()
    # Add a cheaper generic non-private backend serving the same alias
    registry.register(
        Backend(
            id="generic-cheap",
            base_url="https://generic.example.com",
            aliases=["lumo-lite", "private-chat"],
            capabilities={"chat", "tools"},
            context_window=128_000,
            cost_per_1k_input=0.00001,
            cost_per_1k_output=0.00001,
            latency_p50_ms=50,
        )
    )
    register_lumo(registry)
    resolver = Resolver(registry, ResolutionPolicy())

    # Requiring Swiss / zero-training privacy routes strictly to Lumo, NOT generic-cheap
    privacy_spec = lumo_model_spec("lumo-lite", require_privacy=True)
    res = resolver.resolve("lumo-lite", spec=privacy_spec)
    assert res.backend.id == "lumo-lite"
    assert res.backend.provider == "lumo"

    # Non-private-only model refuses when privacy_tier is required
    with pytest.raises(RefusalError, match="requirements"):
        resolver.resolve(
            "private-chat",
            spec=ModelSpec(id="private-chat", requirements={"privacy_tier", "zero_training"}),
        )


def test_lumo_thinking_gate_separates_lite_and_max(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUMO_API_KEY", "lumo_sk_think")
    registry = Registry(lumo_backends())
    resolver = Resolver(registry)

    # lumo-lite does not claim thinking -> refused if thinking=True
    with pytest.raises(RefusalError, match="thinking"):
        resolver.resolve("lumo-lite", spec=ModelSpec(id="lumo-lite", thinking=True))

    # lumo-max supports reasoning_effort -> resolves cleanly
    res = resolver.resolve("lumo-max", spec=ModelSpec(id="lumo-max", thinking=True))
    assert res.backend.id == "lumo-max"


def test_snapshot_exposes_privacy_metadata_never_api_key_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "lumo_sk_NEVER_APPEAR_IN_SNAPSHOT_98765"
    monkeypatch.setenv("LUMO_API_KEY", secret)
    registry = Registry(lumo_backends())

    snap = registry.snapshot()
    raw = json.dumps(snap)
    assert secret not in raw
    by_id = {b["id"]: b for b in snap["backends"]}
    assert by_id["lumo-lite"]["provider"] == "lumo"
    assert by_id["lumo-lite"]["api_key_env"] == "LUMO_API_KEY"
    assert by_id["lumo-lite"]["metadata"]["jurisdiction"] == "CH/EU"
    assert by_id["lumo-lite"]["metadata"]["zero_training"] is True
    assert by_id["lumo-lite"]["metadata"]["zero_retention"] is True


# ── GET /v1/models discovery & live probe ─────────────────────────


def test_from_models_response_parses_official_schema_and_skips_archived() -> None:
    payload = {
        "object": "list",
        "data": [
            {
                "object": "model",
                "id": "lumo-lite",
                "name": "Lumo 2.0 Lite",
                "description": "Fast everyday assistant",
                "max_context_length": 131072,
                "archived": False,
                "capabilities": {
                    "completion_chat": True,
                    "function_calling": True,
                    "vision": True,
                },
            },
            {
                "object": "model",
                "id": "lumo-max",
                "name": "Lumo 2.0 Max",
                "description": "Reasoning & coding",
                "max_context_length": 262144,
                "archived": False,
                "capabilities": {
                    "completion_chat": True,
                    "function_calling": True,
                    "vision": False,
                },
            },
            {
                "object": "model",
                "id": "lumo-legacy-v1",
                "name": "Legacy",
                "max_context_length": 32768,
                "archived": True,
                "capabilities": {"completion_chat": True},
            },
        ],
    }
    backends = from_models_response(payload)
    assert [b.id for b in backends] == ["lumo-lite", "lumo-max"]
    lite, mx = backends
    assert lite.context_window == 131072
    assert "vision" in lite.capabilities
    assert "tools" in lite.capabilities
    assert "zero_training" in lite.capabilities
    assert lite.cost_per_1k_input == pytest.approx(0.00025)

    assert mx.context_window == 262144
    assert "vision" not in mx.capabilities
    assert "thinking" in mx.capabilities
    assert mx.cost_per_1k_output == pytest.approx(0.005)


def test_discover_lumo_backends_sends_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeResp:
        status = 200

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "object": "model",
                            "id": "lumo-lite",
                            "max_context_length": 128000,
                            "archived": False,
                            "capabilities": {
                                "completion_chat": True,
                                "function_calling": True,
                                "vision": True,
                            },
                        }
                    ],
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["method"] = req.get_method()
        return FakeResp()

    monkeypatch.setenv("LUMO_API_KEY", "lumo_live_discover_key")
    monkeypatch.setattr("awrouter.adapters.lumo.urllib.request.urlopen", fake_urlopen)

    backends = discover_lumo_backends()
    assert seen["url"] == "https://lumo-api.proton.me/v1/models"
    assert seen["auth"] == "Bearer lumo_live_discover_key"
    assert seen["method"] == "GET"
    assert len(backends) == 1
    assert backends[0].id == "lumo-lite"


def test_lumo_health_probe_fails_closed_without_key_and_checks_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMO_API_KEY", raising=False)
    called = False

    def fail_if_called(req, timeout):  # type: ignore[no-untyped-def]
        nonlocal called
        called = True
        raise AssertionError("network must not be touched when key is unset")

    monkeypatch.setattr("awrouter.adapters.lumo.urllib.request.urlopen", fail_if_called)
    probe = lumo_health_probe()
    assert probe() is False
    assert called is False

    # With key set, HTTP 200 -> True; HTTP error -> False
    monkeypatch.setenv("LUMO_API_KEY", "lumo_probe_key")

    class OkResp:
        status = 200

        def __enter__(self) -> OkResp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    monkeypatch.setattr(
        "awrouter.adapters.lumo.urllib.request.urlopen", lambda req, timeout: OkResp()
    )
    assert probe() is True

    def raise_err(req, timeout):  # type: ignore[no-untyped-def]
        raise OSError("network down")

    monkeypatch.setattr("awrouter.adapters.lumo.urllib.request.urlopen", raise_err)
    assert probe() is False


def test_lumo_auth_headers_raises_without_secret_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMO_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LUMO_API_KEY"):
        lumo_auth_headers()

    headers = lumo_auth_headers(api_key="lumo_explicit_key")
    assert headers == {
        "Authorization": "Bearer lumo_explicit_key",
        "Content-Type": "application/json",
    }


# ── OpenAI-compatible wire streaming against Lumo API ─────────────


def test_stream_completion_to_lumo_url_auth_and_alias_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _sse_bytes([{"choices": [{"delta": {"content": "Swiss privacy"}}]}])
    seen: dict[str, Any] = {}

    class FakeResp:
        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter([raw])

    def fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp()

    monkeypatch.setenv("LUMO_API_KEY", "lumo_stream_secret_key")
    monkeypatch.setattr("awrouter.wire.urllib.request.urlopen", fake_urlopen)

    registry = Registry(lumo_backends())
    resolution = Resolver(registry).resolve("lumo/lumo-lite")
    events = list(
        stream_completion(
            resolution.backend,
            {"model": "lumo/lumo-lite", "messages": [{"role": "user", "content": "hi"}]},
            route=resolution.route,
        )
    )

    # CRITICAL: no duplicate /v1/v1 segment!
    assert seen["url"] == "https://lumo-api.proton.me/v1/chat/completions"
    assert seen["auth"] == "Bearer lumo_stream_secret_key"
    # Alias `lumo/lumo-lite` normalized to official upstream model id `lumo-lite`
    assert seen["body"]["model"] == "lumo-lite"
    assert events[0]["choices"][0]["delta"]["content"] == "Swiss privacy"
    assert events[0]["aither_route"]["requested"] == "lumo/lumo-lite"


def test_stream_completion_missing_lumo_key_raises_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMO_API_KEY", raising=False)
    backend = lumo_backends(models=["lumo-lite"])[0]
    with pytest.raises(ValueError, match="LUMO_API_KEY"):
        list(stream_completion(backend, {"model": "lumo-lite", "messages": []}))


def test_stream_completion_explicit_auth_header_overrides_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMO_API_KEY", raising=False)
    raw = _sse_bytes([{"choices": [{"delta": {"content": "ok"}}]}])
    seen: dict[str, Any] = {}

    class FakeResp:
        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter([raw])

    def fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        seen["auth"] = req.get_header("Authorization")
        return FakeResp()

    monkeypatch.setattr("awrouter.wire.urllib.request.urlopen", fake_urlopen)
    backend = lumo_backends(models=["lumo-max"])[0]
    events = list(
        stream_completion(
            backend,
            {"model": "lumo-max", "messages": [], "reasoning_effort": "high"},
            headers={"Authorization": "Bearer caller_override_key"},
        )
    )
    assert seen["auth"] == "Bearer caller_override_key"
    assert events[0]["choices"][0]["delta"]["content"] == "ok"


def test_load_config_unknown_provider_raises(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(json.dumps({"providers": ["unknown-cloud"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown provider"):
        load_config(str(cfg_path))


# ── JSON config & CLI integration ─────────────────────────────────


def test_load_config_registers_lumo_provider_and_cli_resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "router.json"
    cfg_path.write_text(
        json.dumps(
            {
                "providers": ["lumo"],
                "standins": {"private-default": ["lumo-lite", "lumo-max"]},
            }
        ),
        encoding="utf-8",
    )

    registry, _fallbacks = load_config(str(cfg_path))
    assert registry.get("lumo-lite") is not None
    assert registry.get("lumo-max") is not None

    monkeypatch.setenv("LUMO_API_KEY", "lumo_cli_key")
    rc = cli_main(["resolve", "private-default", "--config", str(cfg_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["backend"] == "lumo-lite"
    assert out["base_url"] == "https://lumo-api.proton.me/v1"
    assert out["aither_route"]["cross_model"] is True
    assert out["aither_route"]["served_by"] == "lumo-lite"


def test_cli_enable_lumo_flag_and_backends_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LUMO_API_KEY", "lumo_flag_secret")
    rc = cli_main(["backends", "--enable-lumo", "--json"])
    assert rc == 0
    raw = capsys.readouterr().out
    assert "lumo_flag_secret" not in raw
    snap = json.loads(raw)
    ids = {b["id"] for b in snap["backends"]}
    assert {"lumo-lite", "lumo-max"} <= ids

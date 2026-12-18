"""Tests for unified ``awrouter serve`` endpoints and standalone ``/v1/fusion/*`` fallback."""

from __future__ import annotations

import json
import sys

import pytest

from awrouter import __version__, cli
from awrouter.adapters.microscheduler import from_snapshot
from awrouter.registry import Backend, Registry
from awrouter.resolver import ResolutionPolicy, Resolver


def _build_test_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    forward: bool = False,
    stream_fn: object | None = None,
    block_fusion_service: bool = False,
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from awrouter.server import build_app

    if block_fusion_service:
        monkeypatch.setitem(sys.modules, "lib.fusion_service", None)

    reg = Registry()
    reg.register(
        Backend(
            id="fast",
            base_url="http://127.0.0.1:9000",
            aliases=["quick-model", "aitherzeal-35b"],
            capabilities={"chat", "tools"},
            context_window=8192,
            latency_p50_ms=42,
        )
    )
    reg.register(
        Backend(
            id="down",
            base_url="http://127.0.0.1:9001",
            aliases=["offline-model"],
            capabilities={"chat"},
            health_check=lambda: False,
        )
    )
    resolver = Resolver(reg, ResolutionPolicy())
    app = build_app(
        resolver,
        forward=forward,
        stream_fn=stream_fn,  # type: ignore[arg-type]
    )
    return TestClient(app)


def test_unified_health_models_and_snapshot_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_test_client(monkeypatch, block_fusion_service=True)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["ok"] is True
    assert h["service"] == "awrouter"
    assert h["version"] == __version__
    assert h["backends"] == 2
    assert h["healthy_backends"] == 1

    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    m = r_models.json()
    assert m["object"] == "list"
    by_id = {row["id"]: row for row in m["data"]}
    assert by_id["quick-model"]["aither"]["available"] is True
    assert by_id["offline-model"]["aither"]["available"] is False

    r_snap = client.get("/llm/backends/snapshot")
    assert r_snap.status_code == 200
    snap = r_snap.json()
    assert snap["healthy"] == ["fast"]
    assert snap["healthy_count"] == 1
    assert snap["total"] == 2
    adapted = from_snapshot(snap, microscheduler_base_url="http://127.0.0.1:8150")
    assert {b.id for b in adapted} == {"fast", "down"}
    assert {b.id: b.health_check() for b in adapted} == {"fast": True, "down": False}


def test_unified_anthropic_messages_and_count_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_stream(backend: Backend, payload: dict, *, route: dict, timeout: float):
        _ = (backend, payload, timeout)
        yield {"choices": [{"delta": {"role": "assistant", "content": "Hello "}}], "aither_route": dict(route)}
        yield {
            "choices": [
                {
                    "delta": {
                        "content": "world",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "ls", "arguments": '{"path": "."}'},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            "aither_route": dict(route),
        }

    client = _build_test_client(
        monkeypatch, forward=True, stream_fn=_fake_stream, block_fusion_service=True
    )

    r_ct = client.post(
        "/v1/messages/count_tokens",
        json={"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hello world"}]},
    )
    assert r_ct.status_code == 200
    assert r_ct.json()["input_tokens"] >= 1

    r_msg = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Say hi"}],
        },
    )
    assert r_msg.status_code == 200
    doc = r_msg.json()
    assert doc["type"] == "message"
    assert doc["stop_reason"] == "tool_use"
    assert doc["content"][0] == {"type": "text", "text": "Hello world"}
    assert doc["content"][1]["type"] == "tool_use"
    assert doc["content"][1]["name"] == "ls"

    r_sse = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": True,
            "messages": [{"role": "user", "content": "Stream hi"}],
        },
    )
    assert r_sse.status_code == 200
    assert "event: message_start" in r_sse.text
    assert "event: content_block_delta" in r_sse.text
    assert "event: message_stop" in r_sse.text


def test_standalone_fusion_fallback_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_test_client(monkeypatch, block_fusion_service=True)

    presets = client.get("/v1/fusion/presets")
    assert presets.status_code == 200
    presets_list = presets.json()["presets"]
    assert isinstance(presets_list, list)
    assert any(p.get("id") == "sovereign" for p in presets_list)
    assert all("id" in p and "label" in p and "est_cost_per_task_usd" in p for p in presets_list)

    pol0 = client.get("/v1/fusion/policy")
    assert pol0.status_code == 200
    assert pol0.json()["standalone"] is True

    pol_put = client.put("/v1/fusion/policy", json={"preset": "balanced", "daily_cap_usd": 5.0})
    assert pol_put.status_code == 200
    assert pol_put.json()["policy"]["preset"] == "balanced"
    assert pol_put.json()["policy"]["daily_cap_usd"] == 5.0

    run_res = client.post("/v1/fusion/run", json={"task": "summarize status"})
    assert run_res.status_code == 200
    assert run_res.json()["ok"] is True

    usage = client.get("/v1/fusion/usage")
    assert usage.status_code == 200
    assert usage.json()["requests_total"] == 1


def test_cli_backends_json_preserves_list_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["backends", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload["backends"], list)


def test_chat_malformed_json_returns_400_and_stream_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _error_stream(backend: Backend, payload: dict, *, route: dict, timeout: float):
        _ = (backend, payload, route, timeout)
        yield {"object": "error", "error": {"type": "api_error", "message": "upstream overloaded"}}

    client = _build_test_client(
        monkeypatch, forward=True, stream_fn=_error_stream, block_fusion_service=True
    )

    r_bad = client.post(
        "/v1/chat/completions",
        content=b"{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error"]["type"] == "invalid_request"

    r_err = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_err.status_code == 502
    assert r_err.json()["error"]["message"] == "upstream overloaded"

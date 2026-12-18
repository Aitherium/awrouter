"""The OpenAI-compatible wire shape, stdlib-only.

Three pieces: SSE serialization (what the caller receives), SSE parsing (what
the upstream backend sends), and a streaming proxy that carries one to the
other without buffering the body. Tool-call deltas are accumulated and
re-emitted intact — unwrapping means the caller gets complete tool_calls,
not half-assembled fragments.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Generator, Iterator, Optional

from .registry import Backend

DONE_MARKER = "[DONE]"


def sse_chunk(
    model: str,
    *,
    delta: dict[str, Any],
    index: int,
    finish_reason: Optional[str] = None,
) -> str:
    """One OpenAI chat.completion.chunk event, serialized."""
    payload = {
        "id": f"chatcmpl-{index}",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def iter_sse(stream: Iterator[bytes]) -> Generator[dict[str, Any], None, None]:
    """Parse an SSE byte stream into JSON events. [DONE] terminates.

    Tolerates the two real-world line shapers: \n\n and \r\n\r\n splits.
    """
    buffer = b""
    for chunk in stream:
        buffer += chunk
        while True:
            split = buffer.find(b"\n\n")
            if split == -1:
                split = buffer.find(b"\r\n\r\n")
            if split == -1:
                break
            event, buffer = buffer[:split], buffer[split + 2 :]
            for line in event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"":
                    continue
                text = data.decode("utf-8", errors="replace")
                if text == DONE_MARKER:
                    return
                yield json.loads(text)


def unwrap_tool_calls(events: Iterator[dict[str, Any]]) -> dict[str, Any]:
    """Fold a chat completion event stream into one result object.

    Returns {"content": str, "tool_calls": [{"id","name","arguments"}...]}.
    Text deltas and tool-call deltas are kept apart; a stream with neither
    yields empty strings rather than raising.
    """
    content_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    for event in events:
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            text = delta.get("content")
            if text:
                content_parts.append(text)
            for call in delta.get("tool_calls", []):
                slot = calls.setdefault(
                    call.get("index", 0), {"id": "", "name": "", "arguments": ""}
                )
                if call.get("id"):
                    slot["id"] = call["id"]
                fn = call.get("function", {})
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
    ordered = [calls[i] for i in sorted(calls)]
    return {"content": "".join(content_parts), "tool_calls": ordered}


def compose_route(ours: dict[str, Any], upstream: Any) -> dict[str, Any]:
    """Fold an upstream's ``aither_route`` into the one awrouter decided.

    awrouter fronts routers that stamp their own marker (the MicroScheduler
    adapter: every fleet response carries one). The upstream only ever saw
    the model awrouter SENT, so its ``requested`` is awrouter's ``served_by``:
    keep the caller's ``requested`` from ours, take the upstream's
    ``served_by`` (it knows who really answered), and recompute
    ``cross_model`` across the whole chain. Any other upstream keys survive.
    A marker that is not a dict carries nothing to compose: ours stands.
    """
    if not isinstance(upstream, dict):
        return dict(ours)
    requested = str(ours.get("requested") or upstream.get("requested") or "")
    served = str(upstream.get("served_by") or ours.get("served_by") or "")
    merged = dict(upstream)
    merged.update(
        {
            "requested": requested,
            "served_by": served,
            "cross_model": bool(requested and served and served != requested),
        }
    )
    return merged


def stream_completion(
    backend: Backend,
    payload: dict[str, Any],
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 60.0,
    route: Optional[dict[str, Any]] = None,
) -> Generator[dict[str, Any], None, None]:
    """POST a chat completion to the backend and yield parsed SSE events.

    The body is streamed line by line — never buffered — so a long
    generation starts reaching the caller as soon as the first token lands.

    `route` (a Resolution's `route`) does two things. The request body's
    `model` is set to the route's `served_by`, so a stand-in or fallback the
    resolver chose is what the backend is actually asked for (behind a
    shared front door the body's model IS the routing key); the caller's
    payload is not mutated. And `aither_route` is stamped on every event, as
    the fleet scheduler does on every chunk; an upstream's own marker is
    composed with it (`compose_route`), never allowed to hide the
    substitution awrouter made.
    """
    if route is not None and route.get("served_by"):
        payload = {**payload, "model": route["served_by"]}
    upstream_model = backend.metadata.get("upstream_model_id") if backend.metadata else None
    if isinstance(upstream_model, str) and upstream_model:
        current_model = payload.get("model")
        if not current_model or current_model in backend.aliases:
            payload = {**payload, "model": upstream_model}
    body = json.dumps(payload).encode("utf-8")
    merged = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    merged.update(headers or {})
    has_auth = any(k.lower() == "authorization" for k in merged)
    if not has_auth and backend.api_key_env:
        token = os.environ.get(backend.api_key_env, "").strip()
        if not token:
            raise ValueError(
                f"backend {backend.id!r} requires non-empty env var {backend.api_key_env!r}"
            )
        merged["Authorization"] = f"Bearer {token}"
    base = backend.base_url.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    request = urllib.request.Request(url, data=body, headers=merged, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        if route is None:
            yield from iter_sse(response)
            return
        for event in iter_sse(response):
            if isinstance(event, dict):
                upstream = event.get("aither_route")
                event["aither_route"] = (
                    dict(route) if upstream is None else compose_route(route, upstream)
                )
            yield event

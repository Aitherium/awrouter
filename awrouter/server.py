"""Unified FastAPI app builder for ``awrouter serve``.

FastAPI / Starlette / uvicorn are imported lazily inside :func:`build_app` so
``awrouter``'s core package remains 100% stdlib-only with zero mandatory
dependencies.
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any, Callable, Iterator, Optional

from . import __version__
from .failover import LoadTracker
from .resolver import RefusalError, Resolver
from .routing import PRIORITIES, normalize_priority, route_marker
from .wire import stream_completion, unwrap_tool_calls

_ANTHROPIC_STOP_REASON_MAP: dict[str, str] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "stop_sequence": "stop_sequence",
    "content_filter": "end_turn",
}

_STANDALONE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "sovereign",
        "label": "Sovereign Local ($0/task)",
        "description": "Local-only routing across registered sovereign backends ($0.00 egress)",
        "est_cost_per_task_usd": 0.0,
        "tier0_fast_model": "quick-model",
        "tier0_architect_model": "quick-model",
        "tier1_builder_model": "big-model",
        "tier2_closer_model": "big-model",
        "allow_cloud_egress": False,
        "max_task_usd": 0.0,
    },
    {
        "id": "balanced",
        "label": "Balanced Fusion (Local-First)",
        "description": "Local primary with cloud fallback on refusal or overload",
        "est_cost_per_task_usd": 0.35,
        "tier0_fast_model": "quick-model",
        "tier0_architect_model": "quick-model",
        "tier1_builder_model": "big-model",
        "tier2_closer_model": "big-model",
        "allow_cloud_egress": True,
        "max_task_usd": 1.50,
    },
    {
        "id": "max",
        "label": "Frontier Max",
        "description": "Highest-capability frontier & reasoning backends",
        "est_cost_per_task_usd": 1.50,
        "tier0_fast_model": "quick-model",
        "tier0_architect_model": "big-model",
        "tier1_builder_model": "big-model",
        "tier2_closer_model": "big-model",
        "allow_cloud_egress": True,
        "max_task_usd": 3.50,
    },
]

_STANDALONE_PRESET_IDS: frozenset[str] = frozenset(p["id"] for p in _STANDALONE_PRESETS)


def _parse_anthropic_int(
    val: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return val


def _parse_anthropic_float(
    val: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return fval


def effective_priority(asked: Optional[str], ceiling: str) -> str:
    """Cap request priority at the server's ``--max-priority`` ceiling."""
    asked_name = normalize_priority(asked) if asked else ceiling
    rank = PRIORITIES.index
    return asked_name if rank(asked_name) >= rank(ceiling) else ceiling


def completion_from_events(events: list[dict[str, Any]], model: str, route: dict[str, Any]) -> dict[str, Any]:
    """Fold forwarded SSE events into one OpenAI ``chat.completion`` body."""
    for event in reversed(events):
        if isinstance(event.get("aither_route"), dict):
            route = event["aither_route"]
            break
    folded = unwrap_tool_calls(iter(events))
    message: dict[str, Any] = {"role": "assistant", "content": folded["content"]}
    if folded["tool_calls"]:
        message["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in folded["tool_calls"]
        ]
    return {
        "id": "chatcmpl-awrouter",
        "object": "chat.completion",
        "model": model,
        "aither_route": route,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if folded["tool_calls"] else "stop",
            }
        ],
    }


def _anthropic_text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text") or ""))
            elif isinstance(blk, str):
                parts.append(blk)
        return "".join(parts)
    return ""


def _translate_anthropic_tool_choice(tool_choice: Any) -> Any:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        low = tool_choice.strip().lower()
        if low == "any":
            return "required"
        if low in ("auto", "none", "required"):
            return low
        return None
    if isinstance(tool_choice, dict):
        ttype = str(tool_choice.get("type") or "").strip().lower()
        if ttype in ("auto", "none"):
            return ttype
        if ttype == "any":
            return "required"
        if ttype == "tool" and tool_choice.get("name"):
            return {"type": "function", "function": {"name": str(tool_choice["name"])}}
    return None


def _anthropic_to_openai_payload(body: dict[str, Any], target_model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    sys_txt = _anthropic_text_of(body.get("system"))
    if sys_txt.strip():
        messages.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if role == "assistant" and isinstance(content, list):
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text") or ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:10]}"),
                            "type": "function",
                            "function": {
                                "name": str(blk.get("name") or ""),
                                "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or ""}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        elif role == "user" and isinstance(content, list):
            text_parts = []
            tool_results: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    raw_c = blk.get("content")
                    if isinstance(raw_c, list):
                        c_str = _anthropic_text_of(raw_c)
                    elif isinstance(raw_c, str):
                        c_str = raw_c
                    elif raw_c is None:
                        c_str = ""
                    else:
                        c_str = json.dumps(raw_c, ensure_ascii=False)
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(blk.get("tool_use_id") or ""),
                            "content": c_str,
                        }
                    )
                elif btype == "text":
                    text_parts.append(str(blk.get("text") or ""))
            messages.extend(tool_results)
            if text_parts or not tool_results:
                messages.append({"role": "user", "content": "".join(text_parts)})
        else:
            messages.append({"role": role, "content": _anthropic_text_of(content)})

    raw_stream = body.get("stream")
    if raw_stream is not None and not isinstance(raw_stream, bool):
        raise ValueError("stream must be a boolean")

    oai: dict[str, Any] = {
        "model": target_model,
        "messages": messages or [{"role": "user", "content": ""}],
        "stream": bool(raw_stream) if raw_stream is not None else False,
    }
    if body.get("max_tokens") is not None:
        oai["max_tokens"] = _parse_anthropic_int(body["max_tokens"], "max_tokens", min_value=1)
    if body.get("temperature") is not None:
        oai["temperature"] = _parse_anthropic_float(
            body["temperature"], "temperature", min_value=0.0, max_value=2.0
        )
    if body.get("top_p") is not None:
        oai["top_p"] = _parse_anthropic_float(body["top_p"], "top_p", min_value=0.0, max_value=1.0)
    if "stop_sequences" in body and body["stop_sequences"] is not None:
        stop_seq = body["stop_sequences"]
        if not isinstance(stop_seq, list) or not all(isinstance(s, str) for s in stop_seq):
            raise ValueError("stop_sequences must be a list of strings")
        if stop_seq:
            oai["stop"] = list(stop_seq)
    if body.get("priority") is not None:
        oai["priority"] = body["priority"]

    raw_tools = body.get("tools")
    if raw_tools is not None and not isinstance(raw_tools, list):
        raise ValueError("tools must be a list of tool objects")
    oai_tools: list[dict[str, Any]] = []
    for t in raw_tools or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        oai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    if oai_tools:
        oai["tools"] = oai_tools
    tc = _translate_anthropic_tool_choice(body.get("tool_choice"))
    if tc is not None:
        oai["tool_choice"] = tc
    return oai


def _openai_to_anthropic_message(
    oai_resp: dict[str, Any], *, requested_model: str
) -> dict[str, Any]:
    choices = oai_resp.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": str(text)})
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                parsed = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}"),
                "name": str(fn.get("name") or ""),
                "input": parsed,
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    finish_raw = str(choice.get("finish_reason") or "stop")
    stop_reason = "tool_use" if tool_calls else _ANTHROPIC_STOP_REASON_MAP.get(finish_raw, "end_turn")
    usage = oai_resp.get("usage") or {}
    out: dict[str, Any] = {
        "id": f"msg_{uuid.uuid4().hex[:14]}",
        "type": "message",
        "role": "assistant",
        "model": str(requested_model or oai_resp.get("model") or "awrouter"),
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }
    if isinstance(oai_resp.get("aither_route"), dict):
        route_copy = dict(oai_resp["aither_route"])
        if requested_model:
            route_copy["requested"] = requested_model
        out["aither_route"] = route_copy
    return out


def _estimate_anthropic_tokens(body: dict[str, Any]) -> int:
    chars = 0
    image_tokens = 0
    if body.get("system"):
        chars += len(_anthropic_text_of(body.get("system")))
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        chars += 12
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for blk in c:
                if not isinstance(blk, dict):
                    chars += len(str(blk))
                    continue
                btype = blk.get("type")
                if btype == "text":
                    chars += len(str(blk.get("text") or ""))
                elif btype == "image":
                    image_tokens += 1024
                elif btype == "tool_use":
                    chars += len(str(blk.get("name") or "")) + len(json.dumps(blk.get("input") or {})) + 16
                elif btype == "tool_result":
                    raw_c = blk.get("content")
                    chars += len(_anthropic_text_of(raw_c) if isinstance(raw_c, list) else str(raw_c or "")) + 16
                else:
                    chars += len(json.dumps(blk, default=str))
    for t in body.get("tools") or []:
        if isinstance(t, dict):
            chars += len(json.dumps(t, default=str))
    return max(1, (chars + 3) // 4 + image_tokens)


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _anthropic_sse_from_openai_events(
    events: Iterator[dict[str, Any]],
    *,
    first_event: Optional[dict[str, Any]],
    requested_model: str,
    input_tokens: int,
    on_done: Callable[[], None],
) -> Iterator[str]:
    msg_id = f"msg_{uuid.uuid4().hex[:14]}"
    yield _format_sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )

    block_idx = 0
    text_open = False
    text_block_idx = -1
    tool_blocks: dict[int, dict[str, Any]] = {}
    stop_reason = "end_turn"
    out_tokens = 0

    def _handle_chunk(chunk: dict[str, Any]) -> Iterator[str]:
        nonlocal block_idx, text_open, text_block_idx, stop_reason, out_tokens
        if isinstance(chunk.get("error"), dict):
            err = chunk["error"]
            yield _format_sse(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": str(err.get("type") or "api_error"),
                        "message": str(err.get("message") or "upstream error"),
                    },
                },
            )
            return
        usage = chunk.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens"):
            out_tokens = int(usage["completion_tokens"])
        choices = chunk.get("choices") or []
        if not choices:
            return
        c0 = choices[0]
        delta = c0.get("delta") or {}
        if c0.get("finish_reason"):
            stop_reason = _ANTHROPIC_STOP_REASON_MAP.get(str(c0["finish_reason"]), "end_turn")
        txt = delta.get("content") or ""
        if txt:
            if not text_open:
                text_block_idx = block_idx
                block_idx += 1
                text_open = True
                yield _format_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_block_idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            yield _format_sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_block_idx,
                    "delta": {"type": "text_delta", "text": str(txt)},
                },
            )
        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            t_idx = int(tc.get("index", 0))
            if t_idx not in tool_blocks:
                if text_open:
                    yield _format_sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": text_block_idx},
                    )
                    text_open = False
                b_idx = block_idx
                block_idx += 1
                fn = tc.get("function") or {}
                tid = str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}")
                tname = str(fn.get("name") or "")
                tool_blocks[t_idx] = {"block_index": b_idx, "id": tid, "name": tname}
                yield _format_sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b_idx,
                        "content_block": {"type": "tool_use", "id": tid, "name": tname, "input": {}},
                    },
                )
            fn = tc.get("function") or {}
            arg_delta = fn.get("arguments") or ""
            if arg_delta:
                yield _format_sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": tool_blocks[t_idx]["block_index"],
                        "delta": {"type": "input_json_delta", "partial_json": str(arg_delta)},
                    },
                )

    try:
        if first_event is not None:
            yield from _handle_chunk(first_event)
            for ev in events:
                if isinstance(ev, dict):
                    yield from _handle_chunk(ev)
        if text_open:
            yield _format_sse(
                "content_block_stop",
                {"type": "content_block_stop", "index": text_block_idx},
            )
        for tb in tool_blocks.values():
            yield _format_sse(
                "content_block_stop",
                {"type": "content_block_stop", "index": tb["block_index"]},
            )
        if tool_blocks:
            stop_reason = "tool_use"
        yield _format_sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": out_tokens},
            },
        )
        yield _format_sse("message_stop", {"type": "message_stop"})
    finally:
        on_done()


def _build_standalone_fusion_router(resolver: Resolver) -> Any:
    from fastapi import APIRouter, Request  # type: ignore[import-not-found]
    from fastapi.responses import JSONResponse  # type: ignore[import-not-found]

    router = APIRouter(prefix="/v1/fusion", tags=["fusion-standalone"])
    policy_state: dict[str, Any] = {
        "preset": "sovereign",
        "allow_cloud_egress": False,
        "daily_cap_usd": 0.0,
        "tier0_architect_model": "quick-model",
        "tier0_fast_model": "quick-model",
        "tier1_builder_model": "big-model",
        "tier2_closer_model": "big-model",
    }
    usage_state: dict[str, Any] = {
        "requests_total": 0,
        "tokens_total": 0,
        "cost_usd": 0.0,
        "billing_mode": "self_hosted_free",
    }

    @router.get("/presets")
    def fusion_presets() -> dict[str, Any]:
        return {
            "presets": [dict(p) for p in _STANDALONE_PRESETS],
            "default": "sovereign",
            "benchmarks": {
                "copilot_fusion_usd_per_task": 4.13,
                "claude_opus_55_usd_per_task": 12.61,
            },
        }

    @router.get("/policy")
    def fusion_policy_get() -> dict[str, Any]:
        return {"policy": dict(policy_state), "standalone": True}

    @router.put("/policy")
    async def fusion_policy_put(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {exc}"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=422, content={"error": "Body must be a JSON object"})
        updates: dict[str, Any] = {}
        if "preset" in body and body["preset"] is not None:
            raw_preset = body["preset"]
            if not isinstance(raw_preset, str) or raw_preset.strip().lower() not in _STANDALONE_PRESET_IDS:
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": f"preset must be one of {sorted(_STANDALONE_PRESET_IDS)}"
                    },
                )
            updates["preset"] = raw_preset.strip().lower()
        if "allow_cloud_egress" in body and body["allow_cloud_egress"] is not None:
            if not isinstance(body["allow_cloud_egress"], bool):
                return JSONResponse(
                    status_code=422,
                    content={"error": "allow_cloud_egress must be a boolean"},
                )
            updates["allow_cloud_egress"] = body["allow_cloud_egress"]
        if "daily_cap_usd" in body and body["daily_cap_usd"] is not None:
            try:
                updates["daily_cap_usd"] = _parse_anthropic_float(
                    body["daily_cap_usd"], "daily_cap_usd", min_value=0.0
                )
            except ValueError as exc:
                return JSONResponse(status_code=422, content={"error": str(exc)})
        for str_field in (
            "tier0_architect_model",
            "tier0_fast_model",
            "tier1_builder_model",
            "tier2_closer_model",
        ):
            if str_field in body and body[str_field] is not None:
                if not isinstance(body[str_field], str) or not body[str_field].strip():
                    return JSONResponse(
                        status_code=422,
                        content={"error": f"{str_field} must be a non-empty string"},
                    )
                updates[str_field] = body[str_field]
        policy_state.update(updates)
        if policy_state.get("preset") == "sovereign" and "allow_cloud_egress" not in updates:
            policy_state["allow_cloud_egress"] = False
        return {"ok": True, "policy": dict(policy_state), "standalone": True}

    @router.get("/usage")
    def fusion_usage() -> dict[str, Any]:
        return dict(usage_state)

    @router.post("/run")
    async def fusion_run(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {exc}"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=422, content={"error": "Body must be a JSON object"})
        task = str(body.get("task") or body.get("prompt") or "").strip()
        if not task:
            return JSONResponse(status_code=422, content={"error": "task is required"})
        requested_model = str(body.get("model") or policy_state.get("tier0_fast_model") or "quick-model")
        try:
            resolution = resolver.resolve(requested_model, prompt_chars=len(task))
            route = resolution.route
        except RefusalError:
            aliases = [a for b in resolver.registry._by_id.values() for a in b.aliases]
            if not aliases:
                return JSONResponse(status_code=503, content={"ok": False, "error": "no healthy backends"})
            resolution = resolver.resolve(aliases[0], prompt_chars=len(task))
            route = resolution.route
        usage_state["requests_total"] += 1
        return {
            "ok": True,
            "standalone": True,
            "preset": policy_state.get("preset", "sovereign"),
            "backend": resolution.backend.id,
            "model": resolution.model_id,
            "aither_route": route,
        }

    fusion_policy_put.__annotations__["request"] = Request
    fusion_run.__annotations__["request"] = Request
    return router


def build_app(
    resolver: Resolver,
    *,
    max_priority: str = "agent",
    forward: bool = False,
    timeout: float = 60.0,
    stream_fn: Optional[Callable[..., Iterator[dict[str, Any]]]] = None,
    mount_fusion: bool = True,
) -> Any:
    """Build the unified FastAPI application for ``awrouter serve``."""
    from fastapi import FastAPI, Request  # type: ignore[import-not-found]
    from fastapi.responses import JSONResponse, StreamingResponse  # type: ignore[import-not-found]
    from starlette.concurrency import run_in_threadpool  # type: ignore[import-not-found]

    registry = resolver.registry
    load = LoadTracker()
    active_stream_fn = stream_fn or stream_completion
    app = FastAPI(title="awrouter", version=__version__)

    def refused(status: int, message: str, kind: str, route: dict[str, Any]) -> Any:
        return JSONResponse(
            status_code=status,
            content={"error": {"message": message, "type": kind}, "aither_route": route},
        )

    def anthropic_error(status: int, message: str, kind: str = "invalid_request_error") -> Any:
        return JSONResponse(
            status_code=status,
            content={"type": "error", "error": {"type": kind, "message": message}},
        )

    def release(resolution: Any) -> None:
        if resolution.reservation is not None:
            load.release(resolution.reservation)

    @app.get("/health")
    def health() -> dict[str, Any]:
        backends = list(registry._by_id.values())
        healthy_count = sum(1 for b in backends if registry.last_alive(b))
        return {
            "ok": True,
            "service": "awrouter",
            "version": __version__,
            "backends": len(backends),
            "healthy_backends": healthy_count,
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        data: list[dict[str, Any]] = []
        seen: set[str] = set()
        for backend in registry._by_id.values():
            available = bool(registry.last_alive(backend))
            for alias in backend.aliases or [backend.id]:
                if alias in seen:
                    continue
                seen.add(alias)
                data.append(
                    {
                        "id": alias,
                        "object": "model",
                        "owned_by": getattr(backend, "provider", "") or backend.id,
                        "max_model_len": backend.context_window,
                        "aither": {
                            "available": available,
                            "backend": backend.id,
                        },
                    }
                )
        return {"object": "list", "data": data}

    @app.get("/llm/backends/snapshot")
    def backends_snapshot() -> dict[str, Any]:
        backends_map: dict[str, dict[str, Any]] = {}
        healthy_names: list[str] = []
        for backend in registry._by_id.values():
            is_healthy = bool(registry.last_alive(backend))
            if is_healthy:
                healthy_names.append(backend.id)
            backends_map[backend.id] = {
                "healthy": is_healthy,
                "models": list(backend.aliases),
                "latency_ms": float(backend.latency_p50_ms),
                "last_check_age_s": 0.0,
                "check_interval_s": float(registry.health_ttl_s),
            }
        return {
            "backends": backends_map,
            "healthy": healthy_names,
            "healthy_count": len(healthy_names),
            "total": len(backends_map),
        }

    async def chat(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            return refused(400, f"Invalid JSON body: {exc}", "invalid_request", route_marker("", ""))
        if not isinstance(body, dict):
            return refused(
                400, "Request body must be a JSON object", "invalid_request", route_marker("", "")
            )
        model_id = str(body.get("model", ""))
        raw_messages = body.get("messages")
        if (
            not isinstance(raw_messages, list)
            or not raw_messages
            or not all(isinstance(m, dict) for m in raw_messages)
        ):
            return refused(
                400,
                "messages must be a non-empty list of message objects",
                "invalid_request",
                route_marker(model_id, ""),
            )
        try:
            priority = effective_priority(body.get("priority"), max_priority)
        except ValueError as exc:
            return refused(400, str(exc), "invalid_request", route_marker(model_id, ""))
        try:
            resolution = resolver.resolve(
                model_id, prompt_chars=len(json.dumps(body)), priority=priority, load=load
            )
        except RefusalError as exc:
            return refused(503, str(exc), "refusal", exc.route)
        route = resolution.route

        if not forward:
            release(resolution)
            return {
                "id": "chatcmpl-resolved",
                "object": "chat.completion",
                "model": resolution.model_id,
                "backend": resolution.backend.id,
                "aither_route": route,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}}],
            }

        payload = {k: v for k, v in body.items() if k != "priority"}
        payload["stream"] = True
        events = active_stream_fn(resolution.backend, payload, route=route, timeout=timeout)
        streaming = bool(body.get("stream"))
        try:
            if streaming:
                first = await run_in_threadpool(next, events, None)
            else:
                collected = await run_in_threadpool(list, events)
        except Exception as exc:
            release(resolution)
            return refused(502, f"upstream {resolution.backend.id}: {exc}", "upstream", route)
        if not streaming:
            release(resolution)
            return completion_from_events(collected, resolution.model_id, route)

        def relay() -> Any:
            try:
                if first is not None:
                    yield f"data: {json.dumps(first)}\n\n"
                    for event in events:
                        yield f"data: {json.dumps(event)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                release(resolution)

        return StreamingResponse(relay(), media_type="text/event-stream")

    async def messages(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            return anthropic_error(400, f"Invalid JSON body: {exc}")
        if not isinstance(body, dict):
            return anthropic_error(400, "Request body must be a JSON object")
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            return anthropic_error(400, "messages must be a non-empty list")

        requested_model = str(body.get("model") or "").strip()
        target_model = requested_model
        if (
            not requested_model
            or (
                "claude" in requested_model.lower()
                and not registry.serving(requested_model)
                and not registry.standins_for(requested_model)
            )
        ):
            for backend in registry._by_id.values():
                if registry.last_alive(backend) and backend.aliases:
                    target_model = backend.aliases[0]
                    break

        try:
            oai_payload = _anthropic_to_openai_payload(body, target_model=target_model)
        except (ValueError, TypeError) as exc:
            return anthropic_error(400, str(exc))
        try:
            priority = effective_priority(oai_payload.get("priority"), max_priority)
        except ValueError as exc:
            return anthropic_error(400, str(exc))
        try:
            resolution = resolver.resolve(
                target_model,
                prompt_chars=len(json.dumps(oai_payload)),
                priority=priority,
                load=load,
            )
        except RefusalError as exc:
            return anthropic_error(503, str(exc), kind="overloaded_error")

        route = dict(resolution.route)
        if requested_model:
            route["requested"] = requested_model
            route["cross_model"] = bool(route.get("served_by") and route["served_by"] != requested_model)

        est_in = _estimate_anthropic_tokens(body)
        streaming = bool(body.get("stream"))

        if not forward:
            release(resolution)
            if not streaming:
                return {
                    "id": f"msg_{uuid.uuid4().hex[:14]}",
                    "type": "message",
                    "role": "assistant",
                    "model": requested_model or resolution.model_id,
                    "content": [{"type": "text", "text": ""}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": est_in, "output_tokens": 0},
                    "aither_route": route,
                }
            return StreamingResponse(
                _anthropic_sse_from_openai_events(
                    iter(()),
                    first_event=None,
                    requested_model=requested_model or resolution.model_id,
                    input_tokens=est_in,
                    on_done=lambda: None,
                ),
                media_type="text/event-stream",
            )

        fwd_payload = {k: v for k, v in oai_payload.items() if k != "priority"}
        fwd_payload["stream"] = True
        events = active_stream_fn(resolution.backend, fwd_payload, route=route, timeout=timeout)
        try:
            if streaming:
                first = await run_in_threadpool(next, events, None)
            else:
                collected = await run_in_threadpool(list, events)
        except Exception as exc:
            release(resolution)
            return anthropic_error(
                502, f"upstream {resolution.backend.id}: {exc}", kind="api_error"
            )

        if not streaming:
            release(resolution)
            oai_doc = completion_from_events(collected, resolution.model_id, route)
            return _openai_to_anthropic_message(
                oai_doc, requested_model=requested_model or resolution.model_id
            )

        if isinstance(first, dict) and isinstance(first.get("error"), dict):
            release(resolution)
            err = first["error"]
            return anthropic_error(
                502,
                str(err.get("message") or "upstream error"),
                kind=str(err.get("type") or "api_error"),
            )

        return StreamingResponse(
            _anthropic_sse_from_openai_events(
                events,
                first_event=first,
                requested_model=requested_model or resolution.model_id,
                input_tokens=est_in,
                on_done=lambda: release(resolution),
            ),
            media_type="text/event-stream",
        )

    async def count_tokens(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            return anthropic_error(400, f"Invalid JSON body: {exc}")
        if not isinstance(body, dict):
            return anthropic_error(400, "Request body must be a JSON object")
        if body.get("messages") is not None and not isinstance(body.get("messages"), list):
            return anthropic_error(400, "messages must be a list")
        if body.get("tools") is not None and not isinstance(body.get("tools"), list):
            return anthropic_error(400, "tools must be a list")
        return {"input_tokens": _estimate_anthropic_tokens(body)}

    # PEP 563 makes `Request` a string under `from __future__ import annotations`.
    chat.__annotations__["request"] = Request
    messages.__annotations__["request"] = Request
    count_tokens.__annotations__["request"] = Request

    app.post("/v1/chat/completions")(chat)
    app.post("/v1/messages")(messages)
    app.post("/v1/messages/count_tokens")(count_tokens)

    if mount_fusion:
        mounted = False
        try:
            from lib.fusion_service import build_fusion_router  # type: ignore[import-not-found]

            app.include_router(build_fusion_router())
            mounted = True
        except Exception:  # noqa: BLE001
            mounted = False
        if not mounted:
            app.include_router(_build_standalone_fusion_router(resolver))

    return app

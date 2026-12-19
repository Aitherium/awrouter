"""MicroScheduler adapter -- the platform's one mandated LLM front door.

`from_snapshot` turns a MicroScheduler `GET /llm/backends/snapshot` response
into a list of `Backend` objects, WITHOUT ever inventing a per-backend URL:
the snapshot carries none (measured live, 2026-09-19: 16 backends, shape
`{"backends": {name: {healthy, models, latency_ms, last_check_age_s,
check_interval_s}}}` -- no `url` field of any kind), and MicroScheduler is
the platform's single mandated LLM front door ("All LLM calls route through
MicroScheduler. Never bypass it." -- root CLAUDE.md).

So every `Backend` this returns gets the SAME `base_url` -- the resolved
MicroScheduler/standby endpoint -- and the snapshot's `name` key (e.g.
`vllm_gemma4_12b`, `deepseek_api`) becomes `Backend.id`/an alias for MODEL
ROUTING ONLY. It is never substituted into `base_url` and never used to
construct a direct backend host:port.

Scheme negotiation (`resolve_microscheduler_url` / `fetch_snapshot`):
Containerized `AitherMicroScheduler.py` serves TLS (`https://127.0.0.1:8150`),
while standby `lib.fusion_service:build_fusion_standby_app` and `awrouter serve`
serve plain HTTP (`http://127.0.0.1:8150`). `resolve_microscheduler_url()` probes
the preferred URL first and transparently falls back across `https://` <->
`http://` on TLS/protocol mismatch (`SSLError`, `WRONG_VERSION_NUMBER`,
`packet length too long`, `BadStatusLine`, `RemoteDisconnected`) without
ever bypassing verification on remote non-loopback TLS hosts.
"""

from __future__ import annotations

import errno
import http.client
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator, Optional

from ..registry import Backend

#: Default MicroScheduler front-door endpoint. Callers encountering a plain-HTTP
#: standby router on :8150 should resolve via `resolve_microscheduler_url()`.
DEFAULT_MICROSCHEDULER_BASE_URL = "https://127.0.0.1:8150"

#: The snapshot has no context-window field for any backend. Declaring 0
#: would refuse every request through this resolver's own local
#: `fit_context` check; declaring a plausible-looking number (8192, say)
#: would fabricate precision this adapter does not have. This sentinel says
#: "unknown at this routing layer" honestly -- MicroScheduler enforces the
#: real per-model window server-side, on the request it actually serves.
UNKNOWN_CONTEXT_WINDOW = 2_000_000_000

#: Same reasoning for cost: the snapshot reports no price. An explicit 0.0
#: is "unknown", never a fabricated estimate -- a cost-weighted policy over
#: an all-zero-cost registry degrades to latency-only ranking, which is
#: honest given what is actually known.
UNKNOWN_COST_PER_1K = 0.0

_TLS_MISMATCH_MARKERS = (
    "wrong_version_number",
    "wrong version number",
    "packet length too long",
    "http_request",
    "http request",
    "eof occurred in violation of protocol",
    "unexpected_eof_while_reading",
    "record layer failure",
    "sslv3_alert",
    "tlsv1_alert",
    "bad status line",
    "remote end closed connection",
)

_CERT_VERIFY_MARKERS = (
    "certificate verify failed",
    "certificate_verify_failed",
    "hostname mismatch",
    "self-signed certificate",
    "self signed certificate",
)


def _iter_exc_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        yield cur
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        for attr in ("__cause__", "__context__"):
            nxt = getattr(cur, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)


def _is_cert_verification_error(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        if any(marker in str(cur).lower() for marker in _CERT_VERIFY_MARKERS):
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, str) and any(m in reason.lower() for m in _CERT_VERIFY_MARKERS):
            return True
    return False


def _is_connection_reset_error(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, (ConnectionResetError, BrokenPipeError, EOFError)):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in (
            errno.ECONNRESET,
            errno.EPIPE,
        ):
            return True
        if type(cur).__name__ in (
            "ReadError",
            "RemoteProtocolError",
            "BrokenResourceError",
            "EndOfStream",
        ):
            return True
        msg = str(cur).lower()
        if (
            "connection reset by peer" in msg
            or "errno 104" in msg
            or "brokenresourceerror" in msg
            or "endofstream" in msg
        ):
            return True
    return False


def _is_timeout_error(exc: BaseException) -> bool:
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, TimeoutError):
            return True
        if type(cur).__name__ in (
            "TimeoutException",
            "ReadTimeout",
            "ConnectTimeout",
            "WriteTimeout",
            "PoolTimeout",
        ):
            return True
        if "timed out" in str(cur).lower():
            return True
    return False


def _build_ssl_context(ca_file: Optional[str] = None) -> ssl.SSLContext:
    """Build an SSLContext honouring Aither internal-CA env vars when present."""
    for cand in (
        ca_file,
        os.environ.get("AITHER_CA_CERT"),
        os.environ.get("SSL_CERT_FILE"),
        os.environ.get("REQUESTS_CA_BUNDLE"),
    ):
        path = (cand or "").strip()
        if path and os.path.isfile(path):
            return ssl.create_default_context(cafile=path)
    return ssl.create_default_context()


def is_tls_scheme_mismatch(exc: BaseException) -> bool:
    """Return True when ``exc`` looks like HTTP spoken to HTTPS or HTTPS to HTTP.

    Certificate verification failures (``ssl.SSLCertVerificationError`` and
    related messages) are explicitly excluded so untrusted TLS servers never
    downgrade to plaintext ``http://``.
    """
    if _is_cert_verification_error(exc):
        return False
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, (ssl.SSLError, http.client.BadStatusLine, http.client.RemoteDisconnected)):
            return True
        msg = str(cur).lower()
        if any(marker in msg for marker in _TLS_MISMATCH_MARKERS):
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, str) and any(m in reason.lower() for m in _TLS_MISMATCH_MARKERS):
            return True
    return False


def should_retry_alternate_scheme(url: str, exc: BaseException) -> bool:
    """Return True when ``exc`` warrants flipping ``url``'s scheme safely.

    * Always returns False on TLS certificate verification failures.
    * Retries either direction on explicit TLS/HTTP framing mismatches.
    * Only treats ``ConnectionResetError`` (e.g. plaintext ``http://`` hitting
      an OpenSSL TLS listener) and ``:8150`` ``TimeoutError`` as scheme-retry
      triggers when upgrading ``http://`` -> ``https://``, never when
      downgrading ``https://`` -> ``http://``.
    """
    if _is_cert_verification_error(exc):
        return False
    if is_tls_scheme_mismatch(exc):
        return True
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme.lower() == "http":
        if _is_connection_reset_error(exc):
            return True
        if (parsed.port == 8150 or ":8150" in url) and _is_timeout_error(exc):
            return True
    return False


def alternate_scheme_url(url: str) -> Optional[str]:
    """Flip ``https://`` <-> ``http://`` on a router URL, or return None."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return None
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme == "https":
        return urllib.parse.urlunparse(parsed._replace(scheme="http")).rstrip("/")
    if parsed.scheme == "http":
        return urllib.parse.urlunparse(parsed._replace(scheme="https")).rstrip("/")
    return None


def normalize_router_base_url(url: str) -> str:
    """Normalize a router base URL by stripping trailing slashes and a bare ``/v1`` suffix."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.path.rstrip("/").lower() == "/v1":
        cleaned = urllib.parse.urlunparse(parsed._replace(path="")).rstrip("/")
    return cleaned


def _configured_base_url(base_url: Optional[str] = None) -> str:
    if base_url and base_url.strip():
        return normalize_router_base_url(base_url)
    for env_key in ("AWROUTER_URL", "AITHER_ROUTER_URL", "AITHER_MICROSCHEDULER_URL"):
        val = normalize_router_base_url(os.environ.get(env_key) or "")
        if val:
            return val
    return DEFAULT_MICROSCHEDULER_BASE_URL


def _probe_http_endpoint(
    base_url: str,
    *,
    path: str = "/health",
    timeout: float = 1.5,
    headers: Optional[dict[str, str]] = None,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> tuple[bool, Optional[BaseException]]:
    target = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(
        target,
        headers={"Accept": "application/json", **(headers or {})},
        method="GET",
    )
    ctx = ssl_context or _build_ssl_context()
    try:
        kwargs: dict[str, Any] = {"timeout": timeout}
        if target.startswith("https://"):
            kwargs["context"] = ctx
        with urllib.request.urlopen(req, **kwargs) as resp:  # noqa: S310
            return (200 <= int(resp.status) < 500), None
    except urllib.error.HTTPError:
        # An HTTP status response proves the TCP + TLS/HTTP framing matched.
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, exc


def resolve_microscheduler_url(
    base_url: Optional[str] = None,
    *,
    timeout: float = 1.5,
    headers: Optional[dict[str, str]] = None,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> str:
    """Resolve the active scheme (``https://`` or ``http://``) for MicroScheduler/standby.

    Tries the configured/default URL first; if TLS/protocol framing mismatches
    (or an ``http://`` probe to ``:8150`` times out/drops against TLS), retries the
    alternate scheme and returns it when reachable.
    """
    primary = _configured_base_url(base_url)
    ok, exc = _probe_http_endpoint(
        primary, path="/health", timeout=timeout, headers=headers, ssl_context=ssl_context
    )
    if ok:
        return primary

    alt = alternate_scheme_url(primary)
    should_try_alt = bool(alt and exc is not None and should_retry_alternate_scheme(primary, exc))
    if should_try_alt and alt is not None:
        alt_ok, _alt_exc = _probe_http_endpoint(
            alt, path="/health", timeout=timeout, headers=headers, ssl_context=ssl_context
        )
        if alt_ok:
            return alt
    return primary


def _http_get_json(
    url: str,
    *,
    timeout: float = 2.0,
    headers: Optional[dict[str, str]] = None,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", **(headers or {})},
        method="GET",
    )
    kwargs: dict[str, Any] = {"timeout": timeout}
    if url.startswith("https://"):
        kwargs["context"] = ssl_context or _build_ssl_context()
    with urllib.request.urlopen(req, **kwargs) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
        return body if isinstance(body, dict) else {}


def fetch_snapshot(
    base_url: Optional[str] = None,
    *,
    timeout: float = 2.0,
    headers: Optional[dict[str, str]] = None,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> tuple[str, dict[str, Any]]:
    """Negotiate active scheme and fetch ``GET /llm/backends/snapshot``."""
    resolved = resolve_microscheduler_url(
        base_url, timeout=timeout, headers=headers, ssl_context=ssl_context
    )
    snap_url = f"{resolved}/llm/backends/snapshot"
    try:
        return resolved, _http_get_json(
            snap_url, timeout=timeout, headers=headers, ssl_context=ssl_context
        )
    except Exception as exc:
        alt = alternate_scheme_url(resolved)
        if alt is not None and should_retry_alternate_scheme(snap_url, exc):
            return alt, _http_get_json(
                f"{alt}/llm/backends/snapshot",
                timeout=timeout,
                headers=headers,
                ssl_context=ssl_context,
            )
        raise


def probe_router_8150(
    base_url: Optional[str] = None,
    *,
    timeout: float = 0.8,
    headers: Optional[dict[str, str]] = None,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> dict[str, Any]:
    """Return a structured status dict for the local :8150 router/standby plane."""
    primary = _configured_base_url(base_url)
    for candidate in [primary, *( [alternate_scheme_url(primary)] if alternate_scheme_url(primary) else [] )]:
        if not candidate:
            continue
        try:
            body = _http_get_json(
                f"{candidate}/health", timeout=timeout, headers=headers, ssl_context=ssl_context
            )
            return {
                "ok": bool(body.get("ok", True)),
                "url": candidate,
                "scheme": urllib.parse.urlparse(candidate).scheme,
                **body,
            }
        except urllib.error.HTTPError as exc:
            return {
                "ok": exc.code < 500,
                "url": candidate,
                "scheme": urllib.parse.urlparse(candidate).scheme,
                "status_code": exc.code,
            }
        except Exception as exc:  # noqa: BLE001
            if candidate == primary and should_retry_alternate_scheme(candidate, exc):
                continue
            return {
                "ok": False,
                "url": candidate,
                "scheme": urllib.parse.urlparse(candidate).scheme,
                "error": str(exc),
            }
    return {"ok": False, "url": primary}


def from_snapshot(
    snapshot: dict[str, Any],
    *,
    microscheduler_base_url: str = DEFAULT_MICROSCHEDULER_BASE_URL,
) -> list[Backend]:
    """Build `Backend` objects from a parsed `/llm/backends/snapshot` body.

    A snapshot with no `"backends"` key, or a non-dict value there, yields an
    empty list rather than guessing. A per-backend entry that is not a dict
    is skipped, not fabricated into one.

    `health_check` on each `Backend` is a closure over the snapshot's OWN
    `healthy` flag at adapt time -- not a live probe. That is deliberate:
    this is a point-in-time snapshot, and re-checking here would silently
    diverge from what the caller actually read. `Resolver.resolve`'s
    failover then only ever selects a backend the snapshot itself reported
    healthy.
    """
    normalized_base = normalize_router_base_url(microscheduler_base_url) or DEFAULT_MICROSCHEDULER_BASE_URL
    backends: list[Backend] = []
    raw = snapshot.get("backends") if isinstance(snapshot, dict) else None
    if not isinstance(raw, dict):
        return backends

    for name, info in raw.items():
        if not isinstance(name, str) or not isinstance(info, dict):
            continue

        models = info.get("models")
        if not isinstance(models, list):
            models = []
        aliases = sorted({name, *(m for m in models if isinstance(m, str))})

        healthy = bool(info.get("healthy", False))

        latency_ms = info.get("latency_ms")
        latency_p50_ms = int(latency_ms) if isinstance(latency_ms, (int, float)) else 0

        backends.append(
            Backend(
                id=name,
                base_url=normalized_base,
                aliases=aliases,
                #: Every snapshot backend answers /v1/chat/completions --
                #: that is the one thing this endpoint is known to serve.
                #: Anything more specific (tools, thinking) is not reported
                #: by the snapshot and is not claimed here.
                capabilities={"chat"},
                context_window=UNKNOWN_CONTEXT_WINDOW,
                cost_per_1k_input=UNKNOWN_COST_PER_1K,
                cost_per_1k_output=UNKNOWN_COST_PER_1K,
                latency_p50_ms=latency_p50_ms,
                health_check=(lambda _h=healthy: _h),
            )
        )
    return backends


def unwrap_microscheduler_stream(events: Iterator[dict[str, Any]]) -> dict[str, Any]:
    """Fold MicroScheduler's OWN native SSE event stream into the same
    `{"content": str, "tool_calls": [...]}` shape `wire.unwrap_tool_calls`
    returns, so a caller can treat either source identically.

    Reads `type == "token"` events' `"t"` field as incremental deltas, and a
    `type == "complete"` event's `"full_content"` (falling back to
    `"content"`) as the authoritative final text -- MicroScheduler sends the
    whole answer there, so it is preferred over the token concatenation
    when both are present. `tool_calls` comes from the same `complete`
    event. A stream that ends with no `complete` event (cut off mid-flight)
    still returns whatever text the `token` events carried, never raises.
    """
    content_parts: list[str] = []
    final_content: Optional[str] = None
    tool_calls: list[Any] = []

    for event in events:
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if etype == "token":
            text = event.get("t")
            if text:
                content_parts.append(str(text))
        elif etype == "complete":
            final_content = event.get("full_content")
            if final_content is None:
                final_content = event.get("content")
            calls = event.get("tool_calls")
            if isinstance(calls, list):
                tool_calls = calls

    content = final_content if final_content is not None else "".join(content_parts)
    return {"content": content, "tool_calls": tool_calls}

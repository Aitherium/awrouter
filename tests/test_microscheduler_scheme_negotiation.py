"""Tests for MicroScheduler :8150 HTTP<->HTTPS scheme negotiation in awrouter."""

from __future__ import annotations

import http.client
import json
import shutil
import ssl
import subprocess
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from awrouter.adapters.microscheduler import (
    DEFAULT_MICROSCHEDULER_BASE_URL,
    alternate_scheme_url,
    fetch_snapshot,
    from_snapshot,
    is_tls_scheme_mismatch,
    probe_router_8150,
    resolve_microscheduler_url,
    should_retry_alternate_scheme,
)
from awrouter.registry import Registry
from awrouter.resolver import ResolutionPolicy, Resolver


def test_default_microscheduler_url_preserved() -> None:
    assert DEFAULT_MICROSCHEDULER_BASE_URL == "https://127.0.0.1:8150"


def test_is_tls_scheme_mismatch_classification() -> None:
    assert is_tls_scheme_mismatch(ssl.SSLError("[SSL: WRONG_VERSION_NUMBER] wrong version number"))
    assert is_tls_scheme_mismatch(
        urllib.error.URLError(ssl.SSLError("[SSL: HTTP_REQUEST] http request"))
    )
    assert is_tls_scheme_mismatch(RuntimeError("SSL: packet length too long"))
    assert is_tls_scheme_mismatch(http.client.BadStatusLine("bad"))
    assert is_tls_scheme_mismatch(http.client.RemoteDisconnected("closed"))
    assert not is_tls_scheme_mismatch(ConnectionRefusedError("Connection refused"))


def test_alternate_scheme_url() -> None:
    assert alternate_scheme_url("https://127.0.0.1:8150") == "http://127.0.0.1:8150"
    assert alternate_scheme_url("http://127.0.0.1:8150/") == "https://127.0.0.1:8150"
    assert alternate_scheme_url("ftp://example.com") is None


def test_resolve_and_fetch_snapshot_falls_back_https_to_http_against_live_server() -> None:
    snapshot_doc = {
        "backends": {
            "standby_awzeal": {
                "healthy": True,
                "models": ["aitherzeal-35b", "aither-small"],
                "latency_ms": 4.2,
                "last_check_age_s": 0.0,
                "check_interval_s": 5.0,
            }
        },
        "healthy": ["standby_awzeal"],
        "healthy_count": 1,
        "total": 1,
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps({"ok": True, "service": "aither-fusion-standby"}).encode()
            elif self.path == "/llm/backends/snapshot":
                payload = json.dumps(snapshot_doc).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Pointing https:// at a plain-HTTP listener produces a real TLS mismatch
        # (WRONG_VERSION_NUMBER / EOF), and resolve/fetch_snapshot must negotiate http://.
        resolved, snap = fetch_snapshot(f"https://127.0.0.1:{port}", timeout=2.0)
        assert resolved == f"http://127.0.0.1:{port}"
        assert snap["healthy_count"] == 1
        backends = from_snapshot(snap, microscheduler_base_url=resolved)
        assert len(backends) == 1
        assert backends[0].base_url == f"http://127.0.0.1:{port}"
        res = Resolver(Registry(backends), ResolutionPolicy()).resolve("aither-small")
        assert res.backend.base_url == f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_resolve_falls_back_http_to_https_on_bad_status_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _fake_probe(
        base_url: str,
        *,
        path: str = "/health",
        timeout: float = 1.5,
        headers: dict[str, str] | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> tuple[bool, BaseException | None]:
        _ = (path, timeout, headers, ssl_context)
        calls.append(base_url)
        if base_url.startswith("http://"):
            return False, http.client.BadStatusLine("TLS binary record")
        return True, None

    monkeypatch.setattr("awrouter.adapters.microscheduler._probe_http_endpoint", _fake_probe)
    resolved = resolve_microscheduler_url("http://127.0.0.1:8150")
    assert resolved == "https://127.0.0.1:8150"
    assert calls == ["http://127.0.0.1:8150", "https://127.0.0.1:8150"]


def test_cert_verification_error_not_misclassified_and_directional_retry() -> None:
    cert_err = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    wrapped_cert_err = urllib.error.URLError(cert_err)
    assert is_tls_scheme_mismatch(cert_err) is False
    assert is_tls_scheme_mismatch(wrapped_cert_err) is False
    assert should_retry_alternate_scheme("https://127.0.0.1:8150", wrapped_cert_err) is False
    assert should_retry_alternate_scheme("http://127.0.0.1:8150", wrapped_cert_err) is False

    # ConnectionResetError(104) upgrades http:// -> https://, NEVER downgrades https:// -> http://
    reset_err = ConnectionResetError(104, "Connection reset by peer")
    assert is_tls_scheme_mismatch(reset_err) is False
    assert should_retry_alternate_scheme("http://127.0.0.1:9443", reset_err) is True
    assert should_retry_alternate_scheme("https://127.0.0.1:9443", reset_err) is False

    # TimeoutError retries ONLY on :8150 http:// -> https://, never https:// -> http://
    to_err = TimeoutError("timed out")
    assert should_retry_alternate_scheme("http://127.0.0.1:8150", to_err) is True
    assert should_retry_alternate_scheme("https://127.0.0.1:8150", to_err) is False
    assert should_retry_alternate_scheme("http://127.0.0.1:9000", to_err) is False


def _make_loopback_tls_cert(tmp_path: Path) -> tuple[Path, Path]:
    if not shutil.which("openssl"):
        pytest.skip("openssl CLI not available")
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def test_real_openssl_tls_server_http_to_https_and_cert_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert, key = _make_loopback_tls_cert(tmp_path)
    snapshot_doc = {
        "backends": {
            "tls_awzeal": {
                "healthy": True,
                "models": ["aitherzeal-35b"],
                "latency_ms": 2.0,
                "last_check_age_s": 0.0,
                "check_interval_s": 5.0,
            }
        },
        "healthy": ["tls_awzeal"],
        "healthy_count": 1,
        "total": 1,
    }

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps({"ok": True, "service": "tls-router"}).encode()
            elif self.path == "/llm/backends/snapshot":
                payload = json.dumps(snapshot_doc).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), _H)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))
    srv.socket = srv_ctx.wrap_socket(srv.socket, server_side=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ca_ctx = ssl.create_default_context(cafile=str(cert))

        # Plain http:// hitting a real OpenSSL TLS listener gets ConnectionResetError(104)
        # and must upgrade cleanly to https:// across resolve, fetch_snapshot, and probe_router_8150.
        resolved = resolve_microscheduler_url(f"http://127.0.0.1:{port}", timeout=2.0, ssl_context=ca_ctx)
        assert resolved == f"https://127.0.0.1:{port}"

        snap_url, snap = fetch_snapshot(f"http://127.0.0.1:{port}", timeout=2.0, ssl_context=ca_ctx)
        assert snap_url == f"https://127.0.0.1:{port}"
        assert snap["healthy"] == ["tls_awzeal"]

        probe = probe_router_8150(f"http://127.0.0.1:{port}", timeout=2.0, ssl_context=ca_ctx)
        assert probe["ok"] is True
        assert probe["scheme"] == "https"
        assert probe["url"] == f"https://127.0.0.1:{port}"

        # Without the trusting CA, https:// fails with SSLCertVerificationError and must NOT
        # be misclassified as a scheme mismatch or downgraded to http://.
        for env_key in ("AITHER_CA_CERT", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            monkeypatch.delenv(env_key, raising=False)
        with pytest.raises(urllib.error.URLError) as exc_info:
            fetch_snapshot(f"https://127.0.0.1:{port}", timeout=2.0)
        assert is_tls_scheme_mismatch(exc_info.value) is False
        assert should_retry_alternate_scheme(f"https://127.0.0.1:{port}", exc_info.value) is False
    finally:
        srv.shutdown()
        srv.server_close()

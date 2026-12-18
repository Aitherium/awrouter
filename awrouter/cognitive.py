"""Stdlib-only cognitive stack & MicroSec probe for awrouter.

Lets ``awrouter`` surface availability of the 7 cognitive bricks (``awpredict``,
``awm``, ``awgraph``, ``awrepl``, ``awrecurse``, ``awgit``, ``awrise`` /
``awroutine``), ``microsec``, ``awneuron``, ``awmodel``, ``awharness``, and
``awengine`` without importing any heavy dependency or monorepo module.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger("awrouter.cognitive")

COGNITIVE_BRICK_IDS: tuple[str, ...] = (
    "awpredict",
    "awm",
    "awgraph",
    "awrepl",
    "awrecurse",
    "awgit",
    "awrise",
    "microsec",
    "awneuron",
    "awmodel",
    "awharness",
    "awengine",
)

_BRICK_MAP: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("awpredict", "awpredict", ("awpredict",)),
    ("awm", "awm", ("awm",)),
    ("awgraph", "awgraph", ("awgraph",)),
    ("awrepl", "awrepl", ("awrepl",)),
    ("awrecurse", "awrecurse", ("awrecurse",)),
    ("awgit", "awgit", ("awgit",)),
    ("awrise", "awrise", ("awrise",)),
    ("microsec", "awpatch", ("awzeal-microsec", "awnix-microsec-verify", "awpatch")),
    ("awneuron", "awneuron", ("awneuron",)),
    ("awmodel", "awmodel", ("awmodel",)),
    ("awharness", "awharness", ("awharness",)),
    ("awengine", "awengine", ("awengine",)),
)


def _version_of(mod: str, dist: str) -> str:
    for cand in (dist, mod):
        try:
            return importlib.metadata.version(cand)
        except importlib.metadata.PackageNotFoundError:
            continue
    return ""


def _probe_fast_worldmodel(timeout_s: float = 0.6) -> dict[str, Any]:
    url = (os.environ.get("AITHER_WM_FAST_URL") or "").strip().rstrip("/")
    if not url:
        cfg = Path.home() / ".aither" / "world-model.json"
        if cfg.is_file():
            try:
                parsed = json.loads(cfg.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and parsed.get("fast_url"):
                    url = str(parsed["fast_url"]).strip().rstrip("/")
            except (OSError, ValueError) as exc:
                logger.debug("world-model config read skipped: %s", exc)
    if not url:
        url = "http://127.0.0.1:8129"
    try:
        req = urllib.request.Request(f"{url}/health", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return {"ok": resp.status == 200 and bool(body.get("ok", True)), "url": url, **body}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        logger.debug("World-model fast plane probe skipped (%s): %s", url, exc)
        return {"ok": False, "url": url}


def probe_cognitive_stack(*, probe_planes: bool = True) -> dict[str, Any]:
    """Inspect all 12 cognitive & MicroSec bricks plus live world-model fast plane."""
    bricks: dict[str, dict[str, Any]] = {}
    ready = 0
    for bid, mod, clis in _BRICK_MAP:
        mod_ok = importlib.util.find_spec(mod) is not None
        cli_path = ""
        for exe in clis:
            found = shutil.which(exe)
            if found:
                cli_path = found
                break
        is_ready = bool(mod_ok or cli_path)
        if is_ready:
            ready += 1
        bricks[bid] = {
            "ready": is_ready,
            "importable": mod_ok,
            "version": _version_of(mod, bid) if mod_ok else "",
            "cli": cli_path,
        }
    out: dict[str, Any] = {
        "ok": ready > 0,
        "ready_count": ready,
        "total_count": len(_BRICK_MAP),
        "aliases": {"awroutine": "awrise"},
        "bricks": bricks,
    }
    if probe_planes:
        out["world_model_fast"] = _probe_fast_worldmodel()
    return out


def attach_cognitive_route_hints(
    route_meta: dict[str, Any],
    *,
    cvar_score: float | None = None,
    microsec_verdict: str = "ALLOW",
) -> dict[str, Any]:
    """Attach world-model CVaR and MicroSec hints to a routing metadata dictionary."""
    enriched = dict(route_meta)
    enriched["microsec_verdict"] = microsec_verdict
    if cvar_score is not None:
        enriched["wm_cvar_score"] = round(float(cvar_score), 6)
        enriched["wm_risk_elevated"] = float(cvar_score) < -0.25
    return enriched


def verify_imagined_futures(
    goal: str,
    candidates: list[dict[str, Any]],
    *,
    cwd: str = ".",
    allow_shell_probes: bool = True,
    enable_neurons: bool = True,
) -> dict[str, Any]:
    """Delegate real-time imagined future testing to ``awmodel`` (in-process or CLI)."""
    try:
        from awmodel import FutureVerifier  # type: ignore[import-not-found]

        verifier = FutureVerifier(
            cwd=cwd,
            allow_shell_probes=allow_shell_probes,
            enable_neurons=enable_neurons,
        )
        return verifier.verify_futures_sync(goal, candidates).to_dict()
    except ImportError as exc:
        logger.debug("awmodel import unavailable in awrouter, falling back to CLI: %s", exc)

    import subprocess

    exe = shutil.which("awmodel")
    if not exe:
        return {"ok": False, "error": "awmodel>=0.2.0 not installed"}
    cmd = [
        exe,
        "verify",
        "--goal",
        goal,
        "--candidates-json",
        json.dumps(candidates),
        "--cwd",
        cwd,
        "--json",
    ]
    if not allow_shell_probes:
        cmd.append("--no-shell")
    if not enable_neurons:
        cmd.append("--no-neurons")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if proc.stdout.strip():
            return json.loads(proc.stdout.strip())
        return {"ok": False, "error": proc.stderr.strip() or f"exit={proc.returncode}"}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}

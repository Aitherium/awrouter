"""Stdlib-only cognitive stack & MicroSec probe for awrouter.

Lets ``awrouter`` surface availability of the Aither World cognitive bricks
(``awpredict``, ``awm``, ``awgraph``, ``awrepl``, ``awrecurse``, ``awgit``,
``awrise`` / ``awroutine``, ``awseal``, ``awsettings``, ``awrouter``,
``openaw-copilot``), zero-libc ``microsec`` (``awpatch``), ``awneuron``,
``awmodel``, ``awharness``, and ``awengine`` without mandatory external
dependencies. Delegates to canonical ``opencopilot.bricks`` when installed and
falls back to a stdlib-only probe otherwise.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import shutil
import subprocess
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

BRICK_ALIASES: dict[str, str] = {
    "awroutine": "awrise",
    "routine": "awrise",
    "routines": "awrise",
    "aitherneuron": "awneuron",
    "neurons": "awneuron",
    "aithermicrosec": "microsec",
    "awzeal-microsec": "microsec",
    "awpatch": "microsec",
    "aither-router": "awrouter",
    "router": "awrouter",
    "settings": "awsettings",
    "seal": "awseal",
    "opencopilot": "openaw-copilot",
}

#: (id, python_module, cli_candidates, pypi_published, pip_dist, role)
_BRICK_SPECS: tuple[tuple[str, str, tuple[str, ...], bool, str, str], ...] = (
    ("awpredict", "awpredict", ("awpredict",), True, "awpredict", "World Models v2 (H/LV/Slot-JEPA & Causal VoI)"),
    ("awm", "awm", ("awm",), True, "awm", "Scoped agent memory and tabular world dynamics"),
    ("awgraph", "awgraph", ("awgraph",), True, "awgraph", "Call-graph code index and blast-radius analysis"),
    ("awrepl", "awrepl", ("awrepl",), True, "awrepl", "Persistent stateful Python REPL across tool turns"),
    ("awrecurse", "awrecurse", ("awrecurse",), True, "awrecurse", "Recursive chunked querying for oversized files"),
    ("awgit", "awgit", ("awgit",), True, "awgit", "Concurrent-safe semantic VCS, leases, and worktrees"),
    ("awrise", "awrise", ("awrise",), True, "awrise", "Scheduled wakes and autonomous routines (awroutine)"),
    ("microsec", "awpatch", ("awzeal-microsec", "awnix-microsec-verify", "awpatch"), False, "", "Zero-libc MicroSec security triage and patching"),
    ("awneuron", "awneuron", ("awneuron",), False, "", "Parallel auto-firing cognitive neuron swarms"),
    ("awmodel", "awmodel", ("awmodel",), False, "", "Unified World Model facade"),
    ("awharness", "awharness", ("awharness",), False, "", "Super agent harness umbrella"),
    ("awengine", "awengine", ("awengine",), False, "", "Unified World Engine (tick, continuity, dream)"),
    ("awseal", "awseal", ("awseal",), True, "awseal", "Ed25519 signing, verification, and receipt attestation"),
    ("awsettings", "awsettings", ("awsettings",), True, "awsettings", "Typed configuration and settings registry"),
    ("awrouter", "awrouter", ("awrouter", "aither-router"), True, "awrouter", "Local-first multi-model router and Fusion policy server"),
    ("openaw-copilot", "opencopilot", ("opencopilot", "openaw-copilot"), True, "openaw-copilot", "Canonical zero-dep cognitive verification and guard/shield core"),
)

COGNITIVE_BRICKS: list[dict[str, Any]] = [
    {
        "id": bid,
        "module": mod,
        "clis": list(clis),
        "pypi_published": pypi_pub,
        "optional": not pypi_pub,
        "pip_dist": pip_dist,
        "role": role,
    }
    for bid, mod, clis, pypi_pub, pip_dist, role in _BRICK_SPECS
]

_BRICK_MAP: tuple[tuple[str, str, tuple[str, ...]], ...] = tuple(
    (bid, mod, clis) for bid, mod, clis, _pub, _dist, _role in _BRICK_SPECS
)


def canonical_brick_name(name: str) -> str:
    key = (name or "").strip().lower()
    return BRICK_ALIASES.get(key, key)


def _version_of(mod: str, dist: str) -> str:
    for cand in (dist, mod):
        if not cand:
            continue
        try:
            return importlib.metadata.version(cand)
        except importlib.metadata.PackageNotFoundError:
            continue
    return ""


def _find_spec_safe(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def probe_worldmodel_fast(timeout_s: float = 0.6) -> dict[str, Any]:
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
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            if not isinstance(body, dict):
                body = {"raw": body}
            return {"ok": resp.status == 200 and bool(body.get("ok", True)), "url": url, **body}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        logger.debug("World-model fast plane probe skipped (%s): %s", url, exc)
        return {"ok": False, "url": url, "error": str(exc)}


_probe_fast_worldmodel = probe_worldmodel_fast


def _probe_single_brick(spec: dict[str, Any]) -> dict[str, Any]:
    bid = str(spec["id"])
    mod = str(spec["module"])
    clis = list(spec.get("clis") or ())
    pip_dist = str(spec.get("pip_dist") or "")
    mod_ok = _find_spec_safe(mod)
    cli_path = ""
    for exe in clis:
        found = shutil.which(exe)
        if found:
            cli_path = found
            break
    is_ready = bool(mod_ok or cli_path)
    return {
        "ready": is_ready,
        "importable": mod_ok,
        "version": _version_of(mod, pip_dist or bid) if mod_ok else "",
        "cli": cli_path,
        "role": str(spec.get("role") or ""),
        "pypi_published": bool(spec.get("pypi_published", False)),
        "optional": bool(spec.get("optional", False)),
        "pip_dist": pip_dist,
    }


def _probe_router_plane(timeout_s: float = 0.6) -> dict[str, Any]:
    from .adapters.microscheduler import probe_router_8150

    return probe_router_8150(timeout=timeout_s)


def probe_cognitive_stack(*, probe_planes: bool = True) -> dict[str, Any]:
    """Inspect cognitive & stack bricks plus optional live control planes."""
    delegated: dict[str, Any] | None = None
    try:
        from opencopilot.bricks import probe_bricks  # type: ignore[import-not-found]

        res = probe_bricks(probe_planes=probe_planes)
        if isinstance(res, dict) and isinstance(res.get("bricks"), dict):
            delegated = dict(res)
    except Exception as exc:  # noqa: BLE001 - optional delegation
        logger.debug("opencopilot.bricks delegation unavailable, using stdlib probe: %s", exc)

    if delegated is not None:
        bricks: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in delegated.get("bricks", {}).items() if isinstance(v, dict)
        }
        for spec in COGNITIVE_BRICKS:
            bid = spec["id"]
            if bid not in bricks:
                bricks[bid] = _probe_single_brick(spec)
            else:
                bricks[bid].setdefault("pypi_published", bool(spec["pypi_published"]))
                bricks[bid].setdefault("optional", bool(spec["optional"]))
                bricks[bid].setdefault("pip_dist", str(spec["pip_dist"]))
                bricks[bid].setdefault("role", str(spec["role"]))
        ready = sum(1 for info in bricks.values() if info.get("ready"))
        pypi_total = sum(1 for info in bricks.values() if info.get("pypi_published"))
        pypi_ready = sum(
            1 for info in bricks.values() if info.get("pypi_published") and info.get("ready")
        )
        aliases = dict(BRICK_ALIASES)
        if isinstance(delegated.get("aliases"), dict):
            aliases.update(delegated["aliases"])
        out: dict[str, Any] = {
            **delegated,
            "ok": ready > 0,
            "ready_count": ready,
            "total_count": len(bricks),
            "pypi_ready_count": pypi_ready,
            "pypi_total_count": pypi_total,
            "aliases": aliases,
            "bricks": bricks,
        }
        return out

    bricks = {}
    ready = 0
    pypi_ready = 0
    pypi_total = 0
    for spec in COGNITIVE_BRICKS:
        info = _probe_single_brick(spec)
        bricks[spec["id"]] = info
        if info["ready"]:
            ready += 1
        if info["pypi_published"]:
            pypi_total += 1
            if info["ready"]:
                pypi_ready += 1

    out = {
        "ok": ready > 0,
        "ready_count": ready,
        "total_count": len(COGNITIVE_BRICKS),
        "pypi_ready_count": pypi_ready,
        "pypi_total_count": pypi_total,
        "aliases": dict(BRICK_ALIASES),
        "bricks": bricks,
    }
    if probe_planes:
        wm_fast = probe_worldmodel_fast()
        router_plane = _probe_router_plane()
        out["world_model_fast"] = wm_fast
        out["planes"] = {
            "awwm_v2_fast": wm_fast,
            "router": router_plane,
        }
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
    """Delegate real-time imagined future testing to ``awmodel`` or ``opencopilot``."""
    try:
        from awmodel import FutureVerifier  # type: ignore[import-not-found]

        verifier = FutureVerifier(
            cwd=cwd,
            allow_shell_probes=allow_shell_probes,
            enable_neurons=enable_neurons,
        )
        return verifier.verify_futures_sync(goal, candidates).to_dict()
    except ImportError as exc:
        logger.debug("awmodel import unavailable in awrouter, trying CLI/fallback: %s", exc)

    exe = shutil.which("awmodel")
    if exe:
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

    try:
        from opencopilot.bricks import verify_futures  # type: ignore[import-not-found]

        return verify_futures(
            candidates,
            goal=goal,
            cwd=cwd,
            allow_shell_probes=allow_shell_probes,
            enable_neurons=enable_neurons,
        )
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": "awmodel>=0.2.0 not installed"}

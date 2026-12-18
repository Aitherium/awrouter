"""awrouter CLI — resolve, backends, serve, and a self-test that can fail.

The `serve` subcommand needs the optional `serve` extra (fastapi + uvicorn);
everything else is stdlib-only.

`--config FILE` (JSON) replaces the demo inventory with your own:
``{"backends": [{"id", "base_url", "aliases", "max_concurrent", "health_url",
...}], "standins": {"model": ["a", "b"]}, "interactive_fallbacks": {"model":
"fallback"}, "health_ttl_s": 5}``. The CLI also honours the posture env
(AITHER_MODEL_STANDINS, AITHER_INTERACTIVE_BUSY_FALLBACKS) over the file.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Any, Callable, Optional

from .registry import Backend, Registry
from .resolver import (
    ModelSpec,
    RefusalError,
    ResolutionPolicy,
    Resolver,
    TierMap,
    fit_context,
)
from .routing import PRIORITIES
from .wire import stream_completion

#: Backend fields a config entry may set (health_url is the CLI's own probe).
_BACKEND_KEYS = {
    "id", "base_url", "aliases", "capabilities", "context_window", "max_output_tokens",
    "cost_per_1k_input", "cost_per_1k_output", "latency_p50_ms", "max_concurrent",
    "provider", "api_key_env", "metadata",
}

_LUMO_PROVIDER_KEYS = {
    "base_url",
    "api_key_env",
    "models",
    "live_probe",
    "probe_timeout",
    "max_concurrent",
}


def _demo_registry() -> Registry:
    """A tiny example inventory, used by resolve/backends/serve/self-test."""
    registry = Registry()
    registry.register(
        Backend(
            id="fast",
            base_url="http://127.0.0.1:9000",
            aliases=["quick-model"],
            capabilities={"chat", "tools"},
            context_window=8192,
            cost_per_1k_input=0.5,
            cost_per_1k_output=1.5,
            latency_p50_ms=200,
        )
    )
    registry.register(
        Backend(
            id="big",
            base_url="http://127.0.0.1:9001",
            aliases=["big-model", "quick-model"],
            capabilities={"chat", "tools", "thinking"},
            context_window=65536,
            max_output_tokens=8192,
            cost_per_1k_input=3.0,
            cost_per_1k_output=6.0,
            latency_p50_ms=2500,
        )
    )
    registry.register(
        Backend(
            id="tiny",
            base_url="http://127.0.0.1:9002",
            aliases=["tiny-model"],
            capabilities={"chat"},
            context_window=4096,
            cost_per_1k_input=0.1,
            cost_per_1k_output=0.2,
            latency_p50_ms=100,
        )
    )
    return registry


def _http_probe(url: str, timeout: float = 2.0) -> Callable[[], bool]:
    """A liveness probe for a config backend: GET url answers 2xx in time."""

    def probe() -> bool:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            return 200 <= int(resp.status) < 300

    return probe


def _register_config_providers(registry: Registry, providers: Any) -> None:
    """Register declared built-in cloud providers from config (e.g. `lumo`)."""
    if not providers:
        return
    if isinstance(providers, list):
        items = [(str(name), {}) for name in providers]
    elif isinstance(providers, dict):
        items = [(str(name), cfg or {}) for name, cfg in providers.items()]
    else:
        raise ValueError("providers must be a list of names or a dict of name -> options")

    from .adapters.lumo import LUMO_PROVIDER_ID, register_lumo

    for name, opts in items:
        key = name.strip().lower()
        if key == LUMO_PROVIDER_ID:
            if not isinstance(opts, dict):
                raise ValueError("provider 'lumo' options must be a JSON object")
            unknown = set(opts) - _LUMO_PROVIDER_KEYS
            if unknown:
                raise ValueError(f"provider 'lumo': unknown keys {sorted(unknown)}")
            register_lumo(registry, **opts)
        else:
            raise ValueError(f"unknown provider {name!r}; supported providers: ['lumo']")


def load_config(path: str) -> tuple[Registry, dict[str, str]]:
    """Read a JSON router config: (registry, interactive_fallbacks).

    Unknown backend keys raise (a typo never silently drops a cap); a
    ``health_url`` becomes the backend's probe, else it is declared up.
    Optional top-level ``providers`` (e.g. ``["lumo"]``) registers built-in
    cloud providers such as Proton Lumo API.
    """
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    registry = Registry(
        standins=raw.get("standins") or {},
        health_ttl_s=float(raw.get("health_ttl_s", 5.0)),
    )
    for entry in raw.get("backends") or []:
        entry = dict(entry)
        health_url = entry.pop("health_url", None)
        unknown = set(entry) - _BACKEND_KEYS
        if unknown:
            raise ValueError(f"backend {entry.get('id')!r}: unknown keys {sorted(unknown)}")
        entry["capabilities"] = set(entry.get("capabilities") or ())
        if health_url:
            entry["health_check"] = _http_probe(str(health_url))
        registry.register(Backend(**entry))
    _register_config_providers(registry, raw.get("providers"))
    return registry, dict(raw.get("interactive_fallbacks") or {})


def _build_resolver(args: argparse.Namespace) -> Resolver:
    """The demo inventory, or --config's; the posture env is honoured either way."""
    fallbacks: dict[str, str] = {}
    registry = _demo_registry()
    if getattr(args, "config", None):
        registry, fallbacks = load_config(args.config)
    if getattr(args, "enable_lumo", False):
        from .adapters.lumo import register_lumo

        if registry.get("lumo-lite") is None and registry.get("lumo-max") is None:
            register_lumo(registry)
    policy = ResolutionPolicy(
        cost_weight=getattr(args, "cost_weight", 1.0),
        latency_weight=getattr(args, "latency_weight", 0.0),
        interactive_fallbacks=fallbacks,
    )
    return Resolver(registry, policy, use_env=True)


def effective_priority(asked: Optional[str], ceiling: str) -> str:
    """The priority a serve request gets: a client may LOWER its own
    priority, never raise it above the server's ``--max-priority``.
    """
    from .server import effective_priority as _effective_priority

    return _effective_priority(asked, ceiling)


def _completion_from_events(events: list[dict[str, Any]], model: str, route: dict) -> dict:
    """Fold forwarded SSE events into one chat.completion body."""
    from .server import completion_from_events

    return completion_from_events(events, model, route)


def _cmd_resolve(args: argparse.Namespace) -> int:
    resolver = _build_resolver(args)
    tier_map = TierMap({"free": {"quick-model"}})
    spec = ModelSpec(id=args.model, thinking=args.thinking, requirements=set(args.requires))
    try:
        resolution = resolver.resolve(
            args.model,
            tier=args.tier,
            tier_map=tier_map if args.tier else None,
            spec=spec,
            prompt_chars=args.prompt_chars,
            priority=args.priority,
        )
    except Exception as exc:
        print(f"refused: {exc}")
        return 1
    result = {
        "model": resolution.model_id,
        "backend": resolution.backend.id,
        "base_url": resolution.backend.base_url,
        "ranked": resolution.ranked,
        "aither_route": resolution.route,
    }
    print(json.dumps(result, indent=2) if args.json else result["backend"])
    return 0


def _cmd_backends(args: argparse.Namespace) -> int:
    registry = _build_resolver(args).registry
    snapshot = registry.snapshot()
    print(json.dumps(snapshot, indent=2) if args.json else json.dumps(snapshot))
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    policy = ResolutionPolicy()
    try:
        tokens, headroom = fit_context(
            args.prompt_chars, args.window, args.output, policy.tokens_per_char
        )
    except Exception as exc:
        print(f"refused: {exc}")
        return 1
    print(f"input ~{tokens} tokens, headroom {headroom} tokens")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn  # type: ignore[import-not-found]
        import fastapi  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        print(f"serve needs the 'serve' extra: pip install 'awrouter[serve]' ({exc})")
        return 2

    from .server import build_app

    resolver = _build_resolver(args)
    app = build_app(
        resolver,
        max_priority=args.max_priority,
        forward=bool(args.forward),
        timeout=float(args.timeout),
        stream_fn=stream_completion,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_self_test() -> int:
    """Prove the refusals can fire. Any silent pass here is a broken gate."""
    registry = _demo_registry()
    policy = ResolutionPolicy()
    tier_map = TierMap({"free": {"quick-model"}})
    failures: list[str] = []

    def expect_refusal(label: str, fn: object) -> None:
        try:
            fn()  # type: ignore[operator]
            failures.append(f"{label}: did NOT refuse")
        except Exception as exc:
            if not isinstance(exc, RefusalError):
                failures.append(f"{label}: refused with {type(exc).__name__}, not RefusalError")

    resolver = Resolver(registry, policy)

    def unknown() -> object:
        return resolver.resolve("nope")

    def tier_blocked() -> object:
        return resolver.resolve("big-model", tier="free", tier_map=tier_map)

    def thinking_mismatch() -> object:
        return resolver.resolve("tiny-model", spec=ModelSpec(id="tiny-model", thinking=True))

    def window_overflow() -> object:
        return resolver.resolve(
            "quick-model", spec=ModelSpec(id="quick-model"), prompt_chars=100_000
        )

    def no_live_backend() -> object:
        dead = Registry()
        dead.register(
            Backend(
                id="dead", base_url="http://127.0.0.1:1", aliases=["m"], health_check=lambda: False
            )
        )
        return Resolver(dead, policy).resolve("m")

    expect_refusal("unknown model", unknown)
    expect_refusal("tier block", tier_blocked)
    expect_refusal("thinking without a thinking backend", thinking_mismatch)
    expect_refusal("context overflow", window_overflow)
    expect_refusal("no live backend", no_live_backend)

    # And the positive arm: a routable request resolves.
    resolution = resolver.resolve("quick-model")
    if resolution.backend.id not in ("fast", "big"):
        failures.append(f"resolve returned {resolution.backend.id}")

    if failures:
        print("\n".join(f"FAIL: {f}" for f in failures))
        return 1
    print("self-test ok: 5 refusal arms + 1 positive arm")
    return 0


def _cmd_bricks(args: argparse.Namespace) -> int:
    from .cognitive import probe_cognitive_stack

    report = probe_cognitive_stack(probe_planes=not getattr(args, "no_planes", False))
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    else:
        print(f"awrouter cognitive stack: {report['ready_count']}/{report['total_count']} ready")
        for bid, info in report["bricks"].items():
            mark = "OK  " if info["ready"] else "MISS"
            ver = f" v{info['version']}" if info.get("version") else ""
            print(f"  [{mark}] {bid:10s}{ver}")
        wm = report.get("world_model_fast")
        if isinstance(wm, dict):
            print(f"  world_model_fast: {'UP' if wm.get('ok') else 'DOWN'} ({wm.get('url', '')})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="awrouter", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    resolve = sub.add_parser("resolve", help="resolve a model to a backend (or refuse)")
    resolve.add_argument("model")
    resolve.add_argument("--tier")
    resolve.add_argument("--thinking", action="store_true")
    resolve.add_argument("--requires", nargs="*", default=[])
    resolve.add_argument("--prompt-chars", type=int, default=0)
    resolve.add_argument("--cost-weight", type=float, default=1.0)
    resolve.add_argument("--latency-weight", type=float, default=0.0)
    resolve.add_argument("--priority", choices=["user", "agent", "background"], default=None)
    resolve.add_argument("--json", action="store_true")
    resolve.add_argument("--config", help="router config JSON (default: the demo inventory)")
    resolve.add_argument(
        "--enable-lumo", action="store_true",
        help="register Proton Lumo API privacy-tier backends (requires LUMO_API_KEY)",
    )
    resolve.set_defaults(func=_cmd_resolve)

    backends = sub.add_parser("backends", help="show the registry inventory")
    backends.add_argument("--json", action="store_true")
    backends.add_argument("--config", help="router config JSON (default: the demo inventory)")
    backends.add_argument(
        "--enable-lumo", action="store_true",
        help="register Proton Lumo API privacy-tier backends",
    )
    backends.set_defaults(func=_cmd_backends)

    fit = sub.add_parser("fit", help="context-window fit check")
    fit.add_argument("--prompt-chars", type=int, required=True)
    fit.add_argument("--window", type=int, required=True)
    fit.add_argument("--output", type=int, default=1024)
    fit.set_defaults(func=_cmd_fit)

    serve = sub.add_parser("serve", help="serve the OpenAI wire shape (needs serve extra)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8240)
    serve.add_argument("--config", help="router config JSON (default: the demo inventory)")
    serve.add_argument(
        "--enable-lumo", action="store_true",
        help="register Proton Lumo API privacy-tier backends (requires LUMO_API_KEY)",
    )
    serve.add_argument(
        "--max-priority", choices=list(PRIORITIES), default="agent",
        help="highest priority a request body may claim (user: a single-user local router)",
    )
    serve.add_argument(
        "--forward", action="store_true",
        help="proxy to the resolved backend (default: answer with the resolution only)",
    )
    serve.add_argument("--timeout", type=float, default=60.0, help="upstream timeout, seconds")
    serve.set_defaults(func=_cmd_serve)

    selftest = sub.add_parser("self-test", help="prove the refusals can fire")
    selftest.set_defaults(func=lambda _args: _cmd_self_test())

    bricks = sub.add_parser(
        "bricks", help="inspect 7-brick cognitive stack, awneuron, awmodel, awengine & MicroSec"
    )
    bricks.add_argument("--json", action="store_true")
    bricks.add_argument("--no-planes", action="store_true")
    bricks.set_defaults(func=_cmd_bricks)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    # GENERATED doctor intercept (gen_aw_doctor.py) -- do not edit
    _dv = locals().get("argv")
    if (_dv if _dv is not None else __import__("sys").argv[1:])[:1] == ["doctor"]:
        from ._doctor import report
        return report()
    # GENERATED repo-state intercept (gen_aw_doctor.py) -- do not edit
    try:
        from awgit import state as _aw_state
    except Exception:
        _aw_state = None
    if _aw_state is not None:
        _sv = locals().get("argv")
        if _aw_state.cli_banner(_sv if _sv is not None else __import__("sys").argv[1:]):
            return 0
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

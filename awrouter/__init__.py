"""awrouter — Aither World Router.

The STATELESS LLM routing plane: given a model id and a request, decide which
backend should serve it right now (capability filter, then cost/latency
score, then failover), fit the context window, and stream the completion
over the OpenAI wire shape.

Deliberately standalone: zero imports from any hosting platform. A backend
registry is a plain dict; auth is a pluggable callable; the stateful
scheduler plane (queues, budgets, heartbeat) belongs to whoever consumes this
package, not to it.
"""

from .adapters.lumo import (
    LUMO_API_KEY_ENV,
    LUMO_BASE_URL,
    LUMO_MODELS,
    LUMO_PROVIDER_ID,
    lumo_backends,
    lumo_model_spec,
    register_lumo,
)
from .cognitive import (
    BRICK_ALIASES,
    COGNITIVE_BRICK_IDS,
    COGNITIVE_BRICKS,
    attach_cognitive_route_hints,
    probe_cognitive_stack,
    verify_imagined_futures,
)
from .failover import (
    LoadTracker,
    Reservation,
    is_retryable,
    order_candidates,
    pressure_band,
    pressure_with_hysteresis,
)
from .registry import Backend, Registry
from .resolver import (
    ModelSpec,
    Resolution,
    ResolutionPolicy,
    Resolver,
    TierMap,
    fit_context,
)
from .routing import (
    lane_state,
    parse_fallbacks,
    parse_standins,
    route_marker,
)
from .wire import stream_completion

__all__ = [
    "BRICK_ALIASES",
    "Backend",
    "COGNITIVE_BRICKS",
    "COGNITIVE_BRICK_IDS",
    "LUMO_API_KEY_ENV",
    "LUMO_BASE_URL",
    "LUMO_MODELS",
    "LUMO_PROVIDER_ID",
    "LoadTracker",
    "ModelSpec",
    "Registry",
    "Reservation",
    "Resolution",
    "ResolutionPolicy",
    "Resolver",
    "TierMap",
    "attach_cognitive_route_hints",
    "fit_context",
    "is_retryable",
    "lane_state",
    "lumo_backends",
    "lumo_model_spec",
    "order_candidates",
    "parse_fallbacks",
    "parse_standins",
    "pressure_band",
    "pressure_with_hysteresis",
    "probe_cognitive_stack",
    "register_lumo",
    "route_marker",
    "stream_completion",
    "verify_imagined_futures",
]

__version__ = "0.3.2"

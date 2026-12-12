"""Demo origin + gateway server for DreamCache (stdlib ``http.server``).

Two modes:

- ``mode="dream"``    -- requests go through the Slice A ``DreamEngine``
  (``dreamcache.engine``) when it is present. Slice A is built in parallel
  per CONTRACT.md; until it merges, a small clearly-labelled fallback
  engine in this module (``_FallbackDreamEngine``) implements the same
  contract surface so the server and its tests run standalone. Once
  ``dreamcache/engine.py`` lands it is picked up automatically -- no code
  change here. ``make_engine()`` reports which one is in use.
- ``mode="reactive"`` -- requests go through a plain LRU cache
  (``ReactiveLRU``): the honest baseline that only caches what was
  already asked for.

Endpoints:
- ``GET <any path>``            the path (plus query string, if any) is the
                                request key. Session id comes from the
                                ``X-Dream-Session`` header (default
                                ``"default"``). Response header
                                ``X-Dream: hit|miss`` in dream mode,
                                ``reactive-hit|reactive-miss`` in reactive.
- ``GET /__dream/stats``        JSON stats for the active mode.
- ``POST /__dream/invalidate?prefix=/x``
                                drop cached/dreamed keys with that prefix;
                                JSON ``{"invalidated": n, "prefix": "/x"}``.

Origin compute is simulated and deterministic: ``compute(key)`` returns a
hash-derived value and a cost in abstract units by key class. No sleeping,
no randomness, no network beyond the listening socket.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

__all__ = ["compute", "ReactiveLRU", "make_engine", "make_server",
           "ENGINE_SOURCE"]


# --------------------------------------------------------------------------
# Simulated origin
# --------------------------------------------------------------------------

def compute(key: str) -> tuple[str, int]:
    """Deterministic simulated origin computation.

    Returns ``(value, cost_units)``. The value is derived from the key's
    SHA-256 so it is stable across calls and processes; the cost depends
    only on the key class:

    ============  =====
    key class     units
    ============  =====
    /checkout, /order/*   50
    /products/*, /articles/*  30
    /cart                 25
    /api/*                20
    everything else       10
    ============  =====
    """
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    if key.startswith("/checkout") or key.startswith("/order/"):
        cost = 50
    elif key.startswith("/products/") or key.startswith("/articles/"):
        cost = 30
    elif key.startswith("/cart"):
        cost = 25
    elif key.startswith("/api/"):
        cost = 20
    else:
        cost = 10
    return f"dreamcache:{key}:{digest[:16]}", cost


# --------------------------------------------------------------------------
# Reactive baseline: plain LRU cache
# --------------------------------------------------------------------------

class ReactiveLRU:
    """Least-recently-used cache: caches only what was already requested.

    This is the baseline DreamCache must beat honestly. ``capacity`` is a
    count of entries. Thread-safety is the caller's job (the server holds
    a lock); the benchmark is single-threaded.
    """

    def __init__(self, capacity: int = 128):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._entries: OrderedDict[str, str] = OrderedDict()
        self.requests = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.invalidated = 0

    def get_or_compute(self, key: str, compute_fn=compute) -> tuple[str, bool]:
        """Return ``(value, hit)``; on miss compute, store, maybe evict."""
        self.requests += 1
        if key in self._entries:
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key], True
        self.misses += 1
        value, _cost = compute_fn(key)
        self._entries[key] = value
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.evictions += 1
        return value, False

    def invalidate(self, prefix: str) -> int:
        """Drop entries whose key startswith ``prefix``; return count."""
        doomed = [k for k in self._entries if k.startswith(prefix)]
        for k in doomed:
            del self._entries[k]
        self.invalidated += len(doomed)
        return len(doomed)

    def stats(self) -> dict:
        return {
            "requests": self.requests,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / self.requests) if self.requests else 0.0,
            "evictions": self.evictions,
            "invalidated": self.invalidated,
            "size": len(self._entries),
            "capacity": self.capacity,
        }


# --------------------------------------------------------------------------
# Fallback dream engine (only used until Slice A's engine.py merges)
# --------------------------------------------------------------------------

class _FallbackDreamEngine:
    """Minimal contract-shaped dream engine, used ONLY if Slice A is absent.

    Implements the CONTRACT.md surface -- ``request`` / ``dream_cycle`` /
    ``invalidate`` / ``end_session`` / ``stats`` with the same accounting
    rules (budget hard cap per cycle, TTL expiry counts as evaporated
    waste, ``dream_accuracy = popped / formed``) -- with a plain
    order-2 Markov predictor with backoff to order-1 then global
    popularity, ties broken by key name. It exists so Slice B runs and
    tests standalone; the real engine replaces it automatically on merge.
    """

    def __init__(self, compute_fn, budget: int = 100, ttl: float = 30.0,
                 clock=None):
        self._compute = compute_fn
        self.budget = budget
        self.ttl = ttl
        self._clock = clock or time.time
        self._histories: dict[str, list[str]] = defaultdict(list)
        self._order2: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self._order1: dict[str, Counter] = defaultdict(Counter)
        self._global: Counter = Counter()
        # key -> (value, cost, expiry)
        self._dreams: dict[str, tuple[str, int, float]] = {}
        self._cost_total = 0
        self._cost_count = 0
        self.requests = 0
        self.dream_hits = 0
        self.origin_fetches = 0
        self.dreams_formed = 0
        self.dreams_popped = 0
        self.dreams_evaporated = 0
        self.dreams_invalidated = 0
        self.dream_compute_units = 0
        self.wasted_compute_units = 0

    # -- prediction ------------------------------------------------------
    def _observe(self, session_id: str, key: str) -> None:
        history = self._histories[session_id]
        if history:
            self._order1[history[-1]][key] += 1
        if len(history) >= 2:
            self._order2[(history[-2], history[-1])][key] += 1
        self._global[key] += 1
        history.append(key)

    def _predict(self, session_id: str, k: int = 3) -> list[tuple[str, float]]:
        history = self._histories.get(session_id, [])
        counter = None
        if len(history) >= 2:
            counter = self._order2.get((history[-2], history[-1]))
        if not counter and history:
            counter = self._order1.get(history[-1])
        if not counter:
            counter = self._global
        if not counter:
            return []
        total = sum(counter.values())
        ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(key, count / total) for key, count in ranked[:k]]

    # -- dream lifecycle ---------------------------------------------------
    def _sweep_expired(self) -> None:
        now = self._clock()
        expired = [k for k, (_v, _c, exp) in self._dreams.items()
                   if exp <= now]
        for k in expired:
            _v, cost, _e = self._dreams.pop(k)
            self.dreams_evaporated += 1
            self.wasted_compute_units += cost

    def _charge(self, cost: int) -> None:
        self._cost_total += cost
        self._cost_count += 1

    def dream_cycle(self, session_id: str) -> list[str]:
        self._sweep_expired()
        # Cost is unknown before compute: estimate = mean observed cost
        # (1.0 initially); actual cost is charged after. Budget is a hard
        # cap on cumulative *expected* cost per cycle (contract rule).
        estimate = (self._cost_total / self._cost_count
                    if self._cost_count else 1.0)
        spent_expected = 0.0
        dreamed: list[str] = []
        for key, _prob in self._predict(session_id, k=3):
            if key in self._dreams:
                continue
            if spent_expected + estimate > self.budget:
                break
            value, cost = self._compute(key)
            self._charge(cost)
            self._dreams[key] = (value, cost, self._clock() + self.ttl)
            self.dreams_formed += 1
            self.dream_compute_units += cost
            spent_expected += estimate
            dreamed.append(key)
        return dreamed

    def request(self, session_id: str, key: str) -> dict:
        self._sweep_expired()
        self.requests += 1
        dream = self._dreams.pop(key, None)
        if dream is not None:
            value = dream[0]
            self.dream_hits += 1
            self.dreams_popped += 1
            source = "dream"
        else:
            value, cost = self._compute(key)
            self._charge(cost)
            self.origin_fetches += 1
            source = "origin"
        self._observe(session_id, key)
        self.dream_cycle(session_id)
        return {"value": value, "source": source, "key": key}

    def invalidate(self, prefix: str) -> int:
        doomed = [k for k in self._dreams if k.startswith(prefix)]
        for k in doomed:
            _v, cost, _e = self._dreams.pop(k)
            self.dreams_invalidated += 1
            self.wasted_compute_units += cost
        return len(doomed)

    def end_session(self, session_id: str) -> None:
        # Dreams are shareable across sessions and accounting is global;
        # ending a session evaporates all live dreams (contract surface).
        self._histories.pop(session_id, None)
        for _v, cost, _e in self._dreams.values():
            self.dreams_evaporated += 1
            self.wasted_compute_units += cost
        self._dreams.clear()

    def stats(self) -> dict:
        self._sweep_expired()
        return {
            "requests": self.requests,
            "dream_hits": self.dream_hits,
            "origin_fetches": self.origin_fetches,
            "dreams_formed": self.dreams_formed,
            "dreams_popped": self.dreams_popped,
            "dreams_evaporated": self.dreams_evaporated,
            "dreams_invalidated": self.dreams_invalidated,
            "dream_compute_units": self.dream_compute_units,
            "wasted_compute_units": self.wasted_compute_units,
            "hit_rate": (self.dream_hits / self.requests
                         if self.requests else 0.0),
            "dream_accuracy": (self.dreams_popped / self.dreams_formed
                               if self.dreams_formed else 0.0),
            "budget": self.budget,
            "live_dreams": len(self._dreams),
        }


def _load_engine_class():
    """Return (engine class, source label); Slice A wins when present."""
    try:
        from .engine import DreamEngine
    except ImportError:
        return _FallbackDreamEngine, "fallback (Slice A engine not merged)"
    return DreamEngine, "dreamcache.engine.DreamEngine (Slice A)"


_ENGINE_CLASS, ENGINE_SOURCE = _load_engine_class()


def make_engine(compute_fn=compute, budget: int = 100, ttl: float = 30.0,
                clock=None):
    """Build a dream engine: Slice A's if merged, else the fallback.

    Returns ``(engine, source_label)`` so callers can label results
    honestly with which implementation produced them.
    """
    engine = _ENGINE_CLASS(compute_fn, budget=budget, ttl=ttl, clock=clock)
    return engine, ENGINE_SOURCE


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------

def make_server(port: int = 0, mode: str = "dream", budget: int = 100,
                ttl: float = 30.0, capacity: int = 128, clock=None):
    """Create (but do not start) the demo server.

    ``port=0`` picks an ephemeral port (read it back via
    ``server.server_address[1]``). The returned ``ThreadingHTTPServer``
    (an ``http.server.HTTPServer`` subclass) carries ``.mode``,
    ``.engine`` (dream mode, else ``None``), ``.cache`` (reactive mode,
    else ``None``) and ``.engine_source``.
    """
    if mode not in ("dream", "reactive"):
        raise ValueError(f"mode must be 'dream' or 'reactive', got {mode!r}")

    engine = cache = None
    engine_source = None
    if mode == "dream":
        engine, engine_source = make_engine(compute, budget=budget,
                                            ttl=ttl, clock=clock)
    else:
        cache = ReactiveLRU(capacity=capacity)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # keep test/demo output clean
            pass

        def _send(self, code: int, body: bytes, content_type: str,
                  dream_header: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if dream_header is not None:
                self.send_header("X-Dream", dream_header)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"),
                       "application/json")

        def do_GET(self):  # noqa: N802 (http.server naming)
            parts = urlsplit(self.path)
            if parts.path == "/__dream/stats":
                with lock:
                    stats = (engine.stats() if mode == "dream"
                             else cache.stats())
                payload = {"mode": mode, "stats": stats}
                if mode == "dream":
                    payload["engine_source"] = engine_source
                self._send_json(200, payload)
                return
            key = parts.path + (f"?{parts.query}" if parts.query else "")
            session_id = self.headers.get("X-Dream-Session", "default")
            with lock:
                if mode == "dream":
                    result = engine.request(session_id, key)
                    value = result["value"]
                    header = "hit" if result["source"] == "dream" else "miss"
                else:
                    value, hit = cache.get_or_compute(key)
                    header = "reactive-hit" if hit else "reactive-miss"
            body = value if isinstance(value, str) else json.dumps(value)
            self._send(200, body.encode("utf-8"), "text/plain", header)

        def do_POST(self):  # noqa: N802
            parts = urlsplit(self.path)
            if parts.path != "/__dream/invalidate":
                self._send_json(404, {"error": "not found"})
                return
            prefix = parse_qs(parts.query).get("prefix", [None])[0]
            if prefix is None:
                self._send_json(400, {"error": "missing ?prefix="})
                return
            with lock:
                count = (engine.invalidate(prefix) if mode == "dream"
                         else cache.invalidate(prefix))
            self._send_json(200, {"invalidated": count, "prefix": prefix})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.mode = mode
    server.engine = engine
    server.cache = cache
    server.engine_source = engine_source
    return server

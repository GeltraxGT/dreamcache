#!/usr/bin/env python3
"""DreamCache benchmark: dreaming vs a reactive LRU cache.

METHODOLOGY (read before quoting any number)
--------------------------------------------
- SYNTHETIC workloads only (dreamcache/workloads.py): hand-written
  distributions imitating shopping / browsing / API traffic, plus an
  adversarial uniform-random workload where prediction should fail.
  These numbers say nothing about any real production system.
- Train/test split: sessions are generated deterministically from a seed,
  the first 70% are replayed as training (the predictor observes them;
  the reactive LRU warms up on the same traffic), the remaining 30% are
  replayed as the test set. Reported metrics are test-window deltas, so
  training traffic is excluded from every rate. The predictor carries
  over from training (that is the training); live dreams do not, because
  each training session is ended (see below). The LRU stays warm.
- Latency is in abstract units, not milliseconds: a dream/LRU hit costs
  1 unit, an origin fetch costs compute(key)'s cost units for that key
  class. Dream compute itself is NOT charged to latency (it happens in
  idle time by assumption) -- it is charged to wasted % instead, which
  is where dishonest dreaming would show up.
- Session lifecycle is honoured: ``end_session`` is called after every
  replayed session (train and test), evaporating that session's live
  dreams. Without this, live dreams would accumulate without bound
  across the compressed-time replay and the "dream cache" would quietly
  become an unbounded prefetch-everything cache -- the adversarial
  workload exists to catch exactly that. With it, formed = popped +
  evaporated + invalidated within the window and wasted % counts every
  dream that never paid off. (The reactive LRU, by contrast, persists
  across sessions up to its capacity -- that asymmetry is the point of
  the comparison: prediction within a session vs memory across them.)
- Engine: Slice A's dreamcache.engine.DreamEngine when merged. Until
  then this file uses _ReferenceDreamEngine below, a clearly-labelled
  reference implementation mirroring the CONTRACT.md accounting rules,
  and says so in the output and in results.json ("engine_source").
  Numbers from the reference engine are NOT numbers from Slice A.

Usage: python3 bench/benchmark.py [--seed N] [--sessions N]
       [--budget N] [--capacity N] [--workload NAME]
Writes bench/results.json next to this file. Exit 0 on success, 2 on
bad arguments, 1 on runtime failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Runnable both as `python3 bench/benchmark.py` and via the CLI.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dreamcache import workloads  # noqa: E402
from dreamcache.server import ReactiveLRU, compute  # noqa: E402


# --------------------------------------------------------------------------
# Reference engine -- ONLY used until Slice A's dreamcache/engine.py merges.
# Mirrors CONTRACT.md accounting: order-2 Markov + backoff, budget hard cap
# per cycle on cumulative expected cost (estimate = mean observed cost),
# TTL expiry evaporates, accuracy = popped/formed, wasted = evaporated +
# invalidated compute. Replaced automatically once the real engine exists.
# --------------------------------------------------------------------------

class _ReferenceDreamEngine:
    def __init__(self, compute_fn, budget=100, ttl=30.0, clock=None):
        self._compute = compute_fn
        self.budget = budget
        self.ttl = ttl
        self._clock = clock or time.time
        self._histories = defaultdict(list)
        self._order2 = defaultdict(Counter)
        self._order1 = defaultdict(Counter)
        self._global = Counter()
        self._dreams = {}  # key -> (value, cost, expiry)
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

    def _observe(self, session_id, key):
        history = self._histories[session_id]
        if history:
            self._order1[history[-1]][key] += 1
        if len(history) >= 2:
            self._order2[(history[-2], history[-1])][key] += 1
        self._global[key] += 1
        history.append(key)

    def _predict(self, session_id, k=3):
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

    def _sweep_expired(self):
        now = self._clock()
        for key in [k for k, (_v, _c, exp) in self._dreams.items()
                    if exp <= now]:
            _v, cost, _e = self._dreams.pop(key)
            self.dreams_evaporated += 1
            self.wasted_compute_units += cost

    def _charge(self, cost):
        self._cost_total += cost
        self._cost_count += 1

    def dream_cycle(self, session_id):
        self._sweep_expired()
        estimate = (self._cost_total / self._cost_count
                    if self._cost_count else 1.0)
        spent_expected = 0.0
        dreamed = []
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

    def request(self, session_id, key):
        self._sweep_expired()
        self.requests += 1
        dream = self._dreams.pop(key, None)
        if dream is not None:
            value, source = dream[0], "dream"
            self.dream_hits += 1
            self.dreams_popped += 1
        else:
            value, cost = self._compute(key)
            self._charge(cost)
            self.origin_fetches += 1
            source = "origin"
        self._observe(session_id, key)
        self.dream_cycle(session_id)
        return {"value": value, "source": source, "key": key}

    def invalidate(self, prefix):
        doomed = [k for k in self._dreams if k.startswith(prefix)]
        for key in doomed:
            _v, cost, _e = self._dreams.pop(key)
            self.dreams_invalidated += 1
            self.wasted_compute_units += cost
        return len(doomed)

    def end_session(self, session_id):
        self._histories.pop(session_id, None)
        for _v, cost, _e in self._dreams.values():
            self.dreams_evaporated += 1
            self.wasted_compute_units += cost
        self._dreams.clear()

    def stats(self):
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
    try:
        from dreamcache.engine import DreamEngine
    except ImportError:
        return _ReferenceDreamEngine, (
            "bench reference implementation "
            "(Slice A dreamcache.engine not merged yet)")
    return DreamEngine, "dreamcache.engine.DreamEngine (Slice A)"


# --------------------------------------------------------------------------
# Benchmark proper
# --------------------------------------------------------------------------

def _delta(after: dict, before: dict, key: str):
    return after.get(key, 0) - before.get(key, 0)


def run_workload(name: str, seed: int, sessions: int, budget: int,
                 capacity: int, ttl: float = 30.0) -> dict:
    """Train on 70% of synthetic sessions, measure on the other 30%."""
    generator = workloads.WORKLOADS[name]
    all_sessions = generator(seed, sessions)
    split = int(len(all_sessions) * 0.7)
    train, test = all_sessions[:split], all_sessions[split:]

    engine_cls, _source = _load_engine_class()
    engine = engine_cls(compute, budget=budget, ttl=ttl)
    cache = ReactiveLRU(capacity=capacity)

    # Training: predictor observes real traffic; LRU warms on the same.
    # Each session is ended so its dreams evaporate (see header).
    for i, session in enumerate(train):
        for key in session:
            engine.request(f"train-{i}", key)
            cache.get_or_compute(key)
        engine.end_session(f"train-{i}")

    engine_before = engine.stats()
    cache_before = cache.stats()

    # Test window.
    requests = 0
    dream_latency = 0
    reactive_latency = 0
    for i, session in enumerate(test):
        for key in session:
            requests += 1
            result = engine.request(f"test-{i}", key)
            dream_latency += 1 if result["source"] == "dream" \
                else compute(key)[1]
            _value, hit = cache.get_or_compute(key)
            reactive_latency += 1 if hit else compute(key)[1]
        engine.end_session(f"test-{i}")

    engine_after = engine.stats()
    cache_after = cache.stats()

    formed = _delta(engine_after, engine_before, "dreams_formed")
    popped = _delta(engine_after, engine_before, "dreams_popped")
    dream_compute = _delta(engine_after, engine_before,
                           "dream_compute_units")
    wasted = _delta(engine_after, engine_before, "wasted_compute_units")
    dream_hits = _delta(engine_after, engine_before, "dream_hits")
    reactive_hits = _delta(cache_after, cache_before, "hits")

    return {
        "workload": name,
        "synthetic": True,
        "train_sessions": len(train),
        "test_sessions": len(test),
        "requests": requests,
        "dream_hit_rate": dream_hits / requests if requests else 0.0,
        "reactive_hit_rate": reactive_hits / requests if requests else 0.0,
        "dream_mean_latency_units": (dream_latency / requests
                                     if requests else 0.0),
        "reactive_mean_latency_units": (reactive_latency / requests
                                        if requests else 0.0),
        "dreams_formed": formed,
        "dreams_popped": popped,
        "dreams_evaporated": _delta(engine_after, engine_before,
                                    "dreams_evaporated"),
        "dreams_invalidated": _delta(engine_after, engine_before,
                                     "dreams_invalidated"),
        "dream_compute_units": dream_compute,
        "wasted_compute_units": wasted,
        "wasted_pct": (100.0 * wasted / dream_compute
                       if dream_compute else 0.0),
        "dream_accuracy": popped / formed if formed else 0.0,
    }


def run_benchmark(seed: int = 42, sessions: int = 400, budget: int = 100,
                  capacity: int = 128,
                  workload_names: list[str] | None = None) -> dict:
    """Run all (or named) workloads; return the results dict."""
    _cls, source = _load_engine_class()
    names = workload_names or list(workloads.WORKLOADS)
    return {
        "synthetic": True,
        "methodology": (
            "Synthetic sessions (dreamcache/workloads.py), 70/30 "
            "train/test split, test-window deltas, latency in abstract "
            "units (hit=1, origin=compute cost), dream compute charged "
            "to wasted % not latency, end_session after every session "
            "evaporates its live dreams. See bench/benchmark.py header."),
        "engine_source": source,
        "seed": seed,
        "sessions_per_workload": sessions,
        "budget": budget,
        "reactive_capacity": capacity,
        "workloads": [
            run_workload(name, seed, sessions, budget, capacity)
            for name in names
        ],
    }


def print_table(results: dict) -> None:
    print("DreamCache benchmark -- SYNTHETIC workloads, abstract latency "
          "units")
    print(f"engine: {results['engine_source']}")
    print(f"seed={results['seed']} sessions/workload="
          f"{results['sessions_per_workload']} (70% train / 30% test) "
          f"budget={results['budget']} reactive_capacity="
          f"{results['reactive_capacity']}")
    print("hit = 1 unit, origin = compute cost; dream compute is charged "
          "to wasted %, not latency.")
    print()
    header = (f"{'workload':<14}{'reqs':>6}{'dream hit':>11}"
              f"{'react hit':>11}{'dream lat':>11}{'react lat':>11}"
              f"{'formed':>8}{'popped':>8}{'evap':>7}{'wasted%':>9}"
              f"{'accuracy':>10}")
    print(header)
    print("-" * len(header))
    for row in results["workloads"]:
        print(f"{row['workload']:<14}{row['requests']:>6}"
              f"{row['dream_hit_rate']:>11.3f}"
              f"{row['reactive_hit_rate']:>11.3f}"
              f"{row['dream_mean_latency_units']:>11.2f}"
              f"{row['reactive_mean_latency_units']:>11.2f}"
              f"{row['dreams_formed']:>8}{row['dreams_popped']:>8}"
              f"{row['dreams_evaporated']:>7}{row['wasted_pct']:>8.1f}%"
              f"{row['dream_accuracy']:>10.3f}")
    print()
    print("random_walk is adversarial (uniform random keys): a near-zero "
          "dream hit rate there is the honest result.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sessions", type=int, default=400)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--workload", choices=list(workloads.WORKLOADS),
                        default=None)
    parser.add_argument("--out", default=None,
                        help="results path (default bench/results.json)")
    args = parser.parse_args(argv)
    if args.sessions < 1 or args.budget < 0 or args.capacity < 1:
        parser.error("sessions >= 1, budget >= 0, capacity >= 1 required")
    try:
        results = run_benchmark(
            seed=args.seed, sessions=args.sessions, budget=args.budget,
            capacity=args.capacity,
            workload_names=[args.workload] if args.workload else None)
        out_path = Path(args.out) if args.out else \
            Path(__file__).resolve().parent / "results.json"
        out_path.write_text(json.dumps(results, indent=2) + "\n",
                            encoding="utf-8")
    except Exception as exc:  # runtime failure -> exit 1, no traceback spam
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 1
    print_table(results)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

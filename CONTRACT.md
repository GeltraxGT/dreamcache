# DreamCache — binding build contract

Speculative backend: the server *dreams* — predicts next requests from session
patterns, precomputes responses during idle time, serves from the future.
Dream budget + accuracy accounting; wrong dreams are wasted work, measured
honestly. Python stdlib only. GeltraxGT only.

## Concepts
- A **request key** is a string path, e.g. `/products/42`, `/cart`, `/checkout`.
- A **session** is an ordered sequence of request keys from one client.
- A **dream** is a precomputed response for a predicted future request key,
  produced before that request arrives, charged against the dream budget.
- A dream **pops** (hits) when the real request arrives and is served from
  the dream; it **evaporates** (wasted) when it expires, is invalidated, or
  the session ends without it. Every dream is accounted: formed / popped /
  evaporated / invalidated, with compute cost in abstract units + wall ms.

## Slice A — core engine (`dreamcache/`)
Files: `dreamcache/__init__.py`, `dreamcache/predictor.py`,
`dreamcache/engine.py`, `tests/test_predictor.py`, `tests/test_engine.py`.

### predictor.py
```python
class Predictor:
    def __init__(self, order=2): ...        # Markov order 1 or 2
    def observe(self, session_id, key): ... # record one real request
    def end_session(self, session_id): ...
    def predict(self, session_id, k=3):     # -> list[(key, probability)]
        # next-key predictions for this session, prob desc, sums <= 1.0
    def predict_after(self, history, k=3):  # history: list[key] -> same
    def stats(self): -> dict  # sessions, observations, contexts, transitions
```
- Order-2 Markov with backoff to order-1 then global popularity.
- Sequence mining: frequent subsequences (support >= 3) boost predictions
  whose key continues a mined pattern; document the rule in code.
- Deterministic: ties broken by key name. No randomness.

### engine.py
```python
class DreamEngine:
    def __init__(self, compute, budget=100, ttl=30.0, clock=None):
        # compute(key) -> (value, cost_units)  # expensive origin computation
        # budget: max dream compute units per dream cycle
        # clock: callable -> float seconds (injectable for tests)
    def request(self, session_id, key): -> dict
        # {"value":..., "source": "dream"|"origin", "key": key}
        # dream hit serves precomputed; miss computes via origin.
        # Always observes into predictor. Triggers a dream cycle after.
    def dream_cycle(self, session_id): -> list[str]
        # predict, precompute top predictions within budget, store dreams.
        # Returns keys dreamed this cycle. Never exceeds budget.
    def invalidate(self, prefix): -> int
        # drop dreams whose key startswith prefix; count as invalidated.
    def end_session(self, session_id): ...  # dreams for session evaporate
    def stats(self): -> dict
        # requests, dream_hits, origin_fetches, dreams_formed, dreams_popped,
        # dreams_evaporated, dreams_invalidated, dream_compute_units,
        # wasted_compute_units, hit_rate, dream_accuracy, budget, live_dreams
```
- A dream stores value + cost + expiry (clock + ttl) + session-independent key
  (dreams are shareable across sessions; accounting is global).
- Expired dreams evaporate lazily on access/cycle and count wasted compute.
- `dream_accuracy = popped / formed` (0.0 if none formed).
- `wasted_compute_units` = cost of evaporated + invalidated dreams.
- Budget is a hard cap per cycle; predictions sorted by probability, dream
  greedily while cumulative expected cost fits. Cost unknown before compute:
  use predictor-independent estimate = mean observed compute cost (or 1.0
  initially); actual cost charged after. Document this.

## Slice B — server, reactive baseline, benchmark, CLI
Files: `dreamcache/server.py`, `dreamcache/workloads.py`,
`dreamcache/cli.py`, `dreamcache/__main__.py`, `bin/dreamcache`,
`bench/benchmark.py`, `tests/test_server.py`, `tests/test_workloads.py`.

- `server.py`: stdlib `http.server` based demo origin+gateway.
  `make_server(port=0, mode="dream"|"reactive") -> HTTPServer` with
  `.engine` (dream mode) / `.cache` stats; endpoints: any GET path is a
  request key served via engine (dream) or plain LRU reactive cache;
  `GET /__dream/stats` JSON stats; `POST /__dream/invalidate?prefix=/x`.
  Origin compute is simulated: deterministic pseudo-expensive function
  (hash-based value, cost units by key class, small sleep optional off).
  Response header `X-Dream: hit|miss|reactive-hit|reactive-miss`.
- `workloads.py`: synthetic-but-labelled session generators:
  `shopping(seed, sessions)`, `browsing(seed, sessions)`,
  `api_flow(seed, sessions)`, `random_walk(seed, sessions)` (adversarial:
  prediction should fail — report it). Each returns list[list[key]].
  Deterministic per seed. Document distributions in docstrings.
- `bench/benchmark.py`: trains predictor on train split, replays test split
  through DreamEngine vs reactive LRU cache (same capacity spirit), prints
  table + writes `bench/results.json`:
  per workload: requests, dream hit_rate, reactive hit_rate, mean latency
  units (dream hit = 1, origin = cost), dreams formed/popped/evaporated,
  wasted compute %, dream accuracy. Honest methodology header in output.
- CLI `python3 -m dreamcache bench|demo|serve`, exit codes 0/2/1.
  `bin/dreamcache` executable wrapper.

## Slice C — SPEC + demo dashboard
Files: `SPEC.md`, `web/index.html`, `web/dream.css`, `web/dream.js`,
`index.html` (redirect to web/), `tests/test_web_contract.py`.

- `SPEC.md`: RFC-style (DREAM-0001): abstract, terminology, prediction
  model, dream lifecycle, budget accounting, **dream invalidation protocol**
  (INV messages: prefix, epoch, seq; ACK; ordering; stale-dream safety),
  security considerations, honest limits.
- `web/`: vanilla JS dashboard, no external resources, loading state first
  (never blank). Simulated live session stream in-browser implementing the
  same Markov+dream rules in miniature: dreams form as glowing bubbles with
  predicted key + probability, pop green on hit, evaporate grey on waste;
  counters: hit rate, accuracy, wasted compute; workload selector
  (shopping/browsing/random); budget slider. Honest label:
  "Simulation — synthetic sessions, real prediction rules".
- Web contract tests: files exist, no external URLs, required element ids,
  simulation label present.

## Rules
- Stdlib only, Python 3.10 + 3.12, unittest.
- Deterministic tests: inject clock, seed workloads. No network in tests
  except localhost server test on ephemeral port.
- Honest numbers only; synthetic workloads labelled synthetic everywhere.
- No credentials anywhere. No backdating. Real PRs/issues per slice.

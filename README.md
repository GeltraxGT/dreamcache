# DreamCache

**Speculative backend: the server dreams your next requests, precomputes
them during idle time, and serves from the future. Wrong dreams are wasted
work — counted.**

Part of the Crazy Concepts "out-of-box connections" series by GeltraxGT.
Python stdlib only. Live demo: https://geltraxgt.github.io/dreamcache/
Protocol spec: [SPEC.md](SPEC.md) (DREAM-0001, RFC-style).

![DreamCache dashboard](docs/screenshots/dashboard.png)
![Dreams forming and popping](docs/screenshots/dreams.gif)

*Dashboard is a simulation: synthetic sessions, real prediction rules.
Dreams form as bubbles with predicted key + probability, pop green on a
hit, evaporate grey when wasted. Status is written on every bubble, not
carried by colour alone.*

## The idea

A normal cache is reactive: it helps only after someone has already paid
for a request. DreamCache is speculative:

1. **Predict** — an order-2 Markov model over session request sequences,
   with backoff to order-1 then global popularity, plus frequent-subsequence
   mining (support ≥ 3) that boosts continuations the Markov context
   cannot see.
2. **Dream** — after each real request, precompute the most probable next
   responses during idle time, under a hard **dream budget** (max compute
   units per cycle, greedy by probability).
3. **Serve from the future** — when the predicted request arrives, the
   dream *pops* and the response is already there.
4. **Account honestly** — every dream is formed / popped / evaporated /
   invalidated exactly once. Wrong dreams are wasted compute, measured
   and reported, never hidden.
5. **Invalidate safely** — when data changes, INV messages (prefix, epoch,
   seq) purge dreams with tombstones so a stale dream can never pop after
   invalidation. Protocol in [SPEC.md](SPEC.md) §7.

## Quickstart

```bash
git clone https://github.com/GeltraxGT/dreamcache
cd dreamcache
python3 -m unittest discover -s tests     # 88 tests
python3 bench/benchmark.py                # benchmark vs reactive cache
./bin/dreamcache demo                     # simulated sessions, stats out
./bin/dreamcache serve --port 8000        # dream gateway + /__dream/stats
```

Library use:

```python
from dreamcache import DreamEngine

def compute(key):            # your expensive origin
    return (f"response for {key}", 25)   # (value, cost units)

engine = DreamEngine(compute, budget=100, ttl=30.0)
engine.request("session-1", "/products/42")   # origin fetch, then dreams
engine.request("session-1", "/cart")          # maybe served from a dream
print(engine.stats())  # hits, accuracy, wasted compute, ...
engine.invalidate("/products/")               # data changed: purge dreams
```

## Benchmark vs reactive cache (honest result)

Synthetic workloads, labelled as such. Seed 42, 400 sessions/workload,
70% train / 30% test, dream budget 100 units/cycle, reactive baseline is a
warm LRU (capacity 128) warmed on the same training traffic. Latency in
abstract units: hit = 1, origin = compute cost. Dream compute is charged
to wasted %, not latency. Reproduce: `python3 bench/benchmark.py`
(full data in `bench/results.json`).

| workload | reqs | dream hit | reactive hit | dream lat | reactive lat | formed | popped | wasted | accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shopping | 666 | 0.560 | 0.928 | 10.12 | 3.09 | 1544 | 373 | 73.1% | 0.242 |
| browsing | 1450 | 0.562 | 0.903 | 11.52 | 3.80 | 3001 | 815 | 78.8% | 0.272 |
| api_flow | 636 | 0.631 | 0.931 | 8.02 | 2.31 | 1643 | 401 | 75.6% | 0.244 |
| random_walk | 907 | 0.025 | 0.248 | 9.77 | 7.77 | 3390 | 23 | 99.3% | 0.007 |

**Read this honestly: dreaming alone loses to a warm reactive cache on
these workloads.** A shared LRU that has seen the training traffic already
holds the popular keys; per-session dreams mostly re-derive them at extra
compute cost, and ~3/4 of dream compute evaporates. `random_walk` is
adversarial (uniform random keys, no structure) and prediction fails there
exactly as it should: 2.5% hits, 99.3% wasted.

Budget sweep (shopping): budget 25 → accuracy 0.360, wasted 55.2%;
budget 50 → 0.296 / 63.1%; budget 100 → 0.242 / 73.1%; budget 200 →
0.210 / 77.6%. Smaller budgets dream only the surest predictions: less
waste, fewer hits. Budget 10 forms no dreams at all (mean compute cost
exceeds it) — the budget is a real constraint, not decoration.

Where dreaming should win, and what this example does not yet prove:
cold caches and deploys (no warm LRU), first-touch latency on predictable
funnels, per-user/personalised responses a shared cache cannot hold, and
dreaming *on top of* a reactive cache rather than instead of it. Those are
the future-work experiments below, not claims.

## Design

- `dreamcache/predictor.py` — order-2 Markov + strict backoff + sequence
  mining; deterministic tie-breaks; probabilities never invent mass.
- `dreamcache/engine.py` — dream lifecycle, hard budget cap (mean-cost
  estimate, actual charged after), TTL evaporation, prefix invalidation,
  exact accounting invariant
  `formed = popped + evaporated + invalidated + live`.
- `dreamcache/server.py` — stdlib HTTP gateway, dream or reactive mode,
  `X-Dream` header, `/__dream/stats`, invalidation endpoint.
- `dreamcache/workloads.py` — synthetic shopping / browsing / api_flow /
  random_walk session generators, deterministic per seed.
- `SPEC.md` — DREAM-0001: prediction model, lifecycle, budget accounting,
  INV/ACK invalidation protocol, security considerations.

## Honest limits

- Synthetic workloads only; real traffic is messier and prediction
  quality is bounded by session structure. Random traffic defeats it.
- Dreaming alone loses to a warm reactive cache in our own benchmark
  (above). The accounting is the point: you can see exactly what
  speculation costs.
- Single process, in-memory dreams, no persistence, no auth; shareable
  dreams must never hold personalised responses (see SPEC security §).
- Compute cost is abstract units from a simulated origin, not measured
  production latency. Python reference implementation.

## What it could become

- Dream-on-top-of-cache hybrid benchmark (reactive hits first, dreams for
  the long tail and cold starts).
- Per-user dream spaces with privacy isolation; session-poisoning defence.
- Learned sequence models behind the same predictor interface; accuracy
  feedback that adapts budget per route.
- Multi-node dream sharing over the INV/ACK protocol; dream placement
  near the edge, invalidation from the origin.
- Energy-aware dreaming: only dream when idle power is genuinely free.

## Licence

MIT. Research example — measure before you speculate in production.

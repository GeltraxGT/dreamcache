# DREAM-0001: DreamCache — Speculative Precomputation for Session Requests

```
Status:       Experimental (reference implementation in this repository)
Category:     Informational / Experimental
Version:      1
```

## Abstract

DreamCache is a speculative backend: instead of waiting for a client's next
request, the server *dreams* — it predicts likely next requests from observed
session patterns, precomputes their responses during idle time under a hard
compute budget, and serves the real request from the dream when the prediction
is right. Wrong dreams are wasted work. This document specifies the prediction
model, the dream lifecycle, budget accounting, and a dream invalidation
protocol (INV/ACK), and states the honest limits of the approach: every dream
is accounted (formed / popped / evaporated / invalidated), wasted compute is
measured, not hidden, and on adversarial (unpredictable) workloads the correct
outcome is a low hit rate reported plainly.

The key words **MUST**, **MUST NOT**, **SHOULD**, **SHOULD NOT**, and **MAY**
in this document are to be interpreted as described in RFC 2119.

## 1. Terminology

- **Request key** — a string path identifying a request, e.g. `/products/42`,
  `/cart`, `/checkout`. Keys are opaque strings; the only structure this
  specification assumes is that a *prefix* of a key is meaningful for
  invalidation (see §6).
- **Session** — an ordered sequence of request keys from one client.
- **Origin** — the expensive computation that produces a response for a key.
  `compute(key) -> (value, cost_units)`.
- **Dream** — a precomputed response for a predicted future request key,
  produced before that request arrives and charged against the dream budget.
- **Dream cycle** — one round of prediction + precomputation, normally
  triggered after a real request is served.
- **Budget** — the maximum dream compute units allowed per dream cycle. A hard
  cap, never a target.
- **Pop** — a dream is served to a real request (a hit).
- **Evaporate** — a dream expires, or its session ends, without being served.
  Its compute cost becomes wasted compute.
- **Invalidate** — a dream is dropped because its underlying data changed
  (see §6). Its compute cost also becomes wasted compute.
- **Cost units** — abstract units of origin compute. Implementations also
  record wall-clock milliseconds, but accounting and budgets are in units.

## 2. System overview

```
client ──request(key)──▶ DreamEngine ──hit──▶ serve dream (pop)
                              │
                              ├──miss──▶ origin compute ──▶ serve
                              │
                              └── after serving: dream cycle
                                    predict(session) → [(key, p), …]
                                    precompute within budget → store dreams
```

Dreams are stored keyed by request key and are **shareable across sessions**:
a dream formed while serving one session MAY pop for a different session.
Accounting is therefore global, not per-session. A consequence is that dreams
MUST only be formed for responses that are safe to share (see §7).

## 3. Prediction model

### 3.1 Markov model with backoff

The predictor is an order-2 Markov model over request keys, with backoff:

1. **Order 2**: transitions observed after the exact last two keys of the
   session history, `P(next | k[n-1], k[n])`.
2. **Order 1**: if the order-2 context has no (or too few) observations, back
   off to `P(next | k[n])`.
3. **Global popularity**: if neither context is known, back off to the
   marginal frequency of each key across all observations.

`predict(session, k)` returns at most `k` `(key, probability)` pairs, sorted
by probability descending, with probabilities summing to at most 1.0. Ties
MUST be broken deterministically (the reference implementation breaks ties by
key name). The predictor MUST NOT use randomness: the same observation history
always yields the same predictions.

Every real request MUST be observed into the predictor, whether it popped a
dream or was computed by the origin. Predictions are only as honest as the
observations feeding them.

### 3.2 Sequence mining boost

In addition to Markov transitions, the predictor mines **frequent
subsequences**: contiguous key sequences whose support (number of sessions /
occurrences containing them) is at least 3. When a predicted key would
continue a mined pattern that matches the tail of the current session
history, its probability is boosted before ranking; probabilities are then
renormalised so they still sum to at most 1.0. The exact boost factor is
implementation-defined but MUST be documented in code, MUST be deterministic,
and MUST NOT reorder predictions in a way that depends on wall-clock time or
iteration order of an unordered container.

### 3.3 Cold start

With no observations, predictions are empty and no dreams form. With few
observations, backoff reaches global popularity quickly and predictions are
weak. This is expected behaviour, not a failure: DreamCache earns its hit
rate only after it has seen sessions. Implementations SHOULD expose predictor
statistics (sessions, observations, contexts, transitions) so cold start is
visible rather than mysterious.

## 4. Dream lifecycle

```
            dream cycle                real request for key
  (none) ───────────────▶ LIVE ─────────────────────────▶ POPPED
                            │
                            ├── TTL expiry / session end ─▶ EVAPORATED
                            └── INV covering key prefix ──▶ INVALIDATED
```

- A live dream stores: the precomputed value, its compute cost in units, an
  expiry time (`formation time + TTL`), and the invalidation watermark at
  formation time (see §6.4).
- **Pop**: when a real request arrives for a key with a live, unexpired,
  non-invalidated dream, the dream value is served, the dream is removed,
  `dreams_popped` increments, and the response is marked as dream-served
  (the reference server uses the header `X-Dream: hit`).
- **Evaporate**: expired dreams are removed lazily on access or on the next
  dream cycle. Their cost is added to wasted compute. Expiry is a safety
  bound on staleness as well as a memory bound; TTL SHOULD be short relative
  to how fast the underlying data changes.
- **Invalidate**: see §6.
- Every formed dream MUST eventually be accounted in exactly one terminal
  state: popped, evaporated, or invalidated. There is no silent drop path.
  In particular, replacing an existing live dream for the same key counts the
  replaced dream as evaporated (its compute was spent and never served).

## 5. Budget accounting

### 5.1 The budget rule

Each dream cycle has a budget `B` (compute units). The cycle:

1. Obtains predictions `[(key, p), …]` sorted by probability descending.
2. Estimates each candidate's compute cost. Cost is unknown before computing,
   so the estimate is the **mean observed compute cost** so far (or 1.0 unit
   before any observation). The estimate is predictor-independent: it does
   not depend on the key's probability.
3. Dreams greedily in probability order while the cumulative *estimated* cost
   fits within `B`.
4. Charges the *actual* cost of each dream formed to
   `dream_compute_units`.

The budget is a hard cap on the cycle's estimated spend. Because actual costs
can differ from the estimate, a cycle's actual spend MAY exceed `B` by the
estimation error of the last dream(s); implementations MUST document this and
MUST NOT start a new dream once cumulative estimated cost would exceed `B`.
Setting `B = 0` MUST disable dreaming entirely.

### 5.2 Statistics

Implementations MUST expose at least:

| Statistic | Definition |
|---|---|
| `requests` | Real requests served. |
| `dream_hits` | Requests served from a dream (= dreams popped). |
| `origin_fetches` | Requests computed by the origin. |
| `dreams_formed` | Dreams created. |
| `dreams_popped` | Dreams served. |
| `dreams_evaporated` | Dreams expired / session-ended / replaced unserved. |
| `dreams_invalidated` | Dreams dropped by invalidation. |
| `dream_compute_units` | Total actual cost of all dreams formed. |
| `wasted_compute_units` | Cost of evaporated + invalidated dreams. |
| `hit_rate` | `dream_hits / requests` (0.0 if no requests). |
| `dream_accuracy` | `dreams_popped / dreams_formed` (0.0 if none formed). |
| `budget` | Configured per-cycle budget. |
| `live_dreams` | Dreams currently stored and unexpired. |

`hit_rate` and `dream_accuracy` measure different things and both MUST be
reported: a system can have a high hit rate by dreaming extravagantly (low
accuracy, high waste) or high accuracy by dreaming almost never (low hit
rate). Honest reporting shows the trade-off, including
`wasted_compute_units` as a share of `dream_compute_units`.

## 6. Dream invalidation protocol

Dreams are precomputed from data that can change. When it changes, affected
dreams MUST be dropped before they can be served stale. In a single process
this is a direct `invalidate(prefix)` call; across processes (multiple
gateways, a separate writer service) it is the INV/ACK protocol below.

### 6.1 Messages

An **INV** message instructs a receiver to drop every live dream whose key
starts with `prefix`:

```json
{
  "type": "INV",
  "prefix": "/products/",
  "epoch": 7,
  "seq": 1042,
  "origin": "writer-3",
  "issued_at": 1765570000.0
}
```

| Field | Meaning |
|---|---|
| `type` | The literal string `"INV"`. |
| `prefix` | Key prefix to invalidate. Matching is exact string-prefix on the request key. Senders SHOULD use segment-boundary prefixes (e.g. `/products/`, not `/prod`) unless they intend the wider match. |
| `epoch` | Fencing epoch of the origin (see §6.3). |
| `seq` | Per-origin, per-epoch sequence number, strictly increasing by 1 per INV issued. |
| `origin` | Identifier of the issuing writer/gateway. |
| `issued_at` | Wall-clock issue time, for diagnostics only. Ordering MUST NOT depend on it (clocks skew). |

An **ACK** message confirms application:

```json
{
  "type": "ACK",
  "epoch": 7,
  "seq": 1042,
  "origin": "writer-3",
  "applied": 13
}
```

`applied` is the number of live dreams dropped by this INV. A receiver MUST
send ACK only **after** the matching dreams are dropped **and** the
tombstone (§6.4) is recorded, so an ACK means "no dream formed before this
INV for this prefix can be served here any more", not merely "message
received".

### 6.2 Ordering and delivery

- Delivery is **at-least-once**: senders retry unACKed INVs. Receivers MUST
  therefore apply INVs idempotently and deduplicate by `(origin, epoch,
  seq)`; re-applying an INV drops zero additional dreams and is ACKed again.
- Within one `(origin, epoch)`, INVs are ordered by `seq`. A receiver that
  observes a gap (`seq` jumps by more than 1) SHOULD request retransmission
  or buffer briefly, but MUST NOT serve dreams that a missing INV might
  cover if it cannot bound the gap — when in doubt, drop matching dreams for
  the prefixes it knows are affected and treat unknown coverage as stale
  (fail closed, §6.4).
- Across different origins there is no total order. Concurrent INVs from
  different origins for overlapping prefixes are safe because invalidation is
  monotone: dropping a dream twice is a no-op, and tombstones only advance.
  There is no "un-invalidate" message.

### 6.3 Epochs and fencing

`epoch` fences off stale senders. An origin increments its epoch whenever it
restarts or loses its sequence state, and a coordinating authority (or the
origin's own durable store) ensures epochs never repeat for the same origin.
A receiver MUST ignore INVs whose epoch is older than the newest epoch it
has seen from that origin: a partitioned, pre-restart writer MUST NOT be able
to invalidate (or, by its silence, appear to validate) dreams in the new
epoch. Sequence numbers restart at 1 in each epoch; `(origin, epoch, seq)`
is the unique message identity.

### 6.4 Stale-dream safety

The dangerous race is a dream *computed from old data* becoming live *after*
the INV that should have killed it:

```
t1  dream cycle starts computing /products/42   (reads old price)
t2  writer updates price, sends INV /products/ seq=1042
t3  gateway drops live /products/* dreams, records tombstone, ACKs
t4  dream computation finishes, stores dream for /products/42  ← stale!
t5  request /products/42 pops the stale dream                  ← bug
```

To prevent this, every dream carries a **watermark**: the set of
`(origin, epoch, seq)` invalidation high-water marks in effect when its
computation *started*. Receivers maintain **tombstones**: for each prefix,
the highest `(epoch, seq)` INV applied for that prefix (per origin). Rules:

1. A dream whose computation started before an INV covering its key was
   applied MUST be discarded on completion if that INV's `(epoch, seq)` is
   newer than the dream's watermark for that origin. Discarded dreams count
   as invalidated, with their cost in wasted compute.
2. A dream MUST NOT be served if a tombstone covering its key is newer than
   its watermark, even if it is still physically stored (defence in depth:
   check at pop time, not only at store time).
3. Tombstones MUST be retained at least as long as any dream formed before
   them could still be live or in flight — i.e. at least `TTL + maximum
   dream compute time`. After that they MAY be garbage-collected.
4. If a receiver cannot determine whether a dream is stale (e.g. a sequence
   gap, §6.2), it MUST treat the dream as stale: serve from origin, count
   the dream invalidated. Availability of the *dream* is never worth serving
   wrong data; the origin path is always correct.

With these rules, the guarantee is: **once an INV is ACKed, no dream formed
from data older than that INV will be served by that receiver.** Dreams
formed *after* the INV, from new data, are unaffected and may pop normally.
Note the guarantee is per-receiver and starts at ACK, not at issue: during
the propagation window, another gateway may still pop a pre-INV dream. TTL
bounds that window's damage; it does not eliminate it (see §8).

## 7. Security considerations

- **Prediction privacy.** Session patterns are behavioural data. Predictor
  state reveals what clients tend to request next; dream contents reveal what
  the server expects. Predictor state and stats endpoints MUST be treated as
  sensitive operational data, not public telemetry.
- **Shareable dreams and personalisation.** Because dreams are shareable
  across sessions (§2), a dream MUST NOT contain per-user data (account
  pages, personalised prices, anything behind authentication) unless the key
  itself is scoped per-user and the dream store enforces that scoping.
  Dreaming a personalised response into a shared slot is a data leak.
- **Cache poisoning via crafted sessions.** An attacker who can drive
  sessions can train the predictor to dream attacker-chosen keys, wasting
  budget (denial of wallet / compute) or crowding out legitimate dreams.
  Budget caps bound the damage per cycle; operators SHOULD also bound total
  dream compute per unit time and monitor `dream_accuracy` for collapse.
- **Budget as an amplification surface.** One cheap request triggers a dream
  cycle costing up to `B` units. `B` MUST be set with this amplification in
  mind, and dream cycles SHOULD be rate-limited per session.
- **Invalidation authority.** INV is a destructive operation: a forged
  `INV prefix=/` flushes every dream (availability/DoS), and a suppressed INV
  serves stale data (integrity). INV/ACK channels MUST be authenticated and
  authorised; prefix scope SHOULD be limited per origin to the key space that
  origin owns.
- **Timing side channel.** A dream hit is measurably faster than an origin
  fetch, so response timing reveals whether a key was predicted — and
  therefore something about other sessions' behaviour. Where that matters,
  do not dream for sensitive keys.
- **Stats endpoints.** Hit rate, accuracy, and waste counters leak workload
  shape. Expose them to operators, not to the public internet.

## 8. Honest limits

- **Synthetic workloads are synthetic.** The reference workloads (shopping,
  browsing, api-flow, random-walk) are generated session patterns, labelled
  synthetic everywhere they appear. Numbers measured on them demonstrate the
  mechanism and the accounting; they do not predict production hit rates.
- **Unpredictable traffic stays unpredictable.** On a random-walk workload
  the correct result is a low hit rate, collapsed dream accuracy, and
  mostly-wasted dream compute. The
  system's job there is to *measure* the failure and let the budget bound its
  cost, not to pretend otherwise.
- **Markov order 2 is a small model.** It captures local sequence structure,
  not intent, seasonality, or cross-session campaigns. Longer-range structure
  needs a different predictor; the lifecycle, budget, and invalidation rules
  in this document are predictor-agnostic.
- **Wasted compute is real energy.** Every evaporated or invalidated dream
  burned origin compute for nothing. DreamCache trades compute for latency;
  whether that trade is worth it depends on the measured accuracy and the
  cost of latency in the deployment, and the counters in §5.2 exist so that
  decision is made with numbers.
- **Cost estimates are estimates.** Budget enforcement uses mean observed
  cost (§5.1); workloads with wildly varying per-key costs will overshoot or
  undershoot the budget in actual units.
- **Invalidation is eventually consistent across receivers.** The §6.4
  guarantee holds per receiver after ACK. Between a data change and the last
  ACK, some gateway may serve a stale dream; TTL is the backstop, not a
  proof.
- **Latency units are abstract.** Benchmarks in this repository model a
  dream hit as 1 latency unit and an origin fetch as its cost units. That is
  a model for comparing policies, not a measurement of any real network.
- **Cold start is real.** A fresh engine dreams nothing useful until it has
  observed sessions (§3.3). Restarting loses predictor state unless an
  implementation persists it (the reference implementation does not).

## 9. References

- RFC 2119 — Key words for use in RFCs to Indicate Requirement Levels.
- `CONTRACT.md` in this repository — the binding build contract this
  specification was written against (slices A/B/C).
- `dreamcache/` — reference implementation (predictor, engine, server).
- `bench/benchmark.py` — dream vs. reactive-cache benchmark on labelled
  synthetic workloads.

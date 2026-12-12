"""DreamEngine: speculative precomputation with honest accounting.

The engine serves requests either from a *dream* (a response precomputed
before the request arrived) or from the origin ``compute`` callable.  After
every request it runs a dream cycle: it asks the predictor what this session
is likely to request next and precomputes the top predictions, charging
each dream against a per-cycle budget.

Dream lifecycle and accounting
------------------------------
Every formed dream ends in exactly one of three ways, and is counted:

* **popped** -- a real request for its key arrived while it was live and
  was served from the dream (a hit);
* **evaporated** -- it expired (``ttl`` elapsed, checked lazily on every
  access), or the session whose cycle formed it ended;
* **invalidated** -- :meth:`DreamEngine.invalidate` dropped it by prefix.

Invariant: ``formed == popped + evaporated + invalidated + live``.
``wasted_compute_units`` is the summed cost of evaporated + invalidated
dreams; ``dream_accuracy = popped / formed`` (0.0 when none formed).

Dreams are stored by key and are shareable across sessions: a dream formed
during one session's cycle can pop for another session's request.  The
originating session is remembered only so that ``end_session`` can
evaporate that session's still-live dreams.  Accounting is global.

Budget and the cost estimate
----------------------------
``budget`` is a hard cap on the *expected* dream compute per cycle.
A dream's true cost is only known after computing it, so before computing,
each candidate is charged an estimate: the mean of all compute costs
observed so far (origin fetches and dreams alike), or 1.0 before anything
has been computed.  Candidates are considered in predicted-probability
order and dreamed greedily while ``spent_this_cycle + estimate <= budget``,
where ``spent_this_cycle`` is the *actual* cost of dreams already formed in
the cycle.  The estimate is recomputed after each dream, so an unexpectedly
expensive dream immediately shrinks what the rest of the cycle may attempt;
the only way actual spend can pass the budget is the final dream of a cycle
costing more than its estimate, and no further dream is attempted after
that.  Keys that already have a live dream are skipped for free.
"""

import time
from dataclasses import dataclass

from .predictor import Predictor

#: How many top predictions a dream cycle considers.  The budget, not this
#: number, is the real limit; it just bounds the candidate list.
CANDIDATES_PER_CYCLE = 5


@dataclass
class _Dream:
    value: object
    cost: float
    expiry: float
    origin_session: object


class DreamEngine:
    """Speculative request engine: predict, precompute, account."""

    def __init__(self, compute, budget=100, ttl=30.0, clock=None, predictor=None):
        """Create an engine.

        ``compute(key) -> (value, cost_units)`` is the expensive origin
        computation.  ``budget`` caps expected dream compute units per
        cycle.  ``ttl`` is how many seconds a dream stays live.  ``clock``
        is a callable returning float seconds (injectable for tests;
        defaults to :func:`time.monotonic`).  ``predictor`` may inject a
        pre-trained :class:`~dreamcache.predictor.Predictor`; a fresh
        order-2 predictor is created otherwise.  Either way it is exposed
        as ``engine.predictor`` so callers can train it on past sessions.
        """
        if budget < 0:
            raise ValueError("budget must be >= 0, got %r" % (budget,))
        if ttl < 0:
            raise ValueError("ttl must be >= 0, got %r" % (ttl,))
        self._compute = compute
        self.budget = budget
        self.ttl = ttl
        self._clock = clock if clock is not None else time.monotonic
        self.predictor = predictor if predictor is not None else Predictor(order=2)

        self._dreams = {}  # key -> _Dream
        self._requests = 0
        self._dream_hits = 0
        self._origin_fetches = 0
        self._formed = 0
        self._popped = 0
        self._evaporated = 0
        self._invalidated = 0
        self._dream_compute_units = 0
        self._wasted_compute_units = 0
        # Running mean of observed compute costs, for budget estimates.
        self._cost_total = 0.0
        self._cost_count = 0

    # ------------------------------------------------------------------
    # Serving
    # ------------------------------------------------------------------
    def request(self, session_id, key):
        """Serve one request, from a dream if possible, else the origin.

        Returns ``{"value": ..., "source": "dream"|"origin", "key": key}``.
        The request is always observed into the predictor, and a dream
        cycle for the session runs afterwards.
        """
        self._sweep_expired()
        self._requests += 1
        dream = self._dreams.pop(key, None)
        if dream is not None:
            self._dream_hits += 1
            self._popped += 1
            value, source = dream.value, "dream"
        else:
            value, cost = self._compute(key)
            self._origin_fetches += 1
            self._observe_cost(cost)
            source = "origin"
        self.predictor.observe(session_id, key)
        self.dream_cycle(session_id)
        return {"value": value, "source": source, "key": key}

    # ------------------------------------------------------------------
    # Dreaming
    # ------------------------------------------------------------------
    def dream_cycle(self, session_id):
        """Precompute this session's top predicted next requests.

        Returns the keys dreamed this cycle, in prediction order.  Never
        lets the cycle's expected spend pass the budget (see module
        docstring for the estimate rule).
        """
        self._sweep_expired()
        dreamed = []
        spent = 0.0
        predictions = self.predictor.predict(
            session_id, k=CANDIDATES_PER_CYCLE
        )
        for key, _probability in predictions:
            if key in self._dreams:
                continue  # already dreamed and live; costs nothing
            estimate = self._estimated_cost()
            if spent + estimate > self.budget:
                break  # same estimate for every later candidate
            value, cost = self._compute(key)
            self._observe_cost(cost)
            spent += cost
            self._dreams[key] = _Dream(
                value=value,
                cost=cost,
                expiry=self._clock() + self.ttl,
                origin_session=session_id,
            )
            self._formed += 1
            self._dream_compute_units += cost
            dreamed.append(key)
        return dreamed

    def invalidate(self, prefix):
        """Drop live dreams whose key starts with ``prefix``.

        Returns how many were dropped; they count as invalidated and their
        cost as wasted.  Already-expired dreams evaporate first (they are
        not counted as invalidated).  An empty prefix drops everything.
        """
        self._sweep_expired()
        doomed = [key for key in self._dreams if key.startswith(prefix)]
        for key in doomed:
            dream = self._dreams.pop(key)
            self._invalidated += 1
            self._wasted_compute_units += dream.cost
        return len(doomed)

    def end_session(self, session_id):
        """End a session: its still-live dreams evaporate.

        Dreams are shareable, so only dreams formed during this session's
        cycles evaporate; dreams other sessions formed stay live.  The
        predictor forgets the session's history (its learned tables stay).
        """
        self._sweep_expired()
        doomed = [
            key
            for key, dream in self._dreams.items()
            if dream.origin_session == session_id
        ]
        for key in doomed:
            dream = self._dreams.pop(key)
            self._evaporated += 1
            self._wasted_compute_units += dream.cost
        self.predictor.end_session(session_id)

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------
    def stats(self):
        """Return global accounting (expired dreams evaporate first)."""
        self._sweep_expired()
        return {
            "requests": self._requests,
            "dream_hits": self._dream_hits,
            "origin_fetches": self._origin_fetches,
            "dreams_formed": self._formed,
            "dreams_popped": self._popped,
            "dreams_evaporated": self._evaporated,
            "dreams_invalidated": self._invalidated,
            "dream_compute_units": self._dream_compute_units,
            "wasted_compute_units": self._wasted_compute_units,
            "hit_rate": (
                self._dream_hits / self._requests if self._requests else 0.0
            ),
            "dream_accuracy": (
                self._popped / self._formed if self._formed else 0.0
            ),
            "budget": self.budget,
            "live_dreams": len(self._dreams),
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _estimated_cost(self):
        """Mean observed compute cost, or 1.0 before any computation."""
        if self._cost_count == 0:
            return 1.0
        return self._cost_total / self._cost_count

    def _observe_cost(self, cost):
        self._cost_total += cost
        self._cost_count += 1

    def _sweep_expired(self):
        """Evaporate dreams whose ttl has elapsed (lazy expiry)."""
        now = self._clock()
        expired = [
            key for key, dream in self._dreams.items() if dream.expiry <= now
        ]
        for key in expired:
            dream = self._dreams.pop(key)
            self._evaporated += 1
            self._wasted_compute_units += dream.cost

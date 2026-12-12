"""Next-request prediction for DreamCache.

The predictor is an order-``n`` Markov model (``n`` is 1 or 2) over request
keys, with strict backoff:

1. order-2 context ``(history[-2], history[-1])`` if it was ever observed
   (only when ``order == 2`` and the history has at least two keys);
2. otherwise the order-1 context ``history[-1]`` if it was ever observed;
3. otherwise global popularity (every observed key, by frequency).

The first level that has data supplies the whole distribution; levels are
not interpolated.  Probabilities therefore always sum to at most 1.0 after
the top-``k`` cut.

Sequence mining
---------------
On top of the Markov distribution, frequent *contiguous subsequences* boost
the predictions that continue them.  The mined patterns are one key longer
than the Markov context, so they carry information the Markov model cannot
see:

* ``order == 2``: patterns are 4-grams ``(a, b, c, d)``.  If the current
  history ends with ``(a, b, c)`` and the pattern's support (its occurrence
  count across all observed sessions) is >= 3, the score of continuation
  ``d`` is multiplied by :data:`MINING_BOOST`.
* ``order == 1``: patterns are trigrams ``(a, b, c)``; a history ending
  with ``(a, b)`` boosts ``c`` the same way.

After boosting, scores are renormalised so their total equals the total of
the un-boosted distribution (1.0 before the top-``k`` cut): mining
redistributes probability mass toward mined continuations, it never creates
mass.  A mined continuation is always already present in the Markov
distribution (the pattern was observed, so its last step was too), so mining
only re-ranks candidates, never invents them.

Everything is deterministic: no randomness anywhere, and ties in the final
ranking are broken by key name (ascending).
"""

from collections import Counter

#: Minimum occurrence count for a mined subsequence to count as frequent.
MIN_SUPPORT = 3

#: Score multiplier applied to a continuation of a frequent subsequence.
MINING_BOOST = 1.5


class Predictor:
    """Markov next-key predictor with backoff and sequence-mining boost."""

    def __init__(self, order=2):
        """Create a predictor.  ``order`` is the Markov order: 1 or 2."""
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2, got %r" % (order,))
        self.order = order
        # Live session histories: session_id -> [key, ...].  Learned tables
        # below survive end_session(); only the live history is dropped.
        self._sessions = {}
        self._seen_sessions = set()
        self._observations = 0
        self._transitions = 0
        self._global = Counter()
        self._order1 = {}  # key -> Counter(next_key)
        self._order2 = {}  # (key, key) -> Counter(next_key)
        # Mined contiguous subsequences of length order + 2:
        # tuple(keys) -> occurrence count (support).
        self._patterns = Counter()

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def observe(self, session_id, key):
        """Record one real request ``key`` in session ``session_id``."""
        history = self._sessions.setdefault(session_id, [])
        self._seen_sessions.add(session_id)
        self._observations += 1
        self._global[key] += 1
        if history:
            self._transitions += 1
            self._order1.setdefault(history[-1], Counter())[key] += 1
            if self.order == 2 and len(history) >= 2:
                context = (history[-2], history[-1])
                self._order2.setdefault(context, Counter())[key] += 1
        history.append(key)
        pattern_len = self.order + 2
        if len(history) >= pattern_len:
            self._patterns[tuple(history[-pattern_len:])] += 1

    def end_session(self, session_id):
        """Forget the live history of ``session_id`` (learned tables stay).

        Ending an unknown session is a no-op.  Reusing the id afterwards
        starts a fresh history.
        """
        self._sessions.pop(session_id, None)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, session_id, k=3):
        """Predict the next key for a live session.

        Returns a list of ``(key, probability)`` pairs, probability
        descending, ties broken by key name, probabilities summing to at
        most 1.0.  An unknown or ended session predicts from global
        popularity.
        """
        return self.predict_after(self._sessions.get(session_id, []), k=k)

    def predict_after(self, history, k=3):
        """Predict the next key after an explicit ``history`` list of keys.

        Same return contract as :meth:`predict`.  ``k <= 0`` returns ``[]``.
        """
        if k <= 0:
            return []
        history = list(history)
        counter = self._backoff_counter(history)
        if not counter:
            return []
        total = float(sum(counter.values()))
        scores = {key: count / total for key, count in counter.items()}
        self._apply_mining_boost(history, scores)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    def _backoff_counter(self, history):
        """Return the transition counter for the deepest known context."""
        if self.order == 2 and len(history) >= 2:
            counter = self._order2.get((history[-2], history[-1]))
            if counter:
                return counter
        if history:
            counter = self._order1.get(history[-1])
            if counter:
                return counter
        return self._global

    def _apply_mining_boost(self, history, scores):
        """Boost continuations of frequent subsequences, in place.

        See the module docstring for the exact rule.  Scores are
        renormalised afterwards so the total mass is unchanged.
        """
        prefix_len = self.order + 1
        if len(history) < prefix_len:
            return
        prefix = tuple(history[-prefix_len:])
        boosted = False
        for key in list(scores):
            support = self._patterns.get(prefix + (key,), 0)
            if support >= MIN_SUPPORT:
                scores[key] *= MINING_BOOST
                boosted = True
        if boosted:
            mass = sum(scores.values())
            if mass > 0:
                for key in scores:
                    scores[key] /= mass

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def stats(self):
        """Return learning statistics.

        ``sessions`` counts distinct session ids ever observed (ended ones
        included), ``observations`` every observed request, ``contexts``
        the distinct Markov contexts stored (order-1 plus, for order 2,
        order-2), and ``transitions`` the observed requests that had a
        predecessor in their session.
        """
        return {
            "sessions": len(self._seen_sessions),
            "observations": self._observations,
            "contexts": len(self._order1) + len(self._order2),
            "transitions": self._transitions,
        }

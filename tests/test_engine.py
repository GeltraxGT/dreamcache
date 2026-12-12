"""Tests for dreamcache.engine.  Deterministic: injected clock, stub compute."""

import unittest

from dreamcache.engine import DreamEngine
from dreamcache.predictor import Predictor


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class StubCompute:
    """compute(key) -> (value, cost) with per-key costs and a call log."""

    def __init__(self, costs=None, default_cost=10):
        self.costs = costs or {}
        self.default_cost = default_cost
        self.calls = []

    def __call__(self, key):
        self.calls.append(key)
        return ("value:" + key, self.costs.get(key, self.default_cost))


def train(engine, sessions):
    for index, session in enumerate(sessions):
        session_id = "train-%d" % index
        for key in session:
            engine.predictor.observe(session_id, key)
        engine.predictor.end_session(session_id)


def make_engine(budget=100, ttl=30.0, costs=None, default_cost=10):
    clock = FakeClock()
    compute = StubCompute(costs=costs, default_cost=default_cost)
    engine = DreamEngine(compute, budget=budget, ttl=ttl, clock=clock)
    return engine, compute, clock


class EngineTestCase(unittest.TestCase):
    def assertAccountingInvariant(self, engine):
        stats = engine.stats()
        self.assertEqual(
            stats["dreams_formed"],
            stats["dreams_popped"]
            + stats["dreams_evaporated"]
            + stats["dreams_invalidated"]
            + stats["live_dreams"],
        )
        return stats


class TestConstruction(EngineTestCase):
    def test_negative_budget_or_ttl_rejected(self):
        compute = StubCompute()
        with self.assertRaises(ValueError):
            DreamEngine(compute, budget=-1)
        with self.assertRaises(ValueError):
            DreamEngine(compute, ttl=-0.5)

    def test_initial_stats_are_zero(self):
        engine, _, _ = make_engine(budget=42)
        self.assertEqual(
            engine.stats(),
            {
                "requests": 0,
                "dream_hits": 0,
                "origin_fetches": 0,
                "dreams_formed": 0,
                "dreams_popped": 0,
                "dreams_evaporated": 0,
                "dreams_invalidated": 0,
                "dream_compute_units": 0,
                "wasted_compute_units": 0,
                "hit_rate": 0.0,
                "dream_accuracy": 0.0,
                "budget": 42,
                "live_dreams": 0,
            },
        )

    def test_default_clock_smoke(self):
        engine = DreamEngine(StubCompute(), budget=0)
        result = engine.request("s", "/a")
        self.assertEqual(result["source"], "origin")

    def test_injected_predictor_is_used(self):
        predictor = Predictor()
        for index in range(3):
            predictor.observe("t%d" % index, "/a")
            predictor.observe("t%d" % index, "/b")
            predictor.end_session("t%d" % index)
        engine = DreamEngine(
            StubCompute(), budget=10, clock=FakeClock(), predictor=predictor
        )
        self.assertIs(engine.predictor, predictor)
        self.assertEqual(engine.request("s", "/a")["source"], "origin")
        self.assertEqual(engine.request("s", "/b")["source"], "dream")


class TestRequestAndHit(EngineTestCase):
    def test_miss_dreams_then_hit_exact_accounting(self):
        engine, compute, _ = make_engine(budget=10, ttl=1000.0)
        train(engine, [["/a", "/b", "/c"]] * 3)

        first = engine.request("s", "/a")
        self.assertEqual(
            first, {"value": "value:/a", "source": "origin", "key": "/a"}
        )
        # The cycle after /a dreamed /b (budget 10 fits exactly one dream).
        second = engine.request("s", "/b")
        self.assertEqual(
            second, {"value": "value:/b", "source": "dream", "key": "/b"}
        )
        # /b was computed once, as a dream; the hit did not recompute it.
        # The cycle after /b dreamed /c, which now evaporates at session end.
        self.assertEqual(compute.calls, ["/a", "/b", "/c"])
        engine.end_session("s")
        self.assertEqual(
            engine.stats(),
            {
                "requests": 2,
                "dream_hits": 1,
                "origin_fetches": 1,
                "dreams_formed": 2,
                "dreams_popped": 1,
                "dreams_evaporated": 1,
                "dreams_invalidated": 0,
                "dream_compute_units": 20,
                "wasted_compute_units": 10,
                "hit_rate": 0.5,
                "dream_accuracy": 0.5,
                "budget": 10,
                "live_dreams": 0,
            },
        )

    def test_request_always_observes_into_predictor(self):
        engine, _, _ = make_engine(budget=0)  # no dreaming, pure learning
        engine.request("s", "/a")
        engine.request("s", "/b")
        stats = engine.predictor.stats()
        self.assertEqual(stats["observations"], 2)
        self.assertEqual(stats["transitions"], 1)
        self.assertEqual(
            engine.predictor.predict_after(["/a"]), [("/b", 1.0)]
        )
        self.assertEqual(engine.stats()["dreams_formed"], 0)

    def test_dream_is_shareable_across_sessions(self):
        engine, _, _ = make_engine(budget=10)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        self.assertEqual(engine.dream_cycle("s1"), ["/b"])
        # A different session pops s1's dream.
        self.assertEqual(engine.request("s2", "/b")["source"], "dream")
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dream_hits"], 1)
        self.assertEqual(stats["dreams_popped"], 1)

    def test_live_dream_is_not_reformed(self):
        engine, compute, _ = make_engine(budget=100)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        self.assertEqual(engine.dream_cycle("s1"), ["/b"])
        self.assertEqual(engine.dream_cycle("s1"), [])
        engine.predictor.observe("s2", "/a")
        self.assertEqual(engine.dream_cycle("s2"), [])
        self.assertEqual(compute.calls, ["/b"])
        self.assertEqual(engine.stats()["dreams_formed"], 1)


class TestBudget(EngineTestCase):
    def test_greedy_cycle_stops_at_budget(self):
        engine, _, _ = make_engine(budget=25)
        train(engine, [["/a", "/b"], ["/a", "/c"], ["/a", "/d"], ["/a", "/e"]])
        engine.predictor.observe("s", "/a")
        # Equal probabilities, key order; each dream costs 10, so the
        # 25-unit budget fits two dreams (20) but not a third (30).
        self.assertEqual(engine.dream_cycle("s"), ["/b", "/c"])
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_formed"], 2)
        self.assertEqual(stats["dream_compute_units"], 20)
        self.assertLessEqual(stats["dream_compute_units"], 25)

    def test_higher_probability_dreamed_first(self):
        engine, _, _ = make_engine(budget=15)
        train(engine, [["/a", "/c"]] * 3 + [["/a", "/b"]])
        engine.predictor.observe("s", "/a")
        # /c (0.75) before /b (0.25); budget fits only one 10-unit dream.
        self.assertEqual(engine.dream_cycle("s"), ["/c"])

    def test_zero_budget_dreams_nothing(self):
        engine, compute, _ = make_engine(budget=0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s", "/a")
        self.assertEqual(engine.dream_cycle("s"), [])
        self.assertEqual(compute.calls, [])

    def test_estimate_from_mean_observed_cost_blocks_cycle(self):
        # Origin cost 100 observed -> estimate 100 > budget 50 -> no dream,
        # even though the initial estimate (1.0) would have fit.
        engine, _, _ = make_engine(budget=50, default_cost=100)
        train(engine, [["/a", "/b"]] * 3)
        self.assertEqual(engine.request("s", "/a")["source"], "origin")
        stats = engine.stats()
        self.assertEqual(stats["dreams_formed"], 0)
        self.assertEqual(stats["live_dreams"], 0)

    def test_mean_estimate_admits_expected_spend_up_to_budget(self):
        engine, _, _ = make_engine(budget=65, default_cost=30)
        train(engine, [["/a", "/b"], ["/a", "/c"], ["/a", "/d"]])
        engine.request("s", "/a")  # origin cost 30 -> estimate 30
        # Two 30-unit dreams fit the 65 budget in expectation (60); a
        # third would take expected spend to 90.
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_formed"], 2)
        self.assertEqual(stats["dream_compute_units"], 60)

    def test_unexpectedly_expensive_dream_ends_cycle(self):
        # Estimate starts at 1.0, so /b is attempted; it actually costs
        # 100 against a budget of 10.  Actual spend now exceeds the budget,
        # so no further dream is attempted this cycle.
        engine, _, _ = make_engine(budget=10, costs={"/b": 100})
        train(engine, [["/a", "/b"], ["/a", "/c"]])
        engine.predictor.observe("s", "/a")
        self.assertEqual(engine.dream_cycle("s"), ["/b"])
        stats = engine.stats()
        self.assertEqual(stats["dreams_formed"], 1)
        self.assertEqual(stats["dream_compute_units"], 100)


class TestTtlEvaporation(EngineTestCase):
    def test_dream_hits_before_ttl(self):
        engine, _, clock = make_engine(budget=10, ttl=30.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        engine.dream_cycle("s1")
        clock.advance(29.0)
        self.assertEqual(engine.request("s2", "/b")["source"], "dream")

    def test_dream_evaporates_at_ttl_boundary(self):
        engine, _, clock = make_engine(budget=10, ttl=30.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        engine.dream_cycle("s1")
        clock.advance(30.0)  # expiry <= now: gone
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["live_dreams"], 0)
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["wasted_compute_units"], 10)
        self.assertEqual(stats["dream_accuracy"], 0.0)

    def test_expired_dream_is_not_served(self):
        engine, _, clock = make_engine(budget=10, ttl=30.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        engine.dream_cycle("s1")
        clock.advance(31.0)
        self.assertEqual(engine.request("s2", "/b")["source"], "origin")
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["wasted_compute_units"], 10)
        self.assertEqual(stats["dream_hits"], 0)

    def test_expired_dream_can_be_redreamed(self):
        engine, _, clock = make_engine(budget=10, ttl=10.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s", "/a")
        self.assertEqual(engine.dream_cycle("s"), ["/b"])
        clock.advance(11.0)
        self.assertEqual(engine.dream_cycle("s"), ["/b"])
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_formed"], 2)
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["live_dreams"], 1)

    def test_zero_ttl_dream_expires_immediately(self):
        engine, _, _ = make_engine(budget=10, ttl=0.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s", "/a")
        self.assertEqual(engine.dream_cycle("s"), ["/b"])
        stats = engine.stats()
        self.assertEqual(stats["live_dreams"], 0)
        self.assertEqual(stats["dreams_evaporated"], 1)


class TestInvalidation(EngineTestCase):
    def _engine_with_dreams(self):
        engine, _, _ = make_engine(
            budget=1000,
            costs={"/products/1": 10, "/products/2": 20, "/cart": 30},
        )
        train(
            engine,
            [["/a", "/products/1"], ["/a", "/products/2"], ["/a", "/cart"]],
        )
        engine.predictor.observe("s", "/a")
        dreamed = engine.dream_cycle("s")
        self.assertEqual(dreamed, ["/cart", "/products/1", "/products/2"])
        return engine

    def test_invalidate_by_prefix(self):
        engine = self._engine_with_dreams()
        self.assertEqual(engine.invalidate("/products/"), 2)
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_invalidated"], 2)
        self.assertEqual(stats["wasted_compute_units"], 30)  # 10 + 20
        self.assertEqual(stats["live_dreams"], 1)
        # An invalidated key misses; the surviving dream still hits.
        # (Checked in this order: the cycle after a hit may re-dream
        # invalidated keys, which is legitimate new dreaming.)
        self.assertEqual(
            engine.request("s3", "/products/1")["source"], "origin"
        )
        self.assertEqual(engine.request("s2", "/cart")["source"], "dream")
        self.assertEqual(engine.stats()["wasted_compute_units"], 30)

    def test_invalidate_no_match_and_empty_prefix(self):
        engine = self._engine_with_dreams()
        self.assertEqual(engine.invalidate("/nope"), 0)
        self.assertEqual(engine.invalidate(""), 3)
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["live_dreams"], 0)
        self.assertEqual(stats["dreams_invalidated"], 3)
        self.assertEqual(stats["wasted_compute_units"], 60)

    def test_expired_dreams_evaporate_rather_than_invalidate(self):
        engine, _, clock = make_engine(budget=10, ttl=10.0)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s", "/a")
        engine.dream_cycle("s")
        clock.advance(11.0)
        self.assertEqual(engine.invalidate("/b"), 0)
        stats = engine.stats()
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["dreams_invalidated"], 0)
        self.assertEqual(stats["wasted_compute_units"], 10)


class TestEndSession(EngineTestCase):
    def test_end_session_evaporates_only_own_dreams(self):
        engine, _, _ = make_engine(budget=100)
        train(engine, [["/a", "/b"], ["/x", "/y"]])
        engine.predictor.observe("s1", "/a")
        self.assertEqual(engine.dream_cycle("s1"), ["/b"])
        engine.predictor.observe("s2", "/x")
        self.assertEqual(engine.dream_cycle("s2"), ["/y"])

        engine.end_session("s1")
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["wasted_compute_units"], 10)
        self.assertEqual(stats["live_dreams"], 1)
        # s1's evaporated dream misses; s2's dream survives and can still
        # pop for a third session.  (Order matters: a cycle after a hit
        # may legitimately re-dream /b.)
        self.assertEqual(engine.request("s3", "/b")["source"], "origin")
        self.assertEqual(engine.request("s3", "/y")["source"], "dream")

    def test_end_unknown_session_is_noop(self):
        engine, _, _ = make_engine(budget=10)
        train(engine, [["/a", "/b"]] * 3)
        engine.predictor.observe("s1", "/a")
        engine.dream_cycle("s1")
        engine.end_session("ghost")
        stats = engine.stats()
        self.assertEqual(stats["live_dreams"], 1)
        self.assertEqual(stats["dreams_evaporated"], 0)


class TestAccuracyAndWasteMath(EngineTestCase):
    def test_mixed_pop_invalidate_evaporate(self):
        # Train: /a -> /b (3/4) or /d (1/4); /a,/b -> /c.
        engine, _, _ = make_engine(budget=20, ttl=1000.0)
        train(engine, [["/a", "/b", "/c"]] * 3 + [["/a", "/d"]])

        engine.request("s", "/a")  # origin; cycle dreams /b and /d
        engine.request("s", "/b")  # dream hit; cycle dreams /c
        self.assertEqual(engine.invalidate("/d"), 1)
        engine.end_session("s")  # /c evaporates

        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["dream_hits"], 1)
        self.assertEqual(stats["origin_fetches"], 1)
        self.assertEqual(stats["dreams_formed"], 3)
        self.assertEqual(stats["dreams_popped"], 1)
        self.assertEqual(stats["dreams_invalidated"], 1)
        self.assertEqual(stats["dreams_evaporated"], 1)
        self.assertEqual(stats["dream_compute_units"], 30)
        # Wasted = invalidated /d (10) + evaporated /c (10); popped /b
        # is not waste.
        self.assertEqual(stats["wasted_compute_units"], 20)
        self.assertEqual(stats["hit_rate"], 0.5)
        self.assertAlmostEqual(stats["dream_accuracy"], 1 / 3)
        self.assertEqual(stats["live_dreams"], 0)

    def test_all_wasted_accuracy_zero(self):
        engine, _, clock = make_engine(budget=40, ttl=10.0)
        train(
            engine,
            [["/a", "/b"], ["/a", "/c"], ["/a", "/d"], ["/a", "/e"]],
        )
        engine.predictor.observe("s", "/a")
        self.assertEqual(engine.dream_cycle("s"), ["/b", "/c", "/d", "/e"])
        self.assertEqual(engine.invalidate("/b"), 1)
        clock.advance(11.0)  # the other three expire
        stats = self.assertAccountingInvariant(engine)
        self.assertEqual(stats["dreams_formed"], 4)
        self.assertEqual(stats["dreams_popped"], 0)
        self.assertEqual(stats["dreams_invalidated"], 1)
        self.assertEqual(stats["dreams_evaporated"], 3)
        self.assertEqual(stats["dream_compute_units"], 40)
        self.assertEqual(stats["wasted_compute_units"], 40)
        self.assertEqual(stats["dream_accuracy"], 0.0)
        self.assertEqual(stats["hit_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()

"""Tests for dreamcache.predictor.  Deterministic, stdlib only."""

import unittest

from dreamcache.predictor import Predictor


def train(predictor, sessions):
    """Observe whole sessions, ending each one."""
    for index, session in enumerate(sessions):
        session_id = "train-%d" % index
        for key in session:
            predictor.observe(session_id, key)
        predictor.end_session(session_id)
    return predictor


class TestConstruction(unittest.TestCase):
    def test_order_must_be_1_or_2(self):
        Predictor(order=1)
        Predictor(order=2)
        Predictor()  # default order 2
        for bad in (0, 3, -1, "2"):
            with self.assertRaises(ValueError):
                Predictor(order=bad)

    def test_empty_predictor_predicts_nothing(self):
        predictor = Predictor()
        self.assertEqual(predictor.predict("nobody"), [])
        self.assertEqual(predictor.predict_after([]), [])
        self.assertEqual(predictor.predict_after(["/a", "/b"]), [])


class TestBackoff(unittest.TestCase):
    def test_global_popularity_for_empty_history(self):
        predictor = train(Predictor(), [["/a"], ["/a"], ["/a"], ["/b"]])
        self.assertEqual(
            predictor.predict_after([]),
            [("/a", 0.75), ("/b", 0.25)],
        )

    def test_unknown_session_uses_global_popularity(self):
        predictor = train(Predictor(), [["/a"], ["/a"], ["/b"]])
        predictions = predictor.predict("never-seen")
        self.assertEqual(predictions[0][0], "/a")
        self.assertAlmostEqual(predictions[0][1], 2 / 3)

    def test_unseen_last_key_backs_off_to_global(self):
        predictor = train(Predictor(), [["/a", "/b"], ["/a", "/b"]])
        predictions = predictor.predict_after(["/zzz"])
        self.assertEqual(predictions, [("/a", 0.5), ("/b", 0.5)])

    def test_order1_backoff_when_order2_context_unseen(self):
        # (/x, /a) was never a context, but /a -> /b and /a -> /c were seen.
        predictor = train(
            Predictor(order=2),
            [["/p", "/a", "/b"], ["/p", "/a", "/b"], ["/p", "/a", "/c"]],
        )
        predictions = predictor.predict_after(["/x", "/a"])
        self.assertEqual(predictions[0][0], "/b")
        self.assertAlmostEqual(predictions[0][1], 2 / 3)
        self.assertEqual(predictions[1][0], "/c")
        self.assertAlmostEqual(predictions[1][1], 1 / 3)

    def test_single_key_history_uses_order1(self):
        predictor = train(Predictor(order=2), [["/a", "/b"], ["/a", "/c"]])
        self.assertEqual(
            predictor.predict_after(["/a"]),
            [("/b", 0.5), ("/c", 0.5)],
        )

    def test_order2_context_is_more_specific_than_order1(self):
        sessions = [["/p", "/a", "/b"]] * 3 + [["/q", "/a", "/c"]] * 3
        predictor = train(Predictor(order=2), sessions)
        self.assertEqual(predictor.predict_after(["/p", "/a"]), [("/b", 1.0)])
        self.assertEqual(predictor.predict_after(["/q", "/a"]), [("/c", 1.0)])
        # An order-1 predictor cannot tell the two apart from /a alone
        # (a neutral prefix avoids the trigram mining boost).
        predictor1 = train(Predictor(order=1), sessions)
        self.assertEqual(
            predictor1.predict_after(["/z", "/a"]),
            [("/b", 0.5), ("/c", 0.5)],
        )

    def test_only_last_two_keys_form_the_context(self):
        predictor = train(
            Predictor(order=2),
            [["/p", "/a", "/b"]] * 2 + [["/q", "/a", "/c"]] * 2,
        )
        self.assertEqual(
            predictor.predict_after(["/anything", "/p", "/a"]),
            [("/b", 1.0)],
        )


class TestRanking(unittest.TestCase):
    def test_ties_broken_by_key_name(self):
        predictor = train(
            Predictor(),
            [["/a", "/zebra"], ["/a", "/apple"], ["/a", "/mango"]],
        )
        predictions = predictor.predict_after(["/a"])
        self.assertEqual(
            [key for key, _ in predictions], ["/apple", "/mango", "/zebra"]
        )
        for _, probability in predictions:
            self.assertAlmostEqual(probability, 1 / 3)

    def test_probabilities_descending_and_sum_at_most_one(self):
        predictor = train(
            Predictor(),
            [["/a", "/b"]] * 5 + [["/a", "/c"]] * 3 + [["/a", "/d"]] * 2,
        )
        predictions = predictor.predict_after(["/a"], k=10)
        probabilities = [p for _, p in predictions]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertLessEqual(sum(probabilities), 1.0 + 1e-12)
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_k_limits_results(self):
        predictor = train(
            Predictor(),
            [["/a", "/b"]] * 3 + [["/a", "/c"]] * 2 + [["/a", "/d"]],
        )
        self.assertEqual(len(predictor.predict_after(["/a"], k=2)), 2)
        self.assertEqual(len(predictor.predict_after(["/a"])), 3)  # default
        self.assertEqual(predictor.predict_after(["/a"], k=0), [])
        self.assertEqual(predictor.predict_after(["/a"], k=-1), [])


class TestSequenceMining(unittest.TestCase):
    """Frequent subsequences (support >= 3) boost their continuation."""

    def test_mined_pattern_flips_ranking_order2(self):
        # Context (/a, /b) overall prefers /d (4 vs 3), but the 4-gram
        # (/p, /a, /b, /c) is frequent, so after /p the boost flips /c
        # ahead: scores /c = 3/7 * 1.5, /d = 4/7, renormalised to
        # /c = 9/17, /d = 8/17.
        sessions = [["/p", "/a", "/b", "/c"]] * 3 + [["/q", "/a", "/b", "/d"]] * 4
        predictor = train(Predictor(order=2), sessions)

        boosted = predictor.predict_after(["/p", "/a", "/b"])
        self.assertEqual([key for key, _ in boosted], ["/c", "/d"])
        self.assertAlmostEqual(boosted[0][1], 9 / 17)
        self.assertAlmostEqual(boosted[1][1], 8 / 17)
        self.assertLessEqual(sum(p for _, p in boosted), 1.0 + 1e-12)

        # Same Markov context without the mined prefix: no boost.
        plain = predictor.predict_after(["/r", "/a", "/b"])
        self.assertEqual([key for key, _ in plain], ["/d", "/c"])
        self.assertAlmostEqual(plain[0][1], 4 / 7)
        self.assertAlmostEqual(plain[1][1], 3 / 7)

    def test_support_below_three_does_not_boost(self):
        sessions = [["/p", "/a", "/b", "/c"]] * 2 + [["/q", "/a", "/b", "/d"]] * 4
        predictor = train(Predictor(order=2), sessions)
        predictions = predictor.predict_after(["/p", "/a", "/b"])
        self.assertEqual([key for key, _ in predictions], ["/d", "/c"])
        self.assertAlmostEqual(predictions[0][1], 4 / 6)
        self.assertAlmostEqual(predictions[1][1], 2 / 6)

    def test_mined_pattern_boosts_order1(self):
        # Order 1 mines trigrams: (/a, /b, /c) is frequent, so a history
        # ending (/a, /b) boosts /c over the order-1 favourite /d.
        sessions = [["/a", "/b", "/c"]] * 3 + [["/x", "/b", "/d"]] * 4
        predictor = train(Predictor(order=1), sessions)
        boosted = predictor.predict_after(["/a", "/b"])
        self.assertEqual([key for key, _ in boosted], ["/c", "/d"])
        self.assertAlmostEqual(boosted[0][1], 9 / 17)
        plain = predictor.predict_after(["/y", "/b"])
        self.assertEqual([key for key, _ in plain], ["/d", "/c"])

    def test_boost_never_invents_candidates(self):
        sessions = [["/p", "/a", "/b", "/c"]] * 3
        predictor = train(Predictor(order=2), sessions)
        self.assertEqual(
            predictor.predict_after(["/p", "/a", "/b"], k=10),
            [("/c", 1.0)],
        )


class TestSessions(unittest.TestCase):
    def test_predict_uses_live_session_history(self):
        predictor = train(
            Predictor(order=2),
            [["/p", "/a", "/b"]] * 2 + [["/q", "/a", "/c"]] * 2,
        )
        predictor.observe("live", "/p")
        predictor.observe("live", "/a")
        self.assertEqual(predictor.predict("live"), [("/b", 1.0)])

    def test_interleaved_sessions_do_not_cross_contaminate(self):
        predictor = Predictor()
        predictor.observe("s1", "/a")
        predictor.observe("s2", "/b")
        predictor.observe("s1", "/c")
        predictor.observe("s2", "/d")
        # Transitions are /a->/c and /b->/d only; never /a->/b or /b->/c.
        self.assertEqual(predictor.predict_after(["/a"]), [("/c", 1.0)])
        self.assertEqual(predictor.predict_after(["/b"]), [("/d", 1.0)])

    def test_end_session_forgets_history_but_keeps_learning(self):
        predictor = train(Predictor(), [["/a", "/b"]] * 2)
        predictor.observe("live", "/a")
        predictor.end_session("live")
        # History gone: falls back to global popularity (/a seen 3x, /b 2x).
        self.assertEqual(
            predictor.predict("live"), [("/a", 0.6), ("/b", 0.4)]
        )
        # Learned transition /a -> /b survives.
        self.assertEqual(predictor.predict_after(["/a"]), [("/b", 1.0)])

    def test_end_unknown_session_is_noop(self):
        predictor = Predictor()
        predictor.end_session("ghost")  # must not raise
        self.assertEqual(predictor.predict("ghost"), [])

    def test_session_id_reuse_starts_fresh_history(self):
        predictor = Predictor()
        predictor.observe("s", "/a")
        predictor.end_session("s")
        predictor.observe("s", "/b")
        # No /a -> /b transition was recorded across the boundary.
        self.assertEqual(predictor.stats()["transitions"], 0)


class TestStatsAndDeterminism(unittest.TestCase):
    def test_stats_counts(self):
        predictor = Predictor(order=2)
        train(predictor, [["/a", "/b", "/c"], ["/a", "/b", "/d"]])
        stats = predictor.stats()
        self.assertEqual(stats["sessions"], 2)
        self.assertEqual(stats["observations"], 6)
        # Transitions: /a->/b, /b->/c, /a->/b, /b->/d.
        self.assertEqual(stats["transitions"], 4)
        # Contexts: order-1 {/a, /b} + order-2 {(/a, /b)}.
        self.assertEqual(stats["contexts"], 3)

    def test_stats_order1_has_no_order2_contexts(self):
        predictor = train(Predictor(order=1), [["/a", "/b", "/c"]])
        self.assertEqual(predictor.stats()["contexts"], 2)

    def test_same_training_same_predictions(self):
        sessions = (
            [["/home", "/products/1", "/cart", "/checkout"]] * 4
            + [["/home", "/products/2", "/cart", "/checkout"]] * 2
            + [["/home", "/search", "/products/1"]] * 3
        )
        first = train(Predictor(), sessions)
        second = train(Predictor(), sessions)
        for history in ([], ["/home"], ["/home", "/products/1"],
                        ["/products/1", "/cart"], ["/search"]):
            self.assertEqual(
                first.predict_after(history, k=5),
                second.predict_after(history, k=5),
            )
        self.assertEqual(first.stats(), second.stats())


if __name__ == "__main__":
    unittest.main()

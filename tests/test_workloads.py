"""Workload generator tests: determinism, shape, documented invariants.

All workloads are synthetic; these tests pin the distributions' structural
promises (funnel order, login first, adversarial pool) so benchmark
numbers stay comparable across changes.
"""

import unittest

from dreamcache import workloads
from dreamcache.workloads import RANDOM_POOL_SIZE


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_sessions(self):
        for name, gen in workloads.WORKLOADS.items():
            with self.subTest(workload=name):
                self.assertEqual(gen(42, 50), gen(42, 50))

    def test_different_seed_differs(self):
        for name, gen in workloads.WORKLOADS.items():
            with self.subTest(workload=name):
                self.assertNotEqual(gen(1, 50), gen(2, 50))

    def test_session_count_and_key_shape(self):
        for name, gen in workloads.WORKLOADS.items():
            with self.subTest(workload=name):
                sessions = gen(7, 30)
                self.assertEqual(len(sessions), 30)
                for session in sessions:
                    self.assertTrue(session)
                    for key in session:
                        self.assertIsInstance(key, str)
                        self.assertTrue(key.startswith("/"), key)

    def test_zero_sessions(self):
        for gen in workloads.WORKLOADS.values():
            self.assertEqual(gen(1, 0), [])

    def test_negative_sessions_rejected(self):
        for gen in workloads.WORKLOADS.values():
            with self.assertRaises(ValueError):
                gen(1, -1)


class TestShopping(unittest.TestCase):
    def test_funnel_order(self):
        for session in workloads.shopping(3, 200):
            self.assertEqual(session[0], "/")
            self.assertTrue(session[1].startswith("/category/"))
            # Funnel steps, when present, appear in order.
            steps = [k for k in session
                     if k in ("/cart", "/checkout", "/order/confirm")]
            self.assertEqual(
                steps,
                sorted(steps, key=["/cart", "/checkout",
                                   "/order/confirm"].index))
            if "/checkout" in session:
                self.assertIn("/cart", session)
            if "/order/confirm" in session:
                self.assertIn("/checkout", session)
            self.assertTrue(any(k.startswith("/products/")
                                for k in session))


class TestBrowsing(unittest.TestCase):
    def test_starts_home_then_section_then_article(self):
        for session in workloads.browsing(3, 100):
            self.assertEqual(session[0], "/")
            self.assertTrue(session[1].startswith("/section/"))
            self.assertTrue(session[2].startswith("/articles/"))
            self.assertLessEqual(len(session), 14)


class TestApiFlow(unittest.TestCase):
    def test_login_then_me_first(self):
        for session in workloads.api_flow(3, 100):
            self.assertEqual(session[0], "/api/auth/login")
            self.assertEqual(session[1], "/api/users/me")
            for key in session:
                self.assertTrue(key.startswith("/api/"), key)

    def test_pagination_is_sequential(self):
        for session in workloads.api_flow(5, 200):
            pages = [int(k.rsplit("=", 1)[1]) for k in session
                     if k.startswith("/api/items?page=")]
            self.assertEqual(pages, list(range(1, len(pages) + 1)))


class TestRandomWalk(unittest.TestCase):
    def test_adversarial_pool_and_length(self):
        for session in workloads.random_walk(3, 100):
            self.assertGreaterEqual(len(session), 5)
            self.assertLessEqual(len(session), 10)
            for key in session:
                self.assertTrue(key.startswith("/r/"))
                self.assertLess(int(key[3:]), RANDOM_POOL_SIZE)


if __name__ == "__main__":
    unittest.main()

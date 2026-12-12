"""Server tests on localhost ephemeral ports (the only network allowed).

These must pass both before Slice A merges (fallback engine) and after
(real DreamEngine), so assertions stick to the CONTRACT.md surface:
X-Dream headers, stats keys, invalidate accounting -- not to either
engine's exact prediction choices.
"""

import json
import threading
import unittest
import urllib.error
import urllib.request

from dreamcache.server import ReactiveLRU, compute, make_server

CONTRACT_STATS_KEYS = {
    "requests", "dream_hits", "origin_fetches", "dreams_formed",
    "dreams_popped", "dreams_evaporated", "dreams_invalidated",
    "dream_compute_units", "wasted_compute_units", "hit_rate",
    "dream_accuracy", "budget", "live_dreams",
}


class ServerFixture(unittest.TestCase):
    mode = "dream"

    def setUp(self):
        self.server = make_server(port=0, mode=self.mode)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def get(self, path, session=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if session:
            req.add_header("X-Dream-Session", session)
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read().decode()

    def post(self, path):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=b"", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def stats(self):
        _code, _headers, body = self.get("/__dream/stats")
        return json.loads(body)


class TestDreamServer(ServerFixture):
    mode = "dream"

    def test_first_request_is_a_miss_with_value(self):
        code, headers, body = self.get("/products/1", session="s1")
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("X-Dream"), "miss")
        self.assertEqual(body, compute("/products/1")[0])

    def test_stats_shape_and_counts(self):
        self.get("/", session="s1")
        self.get("/category/books", session="s1")
        payload = self.stats()
        self.assertEqual(payload["mode"], "dream")
        self.assertIn("engine_source", payload)
        stats = payload["stats"]
        self.assertTrue(CONTRACT_STATS_KEYS.issubset(stats.keys()))
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(
            stats["dream_hits"] + stats["origin_fetches"], 2)
        self.assertGreaterEqual(stats["dreams_formed"], 0)
        self.assertGreaterEqual(stats["hit_rate"], 0.0)
        self.assertLessEqual(stats["hit_rate"], 1.0)

    def test_repeated_pattern_eventually_hits_a_dream(self):
        # Train a tiny alternating pattern in one session; a Markov
        # predictor (fallback or Slice A) should dream the next key.
        headers_seen = []
        for i in range(8):
            key = "/a" if i % 2 == 0 else "/b"
            _code, headers, _body = self.get(key, session="alt")
            headers_seen.append(headers.get("X-Dream"))
        self.assertIn("hit", headers_seen)

    def test_invalidate_accounting(self):
        for key in ("/a", "/b", "/a", "/b"):
            self.get(key, session="inv")
        before = self.stats()["stats"]["dreams_invalidated"]
        code, payload = self.post("/__dream/invalidate?prefix=/b")
        self.assertEqual(code, 200)
        self.assertEqual(payload["prefix"], "/b")
        self.assertIsInstance(payload["invalidated"], int)
        self.assertGreaterEqual(payload["invalidated"], 0)
        after = self.stats()["stats"]["dreams_invalidated"]
        self.assertEqual(after, before + payload["invalidated"])

    def test_invalidate_missing_prefix_is_400(self):
        code, payload = self.post("/__dream/invalidate")
        self.assertEqual(code, 400)
        self.assertIn("error", payload)

    def test_unknown_post_is_404(self):
        code, _payload = self.post("/nope")
        self.assertEqual(code, 404)

    def test_engine_attribute_exposed(self):
        self.assertIsNotNone(self.server.engine)
        self.assertIsNone(self.server.cache)


class TestReactiveServer(ServerFixture):
    mode = "reactive"

    def test_miss_then_reactive_hit(self):
        _c, headers, _b = self.get("/products/9")
        self.assertEqual(headers.get("X-Dream"), "reactive-miss")
        _c, headers, body = self.get("/products/9")
        self.assertEqual(headers.get("X-Dream"), "reactive-hit")
        self.assertEqual(body, compute("/products/9")[0])

    def test_stats_and_invalidate(self):
        self.get("/cart")
        self.get("/cart")
        payload = self.stats()
        self.assertEqual(payload["mode"], "reactive")
        self.assertEqual(payload["stats"]["hits"], 1)
        self.assertEqual(payload["stats"]["misses"], 1)
        code, result = self.post("/__dream/invalidate?prefix=/cart")
        self.assertEqual(code, 200)
        self.assertEqual(result["invalidated"], 1)
        _c, headers, _b = self.get("/cart")
        self.assertEqual(headers.get("X-Dream"), "reactive-miss")

    def test_cache_attribute_exposed(self):
        self.assertIsNotNone(self.server.cache)
        self.assertIsNone(self.server.engine)


class TestComputeAndLRU(unittest.TestCase):
    def test_compute_deterministic_and_cost_classes(self):
        self.assertEqual(compute("/products/1"), compute("/products/1"))
        self.assertEqual(compute("/checkout")[1], 50)
        self.assertEqual(compute("/order/confirm")[1], 50)
        self.assertEqual(compute("/products/1")[1], 30)
        self.assertEqual(compute("/articles/1")[1], 30)
        self.assertEqual(compute("/cart")[1], 25)
        self.assertEqual(compute("/api/users/me")[1], 20)
        self.assertEqual(compute("/")[1], 10)
        self.assertNotEqual(compute("/a")[0], compute("/b")[0])

    def test_lru_eviction_and_invalidate(self):
        cache = ReactiveLRU(capacity=2)
        cache.get_or_compute("/a")
        cache.get_or_compute("/b")
        _v, hit = cache.get_or_compute("/a")  # /b now least recent
        self.assertTrue(hit)
        cache.get_or_compute("/c")  # evicts /b
        _v, hit = cache.get_or_compute("/b")
        self.assertFalse(hit)
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.invalidate("/"), 2)
        self.assertEqual(cache.stats()["size"], 0)

    def test_invalid_mode_and_capacity_rejected(self):
        with self.assertRaises(ValueError):
            make_server(port=0, mode="psychic")
        with self.assertRaises(ValueError):
            ReactiveLRU(capacity=0)


if __name__ == "__main__":
    unittest.main()

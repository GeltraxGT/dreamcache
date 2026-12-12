"""Web contract tests for Slice C (SPEC + demo dashboard).

Files exist, no external URLs anywhere in the web assets, required element
ids present, and the honest simulation label is shown. Stdlib only.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
SIM_LABEL = "Simulation — synthetic sessions, real prediction rules"

REQUIRED_IDS = [
    "loading", "app", "sim-label",
    "workload", "budget", "budget-value", "pause", "reset",
    "stream", "dreams",
    "stat-hit-rate", "stat-accuracy", "stat-wasted",
    "stat-requests", "stat-formed", "stat-popped", "stat-evaporated",
]


def read(path):
    return path.read_text(encoding="utf-8")


class TestFilesExist(unittest.TestCase):
    def test_slice_c_files_exist(self):
        for rel in ("SPEC.md", "index.html", "web/index.html",
                    "web/dream.css", "web/dream.js"):
            self.assertTrue((ROOT / rel).is_file(), f"missing {rel}")

    def test_root_index_redirects_to_web(self):
        html = read(ROOT / "index.html")
        self.assertIn("web/", html)
        self.assertRegex(html, r'http-equiv="refresh"[^>]*url=web/')


class TestNoExternalResources(unittest.TestCase):
    def test_no_external_urls_in_web_assets(self):
        for path in (ROOT / "index.html", WEB / "index.html",
                     WEB / "dream.css", WEB / "dream.js"):
            text = read(path)
            self.assertNotRegex(text, r"https?://", f"external URL in {path}")
            self.assertNotRegex(text, r'(?:src|href)\s*=\s*["\']//',
                                f"protocol-relative URL in {path}")
            self.assertNotIn("@import", text, f"CSS import in {path}")

    def test_web_index_uses_only_local_assets(self):
        html = read(WEB / "index.html")
        self.assertIn('href="dream.css"', html)
        self.assertIn('src="dream.js"', html)


class TestDashboardContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = read(WEB / "index.html")
        cls.css = read(WEB / "dream.css")
        cls.js = read(WEB / "dream.js")

    def test_required_element_ids(self):
        for element_id in REQUIRED_IDS:
            self.assertIn(f'id="{element_id}"', self.html,
                          f"missing element id {element_id}")

    def test_simulation_label_present(self):
        self.assertIn(SIM_LABEL, self.html)
        self.assertIn(SIM_LABEL, read(ROOT / "index.html"))

    def test_loading_state_first_never_blank(self):
        # Loading placeholder is in the initial HTML and the app starts
        # hidden; JS reveals the app only after the simulation is built.
        self.assertIn('id="loading"', self.html)
        self.assertRegex(self.html, r'id="app" hidden')
        self.assertLess(self.html.index('id="loading"'),
                        self.html.index('id="app"'))
        self.assertIn("<noscript>", self.html)

    def test_workload_selector_options(self):
        for value in ("shopping", "browsing", "random"):
            self.assertIn(f'value="{value}"', self.html)
            self.assertIn(value, self.js)

    def test_budget_slider(self):
        self.assertRegex(self.html, r'<input type="range" id="budget"')
        self.assertIn('for="budget"', self.html)

    def test_keyboard_accessible_controls(self):
        # Native labelled controls, visible focus, aria-pressed pause toggle.
        self.assertIn('<label for="workload">', self.html)
        self.assertIn('<label for="budget">', self.html)
        self.assertIn('aria-pressed="false"', self.html)
        self.assertIn(":focus-visible", self.css)

    def test_reduced_motion_respected(self):
        self.assertIn("prefers-reduced-motion", self.css)
        self.assertIn("prefers-reduced-motion", self.js)

    def test_status_not_colour_only(self):
        # Dream/request status is written as text, not carried by colour.
        for text in ("Popped — dream hit", "Evaporated — wasted",
                     "Live — dreaming", "Dream hit", "Origin fetch"):
            self.assertIn(text, self.js)


class TestSpecContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read(ROOT / "SPEC.md")

    def test_rfc_style_sections(self):
        for heading in ("DREAM-0001", "## Abstract", "Terminology",
                        "Prediction model", "Dream lifecycle",
                        "Budget accounting", "invalidation protocol",
                        "Security considerations", "Honest limits"):
            self.assertIn(heading, self.spec)

    def test_invalidation_protocol_terms(self):
        for term in ("INV", "ACK", "prefix", "epoch", "seq",
                     "stale", "tombstone", "watermark"):
            self.assertIn(term, self.spec)

    def test_honest_labelling_in_spec(self):
        self.assertRegex(self.spec, r"[Ss]ynthetic")
        self.assertIn("wasted", self.spec.lower())


if __name__ == "__main__":
    unittest.main()

"""Test with python -m unittest discover -s checks after installing service requirements."""
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from risk.warehouse import prepare
from service.api import create_app
from service.monitor import Monitor, psi
from service.release import benchmark, register
from service.scoring import EXAMPLE, Scorecard


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = prepare()
        b = cls.batch
        cls.summary = benchmark(b, Scorecard(b.artifact, b.snapshot, b.run))
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.card, cls.release = register(b, cls.summary, cls.root)

    def client(self):
        return TestClient(create_app(lambda: (self.card, self.release, self.summary)))

    def test_registry_replay(self):
        card, release = register(self.batch, self.summary, self.root)
        self.assertEqual(release, self.release)
        self.assertEqual(benchmark(self.batch, card), self.summary)
        self.assertEqual(self.summary["n"], 1974)
        self.assertAlmostEqual(self.summary["auc"], .80444472)
        self.assertAlmostEqual(self.summary["brier"], .17962446)

    def test_mismatched_release(self):
        with self.assertRaises(ValueError):
            Scorecard(self.batch.artifact, self.batch.snapshot, "wrong")

    def test_example_and_monitor(self):
        with self.client() as c:
            self.assertEqual(c.get("/health").json()["run_id"], self.batch.run)
            self.assertIn("/v1/score", c.get("/openapi.json").json()["paths"])
            self.assertIn("Credit risk monitor", c.get("/").text)
            profile = c.get("/v1/example").json()
            self.assertEqual(profile, EXAMPLE)
            result = c.post("/v1/score", json=profile).json()
            self.assertAlmostEqual(result["probability"], .31353805)
            self.assertAlmostEqual(result["points"], 622.61078446)
            window = c.get("/v1/monitor").json()["window"]
            self.assertEqual(window["valid"], 1)
            self.assertIsNone(window["psi"])
            self.assertGreater(window["p95_ms"], 0)

    def test_unseen_categories_and_inconsistent_counts(self):
        with self.client() as c:
            for field, value in [("MaxDelqEver", 0), ("MaxDelq2PublicRecLast12M", 8),
                                 ("NumInqLast6Mexcl7days", 2)]:
                self.assertEqual(c.post("/v1/score", json={**EXAMPLE, field: value}).status_code, 422)

    def test_invalid_payloads(self):
        with self.client() as c:
            for row in [{}, dict(EXAMPLE, RiskPerformance="Bad"), dict(EXAMPLE, NumTotalTrades=-7),
                        dict(EXAMPLE, PercentTradesWBalance=101), dict(EXAMPLE, NumTotalTrades="10"),
                        dict(EXAMPLE, NumTotalTrades=True), dict.fromkeys(EXAMPLE, -9)]:
                response = c.post("/v1/score", json=row)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("Bad", response.text)
            self.assertEqual(c.get("/v1/monitor").json()["window"]["rejected"], 7)

    def test_window_and_shift(self):
        ref = [10] * 10
        self.assertEqual(psi(ref, ref), 0)
        window = Monitor()
        window.record(500, 10, None)
        self.assertEqual(window.report(ref)["failures"], 1)
        for _ in range(99):
            window.record(200, 1, .33)
        self.assertIsNone(window.report(ref)["psi"])
        window.record(200, 1, .33)
        self.assertGreater(window.report(ref)["psi"], 0)
        for _ in range(500):
            window.record(422, 2, None)
        self.assertEqual(window.report(ref)["requests"], 500)
        self.assertEqual(window.report(ref)["valid"], 0)

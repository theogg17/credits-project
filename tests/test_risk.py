import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from risk.data import cohort, load, partitions
from risk.evaluation import intervals, scenario, shift
from risk.models import candidate, encode


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"ExternalRiskEstimate": [-9, 62, 62, 75],
                                   "months": [-9, -7, -7, -8],
                                   "RiskPerformance": ["Bad", "Bad", "Bad", "Good"]})

    def test_snapshot_rejects_corruption(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            path.write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                load(path)

    def test_abstain_deduplicate_and_orient(self):
        x, y = cohort(self.frame)
        self.assertEqual(y.tolist(), [1, 0])
        self.assertNotIn("RiskPerformance", x)
        self.assertTrue(encode(x).months.isna().all())
        self.assertEqual(encode(x).months_7.tolist(), [1, 0])
        self.assertNotIn("ExternalRiskEstimate", encode(x, "bureau"))

    def test_conflicting_labels(self):
        self.frame.loc[2, "RiskPerformance"] = "Good"
        with self.assertRaises(ValueError):
            cohort(self.frame)

    def test_unknown_code(self):
        self.frame.loc[0, "months"] = -100
        with self.assertRaises(ValueError):
            cohort(self.frame)

    def test_disjoint_and_complete(self):
        x = pd.DataFrame({"ExternalRiskEstimate": np.arange(100)})
        y = pd.Series([1, 0] * 50)
        splits = partitions(x, y)
        self.assertEqual(sorted(i for part, _ in splits for i in part.index), list(range(100)))
        model = candidate().fit(*splits[0])
        self.assertEqual(model.predict_proba(splits[2][0]).shape, (20, 2))


class EvaluationTests(unittest.TestCase):
    def test_invalid_policy_samples(self):
        for y, p in [([0, 0], [.5, .4]), ([0, 1], [np.nan, .3]), ([0, 1], [.4]),
                     ([0, 1], [1.1, .2])]:
            with self.assertRaises(ValueError):
                scenario(y, p, .5, .1, 5)

    def test_prior_shift(self):
        self.assertAlmostEqual(shift(.5, .5, .1), .1)
        np.testing.assert_allclose(shift([.1, .9], .3, .3), [.1, .9])

    def test_no_volume_and_all_volume(self):
        empty = scenario([0, 1], np.ones(2), .5, .2, 5)
        self.assertTrue(np.isnan(empty["bad_book"]))
        self.assertEqual(empty["value_1k"], 0)
        full = scenario([0, 1], np.zeros(2), .5, .2, 5)
        self.assertAlmostEqual(full["value_1k"], full["all_1k"])

    def test_paired_bootstrap_with_ties(self):
        p = np.full(4, .3)
        result = intervals([1, 1, 0, 0], p, p, repeats=20)
        np.testing.assert_allclose(result.auc, .5)
        np.testing.assert_allclose(result.delta_vs_score, 0)


class ReliabilityTests(unittest.TestCase):
    def test_edges_and_intervals(self):
        from risk.diagnostics import reliability
        table = reliability([0, 0, 1, 1], [0., .1, .95, 1.])
        self.assertEqual(table.n.tolist(), [1, 1, 2])
        self.assertTrue((table.wilson_low >= 0).all())
        self.assertTrue((table.wilson_high <= 1).all())
        self.assertAlmostEqual(table.wilson_high.iloc[0], .79345, places=4)

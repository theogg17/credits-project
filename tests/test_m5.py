import json
import unittest
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from risk.m5 import paired_loss
from risk.tuning import BUDGET, OUTER, TUNED, estimator, search, splits


class SearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(125)
        self.x = pd.DataFrame({"a": rng.integers(0, 100, 600),
                               "b": rng.choice([-7, 1, 2], 600)})
        self.y = ((self.x.a + rng.normal(0, 20, 600)) > 45).astype(int)

    def test_outer_records_stay_out_of_search(self):
        seen = []
        for train, val in splits(self.x, self.y, OUTER):
            seen.extend(val)
            for fit, inner in splits(self.x.iloc[train], self.y.iloc[train], 3):
                self.assertFalse(set(train[fit]) & set(val))
                self.assertFalse(set(train[inner]) & set(val))
                self.assertFalse(set(fit) & set(inner))
        self.assertEqual(sorted(seen), list(range(len(self.x))))

    def test_search_matches_pipeline(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with threadpool_limits(limits=1):
            for name in TUNED:
                best, records = search(name, self.x, self.y, "unit", budget=2)
                losses = []
                for fit, val in splits(self.x, self.y, 3):
                    model = estimator(name, best).fit(self.x.iloc[fit], self.y.iloc[fit])
                    p = model.predict_proba(self.x.iloc[val])[:, 1]
                    losses.append(log_loss(self.y.iloc[val], p))
                self.assertAlmostEqual(np.mean(losses), min(r["log_loss"] for r in records))

    def test_paired_sign_and_reference(self):
        y = np.array([0, 1, 0, 1])
        result = paired_loss(y, {"Better": [.1, .9, .1, .9], "Scorecard": [.5] * 4}, 101)
        self.assertAlmostEqual(result.iloc[0].delta, np.log(.5 / .9))
        self.assertLess(result.iloc[0].high, 0)
        self.assertEqual(result.iloc[1].low, 0)


class EvidenceTests(unittest.TestCase):
    def test_committed_run(self):
        root = Path(__file__).resolve().parents[1] / "reports/m5"
        meta = json.loads((root / "run.json").read_text())
        trials = pd.read_csv(root / "trials.csv")
        outer = pd.read_csv(root / "outer.csv")
        self.assertEqual(len(trials), len(TUNED) * (OUTER + 1) * BUDGET)
        self.assertTrue((trials.groupby(["stage", "model"]).trial.nunique() == BUDGET).all())
        np.testing.assert_allclose(trials.filter(regex="^inner_").mean(axis=1), trials.log_loss)
        self.assertEqual(outer.groupby("model").log_loss.mean().idxmin(), meta["selected_by_cv"])
        for name in TUNED:
            final = trials[(trials.stage == "final") & (trials.model == name)]
            best = final.loc[final.log_loss.idxmin()]
            for key, value in meta["params"][name].items():
                self.assertAlmostEqual(best[key], value)

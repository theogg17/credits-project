import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from risk.attribution import explain
from risk.models import candidate
from risk.scorecard import Evidence, build, lookup, points, probability


class ScorecardTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"months": [1, 2, 3, 4, 5, 6, -7, -8],
                               "MaxDelqEver": [1, 2, 1, 2, 1, 2, 1, 2]})
        self.y = np.array([1, 1, 0, 1, 0, 0, 1, 0])

    def test_permuted_label_index(self):
        with self.assertRaisesRegex(ValueError, "align"):
            Evidence().fit(self.x, pd.Series(self.y, index=self.x.index[::-1]))

    def test_smoothing_and_iv(self):
        enc = Evidence().fit(self.x, self.y)
        self.assertTrue(np.isfinite(enc.table_.woe).all())
        self.assertTrue((enc.table_.iv >= 0).all())
        self.assertAlmostEqual(enc.maps_["months"]["code -7"], np.log(.5 / 1.5))
        self.assertAlmostEqual(enc.maps_["months"]["code -8"], np.log(1.5 / .5))

    def test_neutral_unseen_group_and_column_order(self):
        enc = Evidence().fit(self.x, self.y)
        new = pd.DataFrame({"MaxDelqEver": [9], "months": [-9]})
        np.testing.assert_array_equal(enc.transform(new).values, [[0, 0]])
        self.assertEqual(list(enc.transform(new)), list(self.x))

    def test_points_reconstruct_model(self):
        model = build().fit(self.x, self.y)
        parts = points(model, self.x)
        np.testing.assert_allclose(probability(parts.sum(axis=1)), model.predict_proba(self.x)[:, 1])
        self.assertAlmostEqual(lookup(model).points.sum(), parts.months.sum() +
                               parts.MaxDelqEver.sum() / 4)
        np.testing.assert_allclose(probability(np.array([580, 600, 620])), [2/3, .5, 1/3])

    def test_unscorable(self):
        with self.assertRaises(ValueError):
            Evidence().fit(self.x, self.y).transform(self.x * 0 - 9)


class AttributionTests(unittest.TestCase):
    def test_against_explicit_two_player_game(self):
        rng = np.random.default_rng(13)
        x = pd.DataFrame({"a": rng.choice([-7, 2, 4, 6], 600),
                          "b": rng.integers(0, 10, 600)})
        y = ((x.a > 2) & (x.b > 3) | (x.a == -7)).astype(int)
        with threadpool_limits(limits=1):
            model = candidate(leaves=7).fit(x, y)
            bg, sample = x.iloc[:41], x.iloc[41:46]
            base, shap = explain(model, bg, sample)
            self.assertTrue((shap.abs().sum() > .01).all())
            for i, row in sample.iterrows():
                left = model.decision_function(bg.assign(a=row.a)).mean()
                right = model.decision_function(bg.assign(b=row.b)).mean()
                both = model.decision_function(sample.loc[[i]])[0]
                self.assertAlmostEqual(shap.loc[i, "a"], (left - base + both - right) / 2)
                self.assertAlmostEqual(shap.loc[i, "b"], (right - base + both - left) / 2)

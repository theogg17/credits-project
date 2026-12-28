"""Additive HELOC scorecard. Positive WoE means a larger share among good accounts."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted

from .data import CODES

CATEGORICAL = {"MaxDelq2PublicRecLast12M", "MaxDelqEver"}
BASE = 600
PDO = 20
FACTOR = PDO / np.log(2)


def _groups(series, cuts):
    if cuts is None:
        labels = series.map(lambda v: f"category {v:g}")
    else:
        edges = np.r_[-np.inf, cuts, np.inf]
        names = [f"({a}, {b}]" for a, b in zip(edges[:-1], edges[1:])]
        labels = pd.Series(np.take(names, np.searchsorted(cuts, series, side="left")),
                           index=series.index)
    for code in CODES:
        labels = labels.mask(series.eq(code), f"code {code}")
    return labels


def _validate(x):
    if not np.isfinite(x.to_numpy()).all() or ((x < 0) & ~x.isin(CODES)).any().any():
        raise ValueError("Unexpected value in HELOC fields")
    if x.lt(0).all(axis=1).any():
        raise ValueError("Unscorable records require separate review")


class Evidence(TransformerMixin, BaseEstimator):
    """Learn cut points and outcome distributions inside each training fold."""

    def __init__(self, bins=6, alpha=.5):
        self.bins = bins
        self.alpha = alpha

    def fit(self, X, y):
        _validate(X)
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("Feature and target rows must align")
        if self.alpha <= 0 or self.bins < 2 or set(y) != {0, 1}:
            raise ValueError("Need positive smoothing, at least two bins and both classes")
        self.feature_names_in_ = X.columns.to_numpy()
        self.cuts_, self.maps_ = {}, {}
        rows = []
        for name, s in X.items():
            valid = s[s >= 0]
            cuts = None
            if name not in CATEGORICAL:
                cuts = np.array([])
                if len(valid):
                    q = np.quantile(valid, np.arange(1, self.bins) / self.bins, method="lower")
                    cuts = np.unique(q[q < valid.max()])
            self.cuts_[name] = cuts
            group = _groups(s, cuts)
            counts = pd.crosstab(group, np.asarray(y)).reindex(columns=[0, 1], fill_value=0)
            dist = (counts + self.alpha) / (counts.sum() + self.alpha * len(counts))
            woe = np.log(dist[0] / dist[1])
            self.maps_[name] = woe.to_dict()
            rows.append(pd.DataFrame(dict(feature=name, bin=counts.index, good=counts[0],
                                          bad=counts[1], woe=woe, iv=(dist[0] - dist[1]) * woe)))
        self.table_ = pd.concat(rows, ignore_index=True)
        return self

    def transform(self, X):
        check_is_fitted(self, "maps_")
        if set(X) != set(self.feature_names_in_):
            raise ValueError("Feature schema mismatch")
        _validate(X)
        return pd.DataFrame({
            name: _groups(X[name], self.cuts_[name]).map(self.maps_[name]).fillna(0.)
            for name in self.feature_names_in_
        }, index=X.index)


def build():
    return make_pipeline(Evidence(), LogisticRegression(C=.1, max_iter=1000))


def points(model, x):
    """Unrounded points. Sum across columns, including the intercept exactly once."""
    result = -FACTOR * model[0].transform(x) * model[1].coef_[0]
    result.insert(0, "base", BASE - FACTOR * model[1].intercept_[0])
    return result


def probability(total):
    return expit((BASE - total) / FACTOR)


def lookup(model):
    table = model[0].table_.copy()
    coef = dict(zip(model[0].feature_names_in_, model[1].coef_[0]))
    table["points"] = -FACTOR * table.woe * table.feature.map(coef)
    return table

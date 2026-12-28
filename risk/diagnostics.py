"""Reliability by risk band with Wilson intervals for the historical scorecard."""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .warehouse import prepare


def reliability(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned binary outcomes and probabilities")
    if not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    z = NormalDist().inv_cdf(.975)
    rows = []
    labels = np.searchsorted(np.linspace(0, 1, 11)[1:-1], p, side="right")
    for i in np.unique(labels):
        mask = labels == i
        n = int(mask.sum())
        rate = y[mask].mean()
        center = (rate + z**2 / (2*n)) / (1 + z**2/n)
        radius = z * np.sqrt(rate * (1-rate)/n + z**2 / (4*n*n)) / (1 + z**2/n)
        rows.append([i/10, (i+1)/10, n, int(y[mask].sum()), p[mask].mean(), rate,
                     max(0., center-radius), min(1., center+radius)])
    return pd.DataFrame(rows, columns=["from", "to", "n", "events", "predicted", "observed",
                                      "wilson_low", "wilson_high"])


if __name__ == "__main__":
    b = prepare()
    outcomes = dict(b.outcomes)
    result = reliability([outcomes[i] for i, _, _ in b.predictions],
                         [p for _, p, _ in b.predictions])
    result.to_csv(Path("reports/m8/reliability.csv"), index=False, float_format="%.8f")
    print(result.to_string(index=False))

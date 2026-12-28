"""Historical metrics and a bounded, input-free scoring request window."""
from collections import deque
from threading import Lock

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

EDGES = np.linspace(0., 1., 11)


def distribution(p):
    return np.histogram(p, bins=EDGES)[0]


def psi(reference, current):
    def shares(counts):
        smoothed = np.asarray(counts, dtype=float) + .5
        return smoothed / smoothed.sum()
    a, b = shares(reference), shares(current)
    return float(((a - b) * np.log(a / b)).sum())


def historical(train, test, y):
    ref, observed = distribution(train), distribution(test)
    bins = np.searchsorted(EDGES[1:-1], test, side="right")
    bands = []
    for i in range(10):
        mask = bins == i
        bands.append(dict(n=int(mask.sum()), predicted=float(test[mask].mean()) if mask.any() else None,
                          observed=float(y[mask].mean()) if mask.any() else None))
    return dict(n=len(test), auc=float(roc_auc_score(y, test)), brier=float(brier_score_loss(y, test)),
                observed=float(y.mean()), predicted=float(test.mean()), bands=bands,
                train_counts=ref.tolist(), test_counts=observed.tolist(), psi=psi(ref, observed))


class Monitor:
    def __init__(self):
        self.requests = deque(maxlen=500)
        self.lock = Lock()

    def record(self, status, elapsed_ms, probability):
        with self.lock:
            self.requests.append((status, elapsed_ms, probability))

    def report(self, reference):
        with self.lock:
            rows = list(self.requests)
        p = [v for status, _, v in rows if status == 200 and v is not None]
        counts = distribution(p)
        return dict(requests=len(rows), valid=len(p), rejected=sum(400 <= s < 500 for s, _, _ in rows),
                    failures=sum(s >= 500 for s, _, _ in rows),
                    p95_ms=float(np.percentile([r[1] for r in rows], 95)) if rows else None,
                    counts=counts.tolist(), psi=psi(reference, counts) if len(p) >= 100 else None)

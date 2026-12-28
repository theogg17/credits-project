"""Sample performance, paired uncertainty and hypothetical portfolio economics."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .data import SEED


def metrics(y, p):
    return {"auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p)}


def intervals(y, p, reference, repeats=2000):
    """Resample within class, preserving pairing across models and ties in ranks."""
    rng = np.random.default_rng(SEED)
    bad, good = [np.flatnonzero(np.asarray(y) == k) for k in (1, 0)]
    n, m = len(bad), len(good)

    def auc(scores):
        return (rankdata(scores)[:n].sum() - n * (n + 1) / 2) / (n * m)

    draws = []
    for _ in range(repeats):
        idx = np.r_[rng.choice(bad, n), rng.choice(good, m)]
        value = auc(p[idx])
        draws.append([value, value - auc(reference[idx])])
    return pd.DataFrame(np.quantile(draws, [.025, .975], axis=0),
                        columns=["auc", "delta_vs_score"], index=["lower", "upper"])


def shift(p, source, target):
    """Label-shift sensitivity only. Requires stable feature distributions within class."""
    if not (0 < source < 1 and 0 < target < 1):
        raise ValueError("Both prevalences must be inside (0, 1)")
    return expit(logit(p) + logit(target) - logit(source))


def scenario(y, p, source, target, loss, gain=1):
    if not np.isfinite([loss, gain]).all() or min(loss, gain) <= 0:
        raise ValueError("Positive payoffs required")
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or set(y) != {0, 1}:
        raise ValueError("Aligned vectors with both outcome classes required")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected valid probabilities")
    weights = np.where(y == 1, target / y.sum(), (1 - target) / (1 - y).sum())
    cutoff = gain / (gain + loss)
    accept = shift(p, source, target) < cutoff
    volume = weights @ accept
    bad = weights @ (accept * y)
    return dict(prior=target, loss=loss, cutoff=cutoff, approval=volume,
                bad_book=bad / volume if volume else np.nan,
                value_1k=1000 * (gain * (volume - bad) - loss * bad),
                all_1k=1000 * (gain * (1 - target) - loss * target))

"""Validate the saved M5 finalists without running Optuna again."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import DIGEST, SEED, cohort, load, partitions
from .m5 import evaluate


def replay(folder=Path("reports/m5")):
    meta = json.loads((folder / "run.json").read_text())
    if meta["input_sha256"] != DIGEST or meta["seed"] != SEED:
        raise ValueError("Saved data or split differs from the current configuration")
    train, _, test = partitions(*cohort(load()))
    with threadpool_limits(limits=1):
        actual, _ = evaluate(train, test, meta["params"])
    expected = pd.read_csv(folder / "test.csv").set_index("model")
    scores = actual.set_index("model").drop(columns=["fit_ms", "batch_ms"])
    np.testing.assert_allclose(scores, expected.loc[scores.index, scores.columns],
                               atol=1e-6, rtol=0)
    return scores


if __name__ == "__main__":
    print(replay())

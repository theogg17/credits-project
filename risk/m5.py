"""Run the complete tuning experiment from the repository root."""
import json
import platform
from pathlib import Path
from time import perf_counter

import lightgbm
import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from threadpoolctl import threadpool_limits

from .data import DIGEST, SEED, cohort, load, partitions
from .evaluation import metrics
from .tuning import BUDGET, INNER, MODELS, OUTER, STARTUP, develop, estimator


def paired_loss(y, predictions, repeats=5000):
    """Test log-loss differences relative to the fixed M4 card, conditional on fits."""
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    prob = pd.DataFrame(predictions).clip(1e-15, 1 - 1e-15)
    loss = -np.log(np.where(y[:, None] == 1, prob, 1 - prob))
    delta = loss - loss[:, [prob.columns.get_loc("Scorecard")]]
    samples = np.zeros((repeats, len(predictions)))
    for start in range(0, repeats, 100):
        block = samples[start:start + 100]
        for label in (0, 1):
            group = np.flatnonzero(y == label)
            idx = rng.choice(group, size=(len(block), len(group)))
            block += delta[idx].sum(axis=1) / len(y)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame(dict(model=prob.columns, delta=delta.mean(axis=0), low=lo, high=hi))


def evaluate(train, test, params):
    x, y = train
    xt, yt = test
    rows, predictions = [], {}
    for name in MODELS:
        model = estimator(name, params.get(name, {}))
        start = perf_counter()
        model.fit(x, y)
        fit_ms = 1000 * (perf_counter() - start)
        p = model.predict_proba(xt)[:, 1]
        predictions[name] = p
        times = []
        for _ in range(11):
            start = perf_counter()
            model.predict_proba(xt)
            times.append(1000 * (perf_counter() - start))
        rows.append(dict(model=name, **metrics(yt, p), fit_ms=fit_ms, batch_ms=np.median(times)))
    return pd.DataFrame(rows), paired_loss(yt, predictions)


def run(folder=Path("reports/m5")):
    folder.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, _, test = partitions(*cohort(load()))
    with threadpool_limits(limits=1):
        outer, winner, params, trials = develop(*train)
        meta = dict(input_sha256=DIGEST, seed=SEED, trials_per_search=BUDGET,
                    startup=STARTUP, inner=INNER, outer=OUTER, selected_by_cv=winner,
                    training_rows=len(train[1]), test_rows=len(test[1]), params=params,
                    python=platform.python_version(), platform=platform.system(),
                    machine=platform.machine(), sklearn=sklearn.__version__,
                    xgboost=xgboost.__version__, lightgbm=lightgbm.__version__,
                    optuna=optuna.__version__)
        (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        test_scores, differences = evaluate(train, test, params)
    for name, table in dict(outer=outer, trials=trials, test=test_scores,
                            paired_loss=differences).items():
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g")
    print("Selected by nested CV:", winner)
    print(test_scores.to_string(index=False))


if __name__ == "__main__":
    run()

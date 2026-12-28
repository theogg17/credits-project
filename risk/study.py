"""Run the full benchmark with python -m risk.study."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from .data import SEED, cohort, load, partitions
from .evaluation import intervals, metrics, scenario
from .models import calibrate, select


def study(frame):
    train, cal, (x, y) = partitions(*cohort(frame))
    cv, fitted, baseline = select(train)
    model = calibrate(fitted, cal)
    reference = calibrate(baseline, cal).predict_proba(x)[:, 1]
    p = model.predict_proba(x)[:, 1]
    predictions = {"Constant": np.full(len(y), train[1].mean()), "Score only": reference,
                   "Selected raw": fitted.predict_proba(x)[:, 1], "Selected calibrated": p}
    test = pd.DataFrame({k: metrics(y, v) for k, v in predictions.items()}).T
    bands = pd.DataFrame({"predicted": p, "observed": y}).groupby(
        pd.qcut(p, 10, labels=False, duplicates="drop")).agg(
            n=("observed", "size"), predicted=("predicted", "mean"),
            observed=("observed", "mean"))
    bands.index = np.arange(1, len(bands) + 1)
    bands.index.name = "decile"
    imp = permutation_importance(model, x, y, scoring="neg_log_loss",
                                 n_repeats=5, random_state=SEED)
    importance = pd.DataFrame({"loss_increase": imp.importances_mean,
                               "sd": imp.importances_std}, index=x.columns).sort_values(
                                   "loss_increase", ascending=False)
    policy = pd.DataFrame([scenario(y, p, cal[1].mean(), prior, loss)
                           for prior in (.05, .10, .20) for loss in (5, 10, 20)])
    return dict(validation=cv, test=test, uncertainty=intervals(y, p, reference),
                deciles=bands, importance=importance, scenarios=policy)


if __name__ == "__main__":
    from .visual import plot

    with threadpool_limits(limits=1):
        results = study(load())
    folder = Path("reports")
    folder.mkdir(exist_ok=True)
    for name, table in results.items():
        table.to_csv(folder / f"{name}.csv", float_format="%.8f", index=name != "scenarios")
        print(name, table.round(4), sep="\n")
    plot(results).savefig(folder / "performance.png", dpi=150, bbox_inches="tight")

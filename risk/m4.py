"""Rebuild the interpretability comparison and aggregate audit trail."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from threadpoolctl import threadpool_limits

from .attribution import explain
from .data import DIGEST, SEED, cohort, load, partitions
from .evaluation import intervals, metrics
from .models import candidate
from .scorecard import BASE, PDO, build, lookup, points, probability


def run():
    (train, target), _, (x, y) = partitions(*cohort(load()))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv = cross_validate(build(), train, target, cv=folds, error_score="raise",
                        scoring=["neg_log_loss", "roc_auc"])
    validation = pd.DataFrame(dict(fold=range(1, 6), auc=cv["test_roc_auc"],
                                   log_loss=-cv["test_neg_log_loss"]))
    card = build().fit(train, target)
    boost = candidate(leaves=7).fit(train, target)
    detail = points(card, x)
    totals = detail.sum(axis=1)
    p = probability(totals).to_numpy()
    np.testing.assert_allclose(p, card.predict_proba(x)[:, 1], atol=1e-12, rtol=0)
    ref = boost.predict_proba(x)[:, 1]
    test = pd.DataFrame({"WoE logistic": metrics(y, p), "Boost 7": metrics(y, ref)}).T
    bounds = intervals(y, p, ref).rename(columns={"delta_vs_score": "card_minus_boost"})
    bins = lookup(card)
    iv = bins.groupby("feature").iv.sum().sort_values(ascending=False).to_frame()
    base, shap = explain(boost, train, x)
    importance = shap.abs().mean().sort_values(ascending=False).to_frame("mean_abs_shap")
    bands = pd.DataFrame(dict(points=totals, predicted=p, observed=y)).groupby(
        pd.qcut(totals, 10, labels=False)).agg(n=("points", "size"), points=("points", "mean"),
                                               predicted=("predicted", "mean"),
                                               observed=("observed", "mean"))
    bands.index = np.arange(1, len(bands) + 1)
    bands.index.name = "score_decile"
    meta = dict(seed=SEED, input_sha256=DIGEST, training_rows=len(train), test_rows=len(x),
                shap_base_log_odds=float(base), base_points=float(detail.base.iloc[0]),
                points_at_even_odds=BASE, points_to_double_good_odds=PDO,
                smoothing=card[0].alpha, quantile_bins=card[0].bins, logistic_C=card[1].C)
    tables = dict(validation=validation, test=test, uncertainty=bounds, scorecard=bins,
                  information_value=iv, shap=importance, bands=bands)
    return tables, meta


if __name__ == "__main__":
    from .m4_plot import figure

    with threadpool_limits(limits=1):
        tables, metadata = run()
    folder = Path("reports/m4")
    folder.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=name not in {"scorecard", "validation"},
                     float_format="%.12g")
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    figure(tables).savefig(folder / "comparison.png", dpi=150, bbox_inches="tight")
    print(tables["test"])

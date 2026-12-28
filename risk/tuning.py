"""Equal-trial TPE searches. Only the training partition enters nested CV."""
from time import perf_counter

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from .data import SEED
from .evaluation import metrics
from .models import candidate, encode
from .scorecard import build

TUNED = ("XGBoost", "LightGBM")
MODELS = ("Scorecard", "Boost 7", *TUNED)
BUDGET = 16
STARTUP = 6
INNER = 3
OUTER = 5


def estimator(name, params):
    if name == "Scorecard":
        return build()
    if name == "Boost 7":
        return candidate(leaves=7)
    common = dict(n_jobs=1, random_state=SEED, **params)
    if name == "XGBoost":
        model = xgb.XGBClassifier(tree_method="hist", eval_metric="logloss", **common)
    elif name == "LightGBM":
        model = lgb.LGBMClassifier(verbosity=-1, deterministic=True, force_col_wise=True,
                                   subsample_freq=1, **common)
    else:
        raise ValueError(name)
    return make_pipeline(FunctionTransformer(encode), model)


def suggest(trial, name):
    trial.suggest_int("n_estimators", 60, 240, step=30)
    trial.suggest_float("learning_rate", .02, .15, log=True)
    trial.suggest_float("reg_lambda", .1, 30., log=True)
    trial.suggest_float("subsample", .65, 1.)
    trial.suggest_float("colsample_bytree", .55, 1.)
    if name == "XGBoost":
        trial.suggest_int("max_depth", 2, 5)
        trial.suggest_int("min_child_weight", 5, 60)
    else:
        trial.suggest_int("num_leaves", 5, 24)
        trial.suggest_int("min_child_samples", 30, 150)


def splits(x, y, k):
    return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(x, y))


def search(name, x, y, stage, budget=BUDGET):
    """Cache only row-wise, target-independent encoding within this search."""
    encoded = encode(x)
    folds = splits(x, y, INNER)
    records = []

    def objective(trial):
        start = perf_counter()
        suggest(trial, name)
        losses = []
        for fit, val in folds:
            model = estimator(name, trial.params)[-1]
            model.fit(encoded.iloc[fit], y.iloc[fit])
            pred = model.predict_proba(encoded.iloc[val])[:, 1]
            losses.append(log_loss(y.iloc[val], pred))
        records.append(dict(model=name, stage=stage, trial=trial.number,
                            seconds=perf_counter() - start, log_loss=np.mean(losses),
                            **{f"inner_{i}": loss for i, loss in enumerate(losses, 1)},
                            **trial.params))
        return float(np.mean(losses))

    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=STARTUP)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=budget, n_jobs=1)
    return study.best_params, records


def develop(x, y, budget=BUDGET):
    trials, scores, final = [], [], {}
    for fold, (fit, val) in enumerate(splits(x, y, OUTER), 1):
        for name in MODELS:
            params = {}
            if name in TUNED:
                params, history = search(name, x.iloc[fit], y.iloc[fit], f"fold_{fold}", budget)
                trials.extend(history)
            model = estimator(name, params).fit(x.iloc[fit], y.iloc[fit])
            pred = model.predict_proba(x.iloc[val])[:, 1]
            scores.append(dict(model=name, fold=fold, **metrics(y.iloc[val], pred)))
    outer = pd.DataFrame(scores)
    winner = outer.groupby("model").log_loss.mean().idxmin()
    for name in TUNED:
        final[name], history = search(name, x, y, "final", budget)
        trials.extend(history)
    return outer, winner, final, pd.DataFrame(trials)

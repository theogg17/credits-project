"""Model selection on training folds followed by independent calibration."""
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import CODES, SCORE, SEED


def encode(x, scope="all"):
    if scope == "score":
        x = x[[SCORE]]
    elif scope == "bureau":
        x = x.drop(columns=SCORE)
    categorical = [c for c in ("MaxDelq2PublicRecLast12M", "MaxDelqEver") if c in x]
    numeric = x.drop(columns=categorical)
    parts = [numeric.mask(numeric.isin(CODES))]
    # Fixed schema, including codes absent in a particular fold.
    for code in CODES:
        parts.append(numeric.eq(code).astype(float).add_suffix(f"_{abs(code)}"))
    for col in categorical:
        parts.append(pd.DataFrame({f"{col}_{i}": x[col].eq(i).astype(float)
                                   for i in (*CODES, *range(10))}))
    return pd.concat(parts, axis=1)


def candidate(scope="all", leaves=None):
    transform = FunctionTransformer(encode, kw_args={"scope": scope})
    if leaves is None:
        return make_pipeline(transform, SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
    return make_pipeline(transform, HistGradientBoostingClassifier(
        max_leaf_nodes=leaves, max_iter=100, learning_rate=.05,
        min_samples_leaf=60, l2_regularization=2, early_stopping=False, random_state=SEED))


def select(train):
    x, y = train
    models = {"Score only": candidate("score"), "Bureau only": candidate("bureau"),
              "Logistic": candidate(), "Boost 7": candidate(leaves=7),
              "Boost 15": candidate(leaves=15)}
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        result = cross_validate(model, x, y, cv=folds, error_score="raise",
                                scoring=["neg_log_loss", "roc_auc"])
        loss = -result["test_neg_log_loss"]
        rows.append((name, loss.mean(), loss.std(ddof=1), result["test_roc_auc"].mean()))
    table = pd.DataFrame(rows, columns=["model", "log_loss", "fold_sd", "auc"]).set_index("model")
    winner = table.log_loss.idxmin()
    return table, models[winner].fit(x, y), candidate("score").fit(x, y)


def calibrate(fitted, calibration):
    return CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid").fit(*calibration)

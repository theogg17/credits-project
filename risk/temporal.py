"""M9: annual, label-mature backtest of SBA 7(a) charge-offs at first funding."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .evaluation import metrics

URL = (
    "https://data.sba.gov/sites/default/files/uploaded_resources/"
    "FOIA_7a_FY2010_FY2019_asof_260930.csv"
)
SHA = "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2"
AS_OF = pd.Timestamp("2026-09-30")
DATES = ["ApprovalDate", "FirstDisbursementDate", "ChargeOffDate", "AsOfDate"]
INPUTS = [
    "GrossApproval",
    "InitialInterestRate",
    "FixedorVariableInterestInd",
    "ProcessingMethod",
    "RevolverStatus",
    "NaicsCode",
]
COLUMNS = INPUTS + DATES + ["LoanStatus", "GrossChargeOffAmount"]
YEARS = (2017, 2018, 2019)


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Expected the exact SBA FY2010–19 September 2026 release")


def load_sba(path=Path("data/sba.csv")):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            download = Path(temp.name)
        try:
            with urlopen(URL, timeout=180) as response, download.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify(download)
            download.replace(path)
        finally:
            download.unlink(missing_ok=True)
    else:
        verify(path)
    return pd.read_csv(path, usecols=COLUMNS, dtype={"NaicsCode": "string"}, low_memory=False)


def cohort(raw):
    d = raw[COLUMNS].copy()
    for column in DATES:
        d[column] = pd.to_datetime(d[column], format="%Y-%m-%d", errors="raise")
    if not d.AsOfDate.eq(AS_OF).all() or d.ApprovalDate.isna().any():
        raise ValueError("Unexpected source vintage or missing approval date")
    funded, event = d.FirstDisbursementDate, d.ChargeOffDate
    end = funded + pd.DateOffset(months=24)
    ready = end + pd.Timedelta(days=90)
    invalid = (
        (d.LoanStatus.eq("CHGOFF") != event.notna())
        | (event < funded)
        | (event > AS_OF)
        | (d.GrossChargeOffAmount.gt(0) & event.isna())
        | d.LoanStatus.isin(["CANCLD", "COMMIT"])
    )
    reasons = np.select(
        [
            funded.isna(),
            funded < d.ApprovalDate,
            invalid,
            ready > AS_OF,
            funded >= pd.Timestamp("2019-10-01"),
        ],
        ["missing_funding", "before_approval", "inconsistent_event", "immature", "after_window"],
        default="eligible",
    )
    audit = pd.Series(reasons).value_counts().to_dict()
    keep = reasons == "eligible"
    x = d.loc[keep, INPUTS].copy()
    x["NaicsCode"] = x.NaicsCode.str[:2].fillna("unknown").astype(str)
    if x.isna().any().any() or (x.GrossApproval <= 0).any():
        raise ValueError("Unusable predictors")
    x["GrossApproval"] = np.log(x.GrossApproval)
    timeline = pd.DataFrame(
        {"funded": funded, "ready": ready, "event": (event.notna() & (event < end)).astype(int)}
    )
    return x, timeline.loc[keep], audit


def split(timeline, fy):
    start = pd.Timestamp(f"{fy - 1}-10-01")
    stop = pd.Timestamp(f"{fy}-10-01")
    train = timeline.index[timeline.ready < start]
    test = timeline.index[(timeline.funded >= start) & (timeline.funded < stop)]
    if train.empty or test.empty or len(train.intersection(test)):
        raise ValueError("Invalid temporal split")
    return train, test


def fit(x, y):
    transform = ColumnTransformer(
        [
            ("scale", StandardScaler(), INPUTS[:2]),
            ("levels", OneHotEncoder(handle_unknown="ignore"), INPUTS[2:]),
        ]
    )
    return make_pipeline(transform, LogisticRegression(C=1, max_iter=1000, tol=1e-7)).fit(x, y)


def evaluate(x, timeline):
    annual, monthly, boundaries = [], [], []
    frozen = None
    for year in YEARS:
        train, test = split(timeline, year)
        y = timeline.event
        annual_fit = fit(x.loc[train], y.loc[train])
        if frozen is None:
            frozen = annual_fit
        boundaries.append(
            dict(
                fy=year,
                training_n=len(train),
                last_funding=timeline.funded.loc[train].max().date(),
                last_ready=timeline.ready.loc[train].max().date(),
                test_start=timeline.funded.loc[test].min().date(),
                test_end=timeline.funded.loc[test].max().date(),
                test_n=len(test),
            )
        )
        yy = y.loc[test].to_numpy()
        for name, model in [("Prevalence", None), ("Frozen", frozen), ("Refit", annual_fit)]:
            p = (
                np.full(len(test), y.loc[train].mean())
                if model is None
                else model.predict_proba(x.loc[test])[:, 1]
            )
            annual.append(
                dict(
                    fy=year,
                    model=name,
                    n=len(yy),
                    events=int(yy.sum()),
                    observed=yy.mean(),
                    predicted=p.mean(),
                    **metrics(yy, p),
                )
            )
            if model is not None:
                loss = -np.log(np.where(yy == 1, p, 1 - p))
                by_month = pd.DataFrame(
                    dict(
                        month=timeline.funded.loc[test].dt.strftime("%Y-%m"),
                        event=yy,
                        predicted=p,
                        loss=loss,
                    )
                )
                group = by_month.groupby("month").agg(
                    n=("event", "size"),
                    events=("event", "sum"),
                    predicted=("predicted", "mean"),
                    loss=("loss", "mean"),
                )
                monthly.append(group.assign(model=name, fy=year).reset_index())
    return pd.DataFrame(annual), pd.concat(monthly, ignore_index=True), pd.DataFrame(boundaries)


def comparison(monthly):
    paired = monthly[monthly.fy > YEARS[0]].pivot(
        index="month", columns="model", values=["loss", "n"]
    )
    diff = paired.loss.Refit - paired.loss.Frozen
    weights = paired.n.Refit
    if len(diff) != 24 or not weights.equals(paired.n.Frozen) or diff.isna().any():
        raise ValueError("Expected 24 matched evaluation months")
    total = (diff * weights).sum()
    leave_one_out = (total - diff * weights) / (weights.sum() - weights)
    return dict(
        loans=int(weights.sum()),
        months=len(diff),
        refit_wins=int((diff < 0).sum()),
        delta=float(total / weights.sum()),
        omit_month_min=float(leave_one_out.min()),
        omit_month_max=float(leave_one_out.max()),
    )


def run(root=Path("reports/m9")):
    x, timeline, counts = cohort(load_sba())
    with threadpool_limits(limits=1):
        annual, monthly, boundaries = evaluate(x, timeline)
    summary = dict(
        source=URL,
        sha256=SHA,
        rows=sum(counts.values()),
        disposition=counts,
        horizon_months=24,
        delay_days=90,
        features=INPUTS,
        refit_minus_frozen=comparison(monthly),
    )
    root.mkdir(exist_ok=True, parents=True)
    for name, table in [("annual", annual), ("monthly", monthly), ("splits", boundaries)]:
        table.to_csv(root / f"{name}.csv", index=False, float_format="%.12g")
    (root / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(annual.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    run()

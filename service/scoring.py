"""Serve a declarative HELOC model without deserializing Python objects."""
from bisect import bisect_left
from math import log

from pydantic import ConfigDict, Field, create_model, model_validator
from scipy.special import expit

from risk.warehouse import MODEL_VERSION, digest

# Synthetic, deliberately independent of the public data rows.
EXAMPLE = dict(
    ExternalRiskEstimate=72, MSinceOldestTradeOpen=186, MSinceMostRecentTradeOpen=8,
    AverageMInFile=77, NumSatisfactoryTrades=18, NumTrades60Ever2DerogPubRec=0,
    NumTrades90Ever2DerogPubRec=0, PercentTradesNeverDelq=95, MSinceMostRecentDelq=36,
    MaxDelq2PublicRecLast12M=7, MaxDelqEver=6, NumTotalTrades=20, NumTradesOpeninLast12M=2,
    PercentInstallTrades=25, MSinceMostRecentInqexcl7days=6, NumInqLast6M=1,
    NumInqLast6Mexcl7days=1, NetFractionRevolvingBurden=32, NetFractionInstallBurden=51,
    NumRevolvingTradesWBalance=7, NumInstallTradesWBalance=3,
    NumBank2NatlTradesWHighUtilization=1, PercentTradesWBalance=50)
SPECIAL = {
    "ExternalRiskEstimate": {-9}, "MSinceMostRecentDelq": {-8, -7},
    "MSinceMostRecentInqexcl7days": {-8, -7},
    **{field: {-8} for field in (
        "MSinceOldestTradeOpen", "NetFractionRevolvingBurden", "NetFractionInstallBurden",
        "NumRevolvingTradesWBalance", "NumInstallTradesWBalance",
        "NumBank2NatlTradesWHighUtilization", "PercentTradesWBalance")}
}


def validate(self):
    values = self.model_dump()
    for key, v in values.items():
        if v < 0 and v not in SPECIAL.get(key, ()):
            raise ValueError(f"Unsupported missing code for {key}")
        if (key.startswith("Percent") or key == "ExternalRiskEstimate") and v > 100:
            raise ValueError(f"Invalid scale for {key}")
        if (key == "MaxDelqEver" and v not in range(2, 9)) or (
                key == "MaxDelq2PublicRecLast12M" and v not in {*range(8), 9}):
            raise ValueError("Invalid delinquency category")
    if self.NumInqLast6Mexcl7days > self.NumInqLast6M:
        raise ValueError("Inquiries excluding recent days cannot exceed total inquiries")
    return self


Profile = create_model(
    "SyntheticProfile", __config__=ConfigDict(extra="forbid", strict=True,
                                              json_schema_extra={"examples": [EXAMPLE]}),
    __validators__={"validate_fields": model_validator(mode="after")(validate)},
    **{k: (int, Field(ge=-9, le=1000000)) for k in EXAMPLE})


class Scorecard:
    def __init__(self, artifact, snapshot, run):
        if digest([snapshot, MODEL_VERSION, artifact]) != run:
            raise ValueError("Unexpected scorecard identity")
        if artifact["fields"] != list(EXAMPLE):
            raise ValueError("Unexpected scorecard schema")
        self.run = run
        self.model = artifact

    def score(self, row):
        model = self.model
        logit = model["intercept"]
        for name, weight in zip(model["fields"], model["coef"], strict=True):
            v = row[name]
            cuts = model["cuts"][name]
            if v < 0:
                key = f"code {v}"
            elif cuts is None:
                key = f"category {v}"
            else:
                i = bisect_left(cuts, v)
                low = float(cuts[i - 1]) if i else "-inf"
                high = float(cuts[i]) if i < len(cuts) else "inf"
                key = f"({low}, {high}]"
            mapping = model["woe"][name]
            logit += weight * (mapping[key] if cuts is not None and v >= 0 else mapping.get(key, 0.))
        return dict(probability=float(expit(logit)),
                    points=model["base"] - model["pdo"] * logit / log(2),
                    run_id=self.run)

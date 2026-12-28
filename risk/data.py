"""Immutable input snapshot and feature contract for the HELOC benchmark."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

URL = ("https://raw.githubusercontent.com/yaronshap/GloballyConsistentRules/"
       "d82041da60d2bf3db666100f3896ff8740eb43c1/heloc_dataset_v1.csv")
DIGEST = "e5a914f742ad7f8472c5417902ec06b321ebc5de1d68ec13f136d62c87a7fbf3"
TARGET = "RiskPerformance"
SCORE = "ExternalRiskEstimate"
CODES = (-7, -8, -9)
SEED = 1729


def _download():
    """Retry transient failures using the same pinned file via GitHub Contents."""
    api = Request("https://api.github.com/repos/yaronshap/GloballyConsistentRules/"
                  "contents/heloc_dataset_v1.csv?ref=d82041da60d2bf3db666100f3896ff8740eb43c1",
                  headers={"Accept": "application/vnd.github.raw+json"})
    for attempt, location in enumerate((URL, api, URL, api)):
        try:
            with urlopen(location, timeout=45) as response:
                return response.read()
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def load(path=Path("data/heloc.csv")):
    path = Path(path)
    if path.exists():
        raw = path.read_bytes()
    else:
        raw = _download()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("HELOC snapshot mismatch. Verify source and line endings.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return pd.read_csv(BytesIO(raw))


def cohort(frame):
    if not frame[TARGET].isin(["Good", "Bad"]).all():
        raise ValueError("Unknown target")
    x = frame.drop(columns=TARGET)
    if x.isna().any().any() or ((x < 0) & ~x.isin(CODES)).any().any():
        raise ValueError("Unexpected missing value or sentinel")
    usable = x.ge(0).any(axis=1)
    # Exact repeated records are counted once. Never silently resolve label conflicts.
    unique = frame.loc[usable].drop_duplicates()
    features = unique.drop(columns=TARGET)
    if features.duplicated().any():
        raise ValueError("Conflicting labels require a grouped split")
    return features, unique[TARGET].eq("Bad").astype(int)


def partitions(x, y):
    dev, test = train_test_split(x.index, test_size=.2, stratify=y, random_state=SEED)
    train, cal = train_test_split(dev, test_size=.25, stratify=y.loc[dev], random_state=SEED)
    return [(x.loc[i], y.loc[i]) for i in (train, cal, test)]

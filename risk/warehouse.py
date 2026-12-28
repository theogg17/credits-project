"""Transactional HELOC warehouse. Only the verified historical snapshot is supported."""
import json
import os
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import sklearn
from psycopg.types.json import Jsonb
from sqlalchemy import create_engine, text
from threadpoolctl import threadpool_limits

from .data import DIGEST, SEED, TARGET, cohort, load, partitions
from .scorecard import BASE, PDO, build, points, probability

FEATURE_VERSION = "heloc-raw-v1"
MODEL_VERSION = "woe-logit-v1"
EXPECTED = dict(train=5922, calibration=1974, test=1974, unscorable=588, duplicate=1)


def engine():
    url = os.environ["DATABASE_URL"]
    if not url.startswith("postgresql+psycopg://"):
        raise ValueError("Use a dedicated postgresql+psycopg database")
    return create_engine(url, hide_parameters=True)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Batch:
    snapshot: str
    run: str
    features: list
    outcomes: list
    artifact: dict
    predictions: list


def prepare():
    raw = load()
    x, y = cohort(raw)
    train, calibration, test = partitions(x, y)
    labels = np.full(len(raw), "duplicate", dtype=object)
    fields = raw.drop(columns=TARGET)
    labels[fields.lt(0).all(axis=1)] = "unscorable"
    for name, (part, _) in zip(("train", "calibration", "test"), (train, calibration, test)):
        labels[part.index] = name
    features = [(i, label, row) for i, (label, row) in
                enumerate(zip(labels, fields.to_dict("records")), 1)]
    outcomes = list(enumerate(raw[TARGET].eq("Bad").tolist(), 1))
    if len(fields.columns) != 23 or Counter(labels) != EXPECTED:
        raise ValueError("Unexpected cohort composition")
    snapshot = digest([DIGEST, FEATURE_VERSION, SEED, labels.tolist(), fields.columns.tolist()])
    with threadpool_limits(limits=1):
        card = build().fit(*train)
        parts = points(card, test[0])
        scores = parts.sum(axis=1)
        p = card.predict_proba(test[0])[:, 1]
    np.testing.assert_allclose(probability(scores), p, rtol=0, atol=1e-12)
    evidence = card[0]
    artifact = dict(sklearn=sklearn.__version__, fields=list(evidence.feature_names_in_),
                    cuts={key: None if v is None else v.tolist()
                          for key, v in evidence.cuts_.items()}, woe=evidence.maps_,
                    coef=card[1].coef_[0].tolist(), intercept=float(card[1].intercept_[0]),
                    bins=evidence.bins, alpha=evidence.alpha, C=card[1].C, base=BASE, pdo=PDO)
    run = digest([snapshot, MODEL_VERSION, artifact])
    predictions = sorted((int(i) + 1, float(prob), float(score))
                         for i, prob, score in zip(scores.index, p, scores))
    return Batch(snapshot, run, features, outcomes, artifact, predictions)


def _copy(conn, statement, rows):
    with conn.connection.driver_connection.cursor() as cursor:
        with cursor.copy(statement) as stream:
            for row in rows:
                stream.write_row(row)


def persist(conn, batch):
    """Caller owns the transaction. Concurrent loads serialize per snapshot."""
    ids = dict(snapshot=batch.snapshot, run=batch.run)
    conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:snapshot, 0))"), ids)
    created = conn.scalar(text("""
        INSERT INTO heloc.snapshot(snapshot_id, source_sha256, feature_version, split_seed, source_rows)
        VALUES (:snapshot, :sha, :version, :seed, :n)
        ON CONFLICT DO NOTHING RETURNING snapshot_id
    """), dict(ids, sha=DIGEST, version=FEATURE_VERSION, seed=SEED, n=len(batch.features)))
    if created:
        _copy(conn, "COPY heloc.feature (snapshot_id,row_no,partition,payload) FROM STDIN",
              ((created, i, label, Jsonb(row)) for i, label, row in batch.features))
        _copy(conn, "COPY heloc.outcome (snapshot_id,row_no,bad) FROM STDIN",
              ((created, i, bad) for i, bad in batch.outcomes))
    added = conn.scalar(text("""
        INSERT INTO heloc.model_run(run_id,snapshot_id,model_version,artifact)
        VALUES (:run,:snapshot,:version,CAST(:artifact AS jsonb))
        ON CONFLICT DO NOTHING RETURNING run_id
    """), dict(ids, version=MODEL_VERSION, artifact=json.dumps(batch.artifact, allow_nan=False)))
    if added:
        _copy(conn, "COPY heloc.prediction (run_id,snapshot_id,row_no,probability,points) FROM STDIN",
              ((added, batch.snapshot, *row) for row in batch.predictions))
    verify(conn, batch)
    return bool(added)


def verify(conn, batch):
    """Reject silent drift on first write and on a repeated load."""
    ids = dict(snapshot=batch.snapshot, run=batch.run)
    queries = [
        ("SELECT source_sha256,feature_version,split_seed,source_rows FROM heloc.snapshot "
         "WHERE snapshot_id=:snapshot", [(DIGEST, FEATURE_VERSION, SEED, len(batch.features))]),
        ("SELECT row_no,partition,payload FROM heloc.feature WHERE snapshot_id=:snapshot "
         "ORDER BY row_no", batch.features),
        ("SELECT row_no,bad FROM heloc.outcome WHERE snapshot_id=:snapshot ORDER BY row_no",
         batch.outcomes),
        ("SELECT snapshot_id,model_version,artifact FROM heloc.model_run WHERE run_id=:run",
         [(batch.snapshot, MODEL_VERSION, batch.artifact)]),
        ("SELECT row_no,probability,points FROM heloc.prediction WHERE run_id=:run ORDER BY row_no",
         batch.predictions),
    ]
    for sql, expected in queries:
        if [tuple(row) for row in conn.execute(text(sql), ids)] != expected:
            raise ValueError("Stored evidence differs from the prepared batch")
    result = conn.execute(text("SELECT scored,brier FROM heloc.performance WHERE run_id=:run"),
                          ids).one()
    if result.scored != EXPECTED["test"] or abs(result.brier - .179624463515) > 1e-6:
        raise ValueError("Database metrics disagree with the M5 scorecard benchmark")


def main():
    batch = prepare()
    with engine().begin() as conn:
        added = persist(conn, batch)
        result = conn.execute(text("SELECT * FROM heloc.performance WHERE run_id=:run"),
                              {"run": batch.run}).mappings().one()
    print("Inserted" if added else "Verified existing run", dict(result))


if __name__ == "__main__":
    main()

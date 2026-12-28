"""Publish a content-addressed, non-executable JSON scorecard to a local MLflow registry."""
import json
import os
from pathlib import Path

import numpy as np
from mlflow import MlflowClient
from sqlalchemy import text

from risk.warehouse import MODEL_VERSION, engine, persist, prepare

from .monitor import historical
from .scoring import Profile, Scorecard

NAME = "HELOC-scorecard"


def benchmark(batch, card):
    train = [card.score(row)["probability"] for _, part, row in batch.features if part == "train"]
    p, y = [], []
    for i, prob, points in batch.predictions:
        row = Profile.model_validate(batch.features[i - 1][2]).model_dump()
        result = card.score(row)
        if abs(result["probability"] - prob) > 1e-12 or abs(result["points"] - points) > 1e-9:
            raise ValueError("Serving parity check failed")
        p.append(prob)
        y.append(int(batch.outcomes[i - 1][1]))
    return historical(train, np.array(p), np.array(y))


def register(batch, summary, root):
    root.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{root}/tracking.db"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp = client.get_experiment_by_name(NAME)
    if not exp:
        exp_id = client.create_experiment(NAME, artifact_location=(root / "artifacts").as_uri())
        client.create_registered_model(NAME, description="HELOC research scorecard in JSON format")
    else:
        exp_id = exp.experiment_id
    versions = client.search_model_versions(f"name = '{NAME}'")
    version = next((v for v in versions if v.tags.get("warehouse_run") == batch.run), None)
    if version is None:
        run = client.create_run(exp_id, run_name=f"{MODEL_VERSION}-{batch.run[:10]}")
        key = run.info.run_id
        try:
            for field, value in dict(warehouse_run=batch.run, snapshot=batch.snapshot,
                                     model=MODEL_VERSION, C=batch.artifact["C"],
                                     bins=batch.artifact["bins"], alpha=batch.artifact["alpha"]).items():
                client.log_param(key, field, value)
            for field in ("auc", "brier", "psi", "n"):
                client.log_metric(key, field, summary[field])
            client.log_dict(key, batch.artifact, "model/card.json")
            client.log_dict(key, summary, "benchmark.json")
            version = client.create_model_version(NAME, run.info.artifact_uri + "/model",
                                                  run_id=key, tags={"warehouse_run": batch.run})
            client.set_terminated(key)
        except Exception:
            client.set_terminated(key, status="FAILED")
            raise
    path = client.download_artifacts(version.run_id, "model/card.json")
    artifact = json.loads(Path(path).read_text())
    card = Scorecard(artifact, batch.snapshot, batch.run)
    return card, dict(version=str(version.version), tracking_run=version.run_id,
                      experiment=exp_id, run_id=batch.run, snapshot=batch.snapshot)


def bootstrap():
    batch = prepare()
    db = engine()
    try:
        with db.begin() as conn:
            persist(conn, batch)
            stored = conn.scalar(text("SELECT artifact FROM heloc.model_run WHERE run_id=:id"),
                                 {"id": batch.run})
    finally:
        db.dispose()
    summary = benchmark(batch, Scorecard(stored, batch.snapshot, batch.run))
    root = Path(os.environ.get("HELOC_STATE", "state")).resolve()
    card, release = register(batch, summary, root)
    benchmark(batch, card)
    return card, release, summary

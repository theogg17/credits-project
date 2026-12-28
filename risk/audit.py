"""Export aggregate warehouse checks, with no row-level data or credentials."""
import json
from pathlib import Path

from sqlalchemy import text

from .warehouse import EXPECTED, engine, prepare, verify


def audit(conn, batch):
    verify(conn, batch)
    counts = dict(conn.execute(text("""
        SELECT partition, count(*) FROM heloc.feature
        WHERE snapshot_id=:id GROUP BY partition
    """), {"id": batch.snapshot}).tuples().all())
    if counts != EXPECTED:
        raise ValueError("Partition counts differ from the contract")
    row = conn.execute(text("""
        SELECT scored, mean_prediction, observed, brier, model_version, feature_version
        FROM heloc.performance WHERE run_id=:id
    """), {"id": batch.run}).mappings().one()
    return dict(snapshot_id=batch.snapshot, run_id=batch.run, partitions=counts,
                **{k: round(float(row[k]), 10) if k in ("mean_prediction", "observed", "brier")
                   else row[k] for k in row})


if __name__ == "__main__":
    batch = prepare()
    with engine().connect() as conn:
        summary = audit(conn, batch)
    folder = Path("reports/m6")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary)

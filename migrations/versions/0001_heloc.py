"""Versioned feature snapshots and held-out scorecard runs."""
from alembic import op

revision = "0001_heloc"
down_revision = None

DDL = [
    "CREATE SCHEMA heloc",
    """CREATE TABLE heloc.snapshot (
        snapshot_id text PRIMARY KEY,
        source_sha256 text NOT NULL CHECK (length(source_sha256) = 64),
        feature_version text NOT NULL,
        split_seed integer NOT NULL,
        source_rows integer NOT NULL CHECK (source_rows > 0),
        loaded_at timestamptz NOT NULL DEFAULT now()
    )""",
    """CREATE TABLE heloc.feature (
        snapshot_id text REFERENCES heloc.snapshot,
        row_no integer CHECK (row_no > 0),
        partition text NOT NULL CHECK (partition IN
            ('train','calibration','test','unscorable','duplicate')),
        payload jsonb NOT NULL CHECK (jsonb_typeof(payload) = 'object'
                                     AND NOT (payload ? 'RiskPerformance')),
        PRIMARY KEY (snapshot_id, row_no),
        UNIQUE (snapshot_id, row_no, partition)
    )""",
    """CREATE TABLE heloc.outcome (
        snapshot_id text,
        row_no integer,
        bad boolean NOT NULL,
        PRIMARY KEY (snapshot_id, row_no),
        FOREIGN KEY (snapshot_id, row_no) REFERENCES heloc.feature
    )""",
    """CREATE TABLE heloc.model_run (
        run_id text PRIMARY KEY,
        snapshot_id text NOT NULL REFERENCES heloc.snapshot,
        model_version text NOT NULL,
        artifact jsonb NOT NULL CHECK (jsonb_typeof(artifact) = 'object'),
        created_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE (run_id, snapshot_id)
    )""",
    """CREATE TABLE heloc.prediction (
        run_id text NOT NULL,
        snapshot_id text NOT NULL,
        row_no integer NOT NULL,
        partition text NOT NULL DEFAULT 'test' CHECK (partition = 'test'),
        probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
        points double precision NOT NULL CHECK (points > '-Infinity' AND points < 'Infinity'),
        PRIMARY KEY (run_id, row_no),
        FOREIGN KEY (run_id, snapshot_id) REFERENCES heloc.model_run (run_id, snapshot_id),
        FOREIGN KEY (snapshot_id, row_no, partition)
            REFERENCES heloc.feature (snapshot_id, row_no, partition)
    )""",
    "CREATE INDEX prediction_history ON heloc.prediction (snapshot_id, row_no)",
    """CREATE VIEW heloc.performance AS
        SELECT p.run_id, p.snapshot_id, m.model_version, s.feature_version,
               count(*) AS scored, avg(p.probability) AS mean_prediction,
               avg(o.bad::int) AS observed,
               avg(power(p.probability - o.bad::int, 2)) AS brier
        FROM heloc.prediction p
        JOIN heloc.outcome o USING (snapshot_id, row_no)
        JOIN heloc.model_run m USING (run_id, snapshot_id)
        JOIN heloc.snapshot s USING (snapshot_id)
        GROUP BY p.run_id, p.snapshot_id, m.model_version, s.feature_version""",
]


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    op.execute("DROP VIEW heloc.performance")
    for name in ("prediction", "model_run", "outcome", "feature", "snapshot"):
        op.execute(f"DROP TABLE heloc.{name}")
    op.execute("DROP SCHEMA heloc")

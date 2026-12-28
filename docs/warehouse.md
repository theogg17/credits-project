# Replaying the HELOC scorecard in PostgreSQL

The warehouse records a retrospective experiment. A record number identifies a row inside one file. It cannot link a person across files. A run timestamp records an ETL event, not the date of a loan application.

## Data model

```mermaid
erDiagram
    SNAPSHOT ||--|{ FEATURE : contains
    FEATURE ||--|| OUTCOME : has
    SNAPSHOT ||--o{ MODEL_RUN : supports
    MODEL_RUN ||--|{ PREDICTION : produces
    FEATURE ||--o{ PREDICTION : "test only"
```

| Object in heloc | Grain and purpose |
|---|---|
| snapshot | One verified file, feature contract and split assignment. Stores the source digest, version, seed and count. |
| feature | One source data row per snapshot. The 23 bureau fields live in JSONB. The partition records eligibility. |
| outcome | One separate historical label per row. This separation supports review of leakage. It is not a permissions boundary. |
| model_run | One fitted artifact per snapshot and model release. Stores field order, WoE maps, bin boundaries, coefficients, intercept, scaling, settings and scikit-learn version. |
| prediction | One pair of probability and unrounded points per run and test row. Composite foreign keys enforce snapshot alignment and test membership. |
| performance | SQL view joining outcomes after scoring to compute coverage, observed frequency and mean squared probability error. |

## Run against an empty research database

Use Python 3.12 with the root requirements installed. Set `DATABASE_URL` in the environment for an isolated PostgreSQL 16 database. The URL must start with `postgresql+psycopg://`. The migration role needs permission to create the schema and version table. Keep credentials outside Git.

Example for a local PostgreSQL installation with peer authentication and a role allowed to create databases, from the repository root:

```bash
createdb heloc_research
export DATABASE_URL='postgresql+psycopg:///heloc_research'
python -m alembic upgrade head
python -m risk.warehouse
python -m risk.warehouse
python -m risk.audit
psql -d heloc_research -v ON_ERROR_STOP=1 -f sql/audit.sql
```

The first run verifies the original file, fits the M4 model on the 5,922 training records and uses COPY to store features, outcomes and 1,974 test predictions. The second run checks the existing evidence. The audit writes only aggregates and identifiers to [audit.json](../reports/m6/audit.json). A different numerical environment can change the fitted artifact hash. The final query in [audit.sql](../sql/audit.sql) should return zero rows. For a private row-level trace, pass a snapshot ID and a positive one-based data row number to [history.sql](../sql/history.sql) using psql variables. Do not publish the result.

## Failure and version semantics

- The raw file stays in the ignored data directory. All source rows have a disposition, including 588 unscorable rows and one exact repeat. These rows never receive predictions.
- The snapshot key covers source bytes via SHA-256, field order, feature release, split seed and ordered partition labels. Bump the feature release when transformation semantics change. Row numbers start at one after the CSV header.
- The run key covers the snapshot key, model release and fitted JSON artifact. A changed release or fit creates a new run. Identical retries reuse the original timestamp. Individual retry attempts are not retained.
- A transaction-level advisory lock serializes writers for a snapshot. A new load and its checks share one transaction. The loader compares all five tables against the prepared batch, then checks the SQL Brier score against M5 within 0.000001. Any mismatch aborts the load. Existing drift requires investigation. The loader never overwrites it.
- This full read-back is affordable at this scale. Larger portfolios would need chunk-level validation. The current metric gate intentionally covers only this fixed benchmark. Review it before admitting another model or snapshot.
- Integration tests require a disposable, migrated, empty database with `HELOC_INTEGRATION=1`. Run `python -m unittest discover -s tests -p test_m6.py -v`. CI validates downgrade and upgrade before loading. Downgrading removes all warehouse tables and their data. Never run that check on retained history.

The database does not issue lending decisions. Application code preserves history, but a privileged SQL user can still change it. Production use would require role separation, access logging, retention controls and independent model validation.

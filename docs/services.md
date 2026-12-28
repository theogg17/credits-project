# Local scoring and monitoring lab

The Compose project runs the reference scorecard, PostgreSQL 16 and a local MLflow tracking UI. Use synthetic examples only. The model estimates the event rate for a historical, resampled population. No application is accepted or declined by the API.

## Quick start

Install Docker with Compose v2 and run the following command in the repository root. The first build downloads Python dependencies and the pinned HELOC snapshot.

```bash
docker compose up --build -d --wait
```

| Local address | What to try |
|---|---|
| [Dashboard](http://127.0.0.1:8000/) | Click **Score example**, change the external score, then compare the result. Switch to **Distribution**. |
| [OpenAPI explorer](http://127.0.0.1:8000/docs) | Expand POST /v1/score, select Try it out and execute the prefilled synthetic profile. |
| [MLflow](http://127.0.0.1:5000/) | Open HELOC-scorecard to inspect parameters, metrics, model version and JSON artifacts. |

```bash
curl -fsS http://127.0.0.1:8000/v1/example | \
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8000/v1/score
docker compose ps
docker compose logs --tail 60 api
docker compose down
```

The example should return about **622.61 points** and **0.31354 sample probability**. The run identifier binds the result to a specific artifact. Stopping with the last command retains the three named volumes. The dashboard and registry bind to loopback. PostgreSQL has no host port. The default database password is for this isolated demo. You can set HELOC_DB_PASSWORD to a URL-safe random value before the first start. This local setup has no authentication layer for the HTTP services. Do not expose these ports publicly.

## Startup and model integrity

```mermaid
flowchart TD
    A["Verified HELOC snapshot"] --> B["Fit fixed scorecard"]
    B --> C["PostgreSQL replay"]
    C --> D["MLflow run and JSON model"]
    D --> E["Verify digest and test parity"]
    E --> F["FastAPI"]
    F --> G["Dashboard"]
```

1. The API container applies Alembic migrations and runs the M6 ETL. It recomputes the fixed training fit to verify reproducibility on every startup. The warehouse preserves earlier releases.
2. The loader reads the stored coefficients, cut points and WoE tables. A separate scalar implementation reconstructs the score. All 1,974 test rows must agree with the batch path within absolute tolerances of 1e-12 for probability and 1e-9 for points.
3. The MLflow client stores parameters, aggregate metrics and a declarative JSON model. The model registry entry references the JSON directory. Use the supplied Scorecard reader to load it. Registry metadata is in SQLite and files are on the same local volume. Both containers mount it at the same path.
4. A matching warehouse run reuses an existing model version. The loader downloads that version's artifact, checks its identity against the warehouse run and repeats the parity test. Only then does the API start accepting requests. The UI starts after API readiness.

## Request contract

| Endpoint | Behavior |
|---|---|
| GET /health | Confirms that a verified model is loaded. Subsequent scoring is in memory. This endpoint does not poll the database. |
| GET /v1/example | Returns the fixed synthetic 23-field payload. |
| POST /v1/score | Returns probability, points and run ID. Missing or extra fields, invalid codes and non-integer inputs return HTTP 422. |
| GET /v1/monitor | Returns release metadata, historical aggregates and a bounded traffic summary. |

Validation covers the benchmark schema, recognized special codes and basic ranges. It does not enforce every relationship between bureau variables. The simulator varies three fields independently. Input payloads and individual demo responses are not written to the warehouse. Uvicorn access logs are disabled. Validation failures return a generic message without echoed values.

## Reading the dashboard

**Historical sample.** Calibration plots mean predicted probability and observed delinquency separately in each fixed ten-percentage-point risk band. Distribution compares the training and test shares in those same bins. PSI sums (current share − reference share) × ln(current share / reference share) with 0.5 added to each bin count before normalization. The last bin includes 1. The split is random. A low PSI does not establish stability over calendar time.

**Demo traffic.** One worker holds the last 500 scoring calls in memory. The dashboard refreshes every ten seconds and after each submission. Latency p95 covers API processing up to response construction, including client errors. Counts separate 4xx and 5xx responses. Demo PSI stays blank until the window contains 100 successful scores. This display minimum is an engineering choice. Synthetic repetition can produce large shifts. Demo traffic has no labels, so it cannot establish current accuracy or calibration. Restarting the API clears the window.

**Testing.** Run `docker compose exec api python -m unittest discover -s checks -v` for contract, parity, registry and monitoring checks. CI also exercises the UI in Chrome and checks that the same release survives an API restart. Use `docker compose logs api mlflow` if startup fails. An occupied local port, unavailable snapshot or inconsistent persisted evidence should be investigated before restarting.

# HELOC | Credit risk modeling and monitoring

[![Research checks](https://github.com/theogg17/credits-project/actions/workflows/checks.yml/badge.svg)](https://github.com/theogg17/credits-project/actions/workflows/checks.yml)
[![Local stack](https://github.com/theogg17/credits-project/actions/workflows/services.yml/badge.svg)](https://github.com/theogg17/credits-project/actions/workflows/services.yml)

**Can a transparent scorecard compete with tuned gradient boosting?** On 1,974 historical test accounts, the scorecard achieved **0.8044 ROC AUC** and **0.1796 Brier score**. Its small log-loss advantage over the tree models is uncertain. This project follows the evidence from raw data and nested validation through PostgreSQL, a versioned MLflow model and a FastAPI dashboard.

[Scorecard notebook](notebooks/scorecard.ipynb) · [Tuning study](notebooks/tuning.ipynb) · [Experiment register](docs/experiments.md) · [Service guide](docs/services.md)

## Run the demo

From the repository root with Docker Compose v2 installed:

```bash
docker compose up --build -d --wait
```

Open the [dashboard](http://127.0.0.1:8000/), [Swagger UI](http://127.0.0.1:8000/docs) or [MLflow](http://127.0.0.1:5000/). Use **Score example** to try a synthetic profile. Stop with `docker compose down`. The database and registry persist locally. There is no public scoring endpoint.

![HELOC dashboard showing held-out calibration and the synthetic profile simulator](reports/m8/dashboard.png)

## Review the evidence

| Question | Where to look |
|---|---|
| How much does bureau history add to an existing score? | [Baseline analysis](notebooks/heloc.ipynb) · [Research notes and reproduction](docs/heloc.md) |
| Can the scorecard compete with boosted trees? | [Nested validation](reports/m5/outer.csv) · [Paired uncertainty](reports/m5/paired_loss.csv) |
| Do predicted risks match observed rates? | [Calibration by band with 95% intervals](reports/m8/reliability.csv) |
| How does the pipeline recover from errors? | [PostgreSQL lineage and rollback](docs/warehouse.md) · [Integration tests](tests/test_m6.py) |
| Which model serves a request? | [Registry and startup checks](service/release.py) · [API](service/api.py) |

## Scope

The HELOC label records serious delinquency within 24 months among previously booked accounts. The data are resampled and have no application dates. Future performance, fairness and the outcomes of rejected applicants remain unknown. Simulated payoffs use assumed costs. Use synthetic inputs only.

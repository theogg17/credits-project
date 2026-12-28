# Credit risk | Model validation and monitoring

[![Research checks](https://github.com/theogg17/credits-project/actions/workflows/checks.yml/badge.svg)](https://github.com/theogg17/credits-project/actions/workflows/checks.yml)
[![Local stack](https://github.com/theogg17/credits-project/actions/workflows/services.yml/badge.svg)](https://github.com/theogg17/credits-project/actions/workflows/services.yml)

**When should a lender refresh a model?** In FY2019, an annual refit improved ROC AUC from **0.714 to 0.738** but predicted **456 charge-offs** where 250 were recorded. This repository explores the trade-off between ranking and calibration through two independent studies.

| Study | Design | Evidence |
|---|---|---|
| SBA 7(a) · Business loans | 545,751 source records, 160,385 out-of-time evaluations, three fiscal years | [Temporal notebook](notebooks/temporal.ipynb) · [Backtest and limitations](docs/temporal.md) |
| HELOC · Home equity credit | 10,459 records, 192 tuning trials, 1,974 held-out predictions | [Scorecard](notebooks/scorecard.ipynb) · [Nested validation](notebooks/tuning.ipynb) · [Experiment register](docs/experiments.md) |

## SBA · Annual refit versus a frozen model

The model estimates a recorded charge-off within 24 months of first funding. Each fit uses loans with complete outcome windows plus a 90-day reporting margin. Over FY2018–19, annual refitting reduced average log loss only slightly, from 0.043431 to 0.043391. The advantage reversed in FY2019. **Model promotion should account for calibration as well as ranking.**

![Annual comparison on funding cohorts](reports/m9/temporal.png)

## HELOC · Run the local demo

The separate HELOC scorecard estimates serious delinquency within 24 months. It achieved **0.8044 ROC AUC** and **0.1796 Brier score**. Its small log-loss advantage over tuned trees remains uncertain. The API checks all 1,974 test predictions against the MLflow artifact before it starts accepting requests.

[Service guide](docs/services.md) · [API](service/api.py) · [Warehouse](docs/warehouse.md) · [Monitoring](service/monitor.py)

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

## Reproduce the research

Use Python 3.12 in a clean virtual environment. The SBA and HELOC notebooks cover different targets. Their AUCs should not be compared directly.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m risk.replay
python -m risk.temporal
python -m risk.temporal_plot
```

The SBA download is about 244 MiB and includes identifying fields. Keep it local. The [temporal notebook](notebooks/temporal.ipynb) needs only the published aggregates. The [HELOC instructions](docs/heloc.md) include the full tuning commands.

## Scope

The HELOC label records serious delinquency within 24 months among previously booked accounts. The data are resampled and have no application dates. Future performance, fairness and the outcomes of rejected applicants remain unknown. Simulated payoffs use assumed costs. Use synthetic inputs only.

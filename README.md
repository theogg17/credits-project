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

## M7–M8 · Serving and monitoring

- **Serving.** The API verifies the registered JSON model against all 1,974 held-out predictions before becoming ready. A score returns the model run ID. [API code](service/api.py) · [Registry and parity check](service/release.py)
- **Monitoring.** Inspect calibration, train/test score distributions, rolling p95 latency and error counts. The [reference PSI of 0.0041](reports/m8/benchmark.json) compares random splits. A separate demo PSI appears after 100 valid example requests. [Monitoring code](service/monitor.py)
- **Scope.** This is a local research demo for a resampled historical cohort. Use synthetic inputs only. It makes no lending decisions. Independent temporal validation remains open.

## What does bureau history add to an external score?

[Executed notebook](notebooks/heloc.ipynb) · [Model comparison](reports/validation.csv) · [Policy scenarios](reports/scenarios.csv) · [Tests](tests/test_risk.py)

Can a lender rank serious delinquency risk better by combining an existing score with the underlying credit history? On 1,974 held-out home equity lines of credit, gradient boosting raised ROC AUC from **0.766 to 0.799**. The paired 95% bootstrap interval for the improvement was **+0.023 to +0.043**.

The highest-risk tenth had an observed delinquency rate of 89.4%, compared with 11.1% in the lowest tenth. Both rates describe a resampled research dataset. Applying them directly to a new loan portfolio would be misleading.

![Held-out deciles and calibration curve](reports/performance.png)

## M6 · Can the database reproduce the model evaluation?

[PostgreSQL setup and schema](docs/warehouse.md) · [ETL](risk/warehouse.py) · [Audit SQL](sql/audit.sql) · [Aggregate results](reports/m6/audit.json)

A versioned PostgreSQL 16 pipeline tracks the source snapshot, feature contract, fitted scorecard and held-out predictions. The SQL view joins outcomes after scoring and reproduces the scorecard's **0.179624 Brier score** across **1,974 test records**. The loader checks repeated imports for drift. Integration tests cover rollback, duplicate loads and model history. The Python experiments still run without a database.

## M5 · Does tuning justify the extra complexity?

[Tuning notebook](notebooks/tuning.ipynb) · [Experiment register](docs/experiments.md) · [All 192 trials](reports/m5/trials.csv) · [Test metrics](reports/m5/test.csv)

The scorecard had the lowest mean log loss across five outer folds. Optuna tuned XGBoost and LightGBM on three inner folds per search. All paired test intervals for the change in log loss include zero. The scorecard stays our research reference because it combines competitive probability estimates with an auditable points table.

| Model | Outer log loss ↓ | Test ROC AUC ↑ | Test log loss ↓ |
|---|---:|---:|---:|
| Scorecard | **0.52854** | **0.80444** | **0.54124** |
| LightGBM | 0.52985 | 0.80045 | 0.54335 |
| XGBoost | 0.53060 | 0.79949 | 0.54437 |
| Boost 7 | 0.53137 | 0.79907 | 0.54508 |

![Final search and paired bootstrap differences](reports/m5/tuning.png)

## M4 · Can an interpretable scorecard keep up?

[Executed scorecard notebook](notebooks/scorecard.ipynb) · [Experiment register](docs/experiments.md) · [Point lookup](reports/m4/scorecard.csv) · [SHAP ranking](reports/m4/shap.csv)

A logistic model with weight-of-evidence bins achieved **0.8044 AUC** and **0.5412 log loss** on the same test accounts. The raw boosted model reached 0.7991 and 0.5451. This follow-up reuses an inspected split, so the small difference is exploratory. The points model remains a challenger. Higher points mean lower risk, with 20 points doubling the fitted odds of staying current relative to serious delinquency.

![Scorecard and grouped SHAP](reports/m4/comparison.png)

## M1–M3 · Original experiment

The positive class is `RiskPerformance = Bad`, serious delinquency of 90+ days within 24 months. The study predicts repayment performance on observed accounts. It cannot infer which rejected applicants would have repaid.

| Held-out model | ROC AUC ↑ | Average precision ↑ | Log loss ↓ | Brier ↓ |
|:--|--:|--:|--:|--:|
| Training prevalence | 0.5000 | 0.5203 | 0.6923 | 0.2496 |
| External score only, calibrated | 0.7661 | 0.7505 | 0.5813 | 0.1969 |
| Gradient boosting, raw | 0.7991 | 0.7905 | 0.5451 | 0.1822 |
| Gradient boosting, sigmoid | 0.7991 | 0.7905 | 0.5454 | 0.1823 |

1. **Define coverage.** Of 10,459 records, 588 have no usable bureau values (5.62%). Route these out of the scoring study for separate review. Count one repeated complete record once, leaving 9,870 rows. Identical records may represent distinct people because no borrower ID is available.
2. **Split before fitting.** Stratify into training (5,922), calibration (1,974) and test (1,974) with seed 1729. Encode special values −7, −8 and −9 separately and one-hot encode both maximum delinquency categories. Median imputation and scaling for logistic regression are fitted within folds. Trees handle missing numeric values directly.
3. **Select by five-fold mean log loss.** Compare score-only, bureau-only and full logistic regression against histogram gradient boosting with 7 or 15 leaves per tree. Seven leaves win narrowly (0.5314 vs 0.5326). Removing the external score from logistic regression raises loss from 0.5372 to 0.5409.
4. **Freeze and calibrate.** Estimate a sigmoid on the calibration split. The extra step slightly worsens the two holdout probability losses. Both versions are reported to avoid choosing retrospectively on test results. Scenarios use the prespecified sigmoid version.
5. **Quantify uncertainty.** Draw 2,000 stratified paired bootstrap samples of the test predictions. The AUC interval is 0.779–0.818. It conditions on the fitted models and this split. It excludes variation from retraining and drift.

[Permutation importance](reports/importance.csv) ranks the external score first, followed by time since a recent inquiry and revolving utilization. Shuffling measures model dependence. It cannot establish causation or supply individual adverse-action reasons.

## From probabilities to a hypothetical decision

Assume one unit of gain on a performing exposure, a loss of L on a delinquency and zero payoff for declining. The break-even probability is **1 / (1 + L)**. The simulation accepts exposures below it. It corrects sample odds for an assumed target prevalence and reweights test outcomes to that same mix. This assumes the distribution of features within each class stays fixed.

| Assumed event rate | Loss per event | Threshold | Simulated acceptance | Event rate among accepted | Value per 1,000 scored | Accept all |
|---:|---:|---:|---:|---:|---:|---:|
| 10% | 5 | 16.67% | 80.05% | 5.15% | 553 | 400 |
| 10% | 10 | 9.09% | 64.08% | 3.60% | 387 | −100 |
| 10% | 20 | 4.76% | 45.47% | 2.40% | 226 | −1,100 |

These are normalized, hypothetical payoffs. Declining all yields zero. The dataset supplies neither realized cash flows nor a target market event rate. The nine [scenarios](reports/scenarios.csv) illustrate sensitivity to those assumptions.

## Reproduce locally

Use Python 3.12 from the repository root. The first run needs internet access for the pinned data snapshot. Subsequent runs reuse the verified local file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m risk.study
python -m risk.m4
python -m risk.replay
```

The replay checks saved M5 finalists. To repeat all 576 inner fits and refresh the figure, run `python -m risk.m5` followed by `python -m risk.m5_plot`.

On Windows PowerShell activate with `.venv\\Scripts\\Activate.ps1`. For interactive exploration, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab notebooks/heloc.ipynb`.

| Component | Responsibility |
|---|---|
| [data.py](risk/data.py) | Download, verify SHA-256, check labels and missing codes, construct partitions |
| [models.py](risk/models.py) | Feature transformations, cross-validation, refit and calibration |
| [evaluation.py](risk/evaluation.py) | Scoring rules, paired intervals, prior shift and payoffs |
| [study.py](risk/study.py) | Run experiment and write aggregate CSVs |
| [visual.py](risk/visual.py) | Render the held-out diagnostic figure |
| [Notebook](notebooks/heloc.ipynb) | Explore training data and interpret the same pipeline |

## Evidence and limits

FICO released the HELOC data for its [Explainable Machine Learning Challenge](https://community.fico.com/s/explainable-machine-learning-challenge). See the [published study of the sample and outcome](https://ruixunzhang.com/paper/2023_JFDS_xML.pdf) and the [versioned research mirror](https://github.com/yaronshap/GloballyConsistentRules/blob/d82041da60d2bf3db666100f3896ff8740eb43c1/heloc_dataset_v1.csv). The loader checks the exact file before parsing. Raw data and applicant-level scores stay out of Git. Review source terms before reuse.

This is a retrospective research benchmark. There are no application dates for temporal validation, no reliable borrower key and no protected-group fields to establish subgroup performance. A live study would need timestamped feature snapshots, a verified external-score vintage, mature outcomes, review of selection bias and subgroup errors, measured exposure and recovery economics, and independent validation in the target market. Monitor coverage, calibration and drift separately. Do not use these results to decide individual applications.

# Experiment register

Each milestone records the question, data boundary, reproducible command, evidence and decision. Keep earlier results under their original paths. New comparisons on an inspected test split are exploratory.

## 2026-12-28 · M1–M3 · Baseline through economics

[Reference commit](https://github.com/theogg17/credits-project/commit/faad16aae2ffa5aa046e5571c0ff759f2046e5a6) · Run `python -m risk.study`

- **M1** — Pin the HELOC snapshot, exclude 588 empty histories and collapse one exact repeat. Split 9,870 rows with seed 1729. No time key or borrower ID is available.
- **M2** — Choose seven-leaf boosting by [training CV log loss](../reports/validation.csv). [Test results](../reports/test.csv) show a 0.033 AUC lift over the calibrated external score. Sigmoid calibration slightly worsened log loss. Preserve raw and calibrated results.
- **M3** — Evaluate [nine policy scenarios](../reports/scenarios.csv) under assumed label shift and fixed payoffs. No observed profitability or evidence for rejected applicants is available.

## 2026-12-28 · M4 · Interpretability

Run `python -m risk.m4` · [Run parameters](../reports/m4/run.json) · [Notebook](../notebooks/scorecard.ipynb)

**Question.** Can a logistic points model recover nonlinear effects through binning while retaining competitive ranking and probability loss?

**Protocol.** Reuse the original 5,922 training and 1,974 test rows. Leave the calibration partition unused. Compare raw outputs with the fixed M2 seven-leaf model. Fit all bin boundaries, class counts and logistic coefficients inside each of the five training folds. No IV-based filtering. The same fold supplies the bin counts and logistic fitting rows, which may overfit rare categories. Validation rows never enter those counts.

**Scorecard.** For each observed bin and each class, divide its count plus 0.5 by the class count plus 0.5 times the number of observed bins. WoE is the natural log of the good share divided by the bad share. IV sums (good share − bad share) × WoE. Use up to six quantile bins, with tied cutoffs collapsed. The two delinquency categories and each sentinel retain separate groups. Unseen codes or categories contribute zero. Reject wholly unscorable rows. No monotonicity constraint is imposed.

Read [the lookup table](../reports/m4/scorecard.csv) by taking one row per field, matching negative codes first. Add those points to the fitted base of 598.07304. Each contribution is −20 × coefficient × WoE / ln(2). Keep decimals until the end. At 600 points the sample odds are even. Each additional 20 points doubles good-to-bad odds. Small bins deserve review, especially the external score sentinel with five observations.

**Attribution.** [Grouped interventional SHAP](../risk/attribution.py) explains the raw boosting logit. The 5,922 training rows supply the empirical background. For every leaf, enumerate coalitions of distinct original fields on its path. Multiply the foreground path indicators for present fields by the fraction of background rows satisfying all remaining conditions and by the leaf value. Average marginal contributions over coalition sizes, then sum across leaves. Fields outside each path have zero marginal contribution to that leaf. This exact enumeration scales exponentially in path width and uses the pinned scikit-learn node layout. It is intended for this small ensemble. Hybrid observations can violate feature dependencies.

**Evidence.** [Five folds](../reports/m4/validation.csv) · [Holdout](../reports/m4/test.csv) · [Paired bootstrap](../reports/m4/uncertainty.csv) · [Score deciles](../reports/m4/bands.csv) · [IV](../reports/m4/information_value.csv) · [Mean absolute SHAP](../reports/m4/shap.csv)

| Raw model | AUC | Log loss | Brier |
|---|---:|---:|---:|
| WoE logistic | 0.80444 | 0.54124 | 0.17962 |
| Boost 7 | 0.79907 | 0.54508 | 0.18223 |

**Decision.** Retain the card as an interpretable challenger. The paired AUC difference is +0.00538 with a 95% percentile interval of [+0.000037, +0.010716] from 2,000 stratified resamples. The lower endpoint is sensitive to Monte Carlo error. The test set was inspected in M2, so the result needs independent replication. The original M3 scenarios still use the calibrated tree.

**Checks.** Run `python -m unittest discover -s tests -v`. The suite includes an explicit two-field Shapley game, code handling, neutral fallback and point conversion. The full M4 run also checks all test logits and scorecard probabilities against model outputs, with absolute tolerances of 1e-9 and 1e-12. No individual explanations are committed.

**Next experiment.** Compare tuning budgets against the fixed baselines using training folds only. Reserve a newly sourced, dated cohort for independent confirmation before making any claim of generalization.

## 2026-12-28 · M5 · Tuning under an equal trial budget

[Starting commit](https://github.com/theogg17/credits-project/commit/490cbaebcfac300fd75b1a31806b275b972fbd65) · [Notebook](../notebooks/tuning.ipynb) · [Parameters and environment](../reports/m5/run.json)

**Question.** Can tuned XGBoost or LightGBM reduce mean outer-fold log loss relative to the fixed M4 scorecard and M2 seven-leaf model? All scores here use raw probabilities. The calibration partition and earlier policy analysis remain untouched.

**Selection.** Five stratified outer folds cover the original 5,922 training rows. Each outer training portion contains three stratified inner folds. Each library starts an independent 16-trial Optuna study within each outer split, with six random startup trials followed by ten TPE proposals. Minimize unweighted mean inner log loss. Refit the selected configuration on that outer training portion and predict the excluded fold. Refit the scorecard's supervised bins and coefficients in every outer split. The tree input encoding is row-wise and fixed, so it can be cached before inner splitting.

Choose the family by mean outer log loss. Independently repeat the same search on all training rows for each library to obtain final configurations. This gives 2 × 6 × 16 = 192 trials, or 576 inner fits. The budget equalizes trial counts, not CPU time. No pruning or early stopping. The [trial log](../reports/m5/trials.csv) contains zero-based trial numbers, all fold losses, elapsed times and parameters. Empty cells indicate parameters specific to the other library.

| Search dimensions | Range |
|---|---|
| Both libraries | 60–240 trees in steps of 30, learning rate 0.02–0.15 and L2 0.1–30 on log scales |
| Both libraries | Row fraction 0.65–1 and column fraction 0.55–1 |
| XGBoost | Depth 2–5, minimum child weight 5–60 |
| LightGBM | 5–24 leaves, minimum 30–150 samples per leaf |

**Results.** [Outer folds](../reports/m5/outer.csv) · [Test and timings](../reports/m5/test.csv) · [Paired intervals](../reports/m5/paired_loss.csv)

| Family | Mean outer loss | Test loss | Test ROC AUC | Median batch ms |
|---|---:|---:|---:|---:|
| Scorecard | 0.52854 | 0.54124 | 0.80444 | 14.52 |
| LightGBM | 0.52985 | 0.54335 | 0.80045 | 9.20 |
| XGBoost | 0.53060 | 0.54437 | 0.79949 | 6.50 |
| Boost 7 | 0.53137 | 0.54508 | 0.79907 | 8.43 |

**Compute cost.** Trials took 21.87 s for LightGBM and 27.96 s for XGBoost in aggregate. This excludes feature caching, refits and orchestration. Batch time measures 1,974 rows including preprocessing, one warm-up then the median of 11 calls with one thread. Timings are machine-dependent. Neither final search improved upon its best random startup configuration. That observation is specific to these seeds and ranges.

**Decision.** Use the scorecard as the research reference for subsequent work. The difference in test log loss for LightGBM minus scorecard was +0.00211, with a paired 95% interval of [−0.00413, +0.00847]. All three contrasts include zero. These are marginal percentile intervals from 5,000 stratified paired resamples conditional on fitted models. They omit selection and retraining uncertainty. The test set has been inspected repeatedly, and earlier work informed the baselines. Do not claim superiority or treat this as an independent validation.

**Reproduce.** Run `python -m risk.replay` to refit the four finalists and check all 16 test metrics within 1e-6 of the saved values. For a new full search run `python -m risk.m5` then `python -m risk.m5_plot`. These commands refresh M5 outputs in place. Preserve the prior run in Git before refreshing. The CI workflow tests the search on synthetic data and replays the finalists instead of rerunning all 192 trials.

## 2026-12-28 · M6 · Database replay and lineage

[Starting commit](https://github.com/theogg17/credits-project/commit/f0137cf4cfaa2bc46498789fda2dc2ddd5d6c5b4) · [Runbook](warehouse.md) · [Migration](../migrations/versions/0001_heloc.py) · [Audit](../reports/m6/audit.json)

**Question.** Can an independent SQL aggregation recover the M5 scorecard's Brier score while tracing each prediction to its source row, split and fitted model?

**Method.** Use the M4 scorecard selected in M5 with unchanged partitions. Retain outcomes separately. The database accepts predictions only for test records from the run's snapshot. Compare every stored field, label, score and artifact against the prepared batch. Compute mean squared probability error in PostgreSQL.

**Reference run.** PostgreSQL 16.2 in single-user mode executed the DDL and received the prepared batch via SQL inserts. The 10,459 records include 5,922 training, 1,974 calibration, 1,974 test, 588 unscorable and one duplicate. The mean predicted risk was 0.520926 versus observed frequency 0.520263. SQL returned Brier 0.1796244635, matching the M5 reference. The public report contains aggregates and version IDs only.

**Integration protocol.** The PostgreSQL 16 service in CI runs the SQLAlchemy and psycopg COPY path. It cycles the Alembic migration on an empty database, exercises independent loads across processes, inserts a second model release under rollback, rejects a training-row prediction and detects changed stored predictions. See [integration tests](../tests/test_m6.py).

**Decision.** Retain a single transactional batch at this scale. The model remains a historical research reference. Database replay verifies data consistency and leaves predictive performance unchanged.

**CI regression notes.** The first run encountered a transient HTTP 503 from the raw file host. The downloader now retries through the same pinned GitHub Contents resource and checks the original SHA-256 before caching. The invalid-partition fixture also confirmed that COPY raises psycopg's ForeignKeyViolation directly. The rollback test now asserts that specific driver error and verifies that no snapshot survived.

## 2026-12-28 · M7 · Scorecard serving and registry

[Starting commit](https://github.com/theogg17/credits-project/commit/b711639d9a94a9e9e1539fe1baceab2e33c64f1f) · [Service guide](services.md) · [Tests](../checks/test_service.py)

**Question.** Does an independent single-profile implementation of the persisted M6 model reproduce the batch pipeline after an MLflow round trip?

**Failure found.** The first implementation formatted numeric interval keys with integer boundaries. The training encoder had written decimal boundaries. Missing keys silently fell back to zero contribution, creating a maximum absolute probability discrepancy of about 0.489. The fix formats numeric boundaries identically and fails on absent numeric interval keys. The neutral fallback remains for previously unseen categorical levels and special codes.

**Checks and decision.** Compare every held-out score before registration and again after loading the registered JSON. All 1,974 rows passed at absolute tolerance 1e-12 for probabilities and 1e-9 for points. Repeated registration of the same run reused the version. A synthetic fixture yielded 622.6108 points and probability 0.313538. Retain the parity gate on every startup. The API uses a single in-memory model and a local registry, with no automated promotion.

## 2026-12-28 · M8 · Calibration and monitoring

[Dashboard](../reports/m8/dashboard.png) · [Aggregate diagnostics](../reports/m8/benchmark.json) · [Browser checks](../checks/browser.py)

**Question.** Can a reviewer distinguish historical prediction quality from the behavior of the demo service?

**Evidence.** Mean risk was 52.09% against 52.03% observed. Score PSI was 0.004073 across ten fixed probability bins comparing 5,922 training rows against 1,974 held-out rows. The screenshot shows a single synthetic request. Its latency is illustrative and machine-dependent. Desktop and mobile views were exercised in Chromium.

**Decision.** Keep the labeled holdout panel separate from the latest 500 API calls. Show p95 latency and separate 4xx and 5xx counts immediately. Wait for 100 valid requests before displaying demo PSI. We do not interpret a random split as a time series or use synthetic traffic to measure realized delinquency. M9 should introduce dated data and a genuinely out-of-time test.

**End-to-end evidence.** [Compose run](https://github.com/theogg17/credits-project/actions/runs/52403178547) · [Research and PostgreSQL checks](https://github.com/theogg17/credits-project/actions/runs/52403178675). The three containers passed readiness checks. Chrome exercised both chart modes, changed the example and checked mobile width. Restarting the API preserved the MLflow release and warehouse identity.

## 2026-12-28 · Review before temporal research

[Reviewed revision](https://github.com/theogg17/credits-project/commit/74aa858b7662d7de86ce3c2c70867eee3a2468de)

- **Data and modeling.** Replayed the four M5 finalists and all 16 metrics. Enforced exact index alignment in supervised WoE fitting. Rejected single-class scenarios, malformed probability vectors and nonfinite payoffs. The repeatedly inspected test set remains exploratory.
- **Calibration.** Added [Wilson intervals](../reports/m8/reliability.csv) via `python -m risk.diagnostics`. The 60–70% band has 145 events among 206 accounts, about 70.4% observed versus 65.3% predicted. The 95% interval for that frequency is 63.8–76.2%. These pointwise intervals assume independent rows and condition on the fitted card.
- **Warehouse and service.** Count dispositions once, release database resources on failed startup and reject unsupported delinquency codes or inquiry counts exceeding the total. Other apparent count inconsistencies actually occur in the benchmark. Avoid imposing unsupported accounting identities.
- **Monitoring and delivery.** Prevent a late refresh from replacing newer results or enabling the submit button during scoring. Add CI linting, execution of all HELOC notebooks and a regression check on the reliability report. Move detailed HELOC analysis out of the landing page.

## 2026-12-28 · M9 · SBA temporal evaluation

The reviewed HELOC revision passed [research and warehouse checks](https://github.com/theogg17/credits-project/actions/runs/52410250518) and [Compose and browser tests](https://github.com/theogg17/credits-project/actions/runs/52410250623) before this experiment.

[Study design and limitations](temporal.md) · [Executed notebook](../notebooks/temporal.ipynb) · [Source manifest](../reports/m9/run.json)

**Question.** Does annual refitting reduce 24-month charge-off log loss compared with a frozen logistic model? The separate SBA source covers funded business loans. Its predictors and outcome differ from HELOC, so no transfer of the fitted model is assumed.

**Result.** Evaluated 160,385 disbursements from FY2017–19, including 103,172 in the two fiscal years when the policies differed. Refitting reduced pooled log loss by 0.000041. FY2019 reversed the direction despite better ranking. Retain the HELOC demo unchanged and keep this analysis as a research benchmark.

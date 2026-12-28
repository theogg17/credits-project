# SBA 7(a) | Does annual refitting improve 24-month charge-off estimates?

## Design fixed before evaluating later years

The original HELOC data lack calendar dates. This separate experiment studies a different population, horizon definition and outcome. It cannot validate the deployed HELOC scorecard.

- **Unit and prediction point.** One recorded SBA 7(a) loan at first disbursement. Use the [SBA FOIA release](https://data.sba.gov/dataset/7a-504-foia) for FY2010–19 approvals, dated September 30, 2026. See the [data dictionary](https://data.sba.gov/sites/default/files/uploaded_resources/7a_504_foia_data_dictionary.xlsx). Dates are as recorded. Exclude missing disbursements, approvals after the reported disbursement, inconsistent charge-off evidence, incomplete follow-up and disbursements after September 2019. Count each exclusion once in that order.
- **Target.** A dated SBA charge-off on or after first disbursement and before the second anniversary. A later charge-off counts as zero at this horizon. Missing dates on otherwise valid records mean no recorded event in the window. Exempt outstanding loans stay in the denominator. Loan status and charge-off evidence are used solely for consistency checks and labels.
- **Feature contract.** Use log gross approval, initial interest rate, rate type, processing method, revolver indicator and two-digit industry sector. Exclude geography, borrower and lender identifiers, later sale indicators, payoff fields, term, event dates and status from predictors. Terms may be revised. Pricing and program choices already encode lender judgment. This is risk estimation conditional on funding.
- **Time boundary.** Score FY2017, FY2018 and FY2019 separately. Fiscal years begin October 1 of the prior calendar year. Use only training loans whose second anniversary plus a 90-day reporting buffer precedes that year's start. Apply the same delay to good and bad loans. This prevents recent early events from entering training selectively.
- **Comparison.** Fit a fixed L2 logistic regression (C = 1), with scaling and one-hot levels learned only from eligible training rows. Compare a frozen FY2017 fit, an annual expanding-window refit and a constant equal to each eligible training event rate. The two logistic policies coincide in year one. No search, test-time recalibration or automatic promotion.
- **Primary endpoint.** Compare loan-weighted log loss for FY2018–19, when policies differ. Also report AUC, average precision, Brier score, mean predicted and realized frequencies, and monthly counts. Use paired monthly loss differences to inspect sensitivity. Two years cannot establish performance over a complete credit cycle.

## Results

![Annual risk and ranking](../reports/m9/temporal.png)

| Fiscal year | Loans | Recorded events | Frozen AUC | Refit AUC | Refit mean risk | Observed |
|---|---:|---:|---:|---:|---:|---:|
| 2017 | 57,213 | 526 | 0.7205 | 0.7205 | 0.624% | 0.919% |
| 2018 | 55,669 | 549 | 0.7250 | 0.7307 | 0.726% | 0.986% |
| 2019 | 47,503 | 250 | 0.7143 | 0.7381 | 0.961% | 0.526% |

The refit had lower log loss in 15 of 24 comparison months. Across 103,172 loans, loss fell from 0.043431 to 0.043391. The change was −0.000239 in FY2018 and +0.000191 in FY2019. Omitting each month in turn gave changes between −0.000088 and −0.000002. This measures sensitivity to single months. It is not a sampling interval.

**Recommendation.** Do not automate model promotion on AUC alone. The FY2019 refit predicted about 456 events versus 250 observed. Even the constant baseline had lower Brier loss in FY2019. Before using probabilities for decisions, require fresh calibration evidence from further mature cohorts.

## Data accounting

The pinned file contains 545,751 records. The pipeline keeps 471,634 for possible training or evaluation. Training sets overlap across vintages and must not be summed. Some eligible loans fall in the maturity gap and enter neither the final training pool nor a test year.

| Exclusion in applied order | Rows |
|---|---:|
| Missing first disbursement, including cancellations | 67,051 |
| Funding recorded before approval | 424 |
| Inconsistent charge-off data, including 10 missing event dates and two dates beyond the snapshot | 12 |
| Follow-up plus reporting delay exceeds snapshot date | 12 |
| Funding after the study window among remaining loans | 6,618 |

**Limits.** This is a retrospective simulation using one later extract. Initial terms are proxies for information available at funding. Original field revisions and actual reporting delays are unavailable. The 90-day margin is an assumption. Dates cluster around month boundaries. The source is organized by approval date, so earlier approvals funded after the start may be absent. There is no reliable person-level separation, and loans from the same business may span periods. No raw names, addresses or row-level predictions are published.

## Reproduction

Use Python 3.12 from the project root with the [research requirements](../requirements.txt).

```bash
python -m risk.temporal
python -m risk.temporal_plot
python -m unittest discover -s tests -p test_temporal.py -v
```

The first command downloads the [September 2026 snapshot](https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY2010_FY2019_asof_260930.csv) and verifies its exact digest. The local CSV contains borrower details. Store it privately and remove it when done. If the quarterly release rotates, use a byte-identical archived copy under `data/sba.csv`. Never silently substitute a later release. The [notebook](../notebooks/temporal.ipynb) runs from aggregates alone.

[Code](../risk/temporal.py) · [Manifest](../reports/m9/run.json) · [Fold boundaries](../reports/m9/splits.csv) · [Annual metrics](../reports/m9/annual.csv) · [Monthly aggregates](../reports/m9/monthly.csv)

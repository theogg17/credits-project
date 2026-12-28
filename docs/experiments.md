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

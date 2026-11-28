# clearcredit

**Explainable credit decisioning, from model to production.**

Alternative-data scoring · SHAP reason codes · FastAPI · MLflow · drift monitoring · gender-fairness audit

![ci](https://github.com/asmamaw-aggg/clearcredit/actions/workflows/ci.yml/badge.svg) ![python](https://img.shields.io/badge/python-3.12-blue)

> **Disclaimer:** Built on public data for portfolio purposes. Not affiliated with any financial institution. Results do not reflect any real lender's models or data, and the model must not be used for real lending decisions.

## Why this exists

Many first-time borrowers have no collateral and little or no credit history. Lenders can score them with application and external-score data, but a score alone is not enough: a credit officer needs to know *why* a decision was made, and the model has to be watched after launch.

`clearcredit` is a small, end-to-end reference implementation of that workflow:

1. Train a credit-risk model and compare it with a baseline
2. Serve it through an API that returns a **score and plain-language reason codes**
3. **Monitor** it for data drift
4. **Audit** it for fairness across gender

## Results

Held-out test set: 61,502 applicants, default rate 8.07%.

| Model | ROC-AUC | KS | Brier |
|---|---|---|---|
| Logistic regression (baseline) | 0.7483 | 0.3718 | 0.0686 |
| XGBoost | **0.7666** | **0.3945** | **0.0672** |

Always predicting the 8% base rate scores a Brier of about 0.074, so both models carry real signal. Only the main application table is used; the bureau and installment tables, where much of the dataset's extra signal lives, are not.

### Fairness audit (gender)

Gender is not a model input. The audit checks outcomes by group anyway, because other columns can act as proxies.

| Group | Applicants | Default rate | Mean predicted | Approved | Defaulters declined | Good borrowers declined |
|---|---|---|---|---|---|---|
| Female | 40,544 | 7.0% | 7.2% | 71.4% | 26.9% | 5.1% |
| Male | 20,958 | 10.2% | 9.5% | 59.7% | 36.8% | 9.0% |

- Predicted risk matches observed risk closely for both groups, and ranking quality is nearly identical (AUC 0.763 vs 0.761).
- The approval-rate ratio is 0.836, above the four-fifths screening threshold of 0.8. That threshold is a heuristic, not a legal test for lending.
- Good male borrowers are declined more often than good female borrowers (9.0% vs 5.1%). Base rates differ between the groups, and a calibrated score generally cannot also equalize both error rates. This is reported as a measured trade-off and was not patched with per-gender thresholds, which would use the protected attribute in the decision.

### Drift monitoring

Population Stability Index (PSI) per feature and on the score. On held-out data from the same population the score PSI is 0.0002 with no flagged features. On a simulated shift (weaker external scores, larger loans) it is 0.67 with five features flagged. The shift is an illustrative scenario, not a real finding.

Details: [`docs/model_card.md`](docs/model_card.md)

## Screenshots

![MLflow experiment runs](docs/assets/mlflow_runs.png)

![Scoring an applicant in the dashboard](docs/assets/dashboard_score.png)

![Fairness audit in the dashboard](docs/assets/dashboard_fairness.png)


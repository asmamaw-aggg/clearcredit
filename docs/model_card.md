# Model card: clearcredit default-risk model

## Summary
Gradient-boosted classifier (XGBoost) that estimates the probability that a loan applicant will have payment difficulties, and returns plain-language reason codes for each score. Built as a portfolio project on public data. It is not a production credit model.

## Intended use
- **Intended:** demonstrating an explainable, monitored, auditable scoring workflow.
- **Not intended:** any real lending, hiring, insurance or other decision about real people. The training data comes from a different market and the model has not been validated for any real lender.

## Data
- Home Credit Default Risk, `application_train.csv` (Kaggle): 307,507 applications after removing 4 rows with unknown gender.
- Stratified 80/20 split: 246,005 training and 61,502 held-out test rows, both with a default rate of 8.07%.
- Only the main application table is used. The bureau and installment-history tables, which hold much of the dataset's extra signal, are not.
- The target is `TARGET = 1`, meaning the client had payment difficulties.

## Features
- About 120 application fields, plus engineered features: age and years employed (converted from days), loan-to-income, repayment-to-income and repayment-to-loan ratios, and a flag for an unrecorded employment length.
- A placeholder value (365243 days) in `DAYS_EMPLOYED`, affecting 18% of rows, is converted to missing and flagged.
- Gender is **not** a model input. It is used only for the fairness audit.

## Model and training
- XGBoost with early stopping on a validation split carved from the training data (the test set was not used for tuning). Settings are in `src/clearcredit/train.py`.
- Baseline: logistic regression with median imputation and scaling.
- No class reweighting, so predicted probabilities stay interpretable as risk estimates.

## Performance (held-out test set, 61,502 rows)
| Model | ROC-AUC | KS | Brier |
|---|---|---|---|
| Logistic regression | 0.7483 | 0.3718 | 0.0686 |
| XGBoost | 0.7666 | 0.3945 | 0.0672 |

Always predicting the 8% base rate gives a Brier score of about 0.074. No confidence intervals were computed.

## Decisions
Default probability below 0.08 means approve, 0.20 or above means decline, anything between goes to manual review. These bands are illustrative and not tuned to any cost trade-off.

## Fairness audit (gender, test set)
| | Female | Male |
|---|---|---|
| Applicants | 40,544 | 20,958 |
| Actual default rate | 7.0% | 10.2% |
| Mean predicted risk | 7.2% | 9.5% |
| Approval rate | 71.4% | 59.7% |
| Defaulters declined (TPR) | 26.9% | 36.8% |
| Good borrowers declined (FPR) | 5.1% | 9.0% |
| AUC within group | 0.763 | 0.761 |

- Predicted risk matches observed risk closely for both groups (calibration gaps of +0.002 and -0.007), and ranking quality is nearly identical.
- The approval-rate ratio is 0.836, above the four-fifths screening threshold of 0.8. That threshold is a rule of thumb from US employment practice, not a legal test for lending.
- Good male borrowers are declined more often than good female borrowers (9.0% vs 5.1%). Because base rates differ between groups, a calibrated score generally cannot equalize error rates as well. This trade-off is reported here and was not "fixed", for example by using separate thresholds per gender, which would use the protected attribute in the decision.
- Only gender was audited, with no confidence intervals.

## Drift monitoring
Population Stability Index per feature and on the score. On held-out data from the same population the score PSI is 0.0002 with no flagged features (control). On a simulated shift (weaker external scores, larger loans) the score PSI is 0.67 and five features are flagged. The shift is an illustrative scenario, not a real finding.

## Explanations
Reason codes come from exact TreeSHAP contributions and add up to the model's own score (checked in tests). They describe how the model weighs each feature and are not causal claims. For an applicant with a low score, the listed "reasons" are the largest of small risk contributions, not evidence of real concern.

## Limitations
- Public data from a different market, with no validation against any real lender's population.
- The API accepts about 12 inputs. The remaining features are filled with typical training values and excluded from reason codes.
- Missing external credit scores are treated as missing, and applicants with thin files may be scored less reliably.
- Gender is not a model input, but other features can act as proxies for it, which is why outcomes are audited.
- Models degrade as populations change. The drift check is a signal to investigate, not an automatic retraining trigger.

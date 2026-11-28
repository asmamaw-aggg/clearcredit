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

Details: [`docs/model_card.md`](docs/model_card.md) and [`docs/architecture.md`](docs/architecture.md)

## Screenshots

![MLflow experiment runs](docs/assets/mlflow_runs.png)

![Scoring an applicant in the dashboard](docs/assets/dashboard_score.png)

![Fairness audit in the dashboard](docs/assets/dashboard_fairness.png)


## API example

```bash
curl -s -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
  "applicant_id": "demo-001", "age_years": 34, "annual_income": 180000,
  "loan_amount": 450000, "annuity": 22000, "goods_price": 400000,
  "years_employed": 5, "ext_source_1": 0.8, "ext_source_2": 0.8, "ext_source_3": 0.8,
  "education": "Secondary / secondary special"
}'
```

Abbreviated response:

```json
{
  "applicant_id": "demo-001",
  "default_probability": 0.012,
  "decision": "approve",
  "reason_codes": [
    {
      "feature": "CREDIT_TERM",
      "impact": 0.2278,
      "direction": "increases risk",
      "plain_language": "Repayment as share of loan amount: 0.05"
    }
  ]
}
```

The full response also lists protective factors, the model version, and how many unsupplied features were filled with typical training values. Interactive docs are at `/docs` when the server is running.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check |
| `/score` | POST | Default probability, decision, reason codes |
| `/model/info` | GET | Training date, feature count, test metrics |

## Quickstart

Requires Python 3.12.

```bash
git clone https://github.com/asmamaw-aggg/clearcredit.git
cd clearcredit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # or requirements-lock.txt for the exact tested versions
```

Get the data (see [`data/README.md`](data/README.md)), then:

```bash
python -m src.clearcredit.train        # trains both models, logs to MLflow, saves models/model.joblib
pytest -q                              # 20 tests, no data needed
uvicorn src.clearcredit.api.main:app --port 8000
PYTHONPATH=. streamlit run dashboard/app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m src.clearcredit.monitoring   # drift report
python -m src.clearcredit.fairness     # fairness audit
```

With Docker (after training, since the model file is mounted read-only into the container):

```bash
docker compose up --build
```

## Project structure

```
src/clearcredit/
  config.py        paths, column names, decision bands
  data.py          loading and stratified split
  features.py      stateless cleaning and feature engineering
  train.py         baseline and XGBoost, MLflow tracking, model bundle
  evaluate.py      ROC-AUC, KS, Brier
  explain.py       TreeSHAP reason codes
  monitoring.py    PSI drift detection
  fairness.py      group-level outcome and error rates
  api/             FastAPI app and schemas
dashboard/app.py   Streamlit demo
tests/             API, explanation, feature, drift and fairness tests
docs/model_card.md intended use, data, metrics, limitations
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Design decisions

- **XGBoost over a deep model.** The data is tabular, tree models are strong here, and they support exact SHAP values.
- **No class reweighting.** The 8% default rate is left as is, so predicted probabilities can be read as risk estimates.
- **Reason codes you can trust.** They come from exact TreeSHAP values and a test checks that they add up to the model's own score.
- **Honest handling of missing inputs.** The API accepts about 12 fields. Columns that were never missing in training are filled with typical values, and those filled columns are excluded from the reasons and counted in the response.
- **Gender stays out of the model but is audited.** Outcomes are measured per group, and the trade-off found is reported rather than hidden.
- **Drift check written by hand.** PSI is about 40 lines and every number is explainable. Missing values and unseen categories count as drift.
- **Tests need no data.** They train a tiny synthetic model, so CI runs on a clean machine.

## Limitations

- Public data from a different market, with no validation against any real lender's population.
- Reason codes describe how the model weighs features. They are not causal claims.
- Fairness covers gender only, with no confidence intervals. The decision thresholds (0.08 and 0.20) are illustrative.
- Drift monitoring is demonstrated on a simulated shift. There is no live traffic.

## Roadmap

- [ ] Use the bureau and installment tables to improve accuracy
- [ ] Add climate and rainfall features for agricultural borrowers
- [ ] Streaming drift checks
- [ ] Deploy to a cloud environment

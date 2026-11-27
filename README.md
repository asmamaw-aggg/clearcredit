# clearcredit

**Explainable credit decisioning, from model to production.**

Alternative-data scoring · SHAP reason codes · FastAPI · MLflow · drift monitoring · gender-fairness audit

![python](https://img.shields.io/badge/python-3.12-blue) ![ci](https://img.shields.io/badge/ci-TODO-lightgrey) ![license](https://img.shields.io/badge/license-MIT-green)

> **Disclaimer:** Built on public data for portfolio purposes. Not affiliated with any financial institution. Results do not reflect any real lender's models or data.

---

## Why this exists

Many first-time borrowers have no collateral and no formal credit history. Lenders can score them with alternative data, but a score alone isn't enough: a credit officer needs to know *why* a decision was made, and the model needs to be watched after launch.

`clearcredit` is a small, end-to-end reference implementation of that workflow:

1. Train a credit-risk model on alternative-style data
2. Serve it through an API that returns a **score and human-readable reason codes**
3. **Monitor** it for data drift
4. **Audit** it for fairness across gender

## Demo

<!-- TODO Day 5: add a 60-90 second GIF or video link -->
`[demo video / GIF here]`

Example API response:

```json
{
  "applicant_id": "demo-001",
  "default_probability": 0.00,
  "decision": "TODO",
  "reason_codes": [
    {"feature": "TODO", "impact": "increases risk", "plain_language": "TODO"}
  ],
  "model_version": "TODO"
}
```

## Architecture

<!-- TODO Day 5: add diagram to docs/assets/architecture.png -->
```
raw data -> features -> train (XGBoost) -> MLflow registry
                                              |
client -> FastAPI /score -> model + SHAP -> score + reason codes
                                              |
                          drift report (PSI / Evidently) <- recent requests
                          fairness report (gender slices)
```

## Results

| Metric | Value |
|---|---|
| ROC-AUC (test) | TODO |
| KS statistic | TODO |
| Brier score (calibration) | TODO |
| Baseline (logistic regression) AUC | TODO |

### Fairness snapshot

| Group | Approval rate | TPR | FPR |
|---|---|---|---|
| Female | TODO | TODO | TODO |
| Male | TODO | TODO | TODO |

See [`docs/model_card.md`](docs/model_card.md) for intended use, limitations, and caveats.

## Quickstart

```bash
git clone https://github.com/<you>/clearcredit.git
cd clearcredit
make install        # create venv, install deps
make data           # see data/README.md for download steps
make train          # train + log to MLflow
make serve          # run API at http://localhost:8000/docs
make test
```

Or with Docker:

```bash
docker compose up --build
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check |
| `/score` | POST | Returns default probability, decision, reason codes |
| `/model/info` | GET | Model version, training date, metrics |

## Project structure

```
src/clearcredit/   core library (data, features, training, explain, fairness, monitoring)
src/clearcredit/api/   FastAPI app and request/response schemas
dashboard/         optional Streamlit view of drift and fairness
tests/             unit and API tests
docs/              model card, architecture notes
```

## Data

Uses the public [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset (accept the competition terms on Kaggle to download). Data is not committed to this repo. See [`data/README.md`](data/README.md).

## Design decisions

<!-- TODO: 3-5 short bullets. Examples to consider:
- Why XGBoost over a deep model (tabular data, speed, explainability)
- Why SHAP-based reason codes and how they are mapped to plain language
- Why PSI for drift, and chosen alert thresholds
- How class imbalance was handled
- What fairness metric was chosen and why -->

## Limitations

- Trained on public data from a different market; not validated for any real lending context
- Fairness checks cover gender only, using whatever attribute the dataset provides
- Reason codes are post-hoc explanations (SHAP), not causal claims
- TODO: add anything you discover while building

## Roadmap

- [ ] Add climate / rainfall features for agricultural borrowers
- [ ] Streaming drift checks
- [ ] Deployment to a cloud environment

## License

MIT
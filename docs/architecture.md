# Architecture

```mermaid
flowchart LR
    raw["application_train.csv"] --> split["data.py: stratified split"]
    split --> feat["features.py: cleaning and ratios"]
    feat --> train["train.py: baseline and XGBoost"]
    train --> bundle["models/model.joblib"]
    train --> mlflow["MLflow runs"]
    bundle --> api["FastAPI: /score"]
    api --> explain["explain.py: TreeSHAP reason codes"]
    bundle --> dash["Streamlit dashboard"]
    feat --> drift["monitoring.py: PSI drift"]
    bundle --> fair["fairness.py: gender audit"]
```

## What the model bundle holds

`train.py` saves one file that contains everything serving needs, so training and serving cannot drift apart:

- the XGBoost model and the number of trees kept by early stopping
- the exact feature order
- the category lists for text columns, taken from the training data only
- typical values for columns that were never missing in training
- test metrics and the training timestamp

## Request flow

1. `/score` receives about 12 friendly fields (age in years, income, loan terms, external scores).
2. They are mapped to the raw dataset columns and passed through the same `clean()` used in training.
3. Columns the caller did not supply, but that were never missing in training, are filled with typical values. They are counted in the response and excluded from the reasons.
4. The model scores the row, TreeSHAP contributions give the reason codes, and the decision bands turn the probability into approve, manual review or decline.

## Design notes

- Gender is excluded from the features and used only by the fairness audit.
- The test split is touched once, for final metrics. Early stopping uses a validation split carved from the training data.
- Tests train a tiny synthetic model, so CI needs neither the dataset nor a trained model file.

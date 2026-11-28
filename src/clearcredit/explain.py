"""SHAP-based explanations and plain-language reason codes.

Contributions are in log-odds units: positive pushes default risk up,
negative pushes it down. They are post-hoc explanations, not causal claims.
"""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.clearcredit import config as c

FEATURE_LABELS = {
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "AGE_YEARS": "Applicant age (years)",
    "YEARS_EMPLOYED": "Years in current employment",
    "DAYS_EMPLOYED_ANOM": "Employment record flagged as unrecorded",
    "CREDIT_INCOME_RATIO": "Loan amount relative to annual income",
    "ANNUITY_INCOME_RATIO": "Repayment amount relative to annual income",
    "CREDIT_TERM": "Repayment as share of loan amount",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Repayment amount per period",
    "AMT_GOODS_PRICE": "Price of goods being financed",
    "AMT_INCOME_TOTAL": "Annual income",
    "NAME_EDUCATION_TYPE": "Education level",
    "NAME_INCOME_TYPE": "Income source",
    "OCCUPATION_TYPE": "Occupation",
    "ORGANIZATION_TYPE": "Employer type",
    "DAYS_ID_PUBLISH": "Days since ID document last changed",
    "DAYS_LAST_PHONE_CHANGE": "Days since last phone number change",
    "DAYS_REGISTRATION": "Days since registration last changed",
    "OWN_CAR_AGE": "Age of own car (years)",
}


def load_bundle(path=None) -> dict:
    return joblib.load(path or c.MODELS_DIR / "model.joblib")


def prepare(X: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Align columns and category types with what the model was trained on."""
    X = X.reindex(columns=bundle["feature_names"])
    return X.astype(bundle["category_dtypes"])


def fill_defaults(X: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, list[str]]:
    """Fill columns that were never missing in training with typical values.

    Returns the filled frame and the columns that had to be filled.
    """
    X = X.reindex(columns=bundle["feature_names"])
    defaulted = [col for col in bundle["defaults"] if X[col].isna().any()]
    for col in defaulted:
        X[col] = X[col].fillna(bundle["defaults"][col])
    return X, defaulted


def shap_values(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Exact TreeSHAP values, shape (n_rows, n_features + 1). Last column is the baseline."""
    model = bundle["model"]
    dmat = xgb.DMatrix(X, enable_categorical=True)
    return model.get_booster().predict(
        dmat, pred_contribs=True, iteration_range=(0, model.best_iteration + 1)
    )


def _label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").lower())


def _fmt(name: str, value) -> str:
    """Format a value for humans, depending on what kind of feature it is."""
    if pd.isna(value):
        return "no car recorded" if name == "OWN_CAR_AGE" else "not available"
    if isinstance(value, str):
        return value
    if name.startswith("DAYS_") and name != "DAYS_EMPLOYED_ANOM":
        return f"{abs(value):,.0f} days"      # dataset stores these as negative numbers
    if name.startswith("AMT_"):
        return f"{value:,.0f}"                # money, with thousands separators
    if name in ("AGE_YEARS", "YEARS_EMPLOYED"):
        return f"{value:.1f}"
    return f"{value:.2f}"


def _item(name: str, value, contrib: float) -> dict:
    return {
        "feature": name,
        "value": None if pd.isna(value) else (value if isinstance(value, str) else float(value)),
        "impact": round(float(contrib), 4),
        "direction": "increases risk" if contrib > 0 else "decreases risk",
        "plain_language": f"{_label(name)}: {_fmt(name, value)}",
    }


def explain(bundle: dict, X: pd.DataFrame, top_n: int = 4, top_protective: int = 2,
            exclude: frozenset = frozenset()) -> list[dict]:
    """Default probability plus reason codes for every row of X."""
    X = prepare(X, bundle)
    proba = bundle["model"].predict_proba(X)[:, 1]
    contribs = shap_values(bundle, X)[:, :-1]
    names = list(X.columns)

    results = []
    for i in range(len(X)):
        order = [j for j in np.argsort(-contribs[i]) if names[j] not in exclude]  # largest risk first
        row = X.iloc[i]
        risk = [_item(names[j], row.iloc[j], contribs[i, j]) for j in order[:top_n] if contribs[i, j] > 0]
        protective = [_item(names[j], row.iloc[j], contribs[i, j]) for j in order[::-1][:top_protective] if contribs[i, j] < 0]
        results.append({
            "default_probability": round(float(proba[i]), 4),
            "reason_codes": risk,
            "protective_factors": protective,
        })
    return results

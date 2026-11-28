"""FastAPI service: score an applicant and explain the decision."""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.clearcredit import config as c
from src.clearcredit.api.schemas import Applicant, ScoreResponse
from src.clearcredit.explain import explain, fill_defaults, load_bundle
from src.clearcredit.features import DAYS_EMPLOYED_SENTINEL, clean

# Columns the pipeline computes itself: callers may not supply them
DERIVED = {
    "AGE_YEARS", "YEARS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()  # fails loudly if the model has not been trained
    yield


app = FastAPI(
    title="clearcredit",
    description="Explainable credit scoring: a default probability with reason codes. "
                "Portfolio project built on public data.",
    version="0.1.0",
    lifespan=lifespan,
)


def decide(probability: float) -> str:
    if probability < c.APPROVE_BELOW:
        return "approve"
    if probability >= c.DECLINE_AT_OR_ABOVE:
        return "decline"
    return "manual_review"


def to_features(applicant: Applicant, bundle: dict) -> pd.DataFrame:
    """Turn the friendly request into the raw columns the pipeline expects."""
    allowed = set(bundle["feature_names"]) - DERIVED
    unknown = sorted(set(applicant.extra_features) - allowed)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown extra_features: {unknown}")

    employed = applicant.years_employed
    mapped = {
        "AMT_INCOME_TOTAL": applicant.annual_income,
        "AMT_CREDIT": applicant.loan_amount,
        "AMT_ANNUITY": applicant.annuity,
        "AMT_GOODS_PRICE": applicant.goods_price,
        "DAYS_BIRTH": -applicant.age_years * 365,
        "DAYS_EMPLOYED": DAYS_EMPLOYED_SENTINEL if employed is None else -employed * 365,
        "EXT_SOURCE_1": applicant.ext_source_1,
        "EXT_SOURCE_2": applicant.ext_source_2,
        "EXT_SOURCE_3": applicant.ext_source_3,
        "NAME_EDUCATION_TYPE": applicant.education,
        "NAME_INCOME_TYPE": applicant.income_type,
        "OCCUPATION_TYPE": applicant.occupation,
    }
    df = pd.DataFrame([{**applicant.extra_features, **mapped}])

    categorical = set(bundle["category_dtypes"])
    for col in df.columns:
        if col not in categorical:
            df[col] = pd.to_numeric(df[col], errors="coerce")  # None -> NaN
    return clean(df)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model/info")
def model_info(request: Request) -> dict:
    bundle = request.app.state.bundle
    return {
        "trained_at": bundle["trained_at"],
        "n_features": len(bundle["feature_names"]),
        "test_metrics": bundle["metrics"],
    }


@app.post("/score", response_model=ScoreResponse)
def score(applicant: Applicant, request: Request) -> ScoreResponse:
    bundle = request.app.state.bundle
    X, defaulted = fill_defaults(to_features(applicant, bundle), bundle)
    result = explain(bundle, X, exclude=frozenset(defaulted))[0]
    return ScoreResponse(
        applicant_id=applicant.applicant_id,
        decision=decide(result["default_probability"]),
        model_version=bundle["trained_at"],
        n_defaulted_features=len(defaulted),
        **result,
    )

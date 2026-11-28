"""Request and response models for the scoring API."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Applicant(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "applicant_id": "demo-001",
        "age_years": 34,
        "annual_income": 180000,
        "loan_amount": 450000,
        "annuity": 22000,
        "goods_price": 400000,
        "years_employed": 5,
        "ext_source_1": 0.45,
        "ext_source_2": 0.55,
        "ext_source_3": 0.50,
        "education": "Secondary / secondary special",
        "income_type": "Working",
        "occupation": "Laborers",
    }})

    applicant_id: Optional[str] = None
    age_years: float = Field(..., ge=18, le=100)
    annual_income: float = Field(..., gt=0)
    loan_amount: float = Field(..., gt=0)
    annuity: float = Field(..., gt=0, description="Repayment amount per period")
    goods_price: Optional[float] = Field(None, gt=0)
    years_employed: Optional[float] = Field(
        None, ge=0, le=60, description="Leave empty if employment is not recorded"
    )
    ext_source_1: Optional[float] = Field(None, ge=0, le=1)
    ext_source_2: Optional[float] = Field(None, ge=0, le=1)
    ext_source_3: Optional[float] = Field(None, ge=0, le=1)
    education: Optional[str] = None
    income_type: Optional[str] = None
    occupation: Optional[str] = None
    extra_features: dict[str, float | str | None] = Field(
        default_factory=dict,
        description="Optional raw dataset columns, e.g. {'FLAG_OWN_CAR': 'Y'}",
    )


class ReasonCode(BaseModel):
    feature: str
    value: float | str | None
    impact: float
    direction: str
    plain_language: str


class ScoreResponse(BaseModel):
    applicant_id: Optional[str]
    default_probability: float
    decision: Literal["approve", "manual_review", "decline"]
    reason_codes: list[ReasonCode]
    protective_factors: list[ReasonCode]
    model_version: str
    n_defaulted_features: int

"""Stateless feature cleaning. Nothing is fitted here, so train and test
are always treated identically."""
import numpy as np
import pandas as pd

from src.clearcredit import config as c

DAYS_EMPLOYED_SENTINEL = 365243  # placeholder value found during EDA


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the employment sentinel, convert days to years, add ratio features."""
    out = df.copy()

    # Sentinel -> missing, but keep the information as a flag
    anomaly = out["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
    out["DAYS_EMPLOYED_ANOM"] = anomaly.astype(int)
    out.loc[anomaly, "DAYS_EMPLOYED"] = np.nan

    # Days (negative = before application) -> positive years
    out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365
    out["YEARS_EMPLOYED"] = -out["DAYS_EMPLOYED"] / 365
    out = out.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])

    # Affordability ratios (zero denominators become missing, not infinity)
    income = out["AMT_INCOME_TOTAL"].replace(0, np.nan)
    credit = out["AMT_CREDIT"].replace(0, np.nan)
    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / income
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / income
    out["CREDIT_TERM"] = out["AMT_ANNUITY"] / credit
    return out


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return features X, target y, and the sensitive attribute.

    Gender is kept out of X on purpose: it is used only by the fairness audit.
    """
    y = df[c.TARGET_COL]
    sensitive = df[c.SENSITIVE_COL]
    X = df.drop(columns=[c.ID_COL, c.TARGET_COL, c.SENSITIVE_COL])
    return X, y, sensitive

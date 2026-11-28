import numpy as np
import pandas as pd
import pytest

from src.clearcredit.features import clean


def test_clean_handles_employment_placeholder_and_units():
    df = pd.DataFrame({
        "DAYS_BIRTH": [-10950, -14600],
        "DAYS_EMPLOYED": [365243, -730],
        "AMT_INCOME_TOTAL": [100000, 0],
        "AMT_CREDIT": [200000, 300000],
        "AMT_ANNUITY": [10000, 15000],
    })
    out = clean(df)

    assert out["DAYS_EMPLOYED_ANOM"].tolist() == [1, 0]
    assert np.isnan(out.loc[0, "YEARS_EMPLOYED"])           # placeholder becomes missing
    assert out.loc[1, "YEARS_EMPLOYED"] == pytest.approx(2.0)
    assert out.loc[0, "AGE_YEARS"] == pytest.approx(30.0)
    assert np.isnan(out.loc[1, "CREDIT_INCOME_RATIO"])      # zero income gives NaN, not infinity
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()

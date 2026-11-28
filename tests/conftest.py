"""Shared fixtures: a tiny synthetic model, so tests need no dataset and no trained file."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.clearcredit.api import main
from src.clearcredit.train import category_dtypes, typical_values


def _build():
    rng = np.random.default_rng(0)
    n = 3000
    ext = rng.uniform(0, 1, (n, 3))
    logit = -2.5 + 6 * (0.5 - ext.mean(axis=1))
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))

    X = pd.DataFrame({
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.2, np.nan, ext[:, 0]),
        "EXT_SOURCE_2": ext[:, 1],
        "EXT_SOURCE_3": ext[:, 2],
        "AGE_YEARS": rng.uniform(20, 69, n),
        "YEARS_EMPLOYED": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 30, n)),
        "DAYS_EMPLOYED_ANOM": rng.integers(0, 2, n),
        "CREDIT_INCOME_RATIO": rng.uniform(0.5, 8, n),
        "AMT_GOODS_PRICE": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(5e4, 1e6, n)),
        "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary / secondary special"], n),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity", "Self-employed", "Government"], n),
    })
    defaults = typical_values(X)
    dtypes = category_dtypes(X)
    X = X.astype(dtypes)

    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    model = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, tree_method="hist",
        enable_categorical=True, eval_metric="auc", early_stopping_rounds=10, random_state=0,
    ).fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

    bundle = {
        "model": model,
        "feature_names": list(X.columns),
        "category_dtypes": dtypes,
        "defaults": defaults,
        "metrics": {"roc_auc": 0.0, "ks": 0.0, "brier": 0.0},
        "trained_at": "test-model",
    }
    return bundle, X_val.head(200)


@pytest.fixture(scope="session")
def artifacts():
    return _build()


@pytest.fixture
def bundle(artifacts):
    return artifacts[0]


@pytest.fixture
def sample_X(artifacts):
    return artifacts[1]


@pytest.fixture
def client(bundle, monkeypatch):
    monkeypatch.setattr(main, "load_bundle", lambda: bundle)
    with TestClient(main.app) as test_client:
        yield test_client

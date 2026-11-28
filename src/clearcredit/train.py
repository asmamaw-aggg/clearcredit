"""Train models, track them in MLflow, and save the XGBoost bundle."""
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.clearcredit import config as c
from src.clearcredit.data import load_raw, split_data
from src.clearcredit.evaluate import summarize
from src.clearcredit.features import clean, split_xy

LOGGED_PARAMS = [
    "n_estimators", "learning_rate", "max_depth",
    "min_child_weight", "subsample", "colsample_bytree",
]


def build_baseline() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
    ])
    pre = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def category_dtypes(reference: pd.DataFrame) -> dict:
    """Category lists for text columns, taken from the reference data only."""
    cols = reference.select_dtypes(exclude="number").columns
    return {col: pd.CategoricalDtype(sorted(reference[col].dropna().unique())) for col in cols}


def typical_values(reference: pd.DataFrame) -> dict:
    """Median (numeric) or mode (text) for columns with no missing values in training."""
    out = {}
    for col in reference.columns[reference.notna().all()]:
        s = reference[col]
        out[col] = float(s.median()) if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]
    return out


def to_category(frames: list[pd.DataFrame], dtypes: dict) -> list[pd.DataFrame]:
    return [f.astype(dtypes) for f in frames]


def build_xgb() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=100,
        n_jobs=4,
        random_state=c.RANDOM_SEED,
    )


def main() -> None:
    mlflow.set_tracking_uri(c.MLFLOW_URI)
    mlflow.set_experiment(c.EXPERIMENT_NAME)

    train_df, test_df = split_data(load_raw())
    X_train, y_train, _ = split_xy(clean(train_df))
    X_test, y_test, _ = split_xy(clean(test_df))

    # 1. Baseline
    baseline = build_baseline().fit(X_train, y_train)
    base_metrics = summarize(y_test, baseline.predict_proba(X_test)[:, 1])
    with mlflow.start_run(run_name="logistic_regression"):
        mlflow.log_param("model_type", "logistic_regression")
        mlflow.log_metrics({f"test_{k}": v for k, v in base_metrics.items()})

    # 2. XGBoost
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=c.VAL_SIZE, stratify=y_train, random_state=c.RANDOM_SEED
    )
    defaults = typical_values(X_fit)
    dtypes = category_dtypes(X_fit)
    X_fit, X_val, X_test_x = to_category([X_fit, X_val, X_test], dtypes)

    xgb = build_xgb().fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    xgb_metrics = summarize(y_test, xgb.predict_proba(X_test_x)[:, 1])

    bundle = {
        "model": xgb,
        "feature_names": list(X_fit.columns),
        "category_dtypes": dtypes,
        "defaults": defaults,
        "metrics": xgb_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    c.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = c.MODELS_DIR / "model.joblib"
    joblib.dump(bundle, bundle_path)

    with mlflow.start_run(run_name="xgboost"):
        mlflow.log_param("model_type", "xgboost")
        mlflow.log_params({k: v for k, v in xgb.get_params().items() if k in LOGGED_PARAMS})
        mlflow.log_metric("best_iteration", xgb.best_iteration + 1)
        mlflow.log_metrics({f"test_{k}": v for k, v in xgb_metrics.items()})
        mlflow.log_artifact(str(bundle_path))

    print(f"{'model':<22}{'roc_auc':>9}{'ks':>9}{'brier':>9}")
    for name, m in [("logistic regression", base_metrics), ("xgboost", xgb_metrics)]:
        print(f"{name:<22}{m['roc_auc']:>9.4f}{m['ks']:>9.4f}{m['brier']:>9.4f}")
    print(f"\nSaved bundle: {bundle_path}")
    print("Tracked in MLflow experiment:", c.EXPERIMENT_NAME)


if __name__ == "__main__":
    main()

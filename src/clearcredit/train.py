"""Train models: logistic regression baseline and XGBoost."""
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


def to_category(frames: list[pd.DataFrame], reference: pd.DataFrame) -> list[pd.DataFrame]:
    """Cast text columns to category dtype, with categories taken from `reference` only."""
    cat_cols = reference.select_dtypes(exclude="number").columns
    dtypes = {col: pd.CategoricalDtype(sorted(reference[col].dropna().unique())) for col in cat_cols}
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
    train_df, test_df = split_data(load_raw())
    X_train, y_train, _ = split_xy(clean(train_df))
    X_test, y_test, _ = split_xy(clean(test_df))

    # 1. Baseline (trained on the full training data)
    baseline = build_baseline().fit(X_train, y_train)
    results = {"logistic regression": summarize(y_test, baseline.predict_proba(X_test)[:, 1])}

    # 2. XGBoost (validation split carved from training data only)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=c.VAL_SIZE, stratify=y_train, random_state=c.RANDOM_SEED
    )
    X_fit, X_val, X_test_x = to_category([X_fit, X_val, X_test], reference=X_fit)

    xgb = build_xgb().fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    results["xgboost"] = summarize(y_test, xgb.predict_proba(X_test_x)[:, 1])
    print(f"XGBoost stopped at {xgb.best_iteration + 1} trees")

    print(f"\n{'model':<22}{'roc_auc':>9}{'ks':>9}{'brier':>9}")
    for name, m in results.items():
        print(f"{name:<22}{m['roc_auc']:>9.4f}{m['ks']:>9.4f}{m['brier']:>9.4f}")


if __name__ == "__main__":
    main()

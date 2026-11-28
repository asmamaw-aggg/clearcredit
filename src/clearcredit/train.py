"""Train models. This step: logistic regression baseline."""
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def main() -> None:
    train_df, test_df = split_data(load_raw())
    X_train, y_train, _ = split_xy(clean(train_df))
    X_test, y_test, _ = split_xy(clean(test_df))

    model = build_baseline().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    print("Baseline: logistic regression")
    for name, value in summarize(y_test, proba).items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()

"""Drift monitoring with the Population Stability Index (PSI).

PSI compares the share of records in each bucket between a reference
sample (training data) and a current sample. Rule of thumb:
below 0.10 stable, 0.10 to 0.25 moderate, 0.25 or more significant.
"""
import numpy as np
import pandas as pd

from src.clearcredit.data import load_raw, split_data
from src.clearcredit.explain import load_bundle, prepare
from src.clearcredit.features import clean, split_xy

STABLE_BELOW = 0.10
SIGNIFICANT_AT = 0.25
EPS = 1e-4  # floor for empty buckets, keeps the log finite


def status(value: float) -> str:
    if value < STABLE_BELOW:
        return "stable"
    if value < SIGNIFICANT_AT:
        return "moderate"
    return "significant"


def _bucket(series: pd.Series, edges: np.ndarray) -> pd.Series:
    """Assign numeric values to reference-quantile buckets; missing gets its own bucket."""
    idx = np.digitize(series.to_numpy(dtype=float), edges[1:-1])
    labels = pd.Series(idx, index=series.index).astype(str)
    labels[series.isna()] = "missing"
    return labels


def _labels(series: pd.Series) -> pd.Series:
    """Use each distinct value (or 'missing') as its own bucket."""
    return series.astype(object).where(series.notna(), "missing").astype(str)


def _psi_from_labels(ref_labels: pd.Series, cur_labels: pd.Series) -> float:
    cats = sorted(set(ref_labels) | set(cur_labels))
    ref = ref_labels.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    cur = cur_labels.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI of one feature. Numeric features are bucketed by reference quantiles."""
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > bins:
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
        return _psi_from_labels(_bucket(reference, edges), _bucket(current, edges))
    return _psi_from_labels(_labels(reference), _labels(current))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features=None) -> pd.DataFrame:
    """PSI and status for every shared feature, largest drift first."""
    features = features or [col for col in reference.columns if col in current.columns]
    out = pd.DataFrame([{"feature": f, "psi": psi(reference[f], current[f])} for f in features])
    out["status"] = out["psi"].map(status)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def score_psi(bundle: dict, reference: pd.DataFrame, current: pd.DataFrame) -> float:
    """PSI of the model's predicted default probabilities."""
    model = bundle["model"]
    ref = model.predict_proba(prepare(reference, bundle))[:, 1]
    cur = model.predict_proba(prepare(current, bundle))[:, 1]
    return psi(pd.Series(ref), pd.Series(cur))


def _simulate_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Illustrative scenario: weaker external scores and larger loans."""
    out = df.copy()
    for col in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"):
        out[col] = (out[col] - 0.15).clip(lower=0)
    out["AMT_CREDIT"] = out["AMT_CREDIT"] * 1.4
    return out


def main() -> None:
    bundle = load_bundle()
    train_df, test_df = split_data(load_raw())
    reference, _, _ = split_xy(clean(train_df))

    scenarios = {
        "holdout data (no drift expected)": test_df,
        "simulated shift (weaker scores, larger loans)": _simulate_shift(test_df),
    }
    for name, df in scenarios.items():
        current, _, _ = split_xy(clean(df))
        report = drift_report(reference, current)
        sp = score_psi(bundle, reference, current)
        n_sig = int((report["status"] == "significant").sum())
        print(f"\n{name}")
        print(f"  score PSI: {sp:.4f} ({status(sp)}) | features with significant drift: {n_sig}")
        print(report.head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

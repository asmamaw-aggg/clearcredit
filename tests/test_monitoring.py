import numpy as np
import pandas as pd

from src.clearcredit.monitoring import drift_report, psi, status


def _normal(seed, loc=0.0, n=20000):
    return pd.Series(np.random.default_rng(seed).normal(loc, 1, n))


def test_same_distribution_is_stable():
    assert psi(_normal(1), _normal(2)) < 0.02


def test_shifted_numeric_feature_is_flagged():
    assert psi(_normal(1), _normal(2, loc=1.0)) > 0.25


def test_unseen_category_is_flagged():
    reference = pd.Series(["a", "b"] * 5000)
    current = pd.Series(["a", "b", "c"] * 3000)
    assert psi(reference, current) > 0.25


def test_rising_missing_share_is_flagged():
    rng = np.random.default_rng(3)
    reference = pd.Series(rng.normal(size=20000)).mask(rng.random(20000) < 0.05)
    current = pd.Series(rng.normal(size=20000)).mask(rng.random(20000) < 0.30)
    assert psi(reference, current) > 0.25


def test_status_thresholds():
    assert status(0.05) == "stable"
    assert status(0.15) == "moderate"
    assert status(0.30) == "significant"


def test_report_is_sorted_with_one_row_per_feature():
    reference = pd.DataFrame({"a": _normal(1), "b": _normal(2)})
    current = pd.DataFrame({"a": _normal(3), "b": _normal(4, loc=1.0)})
    report = drift_report(reference, current)
    assert list(report.columns) == ["feature", "psi", "status"]
    assert report["feature"].tolist() == ["b", "a"]

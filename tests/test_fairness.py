import numpy as np
import pytest

from src.clearcredit.fairness import group_metrics, summarize_disparity


def _report():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.50, 0.01, 0.10, 0.30])
    group = np.array(["A", "A", "B", "B"])
    return group_metrics(y, p, group, approve_below=0.08, decline_at=0.20)


def test_group_metrics_known_values():
    report = _report().set_index("group")
    assert report.loc["A", "approval_rate"] == pytest.approx(0.5)
    assert report.loc["B", "approval_rate"] == pytest.approx(0.0)
    assert report.loc["A", "tpr"] == pytest.approx(1.0)   # the one defaulter in A is declined
    assert report.loc["A", "fpr"] == pytest.approx(0.0)   # the one good borrower in A is not
    assert report.loc["B", "tpr"] == pytest.approx(0.0)
    assert report.loc["B", "fpr"] == pytest.approx(1.0)
    assert report.loc["A", "calibration_gap"] == pytest.approx(-0.245)  # mean predicted 0.255 minus default rate 0.5


def test_disparity_summary():
    summary = summarize_disparity(_report())
    assert summary["approval_ratio"] == pytest.approx(0.0)
    assert summary["four_fifths_rule_met"] is False
    assert summary["tpr_gap"] == pytest.approx(1.0)
    assert summary["fpr_gap"] == pytest.approx(1.0)

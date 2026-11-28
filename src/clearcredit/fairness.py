"""Gender fairness audit on the held-out test set.

Gender is not a model input; this audit checks outcomes by group anyway,
because other columns can act as proxies for it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.clearcredit import config as c
from src.clearcredit.data import load_raw, split_data
from src.clearcredit.explain import load_bundle, prepare
from src.clearcredit.features import clean, split_xy

FOUR_FIFTHS = 0.8


def group_metrics(y, p, group, approve_below=c.APPROVE_BELOW, decline_at=c.DECLINE_AT_OR_ABOVE) -> pd.DataFrame:
    """Outcome and error rates per group.

    tpr: share of actual defaulters who were declined.
    fpr: share of non-defaulters who were declined.
    """
    y, p, group = np.asarray(y), np.asarray(p), np.asarray(group)
    rows = []
    for g in sorted(set(group)):
        m = group == g
        yg, pg = y[m], p[m]
        declined = pg >= decline_at
        rows.append({
            "group": g,
            "n": int(m.sum()),
            "default_rate": float(yg.mean()),
            "mean_predicted": float(pg.mean()),
            "calibration_gap": float(pg.mean() - yg.mean()),
            "approval_rate": float((pg < approve_below).mean()),
            "decline_rate": float(declined.mean()),
            "tpr": float(declined[yg == 1].mean()),
            "fpr": float(declined[yg == 0].mean()),
            "auc": float(roc_auc_score(yg, pg)),
        })
    return pd.DataFrame(rows)


def summarize_disparity(report: pd.DataFrame) -> dict:
    approval = report["approval_rate"]
    ratio = float(approval.min() / approval.max()) if approval.max() > 0 else float("nan")
    return {
        "approval_ratio": ratio,
        "four_fifths_rule_met": bool(ratio >= FOUR_FIFTHS),
        "tpr_gap": float(report["tpr"].max() - report["tpr"].min()),
        "fpr_gap": float(report["fpr"].max() - report["fpr"].min()),
        "max_abs_calibration_gap": float(report["calibration_gap"].abs().max()),
    }


def main() -> None:
    bundle = load_bundle()
    _, test_df = split_data(load_raw())
    X, y, sensitive = split_xy(clean(test_df))
    p = bundle["model"].predict_proba(prepare(X, bundle))[:, 1]

    report = group_metrics(y, p, sensitive)
    summary = summarize_disparity(report)

    print(f"Gender audit on {len(y):,} held-out applicants")
    print(f"approve below {c.APPROVE_BELOW:.2f}, decline at {c.DECLINE_AT_OR_ABOVE:.2f}\n")
    print(report.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\napproval-rate ratio (lower / higher): {summary['approval_ratio']:.3f}"
          f" -> four-fifths rule {'met' if summary['four_fifths_rule_met'] else 'NOT met'}")
    print(f"TPR gap: {summary['tpr_gap']:.3f} | FPR gap: {summary['fpr_gap']:.3f}"
          f" | largest calibration gap: {summary['max_abs_calibration_gap']:.3f}")


if __name__ == "__main__":
    main()

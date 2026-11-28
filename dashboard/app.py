"""Streamlit demo: score an applicant, then inspect drift and fairness."""
import pandas as pd
import streamlit as st

from src.clearcredit.api.main import decide, to_features
from src.clearcredit.api.schemas import Applicant
from src.clearcredit.data import load_raw, split_data
from src.clearcredit.explain import explain, fill_defaults, load_bundle, prepare
from src.clearcredit.fairness import group_metrics, summarize_disparity
from src.clearcredit.features import clean, split_xy
from src.clearcredit.monitoring import _simulate_shift, drift_report, score_psi, status

NOT_PROVIDED = "(not provided)"

st.set_page_config(page_title="clearcredit", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data(show_spinner="Computing drift reports (about a minute the first time)...")
def get_drift():
    bundle = get_bundle()
    train_df, test_df = split_data(load_raw())
    reference, _, _ = split_xy(clean(train_df))
    out = {}
    for key, df in {"holdout": test_df, "shifted": _simulate_shift(test_df)}.items():
        current, _, _ = split_xy(clean(df))
        out[key] = {
            "report": drift_report(reference, current),
            "score_psi": score_psi(bundle, reference, current),
        }
    return out


@st.cache_data(show_spinner="Auditing the test set (about a minute the first time)...")
def get_fairness():
    bundle = get_bundle()
    _, test_df = split_data(load_raw())
    X, y, sensitive = split_xy(clean(test_df))
    p = bundle["model"].predict_proba(prepare(X, bundle))[:, 1]
    report = group_metrics(y, p, sensitive)
    report["group"] = report["group"].map({"F": "Female", "M": "Male"})
    return report, summarize_disparity(report)


def options(bundle, column):
    return [NOT_PROVIDED] + list(bundle["category_dtypes"][column].categories)


def picked(value):
    return None if value == NOT_PROVIDED else value


def reasons_table(items):
    return pd.DataFrame({
        "Factor": [i["plain_language"] for i in items],
        "Effect": [i["direction"] for i in items],
        "Impact (log-odds)": [i["impact"] for i in items],
    })


bundle = get_bundle()

st.title("clearcredit")
st.caption(
    "Explainable credit decisioning. Portfolio project on public data "
    "(Home Credit Default Risk). Not affiliated with any financial institution."
)

tab_score, tab_drift, tab_fair = st.tabs(["Score an applicant", "Drift monitoring", "Fairness audit"])

# ---------------------------------------------------------------- score
with tab_score:
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=34)
        income = st.number_input("Annual income", min_value=1.0, value=180000.0, step=5000.0)
        loan = st.number_input("Loan amount", min_value=1.0, value=450000.0, step=10000.0)
        annuity = st.number_input("Repayment amount per period", min_value=1.0, value=22000.0, step=1000.0)
        goods = st.number_input("Price of goods financed", min_value=1.0, value=400000.0, step=10000.0)
    with right:
        employed_known = st.checkbox("Employment length recorded", value=True)
        years = st.number_input(
            "Years employed", min_value=0.0, max_value=60.0, value=5.0, step=0.5,
            disabled=not employed_known,
        )
        ext = {}
        for i in (1, 2, 3):
            available = st.checkbox(f"External credit score {i} available", value=True, key=f"avail{i}")
            value = st.slider(f"External credit score {i}", 0.0, 1.0, 0.5, 0.01,
                              disabled=not available, key=f"ext{i}")
            ext[i] = value if available else None
        education = st.selectbox("Education", options(bundle, "NAME_EDUCATION_TYPE"))
        income_type = st.selectbox("Income source", options(bundle, "NAME_INCOME_TYPE"))
        occupation = st.selectbox("Occupation", options(bundle, "OCCUPATION_TYPE"))

    if st.button("Score applicant", type="primary"):
        applicant = Applicant(
            age_years=float(age), annual_income=income, loan_amount=loan,
            annuity=annuity, goods_price=goods,
            years_employed=years if employed_known else None,
            ext_source_1=ext[1], ext_source_2=ext[2], ext_source_3=ext[3],
            education=picked(education), income_type=picked(income_type),
            occupation=picked(occupation),
        )
        X, defaulted = fill_defaults(to_features(applicant, bundle), bundle)
        st.session_state["result"] = {
            **explain(bundle, X, exclude=frozenset(defaulted))[0],
            "n_defaulted": len(defaulted),
        }

    result = st.session_state.get("result")
    if result:
        probability = result["default_probability"]
        decision = decide(probability)
        a, b, c = st.columns(3)
        a.metric("Default probability", f"{probability:.1%}")
        b.metric("Decision", decision.replace("_", " "))
        c.metric("Features assumed", result["n_defaulted"])
        st.caption(
            "Assumed features were not supplied, so typical training values were used. "
            "They are excluded from the reasons below."
        )

        items = result["reason_codes"] + result["protective_factors"]
        if items:
            chart = reasons_table(items).set_index("Factor")["Impact (log-odds)"]
            st.bar_chart(chart)
        st.markdown("**Reasons that increase risk**")
        st.dataframe(reasons_table(result["reason_codes"]), hide_index=True, width="stretch")
        st.markdown("**Factors that decrease risk**")
        st.dataframe(reasons_table(result["protective_factors"]), hide_index=True, width="stretch")
        st.caption("Reasons describe how the model weighs each feature. They are not causal claims.")

# ---------------------------------------------------------------- drift
with tab_drift:
    st.caption(
        "Population Stability Index (PSI): below 0.10 stable, 0.10 to 0.25 moderate, "
        "0.25 or more significant. Compares recent applicants against the training data."
    )
    if st.checkbox("Load drift report (about a minute the first time)"):
        data = get_drift()
        scenarios = [
            ("holdout", "Holdout data (control: no drift expected)"),
            ("shifted", "Simulated shift: weaker external scores, larger loans (illustrative)"),
        ]
        for key, title in scenarios:
            item = data[key]
            report = item["report"]
            st.markdown(f"**{title}**")
            a, b = st.columns(2)
            a.metric("Score PSI", f"{item['score_psi']:.4f}")
            b.metric("Features with significant drift", int((report["status"] == "significant").sum()))
            st.caption(f"Score drift status: {status(item['score_psi'])}")
            st.dataframe(report.head(10), hide_index=True, width="stretch")

# ---------------------------------------------------------------- fairness
with tab_fair:
    st.caption(
        "Gender is not a model input. This audit checks outcomes by group anyway, "
        "because other columns can act as proxies."
    )
    if st.checkbox("Load fairness audit (about a minute the first time)"):
        report, summary = get_fairness()
        a, b, c = st.columns(3)
        a.metric("Approval-rate ratio", f"{summary['approval_ratio']:.3f}")
        b.metric("TPR gap", f"{summary['tpr_gap']:.3f}")
        c.metric("FPR gap", f"{summary['fpr_gap']:.3f}")
        st.dataframe(report.round(3), hide_index=True, width="stretch")
        st.caption(
            "tpr: share of actual defaulters declined. fpr: share of good borrowers declined. "
            "The four-fifths rule is a screening heuristic, not a legal test for lending."
        )

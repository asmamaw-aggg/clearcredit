from src.clearcredit.api import main

BASE = {
    "age_years": 34, "annual_income": 180000, "loan_amount": 450000,
    "annuity": 22000, "goods_price": 400000, "years_employed": 5,
    "education": "Secondary / secondary special",
}


def score(client, **overrides):
    return client.post("/score", json={**BASE, **overrides})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["n_features"] == 10
    assert "test_metrics" in body


def test_score_response_shape(client):
    r = score(client, applicant_id="t-1", ext_source_1=0.5, ext_source_2=0.5, ext_source_3=0.5)
    assert r.status_code == 200
    body = r.json()
    assert body["applicant_id"] == "t-1"
    assert 0 <= body["default_probability"] <= 1
    assert body["decision"] in {"approve", "manual_review", "decline"}
    assert len(body["reason_codes"]) <= 4
    assert body["model_version"] == "test-model"


def test_weaker_external_scores_raise_risk(client):
    strong = score(client, ext_source_1=0.9, ext_source_2=0.9, ext_source_3=0.9).json()
    weak = score(client, ext_source_1=0.1, ext_source_2=0.1, ext_source_3=0.1).json()
    assert weak["default_probability"] > strong["default_probability"]


def test_decision_matches_bands(client):
    for s in (0.1, 0.5, 0.9):
        body = score(client, ext_source_1=s, ext_source_2=s, ext_source_3=s).json()
        assert body["decision"] == main.decide(body["default_probability"])


def test_only_required_fields_still_scores(client):
    r = client.post("/score", json={
        "age_years": 40, "annual_income": 100000, "loan_amount": 200000, "annuity": 10000,
    })
    assert r.status_code == 200


def test_assumed_features_are_counted_and_hidden(client):
    body = score(client, ext_source_1=0.3, ext_source_2=0.3, ext_source_3=0.3).json()
    assert body["n_defaulted_features"] >= 1            # ORGANIZATION_TYPE was never supplied
    shown = {i["feature"] for i in body["reason_codes"] + body["protective_factors"]}
    assert "ORGANIZATION_TYPE" not in shown


def test_invalid_age_is_rejected(client):
    assert score(client, age_years=12).status_code == 422


def test_unknown_extra_feature_is_rejected(client):
    assert score(client, extra_features={"NOT_A_COLUMN": 1}).status_code == 422

import numpy as np

from src.clearcredit.explain import explain, prepare, shap_values


def test_shap_contributions_reproduce_model_probability(bundle, sample_X):
    X = prepare(sample_X, bundle)
    logit = shap_values(bundle, X).sum(axis=1)
    from_shap = 1 / (1 + np.exp(-logit))
    from_model = bundle["model"].predict_proba(X)[:, 1]
    assert np.abs(from_shap - from_model).max() < 1e-4


def test_excluded_features_never_appear_and_signs_are_right(bundle, sample_X):
    skip = {"EXT_SOURCE_2", "EXT_SOURCE_3"}
    for result in explain(bundle, sample_X.head(50), exclude=frozenset(skip)):
        features = {i["feature"] for i in result["reason_codes"] + result["protective_factors"]}
        assert not features & skip
        assert all(i["impact"] > 0 for i in result["reason_codes"])
        assert all(i["impact"] < 0 for i in result["protective_factors"])
        assert len(result["reason_codes"]) <= 4

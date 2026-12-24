import numpy as np
import pytest

from credit_risk.data import build_features, feature_columns
from credit_risk.models import gradient_boosting, logistic_regression, score_metrics
from tests.synthetic import write_synthetic


def test_metrics_for_perfect_and_useless_scores():
    y = np.array([0, 0, 1, 1])
    perfect = score_metrics(y, y.astype(float))
    assert (perfect["auc"], perfect["gini"], perfect["ks"], perfect["brier"]) == (1, 1, 1, 0)
    useless = score_metrics(y, np.full(4, 0.5))
    assert (useless["auc"], useless["gini"], useless["ks"]) == (0.5, 0, 0)
    assert useless["mean_predicted"] == useless["mean_actual"] == 0.5


@pytest.mark.parametrize("build", [logistic_regression, gradient_boosting])
def test_models_handle_missing_and_unseen_values(tmp_path, build):
    write_synthetic(tmp_path, n=1500)
    df = build_features(tmp_path)
    features = feature_columns(df)
    model = build(features).fit(df[features], df["target"])

    new = df[features].head(20).copy()
    new["occupation"] = "Never seen before"
    new["external_score_2"] = np.nan
    predicted = model.predict_proba(new)[:, 1]
    assert ((predicted > 0) & (predicted < 1)).all()

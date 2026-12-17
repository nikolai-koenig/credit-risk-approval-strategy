"""A simple baseline, a stronger challenger, and standard credit risk metrics."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from credit_risk.data import CATEGORICAL

SEED = 42

# Neither model reweights the classes: the approval decision needs realistic
# probabilities of default, and reweighting would inflate them.


def logistic_regression(features: list[str]):
    numeric = [c for c in features if c not in CATEGORICAL]
    prepare = ColumnTransformer([
        ("num", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ])
    return make_pipeline(prepare, LogisticRegression(max_iter=2000))


def gradient_boosting(features: list[str]):
    numeric = [c for c in features if c not in CATEGORICAL]
    prepare = ColumnTransformer([
        ("cat", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan), CATEGORICAL),
        ("num", "passthrough", numeric),
    ])
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))),
        early_stopping=True,
        random_state=SEED,
    )
    return make_pipeline(prepare, model)


def score_metrics(y, pd_hat) -> dict:
    auc = roc_auc_score(y, pd_hat)
    fpr, tpr, _ = roc_curve(y, pd_hat)
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": float(np.max(tpr - fpr)),
        "brier": brier_score_loss(y, pd_hat),
        "mean_predicted": float(np.mean(pd_hat)),
        "mean_actual": float(np.mean(y)),
    }

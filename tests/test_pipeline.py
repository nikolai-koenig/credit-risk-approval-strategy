import numpy as np
import pandas as pd
import pytest

from credit_risk.benchmark import (
    annual_write_off_rate, downturn_multiplier, load_boe,
)
from credit_risk.data import build_features, feature_columns
from credit_risk.decision import (
    Economics, best_threshold, fairness_table, loan_profit, policy_result, stress_pd,
)
from credit_risk.run import run
from tests.synthetic import write_synthetic

ECON = Economics(margin=0.10, loss_given_default=0.60)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    write_synthetic(folder)
    return folder


def test_sql_matches_pandas(data_dir):
    df = build_features(data_dir).set_index("application_id")
    raw = pd.read_csv(data_dir / "application_train.csv").set_index("SK_ID_CURR")
    bureau = pd.read_csv(data_dir / "bureau.csv")
    previous = pd.read_csv(data_dir / "previous_application.csv")

    assert len(df) == len(raw) and df.index.is_unique
    counts = bureau.groupby("SK_ID_CURR").size().reindex(df.index, fill_value=0)
    assert (df["bureau_loans"] == counts).all()
    refusals = (previous["NAME_CONTRACT_STATUS"] == "Refused").groupby(
        previous["SK_ID_CURR"]).mean().reindex(df.index)
    np.testing.assert_allclose(df["previous_refusal_rate"], refusals)
    unemployed = raw["DAYS_EMPLOYED"] == 365243
    assert (df["years_employed"].isna() == unemployed).all()


def test_protected_characteristics_are_not_features(data_dir):
    features = feature_columns(build_features(data_dir))
    assert not any("gender" in f or "age" in f.split("_") for f in features)
    assert "target" not in features and "application_id" not in features


def test_missing_files_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="bureau.csv"):
        build_features(tmp_path)


def test_profit_and_break_even():
    np.testing.assert_allclose(loan_profit([0, 1], [1000, 1000], ECON), [100, -600])
    assert loan_profit([ECON.break_even_pd], [1000], ECON)[0] == pytest.approx(0)


def test_threshold_separates_good_from_bad():
    y = np.array([0, 0, 1, 1])
    pd_hat = np.array([0.02, 0.05, 0.30, 0.40])
    amount = np.full(4, 1000)
    t = best_threshold(y, pd_hat, amount, ECON)
    assert 0.05 <= t < 0.30
    result = policy_result(y, pd_hat, amount, t, ECON)
    assert result["approval_rate"] == 0.5
    assert result["profit"] == pytest.approx(200)
    assert result["credit_losses"] == 0


@pytest.mark.parametrize("multiplier", [1.0, 1.5, 2.0])
def test_stress_hits_target_and_keeps_ranking(multiplier):
    p = np.random.default_rng(1).beta(1, 10, 5000)
    stressed = stress_pd(p, multiplier)
    assert stressed.mean() == pytest.approx(p.mean() * multiplier, rel=1e-4)
    assert (np.argsort(stressed, kind="stable") == np.argsort(p, kind="stable")).all()


def test_fairness_table_rates():
    groups = ["A"] * 100 + ["B"] * 100 + ["tiny"] * 5
    pd_hat = np.array([0.01] * 100 + [0.01] * 50 + [0.9] * 50 + [0.01] * 5)
    table = fairness_table(groups, np.zeros(205), pd_hat, 0.1).set_index("group")
    assert list(table.index) == ["A", "B"]
    assert table.loc["A", "approval_rate"] == 1.0
    assert table.loc["B", "approval_rate"] == 0.5


def test_write_off_rate_by_hand():
    boe = pd.DataFrame({
        "RPQTFHE": [9, 1, 1, 1, 1, 2], "RPQTFHF": [9, 1, 1, 1, 1, 2],
        "RPQB7YU": [300] * 6, "RPQB7YW": [100] * 6,
    }, index=pd.date_range("2020-03-31", periods=6, freq="QE"))
    rate = annual_write_off_rate(boe)
    # The first quarter has no earlier balance, so its write-offs are not used
    np.testing.assert_allclose(rate, [8 / 200, 10 / 200])
    assert downturn_multiplier(rate) == pytest.approx(1.25)


def test_boe_file_is_complete_and_consistent():
    boe = load_boe()
    assert not boe.isna().any().any()
    assert (pd.Series(boe.index).diff().dropna().dt.days.between(89, 93)).all()
    parts = boe["RPQTFHD"] + boe["RPQTFHE"] + boe["RPQTFHF"]
    assert (parts - boe["RPQTFHG"]).abs().max() <= 1  # published figures are rounded


def test_full_run(data_dir, tmp_path):
    results = run(data_dir, tmp_path)
    for name in ["results.xlsx", "profit_curve.png", "calibration.png", "risk_drivers.png",
                 "uk_write_offs.png"]:
        assert (tmp_path / name).stat().st_size > 0
    assert (results["model_metrics"]["auc"] > 0.65).all()
    policies = results["approval_policies"].set_index("policy")
    assert policies.loc["Logistic regression", "profit"] > policies.loc["Approve everyone", "profit"]
    margins = results["margin_sensitivity"]
    assert margins["threshold"].is_monotonic_increasing
    base = margins.set_index("margin").loc[0.08]
    chosen = policies.loc[results["summary"].set_index("item")["value"].iloc[0]]
    assert base["threshold"] == chosen["threshold"] and base["profit"] == chosen["profit"]
    losses = results["loss_sensitivity"].set_index("loss_given_default")
    assert losses.loc[0.65, "profit"] == chosen["profit"]
    ecl = results["ecl_scenarios"].set_index("scenario")
    assert (ecl["ecl_lifetime"] >= ecl["ecl_12m"]).all()
    assert ecl.loc["Upside", "ecl_12m"] < ecl.loc["Base", "ecl_12m"] < ecl.loc["Downside", "ecl_12m"]
    assert ecl.loc["Base", "average_12m_pd"] <= chosen["threshold"]
    assert (results["ecl_by_risk"]["loans"] > 0).all()
    stress = results["stress_test"]
    assert stress["expected_profit_unchanged"].is_monotonic_decreasing
    assert (stress["expected_profit_tightened"] >= stress["expected_profit_unchanged"]).all()

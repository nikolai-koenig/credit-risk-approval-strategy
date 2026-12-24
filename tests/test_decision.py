import numpy as np
import pytest

from credit_risk.decision import (
    Economics, policy_result, profit_gain_interval, sensitivity_table, stress_pd, stress_table,
)

ECON = Economics(margin=0.10, loss_given_default=0.60)


@pytest.fixture
def loans():
    rng = np.random.default_rng(5)
    pd_hat = rng.beta(1, 10, 4000)
    return (rng.uniform(size=4000) < pd_hat).astype(int), pd_hat, rng.uniform(1000, 9000, 4000)


def test_higher_losses_tighten_the_threshold(loans):
    scenarios = [Economics(0.10, loss) for loss in (0.4, 0.6, 0.9)]
    table = sensitivity_table(loans, loans, scenarios, base_threshold=0.14)
    assert table["break_even_pd"].is_monotonic_decreasing
    assert table["threshold"].is_monotonic_decreasing
    # The threshold is chosen on these same loans, so no fixed threshold can beat it
    assert (table["profit"] >= table["profit_threshold_unchanged"]).all()
    for econ, profit in zip(scenarios, table["profit_threshold_unchanged"]):
        assert profit == policy_result(*loans, 0.14, econ)["profit"]


@pytest.mark.parametrize("late_share, column", [
    (0.0, "expected_profit_tightened"), (1.0, "expected_profit_unchanged")])
def test_late_reaction_limits(loans, late_share, column):
    _, pd_hat, amount = loans
    table = stress_table(pd_hat, amount, 0.14, ECON, [1.0, 1.5, 2.0], late_share)
    np.testing.assert_allclose(table["expected_profit_tightened_late"], table[column])


def test_late_reaction_is_halfway_by_default(loans):
    _, pd_hat, amount = loans
    table = stress_table(pd_hat, amount, 0.14, ECON, [1.5, 2.0])
    middle = (table["expected_profit_unchanged"] + table["expected_profit_tightened"]) / 2
    np.testing.assert_allclose(table["expected_profit_tightened_late"], middle)


def test_impossible_stress_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        stress_pd(np.array([0.5, 0.7]), 2.0)


def test_profit_gain_interval():
    y, amount = np.array([0, 1] * 200), np.full(400, 1000)
    perfect, approve_all = np.where(y == 1, 0.9, 0.01), np.zeros(400)
    low, high = profit_gain_interval(y, perfect, 0.1, approve_all, 0.1, amount, ECON)
    # Avoiding 200 defaults saves 200 * 600
    assert 0 < low < 120_000 < high
    assert profit_gain_interval(y, perfect, 0.1, perfect, 0.1, amount, ECON) == (0, 0)


def test_no_approvals():
    result = policy_result([0, 1], np.array([0.5, 0.6]), [1000, 1000], 0.1, ECON)
    assert result["profit"] == 0 and result["approval_rate"] == 0
    assert np.isnan(result["default_rate_approved"]) and np.isnan(result["loss_rate"])

import numpy as np
import pytest

from credit_risk.ecl import ecl_tables, expected_credit_loss, loan_terms

SCENARIOS = [("Upside", 0.2, 0.8), ("Base", 0.5, 1.0), ("Downside", 0.3, 1.6)]


def loss_one_loan(pd_12m, amount, term, loss_given_default, annual_rate):
    """The same loss worked out by paying off one loan a month at a time."""
    rate = annual_rate / 12
    payment = amount * rate / (1 - (1 + rate) ** -term)
    monthly_pd = 1 - (1 - pd_12m) ** (1 / min(term, 12))
    owed, surviving, losses = amount, 1.0, []
    for month in range(1, term + 1):
        losses.append(surviving * monthly_pd * owed * loss_given_default / (1 + rate) ** month)
        surviving *= 1 - monthly_pd
        owed = owed * (1 + rate) - payment
    assert owed == pytest.approx(0, abs=1e-6)
    return sum(losses[:12]), sum(losses)


@pytest.mark.parametrize("term", [1, 6, 12, 13, 24, 60])
def test_ecl_matches_month_by_month_repayment(term):
    expected = loss_one_loan(0.08, 10_000, term, 0.65, 0.15)
    actual = expected_credit_loss([0.08], [10_000], [term], 0.65, 0.15)
    np.testing.assert_allclose(np.ravel(actual), expected)


def test_ecl_by_hand_without_interest():
    # A 19% PD over two months is 10% a month. 1,000 is owed, then 500.
    twelve_month, lifetime = expected_credit_loss([0.19], [1000], [2], 0.5, 0.0)
    assert twelve_month[0] == pytest.approx(0.1 * 1000 * 0.5 + 0.9 * 0.1 * 500 * 0.5)
    assert lifetime[0] == pytest.approx(twelve_month[0])


def test_mixed_terms_match_separate_calculations():
    pds, amounts, terms = [0.02, 0.05, 0.10], [5000, 8000, 3000], [6, 24, 48]
    together = expected_credit_loss(pds, amounts, terms, 0.65, 0.15)
    apart = [expected_credit_loss([p], [a], [t], 0.65, 0.15)
             for p, a, t in zip(pds, amounts, terms)]
    np.testing.assert_allclose(together, np.hstack(apart))


def test_lifetime_ecl_is_only_higher_beyond_a_year():
    twelve_month, lifetime = expected_credit_loss(
        [0.05] * 3, [1000] * 3, [6, 12, 36], 0.65, 0.15)
    np.testing.assert_allclose(lifetime[:2], twelve_month[:2])
    assert lifetime[2] > twelve_month[2]


def test_ecl_limits():
    twelve_month, lifetime = expected_credit_loss([0.0, 1.0], [1000] * 2, [24] * 2, 0.6, 0.0)
    np.testing.assert_allclose(twelve_month, [0, 600])
    np.testing.assert_allclose(lifetime, [0, 600])


@pytest.mark.parametrize("annual_rate", [0.0, 0.15])
def test_loan_term_is_recovered_from_the_payment(annual_rate):
    terms = np.array([1, 6, 12, 24, 60])
    rate = annual_rate / 12
    payment = 1000 / terms if rate == 0 else 1000 * rate / (1 - (1 + rate) ** -terms)
    np.testing.assert_array_equal(loan_terms([1000] * 5, payment, annual_rate), terms)


def test_unusual_payments():
    # 10 a month doesn't cover the 12.50 interest, so that loan gets the longest term
    np.testing.assert_array_equal(
        loan_terms([1000, 1000, 1000, 1000], [2000, 10, 100, np.nan], 0.15), [1, 60, 11, 11])
    with pytest.raises(ValueError, match="monthly payment"):
        loan_terms([1000], [np.nan], 0.15)


def test_ecl_tables_are_consistent():
    rng = np.random.default_rng(3)
    pds, amounts = rng.beta(2, 30, 500), rng.uniform(1000, 9000, 500)
    terms = rng.integers(6, 61, 500)
    by_scenario, by_risk = ecl_tables(pds, amounts, terms, SCENARIOS, 0.65, 0.15)
    by_scenario = by_scenario.set_index("scenario")
    weighted = by_scenario.loc["Probability-weighted"]
    parts = by_scenario.loc[["Upside", "Base", "Downside"]]
    for column in ["average_12m_pd", "ecl_12m", "ecl_lifetime", "coverage_12m"]:
        assert weighted[column] == pytest.approx((parts[column] * parts["weight"]).sum())
        assert parts[column].is_monotonic_increasing
    base = expected_credit_loss(pds, amounts, terms, 0.65, 0.15)
    assert parts.loc["Base", "ecl_lifetime"] == pytest.approx(base[1].sum())
    assert by_risk["loans"].sum() == 500
    assert by_risk["lent"].sum() == pytest.approx(amounts.sum())
    assert by_risk["ecl_lifetime"].sum() == pytest.approx(weighted["ecl_lifetime"])


@pytest.mark.parametrize("weights", [(0.5, 0.6), (-0.5, 1.5)])
def test_scenario_weights_are_checked(weights):
    scenarios = [("A", weights[0], 1.0), ("B", weights[1], 1.2)]
    with pytest.raises(ValueError, match="weights"):
        ecl_tables([0.05], [1000], [12], scenarios, 0.65, 0.15)

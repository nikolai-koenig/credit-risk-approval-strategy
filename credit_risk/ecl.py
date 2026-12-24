"""A first IFRS 9 expected credit loss (ECL) calculation for newly approved loans.

The model's PD is treated as a 12-month PD. Each loan is assumed to repay in equal
monthly instalments, with the same chance of default in every month of its life.
"""

import numpy as np
import pandas as pd

from credit_risk.decision import stress_pd

RISK_BANDS = [0, 0.02, 0.04, 0.06, 0.08, 0.10, np.inf]
RISK_LABELS = ["Under 2%", "2-4%", "4-6%", "6-8%", "8-10%", "10%+"]


def loan_terms(amount, annuity, annual_rate: float, max_term: int = 60) -> np.ndarray:
    """Months needed to repay `amount` with a monthly payment of `annuity`.

    The data has no loan term. Loans with no recorded payment get the median term.
    """
    amount, annuity = np.asarray(amount, dtype=float), np.asarray(annuity, dtype=float)
    known = np.isfinite(annuity) & (annuity > 0)
    if not known.any():
        raise ValueError("At least one loan needs a monthly payment")

    payments = amount[known] / annuity[known]
    rate = annual_rate / 12
    if rate > 0:
        # A payment that doesn't cover the interest never repays the loan
        repays = payments * rate < 1
        months = np.full(len(payments), np.inf)
        months[repays] = -np.log1p(-payments[repays] * rate) / np.log1p(rate)
    else:
        months = payments
    # The small allowance stops rounding error from adding an extra month
    months = np.clip(np.ceil(months - 1e-9), 1, max_term)

    terms = np.full(len(amount), np.ceil(np.median(months)))
    terms[known] = months
    return terms.astype(int)


def expected_credit_loss(pd_12m, amount, term, loss_given_default: float,
                         annual_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Discounted 12-month and lifetime ECL for each loan.

    Loans shorter than a year reach their full 12-month PD by the end of their term.
    """
    pd_12m, amount = np.asarray(pd_12m, dtype=float), np.asarray(amount, dtype=float)
    term = np.asarray(term, dtype=int)
    rate = annual_rate / 12
    monthly_pd = 1 - (1 - pd_12m) ** (1 / np.minimum(term, 12))

    survival = np.ones(len(amount))
    twelve_month, lifetime = np.zeros(len(amount)), np.zeros(len(amount))
    for month in range(term.max()):
        remaining = np.maximum(term - month, 0)
        if rate > 0:
            owed = (1 - (1 + rate) ** -remaining) / (1 - (1 + rate) ** -term)
        else:
            owed = remaining / term
        discount = (1 + rate) ** -(month + 1)
        loss = survival * monthly_pd * loss_given_default * amount * owed * discount
        lifetime += loss
        if month < 12:
            twelve_month += loss
        survival *= 1 - monthly_pd
    return twelve_month, lifetime


def ecl_tables(pd_12m, amount, term, scenarios, loss_given_default: float,
               annual_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ECL by economic scenario, and probability-weighted ECL by risk band.

    `scenarios` is a list of (name, weight, default multiplier).
    """
    pd_12m, amount = np.asarray(pd_12m, dtype=float), np.asarray(amount, dtype=float)
    weights = [weight for _, weight, _ in scenarios]
    if min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("Scenario weights must not be negative and must add up to 1")

    def row(name, weight, average_pd, twelve_month, lifetime):
        return {
            "scenario": name,
            "weight": weight,
            "average_12m_pd": average_pd,
            "ecl_12m": twelve_month.sum(),
            "ecl_lifetime": lifetime.sum(),
            "coverage_12m": twelve_month.sum() / amount.sum(),
            "coverage_lifetime": lifetime.sum() / amount.sum(),
        }

    rows = []
    weighted_pd = 0.0
    weighted_12m, weighted_lifetime = np.zeros(len(amount)), np.zeros(len(amount))
    for name, weight, multiplier in scenarios:
        stressed = stress_pd(pd_12m, multiplier)
        twelve_month, lifetime = expected_credit_loss(
            stressed, amount, term, loss_given_default, annual_rate)
        rows.append(row(name, weight, stressed.mean(), twelve_month, lifetime))
        weighted_pd += weight * stressed.mean()
        weighted_12m += weight * twelve_month
        weighted_lifetime += weight * lifetime
    rows.append(row("Probability-weighted", 1.0, weighted_pd, weighted_12m, weighted_lifetime))

    by_risk = pd.DataFrame({
        "pd_band": pd.cut(pd_12m, RISK_BANDS, right=False, labels=RISK_LABELS),
        "loans": 1,
        "lent": amount,
        "ecl_12m": weighted_12m,
        "ecl_lifetime": weighted_lifetime,
    }).groupby("pd_band", observed=True).sum().reset_index()
    by_risk["pd_band"] = by_risk["pd_band"].astype(str)
    by_risk["coverage_12m"] = by_risk["ecl_12m"] / by_risk["lent"]
    by_risk["coverage_lifetime"] = by_risk["ecl_lifetime"] / by_risk["lent"]
    return pd.DataFrame(rows), by_risk

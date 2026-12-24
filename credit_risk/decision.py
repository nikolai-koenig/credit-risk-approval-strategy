"""Turn probabilities of default (PDs) into approval decisions, and stress them."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    """Illustrative assumptions, not figures from any lender. Change them in run.py."""

    margin: float = 0.08  # lifetime profit on a repaid loan, as a share of the amount lent
    loss_given_default: float = 0.65  # share of the amount lent that is lost on a default

    @property
    def break_even_pd(self) -> float:
        """PD at which expected profit is zero: (1 - p) * margin = p * loss."""
        return self.margin / (self.margin + self.loss_given_default)


def loan_profit(default, amount, econ: Economics) -> np.ndarray:
    """Profit per loan. `default` can be a 0/1 outcome or a probability."""
    default = np.asarray(default, dtype=float)
    return np.asarray(amount) * (
        (1 - default) * econ.margin - default * econ.loss_given_default
    )


def best_threshold(y, pd_hat, amount, econ: Economics) -> float:
    """PD cut-off that maximised realised profit. Call on validation data only."""
    grid = np.linspace(0.005, 0.5, 496)
    profit = loan_profit(y, amount, econ)
    totals = [profit[pd_hat <= t].sum() for t in grid]
    return float(grid[int(np.argmax(totals))])


def policy_result(y, pd_hat, amount, threshold: float, econ: Economics) -> dict:
    y, amount = np.asarray(y), np.asarray(amount)
    approved = pd_hat <= threshold
    lent = amount[approved].sum()
    profit = loan_profit(y, amount, econ)[approved].sum()
    return {
        "threshold": threshold,
        "approval_rate": approved.mean(),
        "default_rate_approved": y[approved].mean() if approved.any() else np.nan,
        "credit_losses": (amount * y * econ.loss_given_default)[approved].sum(),
        "loss_rate": (amount * y * econ.loss_given_default)[approved].sum() / lent
        if lent else np.nan,
        "profit": profit,
        "return_on_lending": profit / lent if lent else np.nan,
    }


def profit_gain_interval(y, pd_a, t_a, pd_b, t_b, amount, econ, n=1000, seed=42):
    """95% bootstrap interval for profit(policy A) - profit(policy B)."""
    profit = loan_profit(y, amount, econ)
    diff = profit * ((pd_a <= t_a).astype(int) - (pd_b <= t_b).astype(int))
    rng = np.random.default_rng(seed)
    totals = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(n)]
    low, high = np.percentile(totals, [2.5, 97.5])
    return float(low), float(high)


def stress_pd(pd_hat, multiplier: float) -> np.ndarray:
    """Raise the average PD by `multiplier`, shifting every customer's log-odds equally.

    This keeps PDs below 1 and preserves the ranking of customers.
    """
    p = np.clip(pd_hat, 1e-6, 1 - 1e-6)
    target = p.mean() * multiplier
    if not 0 < target < 1:
        raise ValueError("Stressed average PD must be between 0 and 1")
    log_odds = np.log(p / (1 - p))
    low, high = -20.0, 20.0
    for _ in range(80):
        shift = (low + high) / 2
        if (1 / (1 + np.exp(-(log_odds + shift)))).mean() < target:
            low = shift
        else:
            high = shift
    return 1 / (1 + np.exp(-(log_odds + shift)))


def sensitivity_table(valid, test, scenarios, base_threshold: float) -> pd.DataFrame:
    """Choose a new threshold for each set of economics, then measure it on test data.

    `valid` and `test` are (outcomes, PDs, amounts). The last column shows the profit
    from keeping `base_threshold` instead.
    """
    rows = []
    for econ in scenarios:
        cutoff = best_threshold(*valid, econ)
        rows.append({
            "margin": econ.margin,
            "loss_given_default": econ.loss_given_default,
            "break_even_pd": econ.break_even_pd,
            **policy_result(*test, cutoff, econ),
            "profit_threshold_unchanged": policy_result(*test, base_threshold, econ)["profit"],
        })
    return pd.DataFrame(rows)


def stress_table(pd_hat, amount, threshold, econ, multipliers,
                 late_share: float = 0.5) -> pd.DataFrame:
    """Expected profit if defaults rise: keep the current cut-off, or tighten it.

    Tightening assumes the lender knows the new default rates before lending. The
    late version assumes `late_share` of lending happens before it reacts.
    """
    amount = np.asarray(amount)
    rows = []
    for m in multipliers:
        stressed = stress_pd(pd_hat, m)
        expected = loan_profit(stressed, amount, econ)
        keep = pd_hat <= threshold
        tighten = keep & (stressed <= econ.break_even_pd)
        unchanged, tightened = expected[keep].sum(), expected[tighten].sum()
        rows.append({
            "default_multiplier": m,
            "average_pd": stressed.mean(),
            "approval_rate_unchanged": keep.mean(),
            "expected_profit_unchanged": unchanged,
            "approval_rate_tightened": tighten.mean(),
            "expected_profit_tightened": tightened,
            "expected_profit_tightened_late":
                late_share * unchanged + (1 - late_share) * tightened,
        })
    return pd.DataFrame(rows)


def fairness_table(groups, y, pd_hat, threshold, min_size=100) -> pd.DataFrame:
    """Compare outcomes across groups that the model never saw."""
    df = pd.DataFrame({
        "group": np.asarray(groups, dtype=object),
        "default": np.asarray(y),
        "pd": pd_hat,
        "approved": pd_hat <= threshold,
    }).dropna(subset=["group"])
    rows = []
    for name, g in df.groupby("group"):
        if len(g) < min_size:
            continue
        rows.append({
            "group": name,
            "applications": len(g),
            "approval_rate": g["approved"].mean(),
            "approval_rate_good_customers": g.loc[g["default"] == 0, "approved"].mean(),
            "actual_default_rate": g["default"].mean(),
            "average_predicted_pd": g["pd"].mean(),
            "default_rate_approved": g.loc[g["approved"], "default"].mean(),
        })
    return pd.DataFrame(rows)

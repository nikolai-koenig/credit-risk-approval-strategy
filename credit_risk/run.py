"""Run the whole analysis: uv run python -m credit_risk.run"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from credit_risk.benchmark import (
    annual_write_off_rate, benchmark_table, downturn_multiplier, load_boe,
)
from credit_risk.data import build_features, feature_columns
from credit_risk.decision import (
    Economics, best_threshold, fairness_table, loan_profit, policy_result,
    profit_gain_interval, sensitivity_table, stress_table,
)
from credit_risk.ecl import ecl_tables, loan_terms
from credit_risk.models import SEED, gradient_boosting, logistic_regression, score_metrics

ECONOMICS = Economics(margin=0.08, loss_given_default=0.65)
# Alternative values, to show how far the decision depends on those assumptions
MARGINS = [0.06, 0.08, 0.10]
LOSSES_GIVEN_DEFAULT = [0.50, 0.65, 0.80]
# Illustrative rises in defaults. The rise seen in UK data is added when this runs.
STRESS_MULTIPLIERS = [1.0, 1.25, 1.5, 2.0]
# Illustrative IFRS 9 assumptions. The downside uses the rise seen in UK data.
ECL_ANNUAL_RATE = 0.15
ECL_UPSIDE_MULTIPLIER = 0.85
ECL_WEIGHTS = {"Upside": 0.2, "Base": 0.5, "Downside": 0.3}


def run(data_dir: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = build_features(data_dir)
    features = feature_columns(df)
    print(f"{len(df):,} applications, {len(features)} features, "
          f"{df['target'].mean():.1%} default rate")

    # 60% to train, 20% to choose the model and threshold, 20% for the final result
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df["target"], random_state=SEED)
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest["target"], random_state=SEED)
    y, amount = test["target"].to_numpy(), test["credit_amount"].to_numpy()

    fitted, test_pd, thresholds, valid_profit = {}, {}, {}, {}
    metrics, policies = [], []
    for name, build in [("Logistic regression", logistic_regression),
                        ("Gradient boosting", gradient_boosting)]:
        print(f"Training {name.lower()}...")
        model = build(features).fit(train[features], train["target"])
        valid_pd = model.predict_proba(valid[features])[:, 1]
        args = (valid["target"].to_numpy(), valid_pd, valid["credit_amount"].to_numpy())
        thresholds[name] = best_threshold(*args, ECONOMICS)
        valid_profit[name] = policy_result(*args, thresholds[name], ECONOMICS)["profit"]
        fitted[name] = model
        test_pd[name] = model.predict_proba(test[features])[:, 1]
        metrics.append({"model": name, **score_metrics(y, test_pd[name])})
        policies.append({"policy": name, **policy_result(
            y, test_pd[name], amount, thresholds[name], ECONOMICS)})
    policies.insert(0, {"policy": "Approve everyone", **policy_result(
        y, np.zeros(len(y)), amount, 1.0, ECONOMICS)})

    chosen = max(valid_profit, key=valid_profit.get)
    pd_hat, threshold = test_pd[chosen], thresholds[chosen]

    low, high = profit_gain_interval(
        y, test_pd["Gradient boosting"], thresholds["Gradient boosting"],
        test_pd["Logistic regression"], thresholds["Logistic regression"], amount, ECONOMICS)
    summary = pd.DataFrame([
        ("Chosen model (by validation profit)", chosen),
        ("Approval threshold (PD)", threshold),
        ("Theoretical break-even PD", ECONOMICS.break_even_pd),
        ("Assumed margin", ECONOMICS.margin),
        ("Assumed loss given default", ECONOMICS.loss_given_default),
        ("Boosting minus logistic profit, 95% interval low", low),
        ("Boosting minus logistic profit, 95% interval high", high),
    ], columns=["item", "value"])

    print("Measuring feature importance...")
    sample = test.sample(min(len(test), 10_000), random_state=SEED)
    importance = permutation_importance(
        fitted[chosen], sample[features], sample["target"],
        scoring="roc_auc", n_repeats=5, random_state=SEED)
    drivers = pd.DataFrame({
        "feature": features, "auc_drop": importance.importances_mean,
    }).sort_values("auc_drop", ascending=False, ignore_index=True)

    uk_rate = annual_write_off_rate(load_boe())
    uk_rise = downturn_multiplier(uk_rate)
    stress = stress_table(
        pd_hat, amount, threshold, ECONOMICS, sorted([*STRESS_MULTIPLIERS, uk_rise]))
    stress.insert(0, "scenario", [
        "UK 2009-10 rise" if m == uk_rise else "Illustrative"
        for m in stress["default_multiplier"]])

    age_band = pd.cut(
        test["audit_age"], [0, 30, 40, 50, 60, 120], right=False,
        labels=["Under 30", "30-39", "40-49", "50-59", "60+"])
    results = {
        "summary": summary,
        "model_metrics": pd.DataFrame(metrics),
        "approval_policies": pd.DataFrame(policies),
        "stress_test": stress,
        "uk_benchmark": benchmark_table(uk_rate),
        "fairness_gender": fairness_table(test["audit_gender"], y, pd_hat, threshold),
        "fairness_age": fairness_table(age_band, y, pd_hat, threshold),
        "risk_drivers": drivers,
    }

    # Choose a new threshold for each assumption, on validation data as before
    valid_pd = fitted[chosen].predict_proba(valid[features])[:, 1]
    valid_args = (valid["target"].to_numpy(), valid_pd, valid["credit_amount"].to_numpy())
    test_args = (y, pd_hat, amount)
    results["margin_sensitivity"] = sensitivity_table(
        valid_args, test_args,
        [Economics(m, ECONOMICS.loss_given_default) for m in MARGINS], threshold)
    results["loss_sensitivity"] = sensitivity_table(
        valid_args, test_args,
        [Economics(ECONOMICS.margin, loss) for loss in LOSSES_GIVEN_DEFAULT], threshold)

    # Expected credit losses on the loans the chosen policy approves
    approved = pd_hat <= threshold
    terms = loan_terms(amount[approved], test["annuity"].to_numpy()[approved], ECL_ANNUAL_RATE)
    multipliers = {"Upside": ECL_UPSIDE_MULTIPLIER, "Base": 1.0, "Downside": uk_rise}
    results["ecl_scenarios"], results["ecl_by_risk"] = ecl_tables(
        pd_hat[approved], amount[approved], terms,
        [(name, weight, multipliers[name]) for name, weight in ECL_WEIGHTS.items()],
        ECONOMICS.loss_given_default, ECL_ANNUAL_RATE)

    with pd.ExcelWriter(output_dir / "results.xlsx") as writer:
        for sheet, table in results.items():
            table.to_excel(writer, sheet_name=sheet, index=False)
    save_charts(output_dir, y, amount, test_pd, thresholds, drivers)
    save_uk_chart(output_dir, uk_rate)

    for name, table in results.items():
        print(f"\n{name}\n{table.head(12).to_string(index=False)}")
    return results


def save_charts(output_dir, y, amount, test_pd, thresholds, drivers):
    colours = {"Logistic regression": "#8a8f98", "Gradient boosting": "#1f5fa8"}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    profit = loan_profit(y, amount, ECONOMICS)
    grid = np.linspace(0.01, 0.4, 100)
    for name, p in test_pd.items():
        ax.plot(grid, [profit[p <= t].sum() / 1e6 for t in grid],
                color=colours[name], label=name)
        ax.axvline(thresholds[name], color=colours[name], ls="--", lw=1)
    ax.set(title="Profit by approval threshold (dashed = chosen on validation data)",
           xlabel="Maximum probability of default approved",
           ylabel="Profit on test loans (millions)")
    ax.legend(frameon=False)
    _save(fig, output_dir / "profit_curve.png")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    limit = 0.0
    for name, p in test_pd.items():
        actual, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, actual, marker="o", color=colours[name], label=name)
        limit = max(limit, actual.max(), predicted.max())
    ax.plot([0, limit], [0, limit], color="black", lw=1, ls=":", label="Perfect")
    ax.set(title="Are the predicted probabilities right?",
           xlabel="Predicted default rate", ylabel="Actual default rate")
    ax.legend(frameon=False)
    _save(fig, output_dir / "calibration.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = drivers.head(10).iloc[::-1]
    ax.barh(top["feature"], top["auc_drop"], color="#1f5fa8")
    ax.set(title="What drives the model's decisions", xlabel="Fall in AUC when shuffled")
    _save(fig, output_dir / "risk_drivers.png")


def save_uk_chart(output_dir, rate):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rate.index, rate * 100, color="#1f5fa8")
    for date, offset in [(rate.idxmax(), (10, 0)), (rate.index[-1], (-20, 12))]:
        ax.plot(date, rate[date] * 100, "o", color="#1f5fa8")
        ax.annotate(f"{rate[date]:.1%} ({date:%b %Y})", (date, rate[date] * 100),
                    xytext=offset, textcoords="offset points")
    ax.set(title="UK write-off rate on unsecured lending to individuals",
           xlabel="Source: Bank of England, author's calculations",
           ylabel="% of lending, previous four quarters", ylim=(0, None))
    _save(fig, output_dir / "uk_write_offs.png")


def _save(fig, path):
    fig.gca().spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    options = parser.parse_args()
    run(options.data, options.output)

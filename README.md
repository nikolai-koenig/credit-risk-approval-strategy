# Credit Risk Modelling & Loan Approval Strategy

**Which loan applications should a lender approve?**

A credit risk model that predicts the probability of default, sets an approval threshold based on profit, and tests that decision against a downturn and UK lending considerations.

## Results

Measured on 61,503 applications that were not used to train the models or choose the threshold.

| Policy | Approved | Default rate of approved loans | Profit vs approving everyone |
|---|---|---|---|
| Approve everyone | 100% | 8.1% | - |
| Logistic regression | 79.7% | 5.0% | +46.8% |
| **Gradient boosting** | **78.3%** | **4.7%** | **+50.0%** |

![Profit by approval threshold](outputs/profit_curve.png)

- **Recommendation:** approve applications with a predicted default probability of up to 11.1%. Credit losses fall by 52% compared with approving everyone, partly because less is lent.
- **Model choice is a close call:** gradient boosting has an AUC of 0.757 against 0.749 for logistic regression, and makes 2.2% more profit (95% interval: 0.8% to 3.7%). The gain is unlikely to be chance, but it is small. A lender could reasonably give that up for a model that is easier to explain.
- **UK-style downturn:** if defaults rose as sharply as UK write-offs did after the financial crisis (1.6 times), keeping the same threshold would cut expected profit by 49%. Tightening it would limit the fall to 38%, but approvals would drop from 78% to 59%. That is a best case, because it assumes the lender knows at once how far defaults have risen. If half the lending happened before it reacted, the fall would be about 43%.
- **Severe downturn:** if default rates doubled, those falls would be 87% and 57% (72% with the late reaction), with approvals at 47%.
- **Fairness concern, age:** 59% of under-30s are approved, against 92% of those aged 60 or over, even though age is not a model input. Among customers who did repay, the gap is still 63% to 93%. Younger customers do default more often, but this would need investigating before real use.
- **Fairness concern, gender:** 82% of women are approved, against 72% of men, even though gender is not a model input. Among customers who did repay, the gap is 84% to 75%. Men do default more often (10.2% against 7.0%), and the model slightly understates their risk (9.5% predicted) and overstates women's (7.3%). This also needs investigating before real use.
- **Reliance on external scores:** the three most important features are scores from external data sources, not the lender's own data.

![Calibration](outputs/calibration.png)

![Risk drivers](outputs/risk_drivers.png)

### UK benchmark

Bank of England data shows how far losses on unsecured lending to individuals can move:

| Year ending | Annual write-off rate |
|---|---|
| March 2009 (first available) | 4.7% |
| June 2010 (peak) | 7.4% |
| 2015-2019 average | 2.1% |
| September 2026 (latest) | 1.6% |

![UK write-off rate](outputs/uk_write_offs.png)

The rise from 4.7% to 7.4% sets the UK downturn scenario. It probably understates the full cycle, because the data starts after the crisis had begun. The peak was 4.6 times the latest rate, so a downturn starting from today's low level could be proportionally much larger.

For context, the approved loans lose 2.9% of the amount lent under this project's assumptions. **That is not directly comparable with the UK rates:** it covers payment difficulties on new loans in another country, while the UK figures are yearly write-offs, after recoveries, across all outstanding lending.

## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) from Kaggle. Accept the competition rules, then place these files in `data/`:

- `application_train.csv`
- `bureau.csv`
- `previous_application.csv`

**The borrowers are not from the UK.** I found no open, current UK dataset with individual loans and defaults, so the UK element is in the analysis, not the customers.

UK figures are in `reference/boe_write_offs.csv`, downloaded from the [Bank of England database](https://www.bankofengland.co.uk/boeapps/database/) on 17 December 2026. The rate is my calculation: credit card and other unsecured write-offs (RPQTFHE, RPQTFHF) over four quarters, each divided by the previous quarter's unsecured balance (RPQB7YU minus RPQB7YW).

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```
uv run python -m credit_risk.run
uv run python -m pytest
```

Tables and charts are saved to `outputs/`.

## Approach

1. **SQL features** ([features.sql](sql/features.sql)): joins applications to credit bureau and previous application history using DuckDB.
2. **Two models:** logistic regression as an explainable baseline, and gradient boosting as a challenger.
3. **Approval threshold:** chosen to maximise profit on validation data, then measured once on unseen test data.
4. **Stress test:** default rates rise by 25%, 50%, 100% and by the increase seen in UK write-offs in 2009-10, comparing an unchanged threshold with a tighter one.
5. **Fairness audit:** compares approval and default rates by gender and age.
6. **Expected credit loss:** a first IFRS 9 calculation on the approved loans, described below.

## IFRS 9 expected credit loss (in progress)

[ecl.py](credit_risk/ecl.py) estimates the provision a lender would hold against the approved loans. On the 48,141 approved test loans, the probability-weighted 12-month provision is **2.6% of the amount lent**.

| Scenario | Weight | Change in defaults | 12-month loss | Lifetime loss |
|---|---|---|---|---|
| Upside | 20% | 0.85 times | 1.9% | 3.1% |
| Base | 50% | None | 2.3% | 3.6% |
| Downside | 30% | 1.6 times, the rise in UK write-offs | 3.6% | 5.7% |
| **Probability-weighted** | | | **2.6%** | **4.1%** |

Losses are shown as a share of the amount lent.

- **Allowing for a downturn matters:** the weighted 12-month provision is 15% higher than the base scenario alone.
- **Moving to lifetime losses is costly:** if every loan moved to Stage 2, the provision would rise by 59%.
- **Riskier loans need far larger provisions:** the 12-month provision ranges from 0.9% on loans with a PD under 2% to 5.9% on those with a PD of 10% or more.

### How it works

- **12-month and lifetime losses:** new loans normally start in Stage 1, which needs a 12-month provision. The lifetime figure shows what would be needed if they all moved to Stage 2.
- **Calculation:** for each month, the chance of defaulting in that month x loss given default x balance owed, discounted at the loan's interest rate.
- **Economic scenarios:** losses are calculated in each scenario, then weighted.

The weights, the upside and the 15% interest rate are illustrative. The data doesn't include everything IFRS 9 needs, so the calculation also assumes that:

- the model's prediction is a 12-month PD, and the monthly chance of default stays the same for the rest of the loan. The approval decision counts only the defaults the model predicts, so lifetime losses here include later defaults that it leaves out.
- loans are repaid in equal monthly instalments, with the term worked out from the payment and capped at 60 months. This is a rough fit for revolving loans.
- loss given default applies to the balance still owed, not the original loan.
- each scenario lasts for the whole life of the loan.

These figures are not directly comparable with the 2.9% loss rate above, which is actual defaults on the full amount lent, without discounting.

**Still to do:** move loans between stages as their risk changes, which needs data that follows loans over time.

## Assumptions

| Assumption | Value | Meaning |
|---|---|---|
| Margin | 8% | Lifetime profit on a repaid loan, as a share of the amount lent |
| Loss given default | 65% | Share of the amount lent that is lost on a default |

These are illustrative, not taken from any lender. Together they imply a break-even default probability of about 11%. They can be changed at the top of `credit_risk/run.py`.

### How much does the margin matter?

| Margin | Break-even default probability | Chosen threshold | Approved | Default rate of approved loans |
|---|---|---|---|---|
| 6% | 8.5% | 8.4% | 69% | 4.0% |
| **8% (used above)** | 11.0% | 11.1% | 78% | 4.7% |
| 10% | 13.3% | 13.6% | 84% | 5.2% |

A higher margin means each repaid loan covers more losses, so it is worth accepting more risk. The chosen thresholds sit close to the theoretical break-even, margin / (margin + loss), which suggests the predicted probabilities are reliable around the cut-off.

This does not show that raising prices is better. It assumes customers would still apply and repay at the same rate, when higher prices could put off safer customers and make repayments harder to afford.

### How much does loss given default matter?

| Loss given default | Break-even default probability | Chosen threshold | Approved | Default rate of approved loans | Profit change | Profit change if threshold stays at 11.1% |
|---|---|---|---|---|---|---|
| 50% | 13.8% | 14.3% | 85% | 5.4% | +16% | +14% |
| **65% (used above)** | 11.0% | 11.1% | 78% | 4.7% | - | - |
| 80% | 9.1% | 9.4% | 73% | 4.3% | -12% | -14% |

If defaults cost more, the lender should approve fewer loans. Adjusting the threshold recovers only a little of the lost profit, so the loss assumption itself matters more than fine-tuning the cut-off.

## UK considerations

- **Equality Act 2010:** gender, age, marital status and number of children are not model inputs. Income type is also excluded because it includes a maternity leave category. Other features can still act as proxies, which is why outcomes are audited.
- **Affordability:** the model includes credit and repayments relative to income, but it doesn't replace an affordability assessment.
- **Explainability:** a more complex model needs to earn its place over logistic regression, as lenders must be able to explain decisions. Both models rely on external scores whose workings are not published in the data, so even logistic regression is only partly explainable. Those scores could also act as proxies for age or gender.

## Limitations

- The target records payment difficulties, which is broader than a loan being written off, so losses may be overstated.
- It only covers approved applicants, so performance on people who would previously have been rejected is unknown (reject inference).
- The data has no application dates, so the split is random rather than testing on a later period.
- Stress scenarios raise every customer's odds of default equally, and assume defaults move in line with write-offs. In practice, write-offs lag behind defaults.
- The Bank's write-off figures only cover lenders that report them, and are not scaled up for the rest.

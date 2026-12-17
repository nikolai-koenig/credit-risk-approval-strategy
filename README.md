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
- **Model choice is a close call:** gradient boosting has an AUC of 0.757 against 0.749 for logistic regression, and makes 2.2% more profit. A lender could reasonably give that up for a model that is easier to explain.
- **UK-style downturn:** if defaults rose as sharply as UK write-offs did after the financial crisis (1.6 times), keeping the same threshold would cut expected profit by 49%. Tightening it would limit the fall to 38%, but approvals would drop from 78% to 59%.
- **Severe downturn:** if default rates doubled, those falls would be 87% and 57%, with approvals at 47%.
- **Fairness concern:** 59% of under-30s are approved, against 92% of those aged 60 or over, even though age is not a model input. Among customers who did repay, the gap is still 63% to 93%. Younger customers do default more often, but this would need investigating before real use.

![Calibration](outputs/calibration.png)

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

## UK considerations

- **Equality Act 2010:** gender, age, marital status and number of children are not model inputs. Income type is also excluded because it includes a maternity leave category. Other features can still act as proxies, which is why outcomes are audited.
- **Affordability:** the model includes credit and repayments relative to income, but it doesn't replace an affordability assessment.
- **Explainability:** a more complex model needs to earn its place over logistic regression, as lenders must be able to explain decisions.

## Limitations

- The target records payment difficulties, which is broader than a loan being written off, so losses may be overstated.
- It only covers approved applicants, so performance on people who would previously have been rejected is unknown (reject inference).
- The data has no application dates, so the split is random rather than testing on a later period.
- Stress scenarios raise every customer's odds of default equally, and assume defaults move in line with write-offs. In practice, write-offs lag behind defaults.
- The Bank's write-off figures only cover lenders that report them, and are not scaled up for the rest.

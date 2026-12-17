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
- **Downturn:** if default rates doubled, keeping the same threshold would cut expected profit by 87%. Tightening it would limit the fall to 57%, but approvals would drop from 78% to 47%.
- **Fairness concern:** 59% of under-30s are approved, against 92% of those aged 60 or over, even though age is not a model input. Among customers who did repay, the gap is still 63% to 93%. Younger customers do default more often, but this would need investigating before real use.

![Calibration](outputs/calibration.png)
## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) from Kaggle. Accept the competition rules, then place these files in `data/`:

- `application_train.csv`
- `bureau.csv`
- `previous_application.csv`

**The borrowers are not from the UK.** I found no open, current UK dataset with individual loans and defaults, so the UK element is in the analysis, not the customers.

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
4. **Stress test:** default rates rise by 25%, 50% and 100%, comparing an unchanged threshold with a tighter one.
5. **Fairness audit:** compares approval and default rates by gender and age.

## Assumptions

| Assumption | Value | Meaning |
|---|---|---|
| Margin | 8% | Lifetime profit on a repaid loan, as a share of the amount lent |
| Loss given default | 65% | Share of the amount lent that is lost on a default |

These are illustrative, not taken from any lender. Together they imply a break-even default probability of about 11%. They can be changed at the top of `credit_risk/run.py`.

## UK considerations

- **Equality Act 2010:** gender, age, marital status and number of children are not model inputs. Income type is also excluded because it includes a maternity leave category. Other features can still act as proxies, which is why outcomes are audited.
- **Affordability:** the model includes credit and repayments relative to income, but it doesn't replace an affordability assessment.
- **Explainability:** a more complex model needs to earn its place over logistic regression, as lenders must be able to explain decisions.

## Limitations

- The target records payment difficulties, which is broader than a loan being written off, so losses may be overstated.
- It only covers approved applicants, so performance on people who would previously have been rejected is unknown (reject inference).
- The data has no application dates, so the split is random rather than testing on a later period.
- Stress scenarios are illustrative and raise every customer's odds of default equally.

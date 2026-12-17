"""Made-up data with the same column names as Home Credit.

For testing the code only. Never report results from it.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic(folder: Path, n: int = 6000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    ids = np.arange(100_001, 100_001 + n)
    score = rng.uniform(0, 1, n)
    income = rng.lognormal(12, 0.4, n)
    credit = income * rng.uniform(0.5, 6, n)
    log_odds = -1.4 - 3.5 * score + 0.2 * credit / income
    target = rng.uniform(size=n) < 1 / (1 + np.exp(-log_odds))

    pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": target.astype(int),
        "AMT_CREDIT": credit,
        "AMT_INCOME_TOTAL": income,
        "AMT_ANNUITY": credit / 20,
        "AMT_GOODS_PRICE": credit * 0.9,
        "DAYS_EMPLOYED": np.where(rng.uniform(size=n) < 0.18, 365243,
                                  -rng.integers(30, 9000, n)),
        "DAYS_BIRTH": -rng.integers(21 * 365, 69 * 365, n),
        "EXT_SOURCE_1": np.where(rng.uniform(size=n) < 0.5, np.nan, rng.uniform(size=n)),
        "EXT_SOURCE_2": score,
        "EXT_SOURCE_3": np.where(rng.uniform(size=n) < 0.2, np.nan, rng.uniform(size=n)),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary", "Higher education"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents"], n),
        "OCCUPATION_TYPE": rng.choice(np.array(["Laborers", "Managers", None], object), n),
        "CODE_GENDER": rng.choice(["F", "M"], n),
    }).to_csv(folder / "application_train.csv", index=False)

    m = n * 3
    limit = rng.lognormal(11, 1, m)
    pd.DataFrame({
        "SK_ID_CURR": rng.choice(ids[: n * 4 // 5], m),
        "SK_ID_BUREAU": np.arange(m),
        "CREDIT_ACTIVE": rng.choice(["Active", "Closed"], m),
        "DAYS_CREDIT": -rng.integers(1, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(rng.uniform(size=m) < 0.02, 30, 0),
        "AMT_CREDIT_SUM": limit,
        "AMT_CREDIT_SUM_DEBT": limit * rng.uniform(0, 1, m),
    }).to_csv(folder / "bureau.csv", index=False)

    pd.DataFrame({
        "SK_ID_PREV": np.arange(m),
        "SK_ID_CURR": rng.choice(ids[n // 10:], m),
        "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Refused", "Canceled"], m),
        "DAYS_DECISION": -rng.integers(1, 2900, m),
    }).to_csv(folder / "previous_application.csv", index=False)

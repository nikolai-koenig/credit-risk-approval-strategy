-- One row per loan application, using only information known when the customer applied.
-- The views application_train, bureau and previous_application are created in credit_risk/data.py.

WITH bureau_history AS (
    -- Loans held with other lenders, as reported by the credit bureau
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                AS bureau_loans,
        COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Active')        AS bureau_active_loans,
        COUNT(*) FILTER (WHERE DAYS_CREDIT >= -365)             AS bureau_loans_last_year,
        MAX(CREDIT_DAY_OVERDUE)                                 AS bureau_max_days_overdue,
        SUM(AMT_CREDIT_SUM_DEBT)                                AS bureau_total_debt,
        SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0) AS bureau_debt_ratio
    FROM bureau
    GROUP BY SK_ID_CURR
),

previous_ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR
            ORDER BY DAYS_DECISION DESC, SK_ID_PREV DESC
        ) AS recency_rank
    FROM previous_application
),

previous_history AS (
    -- Earlier applications to this lender
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                        AS previous_applications,
        AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS previous_refusal_rate,
        MAX(CASE WHEN recency_rank = 1 AND NAME_CONTRACT_STATUS = 'Refused'
                 THEN 1 ELSE 0 END)                                     AS last_application_refused,
        MAX(DAYS_DECISION)                                              AS days_since_last_decision
    FROM previous_ranked
    GROUP BY SK_ID_CURR
)

SELECT
    a.SK_ID_CURR                                        AS application_id,
    a.TARGET                                            AS target,

    -- Affordability
    a.AMT_CREDIT                                        AS credit_amount,
    a.AMT_INCOME_TOTAL                                  AS income,
    a.AMT_ANNUITY                                       AS annuity,
    a.AMT_CREDIT  / NULLIF(a.AMT_INCOME_TOTAL, 0)       AS credit_to_income,
    a.AMT_ANNUITY / NULLIF(a.AMT_INCOME_TOTAL, 0)       AS annuity_to_income,
    a.AMT_CREDIT  / NULLIF(a.AMT_GOODS_PRICE, 0)        AS credit_to_goods,

    -- Stability. 365243 is the dataset's code for "not employed", not a real duration.
    -NULLIF(a.DAYS_EMPLOYED, 365243) / 365.25           AS years_employed,
    CASE WHEN a.DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS not_employed,

    -- External credit scores
    a.EXT_SOURCE_1                                      AS external_score_1,
    a.EXT_SOURCE_2                                      AS external_score_2,
    a.EXT_SOURCE_3                                      AS external_score_3,

    -- Loan and customer categories
    a.NAME_CONTRACT_TYPE                                AS contract_type,
    a.NAME_EDUCATION_TYPE                               AS education,
    a.NAME_HOUSING_TYPE                                 AS housing,
    a.OCCUPATION_TYPE                                   AS occupation,

    -- Credit history. No history is a genuine zero for counts, but unknown for ratios.
    COALESCE(b.bureau_loans, 0)                         AS bureau_loans,
    COALESCE(b.bureau_active_loans, 0)                  AS bureau_active_loans,
    COALESCE(b.bureau_loans_last_year, 0)               AS bureau_loans_last_year,
    b.bureau_max_days_overdue,
    b.bureau_total_debt,
    b.bureau_debt_ratio,
    COALESCE(p.previous_applications, 0)                AS previous_applications,
    p.previous_refusal_rate,
    p.last_application_refused,
    p.days_since_last_decision,

    -- Fairness audit only: never passed to the models
    a.CODE_GENDER                                       AS audit_gender,
    -a.DAYS_BIRTH / 365.25                              AS audit_age

FROM application_train a
LEFT JOIN bureau_history   b USING (SK_ID_CURR)
LEFT JOIN previous_history p USING (SK_ID_CURR)
ORDER BY a.SK_ID_CURR

"""Load the Home Credit CSV files and build the feature table in SQL."""

from pathlib import Path

import duckdb
import pandas as pd

TABLES = ["application_train", "bureau", "previous_application"]
SQL_FILE = Path(__file__).parent.parent / "sql" / "features.sql"

CATEGORICAL = ["contract_type", "education", "housing", "occupation"]
NOT_FEATURES = ["application_id", "target", "audit_gender", "audit_age"]


def build_features(data_dir: Path) -> pd.DataFrame:
    missing = [f"{t}.csv" for t in TABLES if not (data_dir / f"{t}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing from {data_dir}: {', '.join(missing)}")

    with duckdb.connect() as con:
        for table in TABLES:
            path = (data_dir / f"{table}.csv").as_posix().replace("'", "''")
            con.execute(
                f"CREATE VIEW {table} AS "
                f"SELECT * FROM read_csv('{path}', header=true, sample_size=-1)"
            )
        df = con.execute(SQL_FILE.read_text(encoding="utf-8")).df()

    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), "Missing")
    numeric = [c for c in feature_columns(df) if c not in CATEGORICAL]
    df[numeric] = df[numeric].astype(float)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NOT_FEATURES]

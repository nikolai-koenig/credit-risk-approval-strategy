"""UK unsecured lending write-off rates, from Bank of England data."""

from pathlib import Path

import pandas as pd

BOE_FILE = Path(__file__).parent.parent / "reference" / "boe_write_offs.csv"

WRITE_OFFS_CARDS = "RPQTFHE"  # quarterly write-offs of credit card lending, £m
WRITE_OFFS_OTHER = "RPQTFHF"  # quarterly write-offs of other unsecured lending, £m
BALANCE_TOTAL = "RPQB7YU"  # all sterling lending to individuals, £m
BALANCE_SECURED = "RPQB7YW"  # of which secured on homes, £m


def load_boe(path: Path = BOE_FILE) -> pd.DataFrame:
    """Read a Bank of England export, skipping the series descriptions at the top."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("DATE,"))
    df = pd.read_csv(path, skiprows=header, encoding="utf-8-sig", skip_blank_lines=False)
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d %b %Y")
    return df.set_index("DATE").sort_index()


def annual_write_off_rate(boe: pd.DataFrame) -> pd.Series:
    """Write-offs over four quarters as a share of unsecured lending.

    Each quarter is divided by the previous quarter's closing balance, the
    comparison the Bank describes, and the last four quarters are then added up.
    """
    write_offs = boe[WRITE_OFFS_CARDS] + boe[WRITE_OFFS_OTHER]
    balance = boe[BALANCE_TOTAL] - boe[BALANCE_SECURED]
    return (write_offs / balance.shift()).rolling(4).sum().dropna()


def downturn_multiplier(rate: pd.Series) -> float:
    """How far the write-off rate rose from the start of the data to its peak."""
    return float(rate.max() / rate.iloc[0])


def benchmark_table(rate: pd.Series) -> pd.DataFrame:
    def label(date):
        return f"{date:%b %Y}"

    return pd.DataFrame([
        ("First available", label(rate.index[0]), rate.iloc[0]),
        ("Peak", label(rate.idxmax()), rate.max()),
        ("Average 2015-2019", "2015-2019", rate.loc["2015":"2019"].mean()),
        ("Latest", label(rate.index[-1]), rate.iloc[-1]),
    ], columns=["point", "year_ending", "annual_write_off_rate"])

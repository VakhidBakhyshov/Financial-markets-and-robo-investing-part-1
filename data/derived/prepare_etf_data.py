"""Build the seminar's adjusted-close panel from the two supplied price files.

The local SPY adjusted close supplies both the SPY series and the exchange-session
calendar. The research panel supplies VEA, AGG, BIL, SHY, BND, and QQQ. Reindex its
columns to the SPY calendar without filling missing marks. The research series
for SPY is omitted because it disagrees materially with the local file on
2022-09-30 and 2022-10-11. See the repository README for the adjustment policy
of the research series.

Run this from any directory in a checkout containing both source files.
The lesson scripts run directly from the prepared CSV included with the seminar.
"""

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
SEMINAR = HERE.parents[1]
RESEARCH_FILE = SEMINAR.parent / "datasets" / "csv" / "NewClosePrice.csv"
SEMINAR_FILE = SEMINAR / "data" / "us_equity_ohlcv_2016_2025.csv.gz"
RESEARCH_TICKERS = ["VEA", "AGG", "BIL", "SHY", "BND", "QQQ"]


def check_marks(frame: pd.DataFrame) -> None:
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("Expected one row per date with no missing dates.")
    if frame.isin([float("inf"), -float("inf")]).any().any() or frame.le(0).any().any():
        raise ValueError("Observed adjusted close prices must be finite and positive.")


def main() -> None:
    local = pd.read_csv(
        SEMINAR_FILE, usecols=["Date", "Ticker", "Adj Close"], parse_dates=["Date"]
    )
    spy = (
        local.loc[local["Ticker"].eq("SPY"), ["Date", "Adj Close"]]
        .rename(columns={"Adj Close": "SPY"})
        .set_index("Date")
        .sort_index()
    )
    research = (
        pd.read_csv(
            RESEARCH_FILE, usecols=["Date", *RESEARCH_TICKERS], parse_dates=["Date"]
        )
        .set_index("Date")
        .sort_index()
    )
    check_marks(spy)
    check_marks(research)
    if spy.empty or spy["SPY"].isna().any():
        raise ValueError("The SPY reference calendar must have an adjusted close on every row.")

    closes = spy.join(research[RESEARCH_TICKERS], how="left")
    coverage = pd.DataFrame(
        {
            "First observed close": [closes[t].first_valid_index() for t in closes],
            "Last observed close": [closes[t].last_valid_index() for t in closes],
            "Observed closes": closes.count().to_numpy(),
            "Missing SPY calendar rows": closes.isna().sum().to_numpy(),
        },
        index=pd.Index(closes.columns, name="Ticker"),
    )
    closes.to_csv(HERE / "etf_adjusted_close.csv", date_format="%Y-%m-%d")
    coverage.to_csv(HERE / "price_coverage.csv", date_format="%Y-%m-%d")
    print(coverage.to_string())
    print(f"\nSPY calendar contains {len(spy):,} observed exchange sessions.")
    print(f"Research rows off the SPY calendar: {len(research.index.difference(spy.index))}.")
    print(f"SPY calendar rows absent from research: {len(spy.index.difference(research.index))}.")


if __name__ == "__main__":
    main()

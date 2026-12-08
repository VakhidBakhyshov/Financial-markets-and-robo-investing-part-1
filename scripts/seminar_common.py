"""Shared ETF data, portfolio measurements, and figure settings for the seminar.

The running-peak drawdown follows the research project's build_drawdown.py.
The seminar wealth index includes its opening mark in the running peak.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
PRICE_FILE = ROOT / "data" / "derived" / "etf_adjusted_close.csv"
OUTPUTS = ROOT / "outputs"
SESSIONS = 252
NAVY = "#183759"
TEAL = "#137C78"
ORANGE = "#AD570E"
PLUM = "#77445F"
SLATE = "#657589"
GRID = "#DFE5EB"
COLORS = [NAVY, TEAL, ORANGE, PLUM]


def load_prices():
    """Read adjusted USD closes on the SPY observation calendar."""
    return pd.read_csv(PRICE_FILE, index_col="Date", parse_dates=["Date"])


def matched_prices(prices, tickers, start=None, end=None):
    """Keep dates with an observed close for every selected ETF."""
    return prices.loc[start:end, list(tickers)].dropna()


def observed_returns(closes, calendar):
    """Return close-to-close simple returns and the session count per interval."""
    session = pd.Series(calendar.get_indexer(closes.index), index=closes.index)
    if len(closes) < 2 or not session.is_monotonic_increasing or session.lt(0).any():
        raise ValueError("Need two or more ordered close dates on the SPY calendar.")
    return closes.pct_change().iloc[1:], session.diff().iloc[1:].astype(int)


def monthly_returns(closes):
    """Measure successive changes between final observed closes within each month."""
    month_ends = closes.groupby(closes.index.to_period("M")).tail(1)
    months = month_ends.index.to_period("M").asi8
    if len(months) < 2 or not np.all(np.diff(months) == 1):
        raise ValueError("Need at least two consecutive months of prices.")
    return month_ends.pct_change().iloc[1:]


def wealth_index(returns, opening_date):
    """Compound from one unit of opening wealth, including the initial mark."""
    opening = pd.DataFrame(1.0, index=[opening_date], columns=returns.columns)
    return pd.concat([opening, (1 + returns).cumprod()]).rename_axis("Date")


def performance(returns, opening_date, gaps):
    """Summarize all holding intervals and estimate volatility on one-session returns."""
    wealth = wealth_index(returns, opening_date)
    years = (wealth.index[-1] - wealth.index[0]).days / 365.25
    one_session = returns.loc[gaps.eq(1)]
    return pd.DataFrame(
        {
            "Cumulative return (%)": 100 * (wealth.iloc[-1] - 1),
            "CAGR (%)": 100 * (wealth.iloc[-1].pow(1 / years) - 1),
            "Annual vol (%)": 100 * np.sqrt(SESSIONS) * one_session.std(ddof=1),
            "Max drawdown (%)": 100 * (wealth / wealth.cummax() - 1).min(),
        }
    ).rename_axis("Portfolio")


def sample_window(closes, gaps=None):
    sample = {"Opening close": closes.index[0].date().isoformat(),
              "Last close": closes.index[-1].date().isoformat()}
    if gaps is not None:
        sample.update(
            {"Intervals": len(gaps), "One-session intervals": int(gaps.eq(1).sum())}
        )
    return sample


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#95A2AE",
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
        }
    )


def format_percent(axis, maximum=1):
    axis.set_major_formatter(PercentFormatter(xmax=maximum, decimals=0))


def plot_wealth(wealth, title):
    fig, ax = plt.subplots(figsize=(7.5, 3.25), layout="constrained")
    for color, (label, values) in zip(COLORS, wealth.items(), strict=False):
        ax.plot(wealth.index, 100 * values, color=color, label=label)
    ax.set(title=title, ylabel="Value of $100 at inception", xlabel="Year")
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    return fig


def write_outputs(topic, tables, figures):
    """Persist the exact tables and figures used in the handout and notebook."""
    root = OUTPUTS / topic
    table_dir, figure_dir = root / "tables", root / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(table_dir / f"{name}.csv", float_format="%.12g")
    for name, fig in figures.items():
        fig.savefig(figure_dir / f"{name}.png", dpi=180, facecolor="white")
        plt.close(fig)
    return root

"""Replicate the preservation-layer case and test the allocation on ETF prices."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    COLORS, SESSIONS, load_prices, matched_prices, observed_returns, performance,
    plot_wealth, sample_window, set_plot_style, wealth_index, write_outputs,
)


TOPIC = "capital_preservation_layer"
SLEEVE = np.array([0.40, 0.30, 0.30])
PRESERVATION_WEIGHT = 0.40
CAPITAL = 100_000


def covariance_from_correlation(volatility, correlation):
    return np.outer(volatility, volatility) * correlation


def portfolio_moments(weights, mean, covariance):
    """Return the weighted mean and square root of portfolio variance."""
    return weights @ mean, np.sqrt(weights @ covariance @ weights)


def worked_example():
    instruments = pd.Index(["Treasury bills", "SHY", "BND"], name="Instrument")
    mean = np.array([0.03, 0.035, 0.045])
    vols = np.array([0.005, 0.02, 0.05])
    correlation = np.array([[1.0, 0.20, 0.10], [0.20, 1.0, 0.60], [0.10, 0.60, 1.0]])
    cov = covariance_from_correlation(vols, correlation)
    expected, volatility = portfolio_moments(SLEEVE, mean, cov)
    sleeve_capital = CAPITAL * PRESERVATION_WEIGHT
    perfect_vol = SLEEVE @ vols

    variance_terms = [
        (f"{instruments[i]} variance", SLEEVE[i]**2 * cov[i, i]) for i in range(3)
    ]
    variance_terms.extend(
        (f"{instruments[i]}–{instruments[j]} covariance", 2 * SLEEVE[i] * SLEEVE[j] * cov[i, j])
        for i, j in [(0, 1), (0, 2), (1, 2)]
    )
    stress = np.array([0.03, -0.01, -0.05])
    layer_stress = SLEEVE @ stress
    equity_stress = -0.25
    combined_stress = PRESERVATION_WEIGHT * layer_stress + (1 - PRESERVATION_WEIGHT) * equity_stress
    stress_returns = np.array([layer_stress, combined_stress, equity_stress])
    starts = np.array([sleeve_capital, CAPITAL, CAPITAL])

    return {
        "worked_instruments": pd.DataFrame(
            {"Sleeve weight (%)": 100 * SLEEVE, "Starting value (USD)": sleeve_capital * SLEEVE,
             "Assumed return (%)": 100 * mean, "Assumed vol (%)": 100 * vols,
             "Expected gain (USD)": sleeve_capital * SLEEVE * mean}, index=instruments,
        ),
        "worked_covariance_pp2": pd.DataFrame(10_000 * cov, index=instruments, columns=instruments),
        "worked_variance_terms": pd.DataFrame(variance_terms, columns=["Term", "Variance"]).set_index("Term") * 10_000,
        "worked_sleeve": pd.DataFrame(
            {"Expected return (%)": [100 * expected], "Annual vol (%)": [100 * volatility],
             "Perfect-correlation vol (%)": [100 * perfect_vol],
             "Relative vol reduction (%)": [100 * (1 - volatility / perfect_vol)],
             "Expected value (USD)": [sleeve_capital * (1 + expected)]},
            index=pd.Index(["Preservation sleeve"], name="Portfolio"),
        ),
        "worked_stress": pd.DataFrame(
            {"Start (USD)": starts, "Scenario return (%)": 100 * stress_returns,
             "Gain or loss (USD)": starts * stress_returns, "End (USD)": starts * (1 + stress_returns)},
            index=pd.Index(["Preservation sleeve", "60% equity / 40% preservation", "100% equity"], name="Portfolio"),
        ),
    }


def analyze_etfs(prices):
    tickers = ["BIL", "SHY", "BND", "SPY"]
    closes = matched_prices(prices, tickers)
    returns, gaps = observed_returns(closes, prices.index)
    one_session = returns.loc[gaps.eq(1)]
    covariance = SESSIONS * one_session.cov()
    weights = pd.DataFrame(
        [np.r_[SLEEVE, 0.0], np.r_[PRESERVATION_WEIGHT * SLEEVE, 1 - PRESERVATION_WEIGHT],
         [0.0, 0.0, 0.0, 1.0]],
        index=["Preservation sleeve", "60% SPY / 40% preservation", "100% SPY"],
        columns=tickers,
    )
    portfolio_returns = returns @ weights.T
    calendar = 100 * ((1 + portfolio_returns).groupby(portfolio_returns.index.year).prod() - 1)
    calendar = calendar.loc[calendar.index > closes.index[0].year].rename_axis("Year")
    return {
        "sample": pd.DataFrame([sample_window(closes, gaps)], index=["Matched ETF closes"]),
        "etf_allocations": 100 * weights.rename_axis("Portfolio"),
        "etf_correlation": one_session.corr().rename_axis("ETF"),
        "etf_covariance_pp2": 10_000 * covariance.rename_axis("ETF"),
        "etf_performance": performance(portfolio_returns, closes.index[0], gaps),
        "calendar_year_returns_pct": calendar,
        "etf_wealth": wealth_index(portfolio_returns, closes.index[0]),
    }


def make_figures(worked, etf):
    stress = worked["worked_stress"]
    fig, ax = plt.subplots(figsize=(7.5, 2.3), layout="constrained")
    y = np.arange(len(stress))
    ax.barh(y, stress["Scenario return (%)"], color=COLORS[:3])
    ax.set(title="Lecture stress scenario", yticks=y, yticklabels=stress.index,
           xlabel="One-year scenario return (%)", xlim=(-32, 3))
    for i, value in enumerate(stress["Scenario return (%)"]):
        ax.text(value - 0.45, i, f"{value:.2f}%", ha="right", va="center", color=COLORS[i])
    ax.invert_yaxis()
    ax.grid(axis="x")
    return {
        "worked_stress": fig,
        "etf_wealth": plot_wealth(etf["etf_wealth"], "Preservation sleeve and equity growth"),
    }


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(example, etf))
    print(etf["etf_performance"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

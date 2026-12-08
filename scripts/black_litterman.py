"""Reproduce the Black–Litterman case, then compare fixed ETF allocations.

Adapt the posterior update and quadratic optimization in the existing
Portfolio_Optimization_Seminar notebook to the lecture's one-view ETF case.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from seminar_common import (
    COLORS, SESSIONS, format_percent, load_prices, matched_prices, observed_returns,
    performance, plot_wealth, sample_window, set_plot_style, wealth_index,
    write_outputs,
)


TOPIC = "black_litterman"
REFERENCE = np.array([0.50, 0.30, 0.20])
PICK = np.array([-1.0, 1.0, 0.0])
DELTA = 3.0
TAU = 0.05
RISK_FREE = 0.02
VIEW = 0.01
CONFIDENCE = 0.50
CALIBRATION_END = "2019-12-31"
CAPITAL = 100_000


def posterior_mean(covariance, reference, pick, view, confidence, delta=DELTA, tau=TAU):
    """Update annual excess returns using one relative view and its confidence."""
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must lie in [0, 1].")
    prior = delta * covariance @ reference
    if confidence == 0:
        return prior, prior.copy(), float("inf")
    direction = tau * covariance @ pick
    prior_view_variance = pick @ direction
    omega = (1 - confidence) / confidence * prior_view_variance
    adjustment = direction * (view - pick @ prior) / (prior_view_variance + omega)
    return prior, prior + adjustment, omega


def budget_only(excess_return, covariance, delta=DELTA):
    """Solve quadratic utility with the full-investment constraint."""
    risk_adjusted = np.linalg.solve(covariance, excess_return)
    budget_loading = np.linalg.solve(covariance, np.ones(len(excess_return)))
    multiplier = (risk_adjusted.sum() - delta) / budget_loading.sum()
    return (risk_adjusted - multiplier * budget_loading) / delta


def long_only(excess_return, covariance, delta=DELTA):
    budget_solution = budget_only(excess_return, covariance, delta)
    if (budget_solution >= 0).all():
        return budget_solution

    def objective(weights):
        return 0.5 * delta * weights @ covariance @ weights - weights @ excess_return

    def gradient(weights):
        return delta * covariance @ weights - excess_return

    n = len(excess_return)
    result = minimize(
        objective,
        np.full(n, 1 / n),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        options={"ftol": 1e-12},
    )
    if not result.success or not np.isclose(result.x.sum(), 1, atol=1e-9, rtol=0) or result.x.min() < -1e-9:
        raise RuntimeError(f"Long-only optimization failed: {result.message}")
    return result.x


def compare_allocations(covariance, direct_excess, assets):
    prior, posterior, omega = posterior_mean(covariance, REFERENCE, PICK, VIEW, CONFIDENCE)
    weights = pd.DataFrame(
        [REFERENCE, long_only(direct_excess, covariance), long_only(posterior, covariance)],
        index=pd.Index(["Reference", "Long-only MVO", "Black–Litterman"], name="Portfolio"),
        columns=assets,
    )
    model_moments = pd.DataFrame(
        {"Expected total return (%)": 100 * (RISK_FREE + weights @ posterior),
         "Annual vol (%)": 100 * np.sqrt(np.einsum("ij,jk,ik->i", weights, covariance, weights))},
        index=weights.index,
    )
    model_returns = pd.DataFrame(
        {"Prior excess (%)": 100 * prior, "Direct total (%)": 100 * (direct_excess + RISK_FREE),
         "Posterior excess (%)": 100 * posterior, "Posterior total (%)": 100 * (posterior + RISK_FREE)},
        index=pd.Index(assets, name="Exposure"),
    )
    view_info = pd.DataFrame(
        {"Prior spread (pp)": [100 * (PICK @ prior)],
         "View spread (pp)": [100 * VIEW], "Posterior spread (pp)": [100 * (PICK @ posterior)],
         "Confidence (%)": [100 * CONFIDENCE], "View error variance": [omega]},
        index=pd.Index(["International minus US equities"], name="View"),
    )
    return weights, model_returns, model_moments, view_info


def confidence_table(covariance, assets):
    rows = []
    for confidence in [0.0, 0.20, 0.50, 0.80, 1.0]:
        _, posterior, _ = posterior_mean(covariance, REFERENCE, PICK, VIEW, confidence)
        weights = long_only(posterior, covariance)
        rows.append([100 * confidence, 100 * (PICK @ posterior), *(100 * weights)])
    return pd.DataFrame(
        rows, columns=["Confidence (%)", "Posterior spread (pp)", *assets]
    ).set_index("Confidence (%)")


def worked_example():
    assets = ["US equities", "International equities", "Bonds"]
    vols = np.array([0.20, 0.15, 0.10])
    rho = np.array([[1.0, 0.40, 0.10], [0.40, 1.0, 0.20], [0.10, 0.20, 1.0]])
    covariance = np.outer(vols, vols) * rho
    direct = np.array([0.09, 0.10, 0.04]) - RISK_FREE
    weights, means, moments, view_info = compare_allocations(covariance, direct, assets)
    direct_shifted = direct + [0.0, 0.01, 0.0]
    _, posterior_shifted, _ = posterior_mean(covariance, REFERENCE, PICK, VIEW + 0.01, CONFIDENCE)
    before = weights.loc[["Long-only MVO", "Black–Litterman"], assets[1]]
    after = np.array([long_only(direct_shifted, covariance)[1], long_only(posterior_shifted, covariance)[1]])
    changes = pd.DataFrame(
        {"Before (%)": 100 * before, "After (%)": 100 * after, "Change (pp)": 100 * (after - before)},
    )
    target = weights.loc["Black–Litterman"].to_numpy()
    signed_trades = CAPITAL * (target - REFERENCE)
    gross = np.abs(signed_trades).sum()
    comparison = pd.concat(
        [pd.DataFrame([budget_only(direct, covariance)], index=["Budget-only MVO"], columns=assets), weights],
    ).rename_axis("Portfolio")
    return {
        "worked_covariance": pd.DataFrame(covariance, index=pd.Index(assets, name="Exposure"), columns=assets),
        "worked_returns": means,
        "worked_weights_pct": 100 * comparison,
        "worked_model_moments": moments,
        "worked_view": view_info,
        "worked_confidence_weights_pct": confidence_table(covariance, assets),
        "worked_forecast_sensitivity": changes,
        "worked_trades": pd.DataFrame(
            {"Current value (USD)": CAPITAL * REFERENCE, "Target value (USD)": CAPITAL * target,
             "Signed trade (USD)": signed_trades}, index=pd.Index(assets, name="Exposure"),
        ),
        "worked_trade_cost": pd.DataFrame(
            {"One-way turnover (%)": [100 * gross / (2 * CAPITAL)],
             "Gross trades (USD)": [gross], "Fee at 10 bp (USD)": [0.001 * gross]},
            index=pd.Index(["Before-fee target"], name="Case"),
        ),
    }


def analyze_etfs(prices):
    tickers = ["SPY", "VEA", "AGG"]
    training = matched_prices(prices, tickers, end=CALIBRATION_END)
    returns, gaps = observed_returns(training, prices.index)
    one_session = returns.loc[gaps.eq(1)]
    covariance = (SESSIONS * one_session.cov()).to_numpy()
    direct = (SESSIONS * one_session.mean()).to_numpy() - RISK_FREE
    weights, means, moments, view_info = compare_allocations(covariance, direct, tickers)

    # The first shared close strictly after the decision is the execution mark.
    # For the holdout, use only returns earned after that close.
    closes = matched_prices(prices, tickers)
    holdout = closes.loc[closes.index > pd.Timestamp(CALIBRATION_END)]
    holdout_returns, holdout_gaps = observed_returns(holdout, prices.index)
    portfolio_returns = holdout_returns @ weights.T
    samples = pd.DataFrame(
        [sample_window(training, gaps), sample_window(holdout, holdout_gaps)],
        index=pd.Index(["Calibration", "Holdout"], name="Period"),
    )
    return {
        "sample": samples,
        "etf_calibration_covariance": pd.DataFrame(covariance, index=pd.Index(tickers, name="ETF"), columns=tickers),
        "etf_model_returns": means,
        "etf_view": view_info,
        "etf_weights_pct": 100 * weights,
        "etf_model_moments": moments,
        "etf_confidence_weights_pct": confidence_table(covariance, tickers),
        "holdout_performance": performance(portfolio_returns, holdout.index[0], holdout_gaps),
        "holdout_wealth": wealth_index(portfolio_returns, holdout.index[0]),
    }


def make_figures(etf):
    weights = etf["etf_weights_pct"] / 100
    fig, ax = plt.subplots(figsize=(7.5, 2.7), layout="constrained")
    x = np.arange(len(weights.columns))
    for i, ((label, row), color) in enumerate(zip(weights.iterrows(), COLORS, strict=False)):
        ax.bar(x + (i - 1) * 0.24, row, width=0.22, color=color, label=label)
    ax.set(title="ETF weights set at the December 2019 decision",
           ylabel="Portfolio weight", xticks=x, xticklabels=weights.columns,
           ylim=(0, 1.17), yticks=np.linspace(0, 1, 6))
    format_percent(ax.yaxis)
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="upper center")
    return {
        "etf_weights": fig,
        "holdout_wealth": plot_wealth(etf["holdout_wealth"], "ETF allocations in the 2020–2025 holdout"),
    }


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(etf))
    print(etf["holdout_performance"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

"""Calculate regret gaps and compare an ETF rebalancing rule with holding."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    NAVY, ORANGE, TEAL, format_percent, load_prices, matched_prices, monthly_returns,
    observed_returns, performance, sample_window, set_plot_style, wealth_index,
    write_outputs,
)


TOPIC = "regret_aversion"
CAPITAL = 100_000
EQUITY_TARGET = 0.60
BAND = 0.05


def regret_gaps(outcomes):
    """Subtract each choice's payoff from the best feasible payoff in that row."""
    best = outcomes.max(axis=1)
    return outcomes.rsub(best, axis="index")


def worked_example():
    scenarios = pd.DataFrame(
        {"Growth A": [0.12, -0.25], "Defensive B": [0.02, 0.02]},
        index=["Market rises", "Market falls"],
    )
    p = pd.Series([0.80, 0.20], index=scenarios.index)
    gaps = regret_gaps(scenarios)
    mean = p @ scenarios
    mean_regret = p @ gaps
    mean_sq = p @ gaps.pow(2)
    threshold = (mean.iloc[0] - mean.iloc[1]) / (mean_sq.iloc[0] - mean_sq.iloc[1])
    lambdas = pd.Index([0.0, 2.0, threshold, 5.0, 8.0], name="Regret penalty λ")
    scores = pd.DataFrame(
        {name: 100 * (mean[name] - lambdas * mean_sq[name]) for name in mean.index},
        index=lambdas,
    )

    post_shock = CAPITAL * np.array([EQUITY_TARGET, 1 - EQUITY_TARGET]) * [0.80, 1.0]
    restore = post_shock.sum() * np.array([EQUITY_TARGET, 1 - EQUITY_TARGET])
    later_returns = np.array([[1.20, 1.02], [0.80, 1.02]])
    later_wealth = pd.DataFrame(
        {"Delay": later_returns @ post_shock, "Rebalance": later_returns @ restore},
        index=["Recovery", "Further decline"],
    )
    later_p = pd.Series([0.60, 0.40], index=later_wealth.index)
    prior_price, entry_price, final_price = 100, 150, 105
    position_value = np.array([0.15, 0.05]) * CAPITAL
    position_return = final_price / entry_price - 1
    speculative_loss = position_value * position_return
    return {
        "worked_growth_and_defensive": pd.DataFrame(
            {"Expected return (%)": 100 * mean, "Expected value (USD)": CAPITAL * (1 + mean),
             "Expected regret (%)": 100 * mean_regret, "Mean squared regret": mean_sq},
        ).rename_axis("Choice"),
        "worked_state_regret_pct": 100 * gaps.rename_axis("Scenario"),
        "worked_score_pct": scores,
        "worked_rebalance": pd.DataFrame(
            {"Equity holdings (USD)": [post_shock[0], restore[0]],
             "Bond holdings (USD)": [post_shock[1], restore[1]],
             "Equity weight (%)": 100 * np.array([post_shock[0] / post_shock.sum(), EQUITY_TARGET]),
             "Equity trade (USD)": [0, restore[0] - post_shock[0]]},
            index=pd.Index(["Delay", "Rebalance"], name="Choice"),
        ),
        "worked_rebalance_outcomes": pd.DataFrame(
            {"Expected value (USD)": later_p @ later_wealth,
             "Expected regret (USD)": later_p @ regret_gaps(later_wealth)},
        ).rename_axis("Choice"),
        "worked_trend_following": pd.DataFrame(
            {"Prior rally (%)": 100 * (entry_price / prior_price - 1),
             "Initial exposure (%)": [15.0, 5.0], "Initial position (USD)": position_value,
             "Final position (USD)": position_value + speculative_loss,
             "Position return (%)": 100 * position_return, "Position loss (USD)": speculative_loss,
             "Impact on portfolio (%)": 100 * speculative_loss / CAPITAL},
            index=pd.Index(["Chase the rally", "Illustrative cap"], name="Choice"),
        ),
    }


def rebalance_with_band(returns, target=EQUITY_TARGET, band=BAND):
    """Mark current holdings, execute any pending trade, then test today's drift."""
    allocation = np.array([target, 1 - target])
    holdings = CAPITAL * allocation
    pending = None
    path, trades = [], []
    for date, row in returns.iterrows():
        holdings *= 1 + row.to_numpy()
        value = holdings.sum()
        pretrade = holdings[0] / value
        if pending is not None:
            trades.append(
                {"Decision close": pending, "Execution close": date,
                 "Equity before (%)": 100 * pretrade, "Equity after (%)": 100 * target,
                 "Equity trade (USD)": (target - pretrade) * value,
                 "One-way turnover (%)": 100 * abs(target - pretrade)}
            )
            holdings = value * allocation
            pending = None
        equity_weight = holdings[0] / value
        if abs(equity_weight - target) > band:
            pending = date
        path.append({"Date": date, "Value (USD)": value, "Equity weight (%)": 100 * equity_weight})
    trade_columns = ["Decision close", "Execution close", "Equity before (%)", "Equity after (%)",
                     "Equity trade (USD)", "One-way turnover (%)"]
    return (pd.DataFrame(path).set_index("Date"),
            pd.DataFrame(trades, columns=trade_columns).set_index("Execution close"))


def analyze_etfs(prices):
    closes = matched_prices(prices, ["SPY", "AGG"])
    one_month = monthly_returns(closes)
    regret = regret_gaps(one_month)
    regret_summary = pd.DataFrame(
        {"Months": len(regret), "Mean monthly return (%)": 100 * one_month.mean(),
         "Mean regret (pp)": 100 * regret.mean(), "Worst regret (pp)": 100 * regret.max(),
         "Months with regret": regret.gt(0).sum()},
    ).rename_axis("ETF")

    returns, gaps = observed_returns(closes, prices.index)
    band_path, trades = rebalance_with_band(returns)
    hold_path = (closes / closes.iloc[0]).mul([EQUITY_TARGET, 1 - EQUITY_TARGET], axis=1)
    wealth = pd.DataFrame(
        {"Band rule": band_path["Value (USD)"] / CAPITAL, "Buy and hold": hold_path.sum(axis=1)}
    )
    wealth.iloc[0, wealth.columns.get_loc("Band rule")] = 1.0
    portfolio_returns = wealth.pct_change().iloc[1:]
    perf = performance(portfolio_returns, closes.index[0], gaps)
    perf["Band executions"] = [len(trades), 0]
    equity_path = pd.DataFrame(
        {"Band rule": band_path["Equity weight (%)"], "Buy and hold": 100 * hold_path["SPY"] / hold_path.sum(axis=1)}
    )
    equity_path.iloc[0, equity_path.columns.get_loc("Band rule")] = 100 * EQUITY_TARGET
    period = {**sample_window(closes, gaps), "First monthly return end": one_month.index[0].date().isoformat(),
              "Months": len(one_month)}
    return {
        "sample": pd.DataFrame([period], index=["Matched ETF closes"]),
        "etf_monthly_regret": regret_summary,
        "regret_path_pp": 100 * regret,
        "band_performance": perf,
        "band_trades": trades,
        "equity_weights_pct": equity_path,
        "etf_wealth": wealth_index(portfolio_returns, closes.index[0]),
    }


def make_figures(worked, etf):
    case = worked["worked_growth_and_defensive"]
    grid = np.linspace(0, 8, 101)
    fig, ax = plt.subplots(figsize=(7.5, 2.5), layout="constrained")
    for color, (choice, row) in zip([NAVY, TEAL], case.iterrows(), strict=True):
        ax.plot(grid, row["Expected return (%)"] - 100 * grid * row["Mean squared regret"],
                color=color, label=choice)
    threshold = worked["worked_score_pct"].index[2]
    ax.axvline(threshold, color=ORANGE, linestyle="--", label=f"Tie at λ = {threshold:.2f}")
    ax.set(title="A larger regret penalty can reverse the ranking",
           xlabel="Regret penalty λ", ylabel="Score (%)")
    ax.grid(axis="y")
    ax.legend()

    regret = etf["regret_path_pp"]
    fig2, ax2 = plt.subplots(figsize=(7.5, 2.65), layout="constrained")
    ax2.bar(regret.index, regret["SPY"], width=21, color=NAVY, label="SPY regret")
    ax2.bar(regret.index, -regret["AGG"], width=21, color=TEAL, label="AGG regret")
    ax2.axhline(0, color="#8392A0", linewidth=1)
    ax2.set(title="Foregone return versus the better ETF each month", xlabel="Month ended",
            ylabel="SPY gap / negative AGG gap (pp)")
    ax2.grid(axis="y")
    ax2.legend(loc="lower left", ncol=2)

    weights = etf["equity_weights_pct"] / 100
    fig3, ax3 = plt.subplots(figsize=(7.5, 2.65), layout="constrained")
    ax3.axhspan(EQUITY_TARGET - BAND, EQUITY_TARGET + BAND, color="#D8E7EF",
                alpha=0.70, label="55–65% decision band")
    ax3.plot(weights.index, weights["Band rule"], color=NAVY, label="Band rule")
    ax3.plot(weights.index, weights["Buy and hold"], color=ORANGE, label="Buy and hold")
    ax3.set(title="Equity weight with and without rebalancing", xlabel="Year", ylabel="SPY weight")
    format_percent(ax3.yaxis)
    ax3.grid(axis="y")
    ax3.legend(loc="upper left", ncol=3)
    return {"regret_penalty": fig, "monthly_etf_regret": fig2, "equity_drift": fig3}


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(example, etf))
    print(etf["band_performance"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

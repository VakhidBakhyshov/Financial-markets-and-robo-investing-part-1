"""Apply the lecture's dynamic risk penalty to lagged SPY and VIX signals."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    NAVY, ORANGE, ROOT, SESSIONS, format_percent, load_prices, performance,
    plot_wealth, set_plot_style, wealth_index, write_outputs,
)


TOPIC = "dynamic_risk_aversion"
RISK_FREE = 0.02
EXCESS_RETURN = 0.06
VOL_CEILING = 0.10
EXPOSURE_CAP = 0.80
VIX_THRESHOLD = 25
LOOKBACK = 63


def risk_aversion(drawdown, stress):
    """Map a nonnegative drawdown and a binary flag to the lecture penalty."""
    return np.clip(3 + 10 * drawdown + 1.5 * stress, 2, 8)


def risky_target(expected_excess, aversion, annual_vol):
    """Combine the utility solution, modeled volatility ceiling, and exposure cap."""
    utility_weight = expected_excess / (aversion * annual_vol**2)
    volatility_limit = VOL_CEILING / annual_vol
    return np.clip(np.minimum(utility_weight, volatility_limit), 0, EXPOSURE_CAP)


def worked_example():
    drawdown = np.array([0.0, 0.10, 0.20, 0.08])
    stress = np.array([0, 1, 1, 0])
    volatility = np.array([0.15, 0.22, 0.30, 0.18])
    aversion = risk_aversion(drawdown, stress)
    final = risky_target(EXCESS_RETURN, aversion, volatility)
    weight_stress = final[2]
    return {
        "worked_states": pd.DataFrame(
            {"Drawdown (%)": 100 * drawdown, "Stress flag": stress, "Risk aversion": aversion,
             "Risky vol (%)": 100 * volatility,
             "Constant unconstrained (%)": 100 * EXCESS_RETURN / (3 * volatility**2),
             "Dynamic unconstrained (%)": 100 * EXCESS_RETURN / (aversion * volatility**2),
             "Volatility limit on weight (%)": 100 * VOL_CEILING / volatility,
             "Final risky weight (%)": 100 * final, "Expected return (%)": 100 * (RISK_FREE + final * EXCESS_RETURN),
             "Modeled vol (%)": 100 * final * volatility},
            index=pd.Index(["Calm", "Elevated", "Stress", "Recovery"], name="State"),
        ),
        "worked_rebalance": pd.DataFrame(
            {"Wealth (USD)": [80_000], "Risky holdings (USD)": [48_000], "Current risky weight (%)": [60.0],
             "Target risky weight (%)": [100 * weight_stress],
             "Gap (pp)": [100 * (0.60 - weight_stress)], "Target holdings (USD)": [80_000 * weight_stress],
             "Sale (USD)": [48_000 - 80_000 * weight_stress]},
            index=pd.Index(["Stress rebalance"], name="Case"),
        ),
    }


def load_vix():
    return pd.read_csv(
        ROOT / "data" / "vixcls.csv",
        index_col="observation_date",
        parse_dates=["observation_date"],
    )["VIXCLS"]


def signal_table(spy, vix):
    """Build signals at the SPY decision close using the preceding session's VIX."""
    drawdown = 1 - spy / spy.cummax()
    lagged_vix = vix.reindex(spy.index).shift(1)
    stress = lagged_vix.ge(VIX_THRESHOLD).where(lagged_vix.notna())
    aversion = risk_aversion(drawdown, stress.astype(float))
    volatility = np.sqrt(SESSIONS) * spy.pct_change().rolling(LOOKBACK).std(ddof=1)
    return pd.DataFrame(
        {"SPY drawdown": drawdown, "Previous session VIX": lagged_vix,
         "Stress flag": stress, "Risk aversion": aversion, "Annual volatility": volatility,
         "Constant penalty": risky_target(EXCESS_RETURN, 3, volatility),
         "Dynamic penalty": risky_target(EXCESS_RETURN, aversion, volatility)},
    )


def analyze_etfs(prices, vix):
    spy = prices["SPY"]
    if spy.isna().any():
        raise ValueError("The SPY signal requires every SPY calendar mark.")
    signals = signal_table(spy, vix)
    target_weights = signals[["Constant penalty", "Dynamic penalty"]]

    # Decide after close t, trade at close t+1, earn the interval ending at t+2.
    # In the supplied data only the initial lookback has missing targets.
    applied = target_weights.shift(2).dropna()
    if applied.empty or not applied.index.equals(spy.loc[applied.index[0]:].index):
        raise ValueError("Expected an uninterrupted signal after the lookback.")
    captured = spy.pct_change().loc[applied.index]
    cash = (1 + RISK_FREE)**(1 / SESSIONS) - 1
    portfolio_returns = applied.mul(captured, axis=0) + (1 - applied) * cash
    portfolio_returns["100% SPY"] = captured

    close_dates = spy.index.to_series()
    opening = close_dates.shift(1).loc[applied.index[0]]
    gaps = pd.Series(1, index=applied.index)
    perf = performance(portfolio_returns, opening, gaps)
    perf["Mean risky weight (%)"] = [*list(100 * applied.mean()), 100.0]
    audit = pd.DataFrame(
        {
            "Decision close": close_dates.shift(2),
            "Execution close": close_dates.shift(1),
            "Decision annual vol (%)": 100 * signals["Annual volatility"].shift(2),
            "VIX observation date": close_dates.shift(3),
            "Decision VIX input": signals["Previous session VIX"].shift(2),
            "Applied constant weight (%)": 100 * applied["Constant penalty"],
            "Applied dynamic weight (%)": 100 * applied["Dynamic penalty"],
        }
    ).loc[applied.index].rename_axis("Return end")
    period = {
        "SPY history starts": spy.index[0].date().isoformat(), "Initial execution close": opening.date().isoformat(),
        "First return end": applied.index[0].date().isoformat(), "Last return end": applied.index[-1].date().isoformat(),
        "Intervals": len(applied), "Lookback": LOOKBACK, "VIX threshold": VIX_THRESHOLD,
    }
    return {
        "sample": pd.DataFrame([period], index=["Matched strategy intervals"]),
        "decision_signals": signals,
        "execution_audit": audit,
        "etf_performance": perf,
        "etf_wealth": wealth_index(portfolio_returns, opening),
    }


def make_figures(etf):
    signals = etf["decision_signals"].loc["2020-01-01":"2020-09-30"]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.5, 4.25), layout="constrained")
    a, y = axes
    a.plot(signals.index, signals["Risk aversion"], color=ORANGE)
    a.axhline(3, color="#8392A0", linestyle="--", linewidth=1, label="Constant A = 3")
    a.set(title="Decision signals during the 2020 selloff and recovery", ylabel="Risk aversion A")
    a.legend(loc="upper right")
    a.grid(axis="y")
    y.plot(signals.index, signals["Constant penalty"], color=NAVY, label="Constant penalty")
    y.plot(signals.index, signals["Dynamic penalty"], color=ORANGE, label="Dynamic penalty")
    y.set(xlabel="Decision close", ylabel="Target SPY weight", ylim=(0, 0.85))
    format_percent(y.yaxis)
    y.grid(axis="y")
    y.legend(loc="upper right", ncol=2)
    return {
        "dynamic_decisions_2020": fig,
        "etf_strategy_wealth": plot_wealth(etf["etf_wealth"], "Risk rules versus full SPY exposure"),
    }


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices(), load_vix())
    output = write_outputs(TOPIC, example | etf, make_figures(etf))
    print(etf["etf_performance"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

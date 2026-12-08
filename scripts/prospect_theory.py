"""Reproduce gain–loss asymmetry and apply the value function to ETF outcomes."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    NAVY, ORANGE, TEAL, load_prices, matched_prices, monthly_returns, sample_window,
    set_plot_style, write_outputs,
)


TOPIC = "prospect_theory"
PRINCIPAL = 10_000


def prospect_value(payoff, alpha=0.88, beta=0.88, loss_aversion=2.25):
    """Evaluate gains and losses in dollars relative to a reference payoff."""
    x = np.asarray(payoff, dtype=float)
    gain = np.maximum(x, 0) ** alpha
    loss = np.maximum(-x, 0) ** beta
    return gain - loss_aversion * loss


def worked_example():
    payoff = np.array([100.0, -100.0])
    probability = np.array([0.5, 0.5])
    values = prospect_value(payoff)
    return {
        "worked_outcomes": pd.DataFrame(
            {"Probability (%)": 100 * probability, "Payoff (USD)": payoff,
             "Subjective value": values},
            index=pd.Index(["Gain", "Loss"], name="Outcome"),
        ),
        "worked_expectation": pd.DataFrame(
            {"Mean payoff (USD)": [probability @ payoff],
             "Mean subjective value": [probability @ values]},
            index=pd.Index(["50/50 prospect"], name="Example"),
        ),
    }


def analyze_etfs(prices, principal=PRINCIPAL, reference=0.0, loss_aversion=2.25):
    closes = matched_prices(prices, ["SPY", "AGG"])
    returns = monthly_returns(closes)
    profit = principal * returns
    relative_payoff = profit - reference
    value = relative_payoff.apply(prospect_value, loss_aversion=loss_aversion)
    downside = relative_payoff.lt(0)
    summary = pd.DataFrame(
        {"Months": len(profit), "Mean P/L (USD)": profit.mean(),
         "Below reference (%)": 100 * downside.mean(),
         "Median P/L (USD)": profit.median(), "Mean subjective value": value.mean()}
    ).rename_axis("ETF")

    aversions = np.linspace(1, 3.5, 51)
    sensitivity = pd.DataFrame(
        {
            name: [prospect_value(payoff, loss_aversion=lam).mean() for lam in aversions]
            for name, payoff in relative_payoff.items()
        },
        index=pd.Index(aversions, name="Loss aversion"),
    )
    period = {"First return end": returns.index[0].date().isoformat(),
              **sample_window(closes), "Months": len(returns), "Position (USD)": principal,
              "Reference (USD)": reference, "Loss aversion": loss_aversion}
    return {
        "sample": pd.DataFrame([period], index=["Matched ETF months"]),
        "etf_value_summary": summary,
        "monthly_pnl": profit,
        "monthly_subjective_value": value,
        "loss_aversion_sensitivity": sensitivity,
    }


def make_figures(etf):
    payoffs = np.linspace(-200, 200, 401)
    fig, ax = plt.subplots(figsize=(7.5, 2.7), layout="constrained")
    ax.plot(payoffs, prospect_value(payoffs), color=NAVY, label="λ = 2.25")
    ax.plot(payoffs, prospect_value(payoffs, loss_aversion=1), color=TEAL,
            linestyle="--", label="λ = 1")
    ax.axvline(0, color="#95A2AE", linewidth=1)
    ax.axhline(0, color="#95A2AE", linewidth=1)
    ax.scatter([-100, 100], prospect_value([-100, 100]), color=ORANGE, zorder=3)
    ax.set(title="Prospect value around a zero reference", xlabel="Payoff (USD)",
           ylabel="Subjective value")
    ax.legend()
    ax.grid(axis="y")
    sensitivity = etf["loss_aversion_sensitivity"]
    fig2, ax2 = plt.subplots(figsize=(7.5, 3.1), layout="constrained")
    for color, (label, series) in zip([NAVY, TEAL], sensitivity.items(), strict=True):
        ax2.plot(series.index, series, color=color, label=label)
    loss_aversion = etf["sample"]["Loss aversion"].iloc[0]
    ax2.axvline(loss_aversion, color=ORANGE, linestyle="--", label=f"Case λ = {loss_aversion:g}")
    ax2.axhline(0, color="#95A2AE", linewidth=1)
    ax2.set(title="Mean subjective value of observed ETF months",
            xlabel="Assumed loss aversion λ", ylabel="Mean subjective value")
    ax2.legend()
    ax2.grid(axis="y")
    return {"value_function": fig, "etf_loss_aversion_sensitivity": fig2}


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(etf))
    print(etf["etf_value_summary"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

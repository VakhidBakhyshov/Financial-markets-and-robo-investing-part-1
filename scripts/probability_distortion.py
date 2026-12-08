"""Compute decision weights for hypothetical and historical ETF events."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    NAVY, TEAL, format_percent, load_prices, matched_prices, monthly_returns,
    sample_window, set_plot_style, write_outputs,
)


TOPIC = "probability_distortion"
GAMMA = 0.61
ALPHA = 0.88
THRESHOLD = 0.08
PAYOFF = 1_000


def decision_weight(probability, gamma=GAMMA):
    """Transform a binary event probability using the lecture's weighting rule."""
    p = np.asarray(probability, dtype=float)
    if not 0 < gamma or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Use probabilities in [0, 1] and a positive gamma.")
    numerator = p**gamma
    return numerator / (numerator + (1 - p)**gamma)**(1 / gamma)


def worked_example():
    probabilities = np.array([0.05, 0.95])
    weights = decision_weight(probabilities)
    payouts = np.array([PAYOFF, 75.0])
    chance = np.array([probabilities[0], 1.0])
    return {
        "worked_probabilities": pd.DataFrame(
            {"Probability (%)": 100 * probabilities, "Decision weight (%)": 100 * weights},
            index=pd.Index(["Rare gain", "Zero gain"], name="Event"),
        ),
        "worked_choices": pd.DataFrame(
            {"Gain if paid (USD)": payouts, "Mean gain (USD)": chance * payouts,
             "Subjective value": decision_weight(chance) * payouts**ALPHA},
            index=pd.Index(["Speculative A", "Certain B"], name="Investment"),
        ),
    }


def analyze_etfs(prices, gamma=GAMMA, threshold=THRESHOLD):
    closes = matched_prices(prices, ["SPY", "QQQ"])
    returns = monthly_returns(closes)
    n_months = len(returns)
    rows = []
    for ticker, series in returns.items():
        for limit in sorted({0.04, 0.06, 0.08, 0.10, threshold}):
            counts = {"Gain": int(series.ge(limit).sum()), "Loss": int(series.le(-limit).sum())}
            for tail, count in counts.items():
                p = count / n_months
                rows.append(
                    {"ETF": ticker, "Tail": tail, "Threshold (%)": 100 * limit,
                     "Events": count, "Months": n_months, "Frequency (%)": 100 * p,
                     "Decision weight (%)": 100 * float(decision_weight(p, gamma))}
                )
    sensitivity = pd.DataFrame(rows)
    selected = sensitivity.loc[sensitivity["Threshold (%)"].eq(100 * threshold)].copy()
    selected.index = pd.Index(selected["ETF"] + " " + selected["Tail"].str.lower(), name="Event")
    binary_gain = selected.loc[selected["Tail"].eq("Gain"), ["ETF", "Frequency (%)"]]
    binary_gain = binary_gain.set_index("ETF")
    binary_gain["Mean gain (USD)"] = PAYOFF * binary_gain["Frequency (%)"] / 100
    binary_gain["Subjective value"] = (
        decision_weight(binary_gain["Frequency (%)"] / 100, gamma) * PAYOFF**ALPHA
    )
    period = {"First return end": returns.index[0].date().isoformat(),
              **sample_window(closes), "Months": n_months, "Gamma": gamma,
              "Threshold (%)": 100 * threshold}
    return {
        "sample": pd.DataFrame([period], index=["Matched ETF months"]),
        "etf_tail_weights": selected[["Events", "Months", "Frequency (%)", "Decision weight (%)"]],
        "binary_gain_payoffs": binary_gain,
        "threshold_sensitivity": sensitivity.set_index(["ETF", "Tail", "Threshold (%)"]),
        "monthly_returns": returns,
    }


def make_figures(etf):
    p = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
    ax.plot(p, p, color="#8392A0", linestyle="--", label="No distortion")
    ax.plot(p, decision_weight(p), color=NAVY, label="Lecture γ = 0.61")
    ax.scatter([0.05, 0.95], decision_weight([0.05, 0.95]), color=TEAL, zorder=3)
    ax.set(title="Decision weighting for a binary event", xlabel="Event probability",
           ylabel="Decision weight", xlim=(0, 1), ylim=(0, 1))
    format_percent(ax.xaxis)
    format_percent(ax.yaxis)
    ax.grid(axis="y")
    ax.legend(loc="upper left")

    selected = etf["etf_tail_weights"]
    threshold = etf["sample"]["Threshold (%)"].iloc[0]
    fig2, ax2 = plt.subplots(figsize=(7.5, 2.9), layout="constrained")
    x = np.arange(len(selected))
    ax2.bar(x - 0.18, selected["Frequency (%)"], width=0.34, color=NAVY,
            label="Historical frequency")
    ax2.bar(x + 0.18, selected["Decision weight (%)"], width=0.34, color=TEAL,
            label="Decision weight")
    ax2.set(title=f"ETF months with gains or losses of at least {threshold:g}%",
            xticks=x, xticklabels=selected.index, ylabel="Frequency or weight (%)")
    ax2.legend()
    ax2.grid(axis="y")
    return {"weighting_function": fig, "etf_tail_weights": fig2}


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(etf))
    print(etf["etf_tail_weights"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

"""Apply a classroom scoring rubric and compare the resulting ETF allocations."""

from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminar_common import (
    NAVY, ORANGE, TEAL, load_prices, matched_prices, observed_returns,
    performance, plot_wealth, sample_window, set_plot_style, wealth_index,
    write_outputs,
)


TOPIC = "risk_profiling_questionnaire"
# Points follow the printed choices from left to right. Q1–Q4 are contextual.
SCORING = {
    5: (0, 3, 6, 9),       # Objective
    6: (0, 2, 5, 7, 10),   # Time to liquidity
    7: (0, 2, 5, 8),       # Reaction to a loss
    8: (0, 2, 4, 6, 8),    # Stated risk comfort
    9: (0, 3, 6, 8),       # Selected hypothetical allocation
    10: (0, 2, 4, 7),      # Tolerated fluctuation
}
ALLOCATIONS = {"Conservative": 0.10, "Moderate": 0.40, "Aggressive": 0.70}


def score_profile(answers):
    """Score a complete mapping from Q5–Q10 to one-based option numbers."""
    if answers.keys() != SCORING.keys():
        raise ValueError("Give one option for each of Q5 through Q10.")
    score = 0
    for question, points in SCORING.items():
        option = answers[question]
        if isinstance(option, bool) or not isinstance(option, Integral) or not 1 <= option <= len(points):
            raise ValueError(f"Q{question} has choices 1 through {len(points)}.")
        score += points[option - 1]
    return score


def score_band(score):
    if not 0 <= score <= 50:
        raise ValueError("A questionnaire score must lie between 0 and 50.")
    if score <= 15:
        return "Conservative"
    if score <= 30:
        return "Moderate"
    return "Aggressive"


def worked_example():
    fictitious_answers = {
        "Preservation": [1, 2, 2, 2, 1, 1],
        "Balanced": [3, 3, 3, 3, 2, 3],
        "Long horizon": [4, 5, 4, 5, 3, 4],
        "Short horizon": [4, 1, 4, 5, 4, 4],
    }
    profiles = []
    for label, choices in fictitious_answers.items():
        answers = dict(zip(SCORING, choices, strict=True))
        score = score_profile(answers)
        profiles.append(
            {
                "Example": label,
                "Options Q5 to Q10": ", ".join(map(str, choices)),
                "Score / 50": score,
                "Score band": score_band(score),
                "Capacity review": "Horizon under one year" if answers[6] == 1 else "—",
            }
        )
    points = [list(values) + ["—"] * (5 - len(values)) for values in SCORING.values()]
    return {
        "classroom_points": pd.DataFrame(
            points, columns=[f"Option {n}" for n in range(1, 6)],
            index=pd.Index([f"Q{q}" for q in SCORING], name="Question"),
        ),
        "fictitious_profiles": pd.DataFrame(profiles).set_index("Example"),
    }


def analyze_etfs(prices):
    closes = matched_prices(prices, ["SPY", "AGG"])
    returns, gaps = observed_returns(closes, prices.index)
    equity_weights = pd.Series(ALLOCATIONS, name="SPY weight")
    weights = pd.DataFrame({"SPY": equity_weights, "AGG": 1 - equity_weights})
    portfolio_returns = returns @ weights.T
    results = performance(portfolio_returns, closes.index[0], gaps)
    results.insert(0, "SPY weight (%)", 100 * equity_weights)
    return {
        "sample": pd.DataFrame([sample_window(closes, gaps)], index=["SPY and AGG"]),
        "etf_profile_results": results,
        "etf_wealth": wealth_index(portfolio_returns, closes.index[0]),
    }


def make_figures(etf):
    results = etf["etf_profile_results"]
    fig, ax = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
    for color, (label, row) in zip([NAVY, TEAL, ORANGE], results.iterrows(), strict=True):
        x, y = row["Annual vol (%)"], row["Max drawdown (%)"]
        ax.scatter(x, y, color=color, s=56)
        ax.annotate(label, (x, y), xytext=(8, 1), textcoords="offset points", color=color)
    ax.margins(x=0.18, y=0.25)
    ax.set(title="Historical volatility and drawdown by allocation",
           xlabel="Annualized volatility (%)", ylabel="Maximum drawdown (%)")
    ax.grid()
    return {
        "profile_wealth": plot_wealth(etf["etf_wealth"], "Three classroom allocations"),
        "risk_comparison": fig,
    }


def main():
    set_plot_style()
    example = worked_example()
    etf = analyze_etfs(load_prices())
    output = write_outputs(TOPIC, example | etf, make_figures(etf))
    print(etf["etf_profile_results"].round(2).to_string())
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()

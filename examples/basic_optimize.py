"""Minimal end-to-end example: prompt in, strategy out.

Runs fully offline with synthetic data and the built-in heuristic parser, so it
works without any API key or network access.

    python examples/basic_optimize.py
"""

from qpc import QuantumCopilot


def main() -> None:
    copilot = QuantumCopilot(data_source="synthetic", qaoa_reps=2, seed=42)

    prompt = (
        "Build a low-risk portfolio of 2 from AAPL, MSFT, NVDA, AMZN and TSLA, "
        "based on the last 30 days of market volatility."
    )
    report = copilot.run(prompt)

    print(f"Prompt   : {prompt}\n")
    print(f"Selected : {', '.join(report.selected_tickers)}")
    print(f"Weights  : {report.weights}")
    print(f"Return   : {report.expected_return:.4%} / period")
    print(f"Vol      : {report.volatility:.4%} / period")
    print(f"Sharpe   : {report.sharpe:.2f}")
    print(f"Matched exact optimum: {report.matches_optimum}\n")
    print("Strategy:")
    print(report.narrative)


if __name__ == "__main__":
    main()

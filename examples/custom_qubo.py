"""Drive the quantum solver directly, bypassing the language and data layers.

Useful if you already have expected returns and a covariance matrix and just
want the QAOA selection. Shows how the pieces compose underneath the copilot.

    python examples/custom_qubo.py
"""

import numpy as np

from qpc.finance import PortfolioProblem, brute_force, evaluate
from qpc.quantum import solve_qaoa


def main() -> None:
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN"]
    expected_returns = np.array([0.012, 0.009, 0.020, 0.011])
    covariance = np.array(
        [
            [0.10, 0.03, 0.04, 0.02],
            [0.03, 0.08, 0.03, 0.02],
            [0.04, 0.03, 0.15, 0.05],
            [0.02, 0.02, 0.05, 0.09],
        ]
    )

    problem = PortfolioProblem(
        tickers=tickers,
        expected_returns=expected_returns,
        covariance=covariance,
        risk_aversion=0.5,
        budget=2,
    )

    Q, offset = problem.to_qubo()
    qaoa = solve_qaoa(Q, offset, reps=2, seed=7)
    exact = brute_force(problem, respect_budget=False)

    held = [tickers[i] for i, b in enumerate(qaoa.bitstring) if b]
    metrics = evaluate(problem, qaoa.selection)

    print(f"QAOA selection : {held}")
    print(f"QAOA cost      : {qaoa.cost:.5f}")
    print(f"Exact optimum  : {exact.cost:.5f}  ({exact.tickers(problem)})")
    print(f"Matched optimum: {abs(qaoa.cost - exact.cost) < 1e-6}")
    print(f"Sharpe         : {metrics.sharpe:.2f}")


if __name__ == "__main__":
    main()

"""Portfolio performance metrics for a chosen selection.

Selections are binary (asset held or not). We report the equal-weight portfolio
over the held assets, which is the natural read-out of a cardinality-constrained
selection problem. Continuous weight optimisation is intentionally left as a
downstream step (see README "Roadmap").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .problem import PortfolioProblem


@dataclass(frozen=True)
class PortfolioMetrics:
    """Annualisable performance summary of an equal-weight selection."""

    expected_return: float
    volatility: float
    sharpe: float
    weights: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "sharpe": self.sharpe,
            "weights": self.weights,
        }


def evaluate(
    problem: PortfolioProblem,
    selection: np.ndarray,
    risk_free_rate: float = 0.0,
) -> PortfolioMetrics:
    """Compute equal-weight metrics for a binary ``selection``.

    The returns/covariance are taken in whatever units the caller supplied
    (per-period). Sharpe uses ``risk_free_rate`` in those same units.
    """
    x = np.asarray(selection, dtype=float)
    held = int(x.sum())
    if held == 0:
        return PortfolioMetrics(0.0, 0.0, 0.0, {})

    w = x / held  # equal weight across the held assets
    expected = float(w @ problem.expected_returns)
    variance = float(w @ problem.covariance @ w)
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = (expected - risk_free_rate) / volatility if volatility > 0 else 0.0

    weights = {problem.tickers[i]: float(w[i]) for i in range(problem.n_assets) if x[i] == 1}
    return PortfolioMetrics(expected, volatility, sharpe, weights)

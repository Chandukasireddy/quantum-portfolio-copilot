"""Mean-variance portfolio selection as a QUBO.

The selection problem chooses a subset of assets that balances expected return
against risk, subject to a budget on how many assets may be held. We model it
with one binary variable per asset and encode the constraint as a quadratic
penalty so the whole thing maps cleanly onto a QUBO / Ising Hamiltonian.

Cost to minimise (binary x_i in {0, 1}):

    C(x) = q * xᵀ Σ x  -  μᵀ x  +  λ (Σ x_i - B)²

where
    q  risk-aversion weight (higher q => more risk-averse),
    Σ  asset return covariance matrix,
    μ  expected returns,
    λ  penalty enforcing the cardinality constraint,
    B  budget (target number of selected assets).

Because x_i² = x_i for binaries, this collapses to xᵀ Q x + const, which is the
canonical QUBO form consumed by :mod:`qpc.quantum`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PortfolioProblem:
    """A fully specified portfolio selection instance.

    Attributes
    ----------
    tickers:
        Asset symbols, length ``n``. Index ``i`` corresponds to qubit ``i``.
    expected_returns:
        Per-asset expected return ``μ``, shape ``(n,)``.
    covariance:
        Return covariance matrix ``Σ``, shape ``(n, n)``, symmetric PSD.
    risk_aversion:
        Weight ``q`` on the risk term. ``0`` ignores risk entirely.
    budget:
        Target number of assets to hold ``B``. ``None`` means "no cardinality
        constraint" and the penalty term is dropped.
    penalty:
        Constraint penalty ``λ``. If ``None`` a value is derived from the
        problem scale so the constraint is respected without swamping the
        objective.
    """

    tickers: list[str]
    expected_returns: np.ndarray
    covariance: np.ndarray
    risk_aversion: float = 0.5
    budget: int | None = None
    penalty: float | None = None

    def __post_init__(self) -> None:
        n = len(self.tickers)
        if self.expected_returns.shape != (n,):
            raise ValueError(
                f"expected_returns must have shape ({n},), got {self.expected_returns.shape}"
            )
        if self.covariance.shape != (n, n):
            raise ValueError(f"covariance must have shape ({n}, {n}), got {self.covariance.shape}")
        if self.budget is not None and not (0 < self.budget <= n):
            raise ValueError(f"budget must be in 1..{n}, got {self.budget}")

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    def effective_penalty(self) -> float:
        """Penalty weight actually used when building the QUBO.

        When the caller does not pin ``penalty`` we pick a value on the order of
        the largest objective coefficient. That keeps the constraint binding
        while leaving the return/risk trade-off legible.
        """
        if self.penalty is not None:
            return float(self.penalty)
        scale = max(
            float(np.abs(self.expected_returns).max(initial=0.0)),
            float(self.risk_aversion * np.abs(self.covariance).max(initial=0.0)),
        )
        return max(scale * self.n_assets, 1.0)

    def to_qubo(self) -> tuple[np.ndarray, float]:
        """Return ``(Q, offset)`` with ``C(x) = xᵀ Q x + offset``.

        ``Q`` is symmetric. The constant ``offset`` (from the squared penalty)
        does not affect the minimiser but keeps reported energies comparable to
        raw portfolio cost.
        """
        n = self.n_assets
        q = float(self.risk_aversion)
        Q = q * np.array(self.covariance, dtype=float)
        # Linear expected-return reward lives on the diagonal (x_i² = x_i).
        Q[np.diag_indices(n)] -= self.expected_returns
        offset = 0.0

        if self.budget is not None:
            lam = self.effective_penalty()
            B = self.budget
            # λ (Σ x_i - B)² expanded over binaries.
            Q[np.diag_indices(n)] += lam * (1.0 - 2.0 * B)
            off_diag = lam * (np.ones((n, n)) - np.eye(n))
            Q += off_diag
            offset += lam * B * B

        # Symmetrise defensively against floating-point drift.
        Q = 0.5 * (Q + Q.T)
        return Q, offset

    def cost(self, selection: np.ndarray) -> float:
        """Evaluate the QUBO cost of a binary ``selection`` vector."""
        x = np.asarray(selection, dtype=float)
        Q, offset = self.to_qubo()
        return float(x @ Q @ x + offset)

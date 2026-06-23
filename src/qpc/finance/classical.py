"""Exact and reference solvers used to validate the quantum results.

For the small instances QAOA targets on today's NISQ hardware, the optimum is
cheap to obtain by brute force. We keep an exact solver around so every quantum
run can be scored against ground truth -- this is the honest way to talk about
solution quality rather than asserting the circuit "worked".
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .problem import PortfolioProblem


@dataclass(frozen=True)
class Selection:
    """A candidate portfolio: which assets are held and at what cost."""

    bits: tuple[int, ...]
    cost: float

    @property
    def indices(self) -> list[int]:
        return [i for i, b in enumerate(self.bits) if b == 1]

    def tickers(self, problem: PortfolioProblem) -> list[str]:
        return [problem.tickers[i] for i in self.indices]


def brute_force(problem: PortfolioProblem, respect_budget: bool = True) -> Selection:
    """Return the globally optimal selection by exhaustive enumeration.

    Parameters
    ----------
    problem:
        The instance to solve.
    respect_budget:
        If ``True`` and a budget is set, only enumerate selections that hold
        exactly ``budget`` assets. This compares against the *feasible*
        optimum rather than the penalised optimum.

    Notes
    -----
    Enumeration is ``2ⁿ`` so this is intended for ``n <= ~22``. It exists for
    validation and benchmarking, not production scale.
    """
    n = problem.n_assets
    if n > 24:
        raise ValueError(
            f"brute_force is exponential; refusing n={n} (> 24). "
            "Use the quantum or a classical heuristic solver instead."
        )

    best: Selection | None = None
    for bits in product((0, 1), repeat=n):
        if respect_budget and problem.budget is not None and sum(bits) != problem.budget:
            continue
        x = np.array(bits, dtype=float)
        c = problem.cost(x)
        if best is None or c < best.cost:
            best = Selection(bits=bits, cost=c)

    if best is None:  # pragma: no cover - only if budget is unsatisfiable
        raise ValueError("No feasible selection satisfies the budget constraint.")
    return best

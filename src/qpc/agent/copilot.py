"""The Quantum Copilot orchestrator.

Pipeline:

    prompt
      -> parse           (LLM or heuristic)        -> OptimizationRequest
      -> load market data                          -> MarketData
      -> formulate                                 -> PortfolioProblem -> QUBO
      -> solve with QAOA                           -> QAOAResult
      -> validate against exact solver             -> Selection
      -> score + narrate                           -> StrategyReport

Every stage has a deterministic fallback, so :meth:`QuantumCopilot.run` returns
a full :class:`StrategyReport` with no network access and no API key.
"""

from __future__ import annotations

import logging

from ..data import load_market_data
from ..finance import PortfolioProblem, brute_force, evaluate
from ..quantum import solve_qaoa
from .explain import narrate
from .llm import LLMClient
from .parser import parse_prompt
from .schema import OptimizationRequest, StrategyReport

logger = logging.getLogger("qpc.copilot")


class QuantumCopilot:
    """End-to-end natural-language portfolio optimiser."""

    def __init__(
        self,
        data_source: str = "auto",
        qaoa_reps: int = 2,
        seed: int = 42,
        llm: LLMClient | None = None,
    ) -> None:
        self.data_source = data_source
        self.qaoa_reps = qaoa_reps
        self.seed = seed
        self.llm = llm or LLMClient()

    # -- public API -----------------------------------------------------------

    def run(self, prompt: str) -> StrategyReport:
        """Optimise a portfolio from a natural-language ``prompt``."""
        request = parse_prompt(prompt, self.llm)
        logger.info("Parsed request: %s", request.to_dict())
        return self.solve(request)

    def solve(self, request: OptimizationRequest) -> StrategyReport:
        """Run the optimisation for an already-structured ``request``."""
        market = load_market_data(
            request.tickers,
            lookback_days=request.lookback_days,
            source=self.data_source,
            seed=self.seed,
        )
        problem = PortfolioProblem(
            tickers=market.tickers,
            expected_returns=market.expected_returns,
            covariance=market.covariance,
            risk_aversion=request.risk_aversion,
            budget=request.budget,
        )

        Q, offset = problem.to_qubo()
        qaoa = solve_qaoa(Q, offset, reps=self.qaoa_reps, seed=self.seed)
        exact = brute_force(problem, respect_budget=True)

        selection = qaoa.selection
        metrics = evaluate(problem, selection)
        matches = abs(qaoa.cost - exact.cost) < 1e-6

        report = StrategyReport(
            request=request,
            selected_tickers=[problem.tickers[i] for i, b in enumerate(qaoa.bitstring) if b == 1],
            weights=metrics.weights,
            expected_return=metrics.expected_return,
            volatility=metrics.volatility,
            sharpe=metrics.sharpe,
            quantum_cost=qaoa.cost,
            optimal_cost=exact.cost,
            matches_optimum=matches,
            data_source=market.source,
            qaoa_reps=self.qaoa_reps,
            selection_probability=qaoa.probability,
            diagnostics={
                "n_assets": problem.n_assets,
                "budget": request.budget,
                "exact_selection": exact.tickers(problem),
                "optimizer_params": qaoa.optimal_params.tolist(),
            },
        )
        report.narrative = narrate(report, self.llm)
        return report

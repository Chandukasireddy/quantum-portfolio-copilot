"""Typed contracts exchanged between the language layer and the solver.

These dataclasses are the boundary between "natural language" and "math". The
parser produces an :class:`OptimizationRequest`; the orchestrator turns that
into a solved :class:`StrategyReport`. Keeping them explicit means the LLM is
only ever responsible for filling a small, validated struct -- never for doing
the optimisation itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class RiskProfile(str, Enum):
    """Coarse risk appetite, mapped to a numeric risk-aversion weight."""

    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"

    @property
    def risk_aversion(self) -> float:
        return {
            RiskProfile.CONSERVATIVE: 1.0,
            RiskProfile.BALANCED: 0.5,
            RiskProfile.AGGRESSIVE: 0.2,
        }[self]


@dataclass
class OptimizationRequest:
    """A structured optimisation problem extracted from a user prompt.

    Attributes
    ----------
    tickers:
        Asset symbols to consider.
    risk_profile:
        Risk appetite; sets the risk-aversion weight ``q``.
    budget:
        Number of assets to hold. Defaults to roughly half the universe when
        the user does not specify one.
    lookback_days:
        Trading-day window used to estimate returns and covariance.
    notes:
        Free-text rationale the parser may attach (e.g. assumptions it made).
    """

    tickers: list[str]
    risk_profile: RiskProfile = RiskProfile.BALANCED
    budget: int | None = None
    lookback_days: int = 30
    notes: str = ""

    def __post_init__(self) -> None:
        self.tickers = [t.strip().upper() for t in self.tickers if t.strip()]
        if not self.tickers:
            raise ValueError("An optimisation request needs at least one ticker.")
        if isinstance(self.risk_profile, str):
            self.risk_profile = RiskProfile(self.risk_profile)
        if self.budget is None:
            self.budget = max(1, round(len(self.tickers) / 2))
        self.budget = max(1, min(self.budget, len(self.tickers)))
        self.lookback_days = max(2, int(self.lookback_days))

    @property
    def risk_aversion(self) -> float:
        return self.risk_profile.risk_aversion

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk_profile"] = self.risk_profile.value
        return d


@dataclass
class StrategyReport:
    """The end-to-end result returned to the user."""

    request: OptimizationRequest
    selected_tickers: list[str]
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe: float
    quantum_cost: float
    optimal_cost: float
    matches_optimum: bool
    data_source: str
    qaoa_reps: int
    selection_probability: float
    narrative: str = ""
    diagnostics: dict = field(default_factory=dict)

    @property
    def optimality_gap(self) -> float:
        """Absolute cost gap between QAOA and the exact optimum (0 == optimal)."""
        return abs(self.quantum_cost - self.optimal_cost)

    def to_dict(self) -> dict:
        return {
            "request": self.request.to_dict(),
            "selected_tickers": self.selected_tickers,
            "weights": self.weights,
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "sharpe": self.sharpe,
            "quantum_cost": self.quantum_cost,
            "optimal_cost": self.optimal_cost,
            "optimality_gap": self.optimality_gap,
            "matches_optimum": self.matches_optimum,
            "data_source": self.data_source,
            "qaoa_reps": self.qaoa_reps,
            "selection_probability": self.selection_probability,
            "narrative": self.narrative,
            "diagnostics": self.diagnostics,
        }

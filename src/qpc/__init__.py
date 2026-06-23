"""quantum-portfolio-copilot.

A hybrid classical/quantum agent that turns a natural-language portfolio brief
into a QAOA optimisation and a human-readable strategy.

Public surface::

    from qpc import QuantumCopilot
    report = QuantumCopilot().run("Pick 2 of AAPL, MSFT, NVDA, minimising risk.")
    print(report.narrative)
"""

from __future__ import annotations

from .agent import (
    OptimizationRequest,
    QuantumCopilot,
    RiskProfile,
    StrategyReport,
)
from .finance import PortfolioProblem

__version__ = "0.1.0"

__all__ = [
    "QuantumCopilot",
    "OptimizationRequest",
    "StrategyReport",
    "RiskProfile",
    "PortfolioProblem",
    "__version__",
]

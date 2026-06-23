"""Translate solver output back into a human-readable strategy narrative.

As with parsing, there are two paths to the same string: a deterministic
template (always available) and a Claude-written summary (when an API key is
present). The template is deliberately informative on its own -- the LLM is a
polish step, not a load-bearing dependency.
"""

from __future__ import annotations

from .llm import LLMClient
from .schema import StrategyReport

_EXPLAIN_SYSTEM = (
    "You are a quantitative strategist explaining a portfolio optimisation "
    "result to a portfolio manager. Be precise and concise. Do not overstate "
    "what a small QAOA run proves. Never give financial advice or guarantees; "
    "describe the optimisation outcome and its assumptions."
)


def template_narrative(report: StrategyReport) -> str:
    """A clear, deterministic summary requiring no LLM."""
    req = report.request
    held = ", ".join(report.selected_tickers) or "(none)"
    lines = [
        f"Selected {len(report.selected_tickers)} of {len(req.tickers)} assets: {held}.",
        f"Objective: {req.risk_profile.value} "
        f"(risk-aversion q = {req.risk_aversion:g}), "
        f"estimated over the last {req.lookback_days} trading days "
        f"from {report.data_source} data.",
        f"Equal-weight expected return {report.expected_return:.4%} per period, "
        f"volatility {report.volatility:.4%}, Sharpe {report.sharpe:.2f}.",
    ]
    if report.matches_optimum:
        lines.append(
            f"The QAOA solution ({report.qaoa_reps}-layer circuit) matches the "
            f"exact optimum for this instance; it carried "
            f"{report.selection_probability:.1%} of the measured probability mass."
        )
    else:
        lines.append(
            f"The QAOA solution is near-optimal: cost {report.quantum_cost:.5f} "
            f"vs exact {report.optimal_cost:.5f} "
            f"(gap {report.optimality_gap:.5f}). Increasing circuit depth "
            f"(reps) typically closes this gap."
        )
    return " ".join(lines)


def llm_narrative(report: StrategyReport, client: LLMClient) -> str:
    """A Claude-written summary grounded in the structured result."""
    facts = report.to_dict()
    prompt = (
        "Write a short (3-5 sentence) strategy summary for a portfolio manager "
        "based on these optimisation results. Mention the selected assets, the "
        "risk stance, the return/volatility/Sharpe figures, the data window, and "
        "whether the quantum solution matched the exact optimum. Results JSON:\n\n"
        f"{facts}"
    )
    return client.write(_EXPLAIN_SYSTEM, prompt)


def narrate(report: StrategyReport, client: LLMClient | None = None) -> str:
    """Produce a narrative, preferring the LLM when available."""
    client = client or LLMClient()
    if client.available:
        try:
            return llm_narrative(report, client)
        except Exception:
            pass
    return template_narrative(report)

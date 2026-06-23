"""Turn a natural-language prompt into a structured :class:`OptimizationRequest`.

Two strategies, same output contract:

* :func:`heuristic_parse` -- deterministic, dependency-free regex/keyword
  extraction. Always available; powers offline and CI runs.
* :func:`llm_parse` -- Claude tool-use extraction for messier prose. Used only
  when an API key is present.

:func:`parse_prompt` picks the LLM when available and falls back to heuristics,
so callers get a request either way.
"""

from __future__ import annotations

import re

from .llm import LLMClient
from .schema import OptimizationRequest, RiskProfile

# Common company-name -> ticker aliases so plain-English prompts resolve.
_ALIASES = {
    "APPLE": "AAPL",
    "MICROSOFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "AMAZON": "AMZN",
    "NVIDIA": "NVDA",
    "META": "META",
    "FACEBOOK": "META",
    "TESLA": "TSLA",
    "NETFLIX": "NFLX",
    "INTEL": "INTC",
    "AMD": "AMD",
}

# Words that look like tickers (all caps, short) but are not.
_STOPWORDS = {
    "I",
    "A",
    "AN",
    "THE",
    "AND",
    "OR",
    "ETF",
    "USD",
    "AI",
    "IPO",
    "CEO",
    "GDP",
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "USA",
    "US",
}

_PARSE_TOOL = {
    "name": "submit_portfolio_request",
    "description": "Record the structured portfolio optimisation request "
    "extracted from the user's prompt.",
    "input_schema": {
        "type": "object",
        "properties": {
            "tickers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Uppercase stock ticker symbols to consider.",
            },
            "risk_profile": {
                "type": "string",
                "enum": ["conservative", "balanced", "aggressive"],
                "description": "Risk appetite implied by the prompt. "
                "'minimise risk' => conservative, 'maximise return' => aggressive.",
            },
            "budget": {
                "type": ["integer", "null"],
                "description": "Number of assets to hold, if specified; else null.",
            },
            "lookback_days": {
                "type": "integer",
                "description": "Trading-day window for estimating return/risk. "
                "Default 30 if unspecified.",
            },
            "notes": {
                "type": "string",
                "description": "Brief note on any assumptions made.",
            },
        },
        "required": ["tickers", "risk_profile", "lookback_days"],
    },
}

_PARSE_SYSTEM = (
    "You convert a portfolio manager's plain-English request into a structured "
    "optimisation spec. Extract only what is stated or clearly implied. Resolve "
    "company names to tickers. Do not invent tickers that are not referenced. "
    "If risk preference is ambiguous, choose 'balanced'."
)


def heuristic_parse(prompt: str) -> OptimizationRequest:
    """Extract a request using keywords and regex. Always available."""
    upper = prompt.upper()

    # --- tickers -------------------------------------------------------------
    # Match case-sensitively against the ORIGINAL text: real tickers are written
    # in caps (AAPL), whereas ordinary words are not, which keeps English words
    # out of the candidate set.
    tickers: list[str] = []
    for token in re.findall(r"\b[A-Z]{1,5}\b", prompt):
        if token in _STOPWORDS:
            continue
        tickers.append(token)
    # Resolve aliases from the original-case prompt too.
    for name, ticker in _ALIASES.items():
        if re.search(rf"\b{name}\b", upper):
            tickers.append(ticker)
    # De-duplicate, preserve order.
    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        raise ValueError(
            "Could not find any ticker symbols in the prompt. "
            "Mention symbols like AAPL, MSFT, NVDA."
        )

    # --- risk profile --------------------------------------------------------
    risk = RiskProfile.BALANCED
    # Stems (minimi[sz]) match minimise/minimize/minimising/minimizing, etc.
    if re.search(
        r"\b(minimi[sz]|low.risk|low risk|reduce|conservativ|safe|defensive)", upper, re.I
    ):
        risk = RiskProfile.CONSERVATIVE
    if re.search(r"\b(maximi[sz]|aggressiv|high.?growth|high return)", upper, re.I):
        risk = RiskProfile.AGGRESSIVE

    # --- budget (number of assets) ------------------------------------------
    budget: int | None = None
    m = re.search(r"\b(?:pick|select|choose|hold|top)\s+(\d+)\b", prompt, re.I)
    if m:
        budget = int(m.group(1))
    else:
        m = re.search(r"\b(\d+)\s+(?:assets?|stocks?|positions?|names?)\b", prompt, re.I)
        # Only treat this as a budget if it does not name the universe size.
        if m and not re.search(r"\b(?:from|of|these)\b.*" + re.escape(m.group(0)), prompt, re.I):
            budget = int(m.group(1))

    # --- lookback window -----------------------------------------------------
    lookback = 30
    m = re.search(r"\b(?:last|past|previous|trailing)\s+(\d+)\s*(day|week|month)", prompt, re.I)
    if m:
        value, unit = int(m.group(1)), m.group(2).lower()
        lookback = value * {"day": 1, "week": 5, "month": 21}[unit]

    return OptimizationRequest(
        tickers=tickers,
        risk_profile=risk,
        budget=budget,
        lookback_days=lookback,
        notes="Parsed by built-in heuristic extractor.",
    )


def llm_parse(prompt: str, client: LLMClient) -> OptimizationRequest:
    """Extract a request via Claude tool use."""
    data = client.extract(_PARSE_SYSTEM, prompt, _PARSE_TOOL)
    return OptimizationRequest(
        tickers=list(data.get("tickers", [])),
        risk_profile=data.get("risk_profile", "balanced"),
        budget=data.get("budget"),
        lookback_days=int(data.get("lookback_days", 30)),
        notes=data.get("notes", "Parsed by Claude."),
    )


def parse_prompt(prompt: str, client: LLMClient | None = None) -> OptimizationRequest:
    """Parse ``prompt``, preferring the LLM when available."""
    client = client or LLMClient()
    if client.available:
        try:
            return llm_parse(prompt, client)
        except Exception:
            # Never fail the run because the API hiccuped; degrade gracefully.
            pass
    return heuristic_parse(prompt)

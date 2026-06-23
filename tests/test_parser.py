import pytest

from qpc.agent import heuristic_parse
from qpc.agent.schema import RiskProfile


def test_extracts_tickers_and_risk():
    req = heuristic_parse(
        "Build an optimal portfolio from these 5 tech stocks AAPL, MSFT, "
        "NVDA, AMZN, TSLA, minimising risk based on the last 30 days of "
        "market volatility."
    )
    assert set(req.tickers) == {"AAPL", "MSFT", "NVDA", "AMZN", "TSLA"}
    assert req.risk_profile is RiskProfile.CONSERVATIVE
    assert req.lookback_days == 30


def test_resolves_company_names():
    req = heuristic_parse("Compare Apple and Microsoft and Nvidia, pick 2.")
    assert set(req.tickers) == {"AAPL", "MSFT", "NVDA"}
    assert req.budget == 2


def test_aggressive_profile_and_month_window():
    req = heuristic_parse("Maximise returns across NVDA, AMD, INTC over the past 3 months.")
    assert req.risk_profile is RiskProfile.AGGRESSIVE
    assert req.lookback_days == 63  # 3 * 21 trading days


def test_default_budget_is_half_universe():
    req = heuristic_parse("Optimise AAPL MSFT NVDA AMZN.")
    assert req.budget == 2  # round(4/2)


def test_no_tickers_raises():
    with pytest.raises(ValueError):
        heuristic_parse("Please build me a nice safe portfolio.")

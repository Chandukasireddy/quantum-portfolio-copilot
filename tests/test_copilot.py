"""End-to-end test of the full pipeline on deterministic synthetic data."""

import pytest

from qpc import QuantumCopilot

pytest.importorskip("qiskit")


def test_end_to_end_offline():
    copilot = QuantumCopilot(data_source="synthetic", qaoa_reps=2, seed=42)
    report = copilot.run(
        "Build a low-risk portfolio of 2 from AAPL, MSFT, NVDA, AMZN, TSLA using the last 30 days."
    )

    # Structural guarantees.
    assert len(report.selected_tickers) == 2
    assert set(report.selected_tickers).issubset({"AAPL", "MSFT", "NVDA", "AMZN", "TSLA"})
    assert report.weights
    assert pytest.approx(sum(report.weights.values()), abs=1e-9) == 1.0
    assert report.narrative  # template narrative is always produced

    # On a 5-asset instance QAOA should match the exact optimum.
    assert report.matches_optimum
    assert "synthetic" in report.data_source


def test_solve_is_reproducible():
    copilot = QuantumCopilot(data_source="synthetic", seed=42)
    prompt = "Pick 3 of AAPL MSFT NVDA AMZN TSLA, balanced, last 20 days."
    a = copilot.run(prompt)
    b = copilot.run(prompt)
    assert a.selected_tickers == b.selected_tickers
    assert a.expected_return == pytest.approx(b.expected_return)

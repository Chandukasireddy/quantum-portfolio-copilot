import numpy as np
import pytest

from qpc.finance import PortfolioProblem


def make_problem(budget=None, q=0.5, penalty=None):
    mu = np.array([0.02, 0.01, 0.015])
    sigma = np.array(
        [
            [0.10, 0.02, 0.01],
            [0.02, 0.12, 0.03],
            [0.01, 0.03, 0.09],
        ]
    )
    return PortfolioProblem(
        tickers=["A", "B", "C"],
        expected_returns=mu,
        covariance=sigma,
        risk_aversion=q,
        budget=budget,
        penalty=penalty,
    )


def test_qubo_is_symmetric():
    Q, _ = make_problem(budget=2).to_qubo()
    assert np.allclose(Q, Q.T)


def test_cost_matches_manual_unconstrained():
    p = make_problem(budget=None, q=0.5)
    x = np.array([1.0, 0.0, 1.0])
    # C = q xΣx - μx  (no penalty)
    expected = 0.5 * (x @ p.covariance @ x) - p.expected_returns @ x
    assert p.cost(x) == pytest.approx(expected)


def test_budget_penalty_prefers_correct_cardinality():
    # With a strong penalty, any selection not holding exactly `budget` assets
    # must cost more than the best feasible one.
    p = make_problem(budget=2, q=0.5, penalty=100.0)
    feasible = p.cost(np.array([1.0, 1.0, 0.0]))
    too_few = p.cost(np.array([1.0, 0.0, 0.0]))
    too_many = p.cost(np.array([1.0, 1.0, 1.0]))
    assert feasible < too_few
    assert feasible < too_many


def test_invalid_shapes_rejected():
    with pytest.raises(ValueError):
        PortfolioProblem(
            tickers=["A", "B"],
            expected_returns=np.array([0.01]),
            covariance=np.eye(2),
        )


def test_invalid_budget_rejected():
    with pytest.raises(ValueError):
        make_problem(budget=5)

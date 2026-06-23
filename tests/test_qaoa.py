import numpy as np
import pytest

from qpc.finance import PortfolioProblem, brute_force
from qpc.quantum import solve_qaoa

pytest.importorskip("qiskit")


def small_problem(seed=1):
    rng = np.random.default_rng(seed)
    n = 4
    mu = rng.uniform(0.005, 0.03, size=n)
    A = rng.normal(size=(n, n))
    sigma = A @ A.T / n + np.eye(n) * 0.05
    return PortfolioProblem(
        tickers=[f"S{i}" for i in range(n)],
        expected_returns=mu,
        covariance=sigma,
        risk_aversion=0.5,
        budget=2,
    )


def test_qaoa_finds_global_optimum_small():
    problem = small_problem()
    Q, offset = problem.to_qubo()
    exact = brute_force(problem, respect_budget=False)
    result = solve_qaoa(Q, offset, reps=2, seed=7)
    # QAOA scores candidates with the true cost, so on a 4-qubit problem it
    # should recover the exact optimum.
    assert result.cost == pytest.approx(exact.cost, abs=1e-6)
    assert result.bitstring == exact.bits


def test_qaoa_result_is_deterministic():
    problem = small_problem()
    Q, offset = problem.to_qubo()
    r1 = solve_qaoa(Q, offset, reps=2, seed=7)
    r2 = solve_qaoa(Q, offset, reps=2, seed=7)
    assert r1.bitstring == r2.bitstring
    assert r1.cost == pytest.approx(r2.cost)


def test_distribution_normalised():
    problem = small_problem()
    Q, offset = problem.to_qubo()
    result = solve_qaoa(Q, offset, reps=1, seed=3)
    assert sum(result.distribution.values()) == pytest.approx(1.0, abs=1e-6)

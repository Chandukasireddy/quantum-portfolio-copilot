"""A self-contained QAOA solver for QUBO/Ising problems.

The Quantum Approximate Optimization Algorithm (QAOA) prepares a parameterised
state and classically optimises its parameters to concentrate amplitude on
low-energy bitstrings. We keep circuits shallow (small ``reps``) by design --
the NISQ regime this project targets cannot afford deep circuits.

Implementation notes
--------------------
* Circuits are built with plain Qiskit gates (``rz``, ``rzz``, ``rx``); no
  dependency on the fast-moving ``qiskit-algorithms`` / primitives stack, which
  keeps the code stable across Qiskit 1.x and 2.x.
* Expectation values use exact statevector simulation -- appropriate for the
  small instances here and free of shot noise during parameter search.
* The final state is sampled by reading its probability distribution; every
  candidate bitstring is scored with the *true* QUBO cost (not the Ising
  surrogate), so the returned solution is exact for whatever it selects.

Qiskit is imported lazily inside :func:`solve_qaoa` so importing this module
never hard-requires it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ising import IsingModel, qubo_to_ising


@dataclass(frozen=True)
class QAOAResult:
    """Outcome of a QAOA run.

    Attributes
    ----------
    bitstring:
        Best binary selection found (length ``n``, index ``i`` is asset ``i``).
    cost:
        True QUBO cost of ``bitstring``.
    probability:
        Probability mass the optimised state placed on ``bitstring``.
    optimal_params:
        Optimised ``[gammas..., betas...]`` of length ``2 * reps``.
    reps:
        Number of QAOA layers (circuit depth knob).
    distribution:
        Full ``{bitstring: probability}`` map from the optimised state, useful
        for diagnostics and plotting.
    """

    bitstring: tuple[int, ...]
    cost: float
    probability: float
    optimal_params: np.ndarray
    reps: int
    distribution: dict[str, float]

    @property
    def selection(self) -> np.ndarray:
        return np.array(self.bitstring, dtype=int)


def _build_circuit(model: IsingModel, params: np.ndarray, reps: int):
    from qiskit import QuantumCircuit

    n = model.n_qubits
    gammas = params[:reps]
    betas = params[reps:]

    qc = QuantumCircuit(n)
    qc.h(range(n))  # uniform superposition
    for layer in range(reps):
        gamma = gammas[layer]
        # Cost unitary  exp(-i * gamma * H_C)
        for i, h in model.linear.items():
            qc.rz(2.0 * gamma * h, i)
        for (i, j), J in model.quadratic.items():
            qc.rzz(2.0 * gamma * J, i, j)
        # Mixer unitary  exp(-i * beta * Σ X_i)
        beta = betas[layer]
        for qubit in range(n):
            qc.rx(2.0 * beta, qubit)
    return qc


def _key_to_bits(key: str, n: int) -> tuple[int, ...]:
    # Qiskit bitstrings are little-endian: key[-1] is qubit 0.
    return tuple(int(key[n - 1 - i]) for i in range(n))


def solve_qaoa(
    Q: np.ndarray,
    offset: float = 0.0,
    reps: int = 1,
    optimizer: str = "COBYLA",
    maxiter: int = 200,
    seed: int = 7,
) -> QAOAResult:
    """Solve a QUBO with QAOA on an exact statevector simulator.

    Parameters
    ----------
    Q, offset:
        QUBO defining ``C(x) = xᵀ Q x + offset`` (see :mod:`qpc.finance`).
    reps:
        QAOA depth ``p``. Larger is more expressive but deeper; keep it small
        for NISQ-realistic circuits.
    optimizer:
        Any gradient-free method accepted by :func:`scipy.optimize.minimize`.
    maxiter:
        Iteration budget for the classical optimiser.
    seed:
        Seeds the deterministic parameter initialisation for reproducibility.
    """
    from qiskit.quantum_info import Statevector
    from scipy.optimize import minimize

    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    model = qubo_to_ising(Q, offset)
    hamiltonian = model.to_sparse_pauli_op()

    def expectation(params: np.ndarray) -> float:
        state = Statevector(_build_circuit(model, params, reps))
        return float(np.real(state.expectation_value(hamiltonian)))

    # Deterministic, spread-out initial angles keep runs reproducible.
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, np.pi, size=2 * reps)

    res = minimize(
        expectation,
        x0,
        method=optimizer,
        options={"maxiter": maxiter},
    )

    final_state = Statevector(_build_circuit(model, res.x, reps))
    dist = final_state.probabilities_dict()

    # Score every sampled bitstring with the true QUBO cost and keep the best.
    best_bits: tuple[int, ...] | None = None
    best_cost = np.inf
    for key, prob in dist.items():
        if prob < 1e-12:
            continue
        bits = _key_to_bits(key, n)
        x = np.array(bits, dtype=float)
        cost = float(x @ Q @ x + offset)
        if cost < best_cost:
            best_cost = cost
            best_bits = bits

    assert best_bits is not None  # distribution is never empty
    best_key = "".join(str(b) for b in reversed(best_bits))
    return QAOAResult(
        bitstring=best_bits,
        cost=best_cost,
        probability=float(dist.get(best_key, 0.0)),
        optimal_params=np.asarray(res.x, dtype=float),
        reps=reps,
        distribution={k: float(v) for k, v in dist.items()},
    )

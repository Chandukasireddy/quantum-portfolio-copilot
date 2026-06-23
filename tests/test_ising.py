import itertools

import numpy as np
import pytest

from qpc.quantum.ising import qubo_to_ising


def random_qubo(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, n))
    return 0.5 * (M + M.T)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_ising_energy_matches_qubo_cost(n):
    """The Ising energy of spin z must equal the QUBO cost of x=(1-z)/2."""
    Q = random_qubo(n, seed=n)
    offset = 1.23
    model = qubo_to_ising(Q, offset)

    for bits in itertools.product((0, 1), repeat=n):
        x = np.array(bits, dtype=float)
        z = 1.0 - 2.0 * x  # x=0 -> +1, x=1 -> -1
        qubo_cost = x @ Q @ x + offset
        assert model.energy(z) == pytest.approx(qubo_cost, abs=1e-9)


def test_sparse_pauli_op_diagonal_matches_energy():
    qiskit = pytest.importorskip("qiskit")  # noqa: F841
    from qiskit.quantum_info import Statevector

    n = 3
    Q = random_qubo(n, seed=5)
    model = qubo_to_ising(Q, 0.0)
    op = model.to_sparse_pauli_op()

    # For each computational basis state, <b|H|b> must equal the Ising energy.
    for bits in itertools.product((0, 1), repeat=n):
        # Qiskit is little-endian: qubit 0 is the rightmost character.
        label = "".join(str(b) for b in reversed(bits))
        state = Statevector.from_label(label)
        energy = float(np.real(state.expectation_value(op)))
        z = np.array([1.0 - 2.0 * b for b in bits])
        assert energy == pytest.approx(model.energy(z), abs=1e-9)

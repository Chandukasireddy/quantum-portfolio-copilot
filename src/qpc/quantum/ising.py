"""Map a QUBO matrix onto an Ising Hamiltonian.

QAOA optimises over spin variables ``z_i in {-1, +1}`` (eigenvalues of the
Pauli-Z operator), while the portfolio model is written over binaries
``x_i in {0, 1}``. The substitution ``x_i = (1 - z_i) / 2`` turns the QUBO

    C(x) = Σ_ij Q_ij x_i x_j

into

    H(z) = offset + Σ_i h_i Z_i + Σ_{i<j} J_ij Z_i Z_j

This module derives ``h``, ``J`` and the energy offset, and exposes the
Hamiltonian both as a backend-agnostic dataclass and as a Qiskit
``SparsePauliOp`` (imported lazily so the rest of the package works without
Qiskit installed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class IsingModel:
    """A diagonal Ising Hamiltonian over ``n`` qubits.

    Attributes
    ----------
    n_qubits:
        Number of spins / qubits.
    linear:
        ``{i: h_i}`` single-qubit Z coefficients (zeros omitted).
    quadratic:
        ``{(i, j): J_ij}`` two-qubit ZZ coefficients with ``i < j`` (zeros
        omitted).
    offset:
        Constant energy shift mapping Ising energies back to QUBO cost.
    """

    n_qubits: int
    linear: dict[int, float] = field(default_factory=dict)
    quadratic: dict[tuple[int, int], float] = field(default_factory=dict)
    offset: float = 0.0

    def energy(self, spins: np.ndarray) -> float:
        """Energy of a ``+1/-1`` spin configuration (for validation/tests)."""
        z = np.asarray(spins, dtype=float)
        e = self.offset
        for i, h in self.linear.items():
            e += h * z[i]
        for (i, j), J in self.quadratic.items():
            e += J * z[i] * z[j]
        return float(e)

    def to_sparse_pauli_op(self):
        """Return an equivalent Qiskit ``SparsePauliOp`` (lazy import)."""
        from qiskit.quantum_info import SparsePauliOp

        n = self.n_qubits
        labels: list[str] = []
        coeffs: list[float] = []

        if abs(self.offset) > 0:
            labels.append("I" * n)
            coeffs.append(self.offset)

        for i, h in self.linear.items():
            if h == 0:
                continue
            labels.append(_pauli_label(n, {i: "Z"}))
            coeffs.append(h)

        for (i, j), J in self.quadratic.items():
            if J == 0:
                continue
            labels.append(_pauli_label(n, {i: "Z", j: "Z"}))
            coeffs.append(J)

        if not labels:  # fully trivial Hamiltonian
            labels.append("I" * n)
            coeffs.append(0.0)

        return SparsePauliOp(labels, coeffs=np.array(coeffs, dtype=complex))


def _pauli_label(n: int, ops: dict[int, str]) -> str:
    """Build a Qiskit Pauli label string (qubit 0 is the rightmost char)."""
    chars = ["I"] * n
    for qubit, op in ops.items():
        chars[n - 1 - qubit] = op
    return "".join(chars)


def qubo_to_ising(Q: np.ndarray, offset: float = 0.0) -> IsingModel:
    """Convert a symmetric QUBO matrix to an :class:`IsingModel`.

    Derivation (with ``x_i = (1 - z_i)/2`` and symmetric ``Q``)::

        h_i      = -1/2 * Σ_j Q_ij
        J_ij     =  1/2 * Q_ij                 (i < j)
        ising_offset = 1/4 * Σ_ij Q_ij + 1/4 * Σ_i Q_ii + offset
    """
    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    if Q.shape != (n, n):
        raise ValueError(f"Q must be square, got {Q.shape}")

    Qs = 0.5 * (Q + Q.T)  # enforce symmetry

    linear: dict[int, float] = {}
    for i in range(n):
        h = -0.5 * Qs[i, :].sum()
        if h != 0:
            linear[i] = float(h)

    quadratic: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            J = 0.5 * Qs[i, j]
            if J != 0:
                quadratic[(i, j)] = float(J)

    ising_offset = 0.25 * Qs.sum() + 0.25 * np.trace(Qs) + offset
    return IsingModel(
        n_qubits=n,
        linear=linear,
        quadratic=quadratic,
        offset=float(ising_offset),
    )

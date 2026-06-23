"""Quantum layer: QUBO -> Ising mapping and the QAOA solver."""

from .ising import IsingModel, qubo_to_ising
from .qaoa import QAOAResult, solve_qaoa

__all__ = ["IsingModel", "qubo_to_ising", "QAOAResult", "solve_qaoa"]

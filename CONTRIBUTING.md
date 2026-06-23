# Contributing

Thanks for your interest in improving Quantum Portfolio Copilot.

## Getting set up

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a PR

Run the same checks CI runs:

```bash
ruff check .          # lint
ruff format .         # format
mypy src              # type-check
pytest                # tests
```

All four must pass. New behaviour needs a test; new math needs a test that pins
it against an independent computation (brute force or a manual formula) — see
`tests/test_ising.py` for the pattern.

## Design principles

These are non-negotiable for changes on the default path:

1. **Runs offline.** The pipeline must work with no API key and no network.
   Anything using Claude or live market data needs a deterministic fallback.
2. **Honest results.** QAOA output is always validated against the exact
   optimum for small instances; report the gap rather than asserting success.
3. **Stable Qiskit usage.** Stick to `QuantumCircuit`, `Statevector`, and
   `SparsePauliOp`. Avoid fast-moving primitive/algorithm APIs.
4. **Language and math stay separate.** The LLM only fills typed request
   structs; it never performs optimisation.

See [CLAUDE.md](CLAUDE.md) for the architecture and the QUBO↔Ising derivation.

## Commit style

Small, focused commits with imperative subject lines (e.g. "Add sector-cap
constraint to QUBO"). Reference issues where relevant.

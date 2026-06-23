# CLAUDE.md

Guidance for AI assistants (and humans) working in this repository.

## What this project is

`quantum-portfolio-copilot` is a hybrid classical/quantum agent that converts a
natural-language portfolio request into a QAOA optimisation and a readable
strategy. The core idea is the **translation layer** between a finance question
and a quantum solver — parsing intent, formulating the cost function, running a
shallow circuit, and reporting honestly against a classical baseline.

The single most important design principle: **the project must run end-to-end
with no API key and no network.** Every stage that *can* use an external service
(Claude for language, yfinance for data) has a deterministic fallback. Do not
introduce changes that make an external dependency mandatory on the default
path.

## Architecture

The pipeline is a straight line; each stage has a typed input and output.

```
prompt → parse → OptimizationRequest → load data → PortfolioProblem
       → QUBO → Ising → QAOA → QAOAResult → validate vs exact → StrategyReport → narrate
```

Module map (`src/qpc/`):

| Module | Responsibility | Key types |
| --- | --- | --- |
| `data/market.py` | prices → returns/covariance; synthetic generator | `MarketData` |
| `finance/problem.py` | mean–variance + cardinality → QUBO | `PortfolioProblem` |
| `finance/classical.py` | exact brute-force solver (validation) | `Selection` |
| `finance/metrics.py` | equal-weight return/vol/Sharpe | `PortfolioMetrics` |
| `quantum/ising.py` | QUBO ↔ Ising, Qiskit `SparsePauliOp` | `IsingModel` |
| `quantum/qaoa.py` | QAOA state-vector solver | `QAOAResult` |
| `agent/schema.py` | typed request/report contracts | `OptimizationRequest`, `StrategyReport` |
| `agent/parser.py` | NL → request (LLM + heuristic) | — |
| `agent/explain.py` | result → prose (LLM + template) | — |
| `agent/llm.py` | minimal Claude wrapper | `LLMClient` |
| `agent/copilot.py` | orchestrates the whole pipeline | `QuantumCopilot` |

## Conventions

- **Boundaries are dataclasses.** The LLM only ever fills a small validated
  struct (`OptimizationRequest`); it never performs the optimisation. Keep that
  separation — math stays in `finance/` and `quantum/`, language stays in
  `agent/`.
- **Determinism.** Seeds flow through `synthetic_prices`, `solve_qaoa`, and
  `QuantumCopilot`. Tests rely on reproducibility; preserve it.
- **Honesty over hype.** Always compare QAOA against the exact optimum for small
  instances and report the gap. Do not claim a circuit "worked" without scoring
  it against ground truth.
- **Qiskit stability.** `quantum/` uses only plain Qiskit primitives
  (`QuantumCircuit`, `Statevector`, `SparsePauliOp`) to stay compatible across
  Qiskit 1.x/2.x. Avoid `qiskit-algorithms` / fast-moving primitive APIs.
- **Lazy heavy imports.** Qiskit, anthropic, and yfinance are imported inside
  functions or guarded by `available`/`importorskip`, so importing the package
  is cheap and the non-quantum tests run without them.

## The math (so changes stay correct)

QUBO cost: `C(x) = q·xᵀΣx − μᵀx + λ(Σx_i − B)²`, minimised over `x ∈ {0,1}ⁿ`.

QUBO → Ising via `x_i = (1 − z_i)/2`, giving (for symmetric `Q`):

```
h_i  = −½ Σ_j Q_ij                  (Z_i coefficient)
J_ij =  ½ Q_ij        (i < j)       (Z_i Z_j coefficient)
offset = ¼ ΣᵢⱼQ_ij + ¼ ΣᵢQ_ii + qubo_offset
```

`tests/test_ising.py` verifies Ising energy == QUBO cost for all bitstrings. If
you touch the mapping or the QUBO build, that test is the guardrail.

## Claude API usage

`agent/llm.py` is the only place that calls Anthropic. Default model is
`claude-sonnet-4-6` (override with `QPC_MODEL`). Parsing uses one forced
tool-use call; narration uses one text call. Keep this wrapper minimal — do not
pull in a heavier agent framework. When adding LLM-dependent behaviour, always
provide the deterministic fallback alongside it.

## Testing

```bash
pytest            # full suite
ruff check .      # lint
mypy src          # types
```

Quantum tests `pytest.importorskip("qiskit")` so the suite still runs in a
minimal environment. New features need a test; new math needs a test that pins
it against an independent computation (brute force, manual formula).

## Things to be careful about

- Qiskit bitstrings are **little-endian** (`key[-1]` is qubit 0). Conversions
  live in `qaoa.py` (`_key_to_bits`) and `ising.py` (`_pauli_label`) — keep them
  consistent.
- The cardinality penalty `λ` defaults to a scale derived from the problem; a
  too-small `λ` lets QAOA violate the budget. `effective_penalty()` is the knob.
- `brute_force` is exponential and capped at 24 assets by design. Don't call it
  on large universes.

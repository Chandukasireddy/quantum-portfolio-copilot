# Quantum Portfolio Copilot

A hybrid classical/quantum agent that turns a plain-English portfolio brief into
a **QAOA** optimisation and a readable strategy summary.

> *"Build a low-risk portfolio of 2 from AAPL, MSFT, NVDA, AMZN and TSLA, based
> on the last 30 days of market volatility."*

The copilot parses that sentence into a structured optimisation problem,
formulates it as a QUBO (mean–variance selection with a cardinality
constraint), solves it with the Quantum Approximate Optimization Algorithm on a
state-vector simulator, validates the result against an exact solver, and writes
the answer back in plain English.

It is built to **run end-to-end with no API key and no network access** — the
language layer and the market-data layer both have deterministic fallbacks — so
the repository is reproducible out of the box and easy to extend.

---

## Why this exists

Portfolio managers understand risk and return; they generally do not write
quantum circuits. The interesting engineering problem is the *translation layer*
between a finance question and a quantum processing unit: parsing intent,
formulating the right cost function, keeping circuits shallow enough to be
NISQ-realistic, and reporting results honestly against a classical baseline.

This project is a clean, well-tested reference implementation of that layer. It
is deliberately small and readable rather than a framework.

---

## How it works

```
  natural-language prompt
          │
          ▼
  ┌───────────────┐   LLM (Claude) or built-in heuristic
  │  parse intent │ ─────────────────────────────────────►  OptimizationRequest
  └───────────────┘                                          (tickers, risk, budget, window)
          │
          ▼
  ┌───────────────┐   yfinance or deterministic synthetic
  │  market data  │ ─────────────────────────────────────►  μ (returns), Σ (covariance)
  └───────────────┘
          │
          ▼
  ┌───────────────┐   mean–variance + cardinality penalty
  │  formulate    │ ─────────────────────────────────────►  QUBO  →  Ising Hamiltonian
  └───────────────┘
          │
          ▼
  ┌───────────────┐   shallow QAOA on a state-vector sim
  │  solve (QAOA) │ ─────────────────────────────────────►  selected assets
  └───────────────┘
          │
          ▼
  ┌───────────────┐   brute-force exact optimum (small n)
  │  validate     │ ─────────────────────────────────────►  optimality gap
  └───────────────┘
          │
          ▼
  ┌───────────────┐   LLM (Claude) or template
  │  narrate      │ ─────────────────────────────────────►  StrategyReport + prose
  └───────────────┘
```

### The optimisation model

Each asset gets one binary variable `x_i ∈ {0, 1}` (hold or don't). We minimise

```
C(x) = q · xᵀ Σ x  −  μᵀ x  +  λ (Σ x_i − B)²
```

| Term | Meaning |
| --- | --- |
| `q · xᵀ Σ x` | risk (portfolio variance), weighted by risk-aversion `q` |
| `μᵀ x` | expected return (rewarded, hence the minus sign) |
| `λ (Σ x_i − B)²` | penalty enforcing a budget of `B` held assets |

Because `x_i² = x_i` for binaries, this is exactly a **QUBO**. We map it to an
**Ising Hamiltonian** with `x_i = (1 − z_i)/2` and hand it to QAOA. The
derivation lives in [`ising.py`](src/qpc/quantum/ising.py) and is checked against
brute force in [`tests/test_ising.py`](tests/test_ising.py).

### NISQ-friendly by design

QAOA depth (`reps`) is a first-class knob and defaults to a small value. The
solver uses exact state-vector expectation values during the classical parameter
search (no shot noise), then scores sampled bitstrings with the *true* QUBO cost
— so whatever it returns is exactly evaluated, and every run is compared to the
classical optimum instead of being assumed correct.

---

## Install

```bash
git clone https://github.com/chandukasireddy/quantum-portfolio-copilot.git
cd quantum-portfolio-copilot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .                 # core (numpy, scipy, pandas, qiskit)
pip install -e ".[all]"          # + live data (yfinance) and Claude (anthropic)
pip install -e ".[dev]"          # + test / lint / type-check tooling
```

Requires Python 3.10+.

---

## Usage

### Command line

```bash
# Offline & deterministic (synthetic data, heuristic parser):
qpc optimize --source synthetic \
  "Build a low-risk portfolio of 2 from AAPL, MSFT, NVDA, AMZN, TSLA over the last 30 days"
```

```
  Quantum Portfolio Copilot
  ------------------------------------------------
  Universe      : AAPL, MSFT, NVDA, AMZN, TSLA
  Risk profile  : conservative (q=1)
  Lookback      : 30 trading days
  Data source   : synthetic (yfinance unavailable)
  QAOA depth    : 2 layer(s)

  Selected      : MSFT, AMZN
  Weights       : MSFT 50%, AMZN 50%
  Exp. return   : 0.1043% / period
  Volatility    : 0.8971% / period
  Sharpe        : 0.12

  QAOA cost     : -0.00214
  Exact optimum : -0.00214  (matched)

  Strategy
  ------------------------------------------------
  Selected 2 of 5 assets: MSFT, AMZN. Objective: conservative ...
```

Flags: `--source {auto,synthetic,yfinance}`, `--reps N` (QAOA depth),
`--seed N`, `--json`, `--verbose`. Run `qpc optimize --help` for details.

### Python

```python
from qpc import QuantumCopilot

copilot = QuantumCopilot(data_source="synthetic", qaoa_reps=2)
report = copilot.run("Pick 2 of AAPL, MSFT, NVDA, minimising risk.")

print(report.selected_tickers)   # ['MSFT', 'AMZN']
print(report.sharpe)             # 0.12
print(report.matches_optimum)    # True
print(report.narrative)          # human-readable summary
```

You can also skip the language layer and drive the solver directly with an
`OptimizationRequest`, or call `solve_qaoa(Q, offset)` on any QUBO of your own.
See [`examples/`](examples/).

---

## Enabling the language and live-data layers

Both are optional. Without them the copilot uses a deterministic keyword parser
and template narrator, and synthetic price data.

```bash
cp .env.example .env
# edit .env:
#   ANTHROPIC_API_KEY=sk-ant-...
#   QPC_MODEL=claude-sonnet-4-6   (optional override)

pip install -e ".[all]"
qpc optimize --source yfinance "Low-risk 3 of AAPL MSFT NVDA AMZN TSLA, last 60 days"
```

When `ANTHROPIC_API_KEY` is set, Claude handles messier prompts (company names,
implicit constraints) via a single forced tool-use call, and writes the strategy
narrative. If the API call fails for any reason, the run degrades to the
built-in path rather than erroring.

---

## Development

```bash
pip install -e ".[dev]"

pytest                # run the test suite
ruff check .          # lint
ruff format .         # format
mypy src              # type-check
```

CI runs the same checks on every push — see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

### Project layout

```
src/qpc/
├── data/        market data: yfinance + deterministic synthetic generator
├── finance/     QUBO formulation, exact solver, performance metrics
├── quantum/     QUBO→Ising mapping, QAOA solver (Qiskit state-vector)
├── agent/       parsing, narration, Claude wrapper, orchestrator
└── cli.py       command-line entry point
```

---

## Scope & honest limitations

- **Selection, not weighting.** Output is an equal-weight portfolio over the
  chosen assets. Continuous mean–variance weighting is a natural next step.
- **Simulation, not hardware.** QAOA runs on an exact state-vector simulator.
  The Ising operator is hardware-agnostic, so pointing it at a real backend is a
  contained change, but noise and transpilation are not modelled here.
- **Small instances.** The exact-solver validation is exponential and capped at
  ~24 assets. QAOA itself is meant for the same small/medium regime on NISQ
  devices.
- **Not investment advice.** This is research/engineering software. Estimates
  are based on historical or synthetic data and come with no guarantees.

## Roadmap

- [ ] Continuous weight optimisation (post-selection mean–variance).
- [ ] Real-backend execution via Qiskit primitives with shot-based sampling.
- [ ] Warm-start QAOA and parameter transfer across reps.
- [ ] Additional constraints (sector caps, turnover, long/short).

## License

[MIT](LICENSE).

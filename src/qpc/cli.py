"""Command-line interface for the Quantum Copilot.

Examples
--------
Optimise from a natural-language prompt::

    qpc optimize "Build a low-risk portfolio of 2 from AAPL, MSFT, NVDA, AMZN"

Force synthetic (offline, deterministic) data and JSON output::

    qpc optimize --source synthetic --json "Pick 3 of AAPL MSFT NVDA TSLA AMZN"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import __version__
from .agent import QuantumCopilot
from .agent.schema import StrategyReport


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qpc",
        description="Hybrid LLM + QAOA portfolio optimiser (Quantum Copilot).",
    )
    parser.add_argument("--version", action="version", version=f"qpc {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    opt = sub.add_parser("optimize", help="Optimise a portfolio from a prompt.")
    opt.add_argument("prompt", help="Natural-language portfolio request.")
    opt.add_argument(
        "--source",
        choices=["auto", "synthetic", "yfinance"],
        default="auto",
        help="Market data source (default: auto, falls back to synthetic).",
    )
    opt.add_argument(
        "--reps", type=int, default=2, help="QAOA circuit depth / layers (default: 2)."
    )
    opt.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    opt.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    opt.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")

    return parser


def _render_human(report: StrategyReport) -> str:
    r = report
    lines = [
        "",
        "  Quantum Portfolio Copilot",
        "  " + "-" * 48,
        f"  Universe      : {', '.join(r.request.tickers)}",
        f"  Risk profile  : {r.request.risk_profile.value} (q={r.request.risk_aversion:g})",
        f"  Lookback      : {r.request.lookback_days} trading days",
        f"  Data source   : {r.data_source}",
        f"  QAOA depth    : {r.qaoa_reps} layer(s)",
        "",
        f"  Selected      : {', '.join(r.selected_tickers) or '(none)'}",
        "  Weights       : " + ", ".join(f"{k} {v:.0%}" for k, v in r.weights.items()),
        f"  Exp. return   : {r.expected_return:.4%} / period",
        f"  Volatility    : {r.volatility:.4%} / period",
        f"  Sharpe        : {r.sharpe:.2f}",
        "",
        f"  QAOA cost     : {r.quantum_cost:.5f}",
        f"  Exact optimum : {r.optimal_cost:.5f}"
        + ("  (matched)" if r.matches_optimum else f"  (gap {r.optimality_gap:.5f})"),
        "",
        "  Strategy",
        "  " + "-" * 48,
    ]
    # Wrap the narrative to a readable width.
    import textwrap

    lines += ["  " + line for line in textwrap.wrap(r.narrative, width=72)]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    if args.command == "optimize":
        copilot = QuantumCopilot(data_source=args.source, qaoa_reps=args.reps, seed=args.seed)
        try:
            report = copilot.run(args.prompt)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_render_human(report))
        return 0

    return 1  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

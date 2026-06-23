"""Market data: load prices, derive returns and covariance.

Two sources are supported:

* **Live** -- daily adjusted closes via ``yfinance`` (optional dependency).
* **Synthetic** -- a deterministic, seeded generator of correlated price paths.

The synthetic source is the default fallback so the whole pipeline runs offline
and reproducibly (CI, demos, tests) without network access or API keys. Returns
and covariance are computed identically regardless of source, so the quantum
pipeline downstream cannot tell them apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketData:
    """Per-period return statistics for a set of tickers.

    ``expected_returns`` and ``covariance`` are in the same (per-period) units
    as the underlying returns -- typically daily log returns.
    """

    tickers: list[str]
    expected_returns: np.ndarray
    covariance: np.ndarray
    lookback_days: int
    source: str

    @property
    def n_assets(self) -> int:
        return len(self.tickers)


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns from a price frame (columns = tickers)."""
    if prices.isna().all().any():
        raise ValueError("Price frame contains a column with no data.")
    return np.log(prices / prices.shift(1)).dropna(how="any")


def stats_from_returns(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Expected returns (mean) and covariance from a returns frame."""
    mu = returns.mean().to_numpy()
    sigma = returns.cov().to_numpy()
    # Guard against a singular covariance for tiny samples.
    sigma = sigma + 1e-9 * np.eye(sigma.shape[0])
    return mu, sigma


def synthetic_prices(
    tickers: list[str],
    lookback_days: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic correlated price paths for ``tickers``.

    Each asset gets a small idiosyncratic drift and volatility, plus exposure
    to a shared market factor so the covariance matrix is non-trivial (and the
    optimisation has something interesting to do).
    """
    rng = np.random.default_rng(seed)
    n = len(tickers)
    days = lookback_days + 1  # +1 so returns have `lookback_days` rows

    drift = rng.normal(0.0005, 0.0004, size=n)
    vol = rng.uniform(0.01, 0.03, size=n)
    market_beta = rng.uniform(0.4, 1.2, size=n)

    market = rng.normal(0.0003, 0.012, size=days)
    idio = rng.normal(0.0, 1.0, size=(days, n)) * vol
    daily_returns = drift + market_beta * market[:, None] + idio

    log_prices = np.cumsum(daily_returns, axis=0)
    prices = 100.0 * np.exp(log_prices)
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame(prices, columns=tickers, index=index)


def load_prices_yfinance(tickers: list[str], lookback_days: int) -> pd.DataFrame:
    """Fetch adjusted closes via yfinance. Raises if unavailable."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "yfinance is not installed. Install the 'live' extra "
            "(`pip install quantum-portfolio-copilot[live]`) or use synthetic data."
        ) from exc

    # Pad the window so we still have ~lookback_days of trading days.
    period_days = int(lookback_days * 1.6) + 5
    raw = yf.download(
        tickers,
        period=f"{period_days}d",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:  # pragma: no cover - network dependent
        raise RuntimeError(f"yfinance returned no data for {tickers}.")

    close = raw["Close"] if "Close" in raw else raw
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close[tickers].dropna(how="any").tail(lookback_days + 1)


def load_market_data(
    tickers: list[str],
    lookback_days: int = 30,
    source: str = "auto",
    seed: int = 42,
) -> MarketData:
    """Build :class:`MarketData` for ``tickers``.

    Parameters
    ----------
    source:
        ``"synthetic"`` (deterministic, offline), ``"yfinance"`` (live), or
        ``"auto"`` which tries yfinance and silently falls back to synthetic.
    """
    if not tickers:
        raise ValueError("At least one ticker is required.")

    prices: pd.DataFrame
    resolved_source: str

    if source == "synthetic":
        prices = synthetic_prices(tickers, lookback_days, seed=seed)
        resolved_source = "synthetic"
    elif source == "yfinance":
        prices = load_prices_yfinance(tickers, lookback_days)
        resolved_source = "yfinance"
    elif source == "auto":
        try:
            prices = load_prices_yfinance(tickers, lookback_days)
            resolved_source = "yfinance"
        except Exception:
            prices = synthetic_prices(tickers, lookback_days, seed=seed)
            resolved_source = "synthetic (yfinance unavailable)"
    else:
        raise ValueError(f"Unknown source: {source!r}")

    returns = returns_from_prices(prices)
    mu, sigma = stats_from_returns(returns)
    return MarketData(
        tickers=list(tickers),
        expected_returns=mu,
        covariance=sigma,
        lookback_days=lookback_days,
        source=resolved_source,
    )

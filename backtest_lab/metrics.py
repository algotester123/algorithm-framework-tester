# -*- coding: utf-8 -*-
"""Performance metrics. All annualisation assumes daily data (252 trading days/year)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Volatility below this is treated as zero. Exact `sd == 0` is unsafe: pandas' std() of a
# constant series returns floating-point residue (~1e-19, not 0.0), which slips past an
# equality guard and yields a meaningless Sharpe on the order of 1e16.
_VOL_FLOOR = 1e-12


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate. NaN on empty input; -1.0 (total loss) if capital goes <= 0."""
    if len(returns) == 0:
        return float("nan")
    cum = float((1.0 + returns).prod())
    years = len(returns) / TRADING_DAYS
    return cum ** (1.0 / years) - 1.0 if cum > 0 else -1.0


def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio (excess-return assumed already netted).

    Returns NaN when volatility is zero or undefined. NaN means "not computable"; 0.0 is a real
    result (no reward per unit of risk) and the two must stay distinguishable downstream.
    """
    sd = returns.std()
    if not np.isfinite(sd) or sd <= _VOL_FLOOR:
        return float("nan")
    return float(returns.mean() * TRADING_DAYS / (sd * np.sqrt(TRADING_DAYS)))


def sortino(returns: pd.Series) -> float:
    """Annualised Sortino ratio — Sharpe using downside deviation only.

    Returns NaN when there is no downside (or it is undefined) — see ``sharpe`` on why this is
    NaN rather than 0.0.
    """
    downside = returns[returns < 0]
    dsd = downside.std()
    if not np.isfinite(dsd) or dsd <= _VOL_FLOOR:
        return float("nan")
    return float(returns.mean() * TRADING_DAYS / (dsd * np.sqrt(TRADING_DAYS)))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough loss as a negative fraction (e.g. -0.25 for a 25% drawdown)."""
    cum = (1.0 + returns).cumprod()
    return float((cum / cum.cummax() - 1.0).min())


def calmar(returns: pd.Series) -> float:
    """CAGR / |max drawdown|. NaN when there is no drawdown (ratio undefined)."""
    dd = max_drawdown(returns)
    return cagr(returns) / abs(dd) if dd < 0 else float("nan")


def ann_vol(returns: pd.Series) -> float:
    """Annualised volatility (standard deviation of returns, scaled by sqrt(252))."""
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def worst_month(returns: pd.Series) -> float:
    """Worst calendar-month total return. NaN on empty input."""
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    return float(monthly.min()) if len(monthly) else float("nan")


def summarize(returns: pd.Series) -> dict:
    """The standard scorecard used across the framework."""
    return {
        "cagr": cagr(returns),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_dd": max_drawdown(returns),
        "calmar": calmar(returns),
        "ann_vol": ann_vol(returns),
        "worst_month": worst_month(returns),
        "n_days": len(returns),
    }


def span(returns: pd.Series, start: str, end: str) -> pd.Series:
    """Slice a return series to [start, end] inclusive."""
    return returns[(returns.index >= pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))]


def table(named_returns: dict[str, pd.Series],
          spans: dict[str, tuple[str, str]] | None = None) -> str:
    """Fixed-width comparison table for any number of strategies across any number of spans.

    ``spans`` defaults to the full length of each series.
    """
    spans = spans or {"FULL": (None, None)}
    hdr = (f"{'variant':18} {'span':6} {'CAGR':>7} {'Sharpe':>7} {'Sortino':>8} "
           f"{'maxDD':>7} {'Calmar':>7} {'vol':>6} {'worstMo':>8}")
    lines = [hdr, "-" * len(hdr)]

    def _pct(v, width):
        """Render a fraction as a percentage, or 'n/a' when the metric is undefined."""
        return f"{'n/a':>{width}}" if not np.isfinite(v) else f"{v*100:{width-1}.1f}%"

    def _num(v, width):
        return f"{'n/a':>{width}}" if not np.isfinite(v) else f"{v:{width}.2f}"

    for name, r in named_returns.items():
        for span_name, (a, b) in spans.items():
            x = r if a is None else span(r, a, b)
            m = summarize(x)
            lines.append(
                f"{name:18} {span_name:6} {_pct(m['cagr'], 7)} {_num(m['sharpe'], 7)} "
                f"{_num(m['sortino'], 8)} {_pct(m['max_dd'], 7)} {_num(m['calmar'], 7)} "
                f"{_pct(m['ann_vol'], 6)} {_pct(m['worst_month'], 8)}")
        lines.append("")
    return "\n".join(lines)

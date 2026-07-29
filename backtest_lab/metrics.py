# -*- coding: utf-8 -*-
"""Performance metrics. All annualisation assumes daily data (252 trading days/year)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate. NaN on empty input; -1.0 (total loss) if capital goes <= 0."""
    if len(returns) == 0:
        return float("nan")
    cum = float((1.0 + returns).prod())
    years = len(returns) / TRADING_DAYS
    return cum ** (1.0 / years) - 1.0 if cum > 0 else -1.0


def _excess(returns: pd.Series, risk_free) -> pd.Series:
    """Convert raw returns to excess-of-risk-free returns.

    ``risk_free`` is an ANNUALISED rate: either a scalar (constant) or a Series aligned to the
    return index (time-varying short rate). It is de-annualised by TRADING_DAYS before
    subtraction, so passing 0.05 means "5% per year", not 5% per day.
    """
    if risk_free is None:
        return returns
    if isinstance(risk_free, pd.Series):
        rf = risk_free.reindex(returns.index)
        if rf.isna().any():
            raise ValueError("risk_free Series does not cover every return date")
    else:
        rf = float(risk_free)
    return returns - (rf / TRADING_DAYS)


def sharpe(returns: pd.Series, risk_free=0.0) -> float:
    """Annualised Sharpe ratio of returns in excess of ``risk_free`` (annualised rate).

    Defaults to 0.0 so existing results are unchanged. NaN when volatility is zero/undefined.
    """
    ex = _excess(returns, risk_free)
    sd = ex.std()
    if sd == 0 or np.isnan(sd):          # contract unchanged here; see the NaN-consistency PR
        return 0.0
    return float(ex.mean() * TRADING_DAYS / (sd * np.sqrt(TRADING_DAYS)))


def sortino(returns: pd.Series, risk_free=0.0) -> float:
    """Annualised Sortino ratio (downside deviation only) on excess returns."""
    ex = _excess(returns, risk_free)
    downside = ex[ex < 0]
    dsd = downside.std()
    if dsd == 0 or np.isnan(dsd):        # contract unchanged here; see the NaN-consistency PR
        return 0.0
    return float(ex.mean() * TRADING_DAYS / (dsd * np.sqrt(TRADING_DAYS)))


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


def summarize(returns: pd.Series, risk_free=0.0) -> dict:
    """The standard scorecard used across the framework."""
    return {
        "cagr": cagr(returns),
        "sharpe": sharpe(returns, risk_free),
        "sortino": sortino(returns, risk_free),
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
    for name, r in named_returns.items():
        for span_name, (a, b) in spans.items():
            x = r if a is None else span(r, a, b)
            m = summarize(x)
            lines.append(
                f"{name:18} {span_name:6} {m['cagr']*100:6.1f}% {m['sharpe']:7.2f} "
                f"{m['sortino']:8.2f} {m['max_dd']*100:6.1f}% {m['calmar']:7.2f} "
                f"{m['ann_vol']*100:5.1f}% {m['worst_month']*100:7.1f}%")
        lines.append("")
    return "\n".join(lines)

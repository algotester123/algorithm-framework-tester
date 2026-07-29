# -*- coding: utf-8 -*-
"""Performance metrics. All annualisation assumes daily data (252 trading days/year)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Dispersion at or below this is treated as zero when it sits in a denominator. Exact `== 0` is
# unsafe for floats: the std of a constant series is ~1e-19, not 0.0.
_VOL_FLOOR = 1e-12


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate. NaN on empty input; -1.0 (total loss) if capital goes <= 0."""
    if len(returns) == 0:
        return float("nan")
    cum = float((1.0 + returns).prod())
    years = len(returns) / TRADING_DAYS
    return cum ** (1.0 / years) - 1.0 if cum > 0 else -1.0


def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio (excess-return assumed already netted). 0.0 if zero/undefined vol."""
    sd = returns.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(returns.mean() * TRADING_DAYS / (sd * np.sqrt(TRADING_DAYS)))


def sortino(returns: pd.Series) -> float:
    """Annualised Sortino ratio — Sharpe using downside deviation only. 0.0 if no/zero downside."""
    downside = returns[returns < 0]
    dsd = downside.std()
    if dsd == 0 or np.isnan(dsd):
        return 0.0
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


def _align(returns: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Intersect two return series on their index. Raises if they do not overlap.

    Silently reindex-and-fill would be the dangerous choice here: a misaligned benchmark would
    produce confident-looking tracking error computed against zeros.
    """
    idx = returns.index.intersection(benchmark.index)
    if len(idx) == 0:
        raise ValueError("returns and benchmark share no dates — cannot compute a relative metric")
    return returns.loc[idx], benchmark.loc[idx]


def active_return(returns: pd.Series, benchmark: pd.Series) -> float:
    """Annualised mean active (excess-over-benchmark) return."""
    r, b = _align(returns, benchmark)
    return float((r - b).mean() * TRADING_DAYS)


def tracking_error(returns: pd.Series, benchmark: pd.Series) -> float:
    """Annualised standard deviation of the active return series."""
    r, b = _align(returns, benchmark)
    return float((r - b).std() * np.sqrt(TRADING_DAYS))


def information_ratio(returns: pd.Series, benchmark: pd.Series) -> float:
    """Active return / tracking error — is the deviation from the benchmark earning its risk?

    NaN when tracking error is ~zero (a strategy identical to its benchmark has no active bet,
    so the ratio is undefined rather than infinite or zero).
    """
    te = tracking_error(returns, benchmark)
    if not np.isfinite(te) or te <= _VOL_FLOOR:
        return float("nan")
    return active_return(returns, benchmark) / te


def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    """Sensitivity to the benchmark: cov(r, b) / var(b). NaN if the benchmark never moves."""
    r, b = _align(returns, benchmark)
    var_b = float(b.var())
    if not np.isfinite(var_b) or var_b <= _VOL_FLOOR ** 2:
        return float("nan")
    return float(r.cov(b) / var_b)


def up_capture(returns: pd.Series, benchmark: pd.Series) -> float:
    """Mean strategy return on benchmark-up days, divided by the mean benchmark up-day return."""
    r, b = _align(returns, benchmark)
    up = b > 0
    if not up.any() or abs(float(b[up].mean())) <= _VOL_FLOOR:
        return float("nan")
    return float(r[up].mean() / b[up].mean())


def down_capture(returns: pd.Series, benchmark: pd.Series) -> float:
    """Mean strategy return on benchmark-down days, divided by the mean benchmark down-day return.

    Below 1.0 means the strategy loses less than the benchmark when the benchmark falls — the
    property a risk-reduction design is actually claiming.
    """
    r, b = _align(returns, benchmark)
    dn = b < 0
    if not dn.any() or abs(float(b[dn].mean())) <= _VOL_FLOOR:
        return float("nan")
    return float(r[dn].mean() / b[dn].mean())


def summarize(returns: pd.Series, benchmark: pd.Series | None = None) -> dict:
    """The standard scorecard. Pass ``benchmark`` to append benchmark-relative metrics."""
    out = {
        "cagr": cagr(returns),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_dd": max_drawdown(returns),
        "calmar": calmar(returns),
        "ann_vol": ann_vol(returns),
        "worst_month": worst_month(returns),
        "n_days": len(returns),
    }
    if benchmark is not None:
        out.update({
            "active_return": active_return(returns, benchmark),
            "tracking_error": tracking_error(returns, benchmark),
            "information_ratio": information_ratio(returns, benchmark),
            "beta": beta(returns, benchmark),
            "up_capture": up_capture(returns, benchmark),
            "down_capture": down_capture(returns, benchmark),
        })
    return out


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

# -*- coding: utf-8 -*-
"""Demo strategy: a deliberately GENERIC textbook momentum allocation.

This exists so the framework has something concrete to test. It is a standard example from
the public literature (relative momentum with a trend filter — see e.g. Antonacci's dual
momentum, Faber's tactical asset allocation), with parameters chosen for illustration.
**It is not a live strategy, and no live strategy's rules appear anywhere in this repo.**

Rules: monthly, rank a small ETF universe by 3-month momentum; hold the top 2 equally
weighted, but only while each trades above its own 200-day moving average; park unused
capital in short-term Treasuries.
"""
from __future__ import annotations

import pandas as pd

RISK = ["SPY", "EFA", "EEM", "TLT", "GLD"]
CASH = "SHY"
UNIVERSE = RISK + [CASH]


def demo_momentum(top_n: int = 2, mom_len: int = 63, ma_len: int = 200,
                  candidate_filter=None):
    """Build the strategy callable. ``candidate_filter(selected, view) -> selected`` lets
    research ideas plug into the selection step so the vetting pipeline can judge them."""

    def strategy(view):
        px = view.prices
        risk = [s for s in RISK if s in px.columns]
        if len(px) < max(mom_len + 1, ma_len) or not risk:
            return {}
        R = px[risk]
        last = R.iloc[-1]
        mom = last / R.iloc[-(mom_len + 1)] - 1.0
        above_ma = last > R.rolling(ma_len).mean().iloc[-1]
        eligible = mom[above_ma].dropna()
        selected = list(eligible.sort_values(ascending=False).index[:top_n])
        if candidate_filter is not None:
            selected = candidate_filter(selected, view)
        if not selected:
            return {}
        gross = len(selected) / top_n            # missing slots stay in cash
        w = gross / len(selected)
        return {s: float(w) for s in selected}

    strategy.__name__ = f"demo_momentum_top{top_n}"
    return strategy


# --- candidate filters used by the case studies (research ideas, both ultimately rejected) --

def veto_52wk_high(threshold: float = 0.98, lookback: int = 252):
    """'Don't buy near the 52-week high.' Feels safer; the data disagrees — it vetoes
    exactly what momentum selects. Runnable end-to-end via examples/vet_a_filter.py."""

    def f(selected, view):
        px = view.prices
        keep = []
        for s in selected:
            hi = px[s].iloc[-lookback:].max()
            if hi > 0 and px[s].iloc[-1] < threshold * hi:
                keep.append(s)
        return keep

    return f


def absolute_momentum_floor(mom_len: int = 126):
    """'Hold a pick only if its own recent return is positive' (textbook absolute momentum,
    Antonacci-style). A reasonable, literature-backed idea — which is exactly why it makes a
    good case study in how point estimates mislead (see case study 3)."""

    def f(selected, view):
        px = view.prices
        keep = []
        for s in selected:
            if px[s].iloc[-1] / px[s].iloc[-(mom_len + 1)] - 1.0 > 0.0:
                keep.append(s)
        return keep

    return f

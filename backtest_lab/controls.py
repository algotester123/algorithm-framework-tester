# -*- coding: utf-8 -*-
"""Matched-exposure controls — the guardrail that catches "safety filters" that are secretly
just holding more cash.

Any filter that reduces average market exposure will *mechanically* show a smaller drawdown,
even if its timing contains zero information. The honest comparison is therefore never
"filter vs base" — it is "filter vs a dumb twin that holds the same average exposure
CONSTANTLY, with no timing at all". If the filter cannot beat its own de-grossed twin, its
apparent protection is an illusion of sizing, not a skill of timing.

(In this project's research this test killed two of three proposed safeguards on first contact:
a volatility-targeting overlay and a turbulence de-risking rule both lost to their twins.)
"""
from __future__ import annotations

import pandas as pd

from .engine import run, BacktestResult


def scaled(strategy, k: float):
    """Wrap a strategy so every risk weight is multiplied by ``k`` (residual goes to cash)."""
    if not 0.0 <= k <= 1.0:
        raise ValueError("scale k must be in [0, 1] for an unlevered control")

    def control(view):
        w = strategy(view) or {}
        return {s: v * k for s, v in w.items()}

    control.__name__ = f"matched_control_k{k:.3f}"
    return control


def matched_exposure_control(prices: pd.DataFrame, base_strategy,
                             filter_result: BacktestResult, base_result: BacktestResult,
                             **run_kwargs) -> tuple[BacktestResult, float]:
    """Build and run the de-grossed twin of a filtered strategy.

    ``k`` is chosen so the control's *average* gross exposure equals the filter's:
    k = mean(filter gross) / mean(base gross). Returns (control_result, k).
    """
    base_g = float(base_result.gross.mean())
    filt_g = float(filter_result.gross.mean())
    k = filt_g / base_g if base_g > 0 else 1.0
    k = min(1.0, max(0.0, k))
    ctrl = run(prices, scaled(base_strategy, k), **run_kwargs)
    return ctrl, k

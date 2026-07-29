# -*- coding: utf-8 -*-
"""Sharpe/Sortino on excess-of-risk-free returns.

The Sharpe ratio is defined on excess return. Assuming rf=0 is a special case that was silently
baked in — harmless in 2010-2021, material at 2023-2026 short-rate levels, and regime-dependent,
so two strategies measured across different rate environments were not compared fairly.
"""
import math

import numpy as np
import pandas as pd
import pytest

from backtest_lab import metrics as M


@pytest.fixture
def rets():
    idx = pd.bdate_range("2020-01-01", periods=1000)
    return pd.Series(np.random.default_rng(3).normal(0.0004, 0.01, 1000), index=idx)


def test_default_is_zero_and_unchanged(rets):
    """Back-compat: the default must equal the old raw-return behaviour."""
    assert M.sharpe(rets, 0.0) == pytest.approx(M.sharpe(rets), rel=1e-12)


def test_positive_rate_lowers_sharpe(rets):
    assert M.sharpe(rets, 0.05) < M.sharpe(rets, 0.0)


def test_scalar_and_series_agree(rets):
    """A constant Series must give the same answer as the equivalent scalar."""
    flat = pd.Series(0.05, index=rets.index)
    assert M.sharpe(rets, flat) == pytest.approx(M.sharpe(rets, 0.05), rel=1e-12)


def test_strategy_earning_exactly_the_risk_free_scores_zero():
    """The defining property: no excess return -> Sharpe 0."""
    idx = pd.bdate_range("2020-01-01", periods=800)
    rf_annual = 0.05
    r = pd.Series(rf_annual / M.TRADING_DAYS, index=idx)          # exactly the risk-free rate
    noise = pd.Series(np.random.default_rng(9).normal(0, 0.001, 800), index=idx)
    assert abs(M.sharpe(r + noise, rf_annual)) < 0.35             # ~0 up to sampling noise


def test_rate_is_annualised_not_daily(rets):
    """5.0 would be absurd as a daily rate; it must be de-annualised before subtraction."""
    modest = M.sharpe(rets, 0.05)
    assert math.isfinite(modest) and abs(modest) < 10


def test_sortino_also_accepts_a_rate(rets):
    assert M.sortino(rets, 0.05) < M.sortino(rets, 0.0)


def test_incomplete_rate_series_raises(rets):
    """A short rate Series must not be silently NaN-filled into the excess calculation."""
    partial = pd.Series(0.05, index=rets.index[:100])
    with pytest.raises(ValueError, match="does not cover"):
        M.sharpe(rets, partial)


def test_summarize_threads_the_rate(rets):
    assert M.summarize(rets, 0.05)["sharpe"] == pytest.approx(M.sharpe(rets, 0.05), rel=1e-12)

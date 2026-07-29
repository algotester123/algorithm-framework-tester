# -*- coding: utf-8 -*-
"""Undefined metrics must be NaN, never a plausible-looking 0.0.

`0.0` is a real, interpretable Sharpe ("no reward per unit of risk"). Returning it for
"could not compute" made the two indistinguishable — the same silent-failure pattern the
project already fixed in significance.py.
"""
import math

import numpy as np
import pandas as pd

from backtest_lab import metrics as M


def _flat(n=100, value=0.0):
    return pd.Series([value] * n, index=pd.bdate_range("2020-01-01", periods=n))


def test_zero_variance_sharpe_is_nan_not_zero():
    assert math.isnan(M.sharpe(_flat()))


def test_constant_positive_returns_sharpe_is_nan():
    """Zero volatility, positive mean: the ratio is genuinely undefined, not zero."""
    assert math.isnan(M.sharpe(_flat(value=0.001)))


def test_no_downside_sortino_is_nan_not_zero():
    r = pd.Series([0.001] * 50, index=pd.bdate_range("2020-01-01", periods=50))
    assert math.isnan(M.sortino(r))


def test_genuine_zero_sharpe_still_returns_zero():
    """A real zero-Sharpe strategy must remain distinguishable from an undefined one."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0, 0.01, 4000))
    r = r - r.mean()                      # force realised mean to exactly 0
    s = M.sharpe(r)
    assert math.isfinite(s) and abs(s) < 1e-9


def test_undefined_and_zero_are_distinguishable():
    undefined, genuine = M.sharpe(_flat()), 0.0
    assert math.isnan(undefined) and undefined != genuine


def test_table_renders_undefined_as_na():
    out = M.table({"flat": _flat()})
    assert "n/a" in out and "0.00" not in out.split("\n")[2]


def test_table_still_renders_normal_numbers():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 500),
                  index=pd.bdate_range("2020-01-01", periods=500))
    out = M.table({"real": r})
    assert "real" in out and "n/a" not in out

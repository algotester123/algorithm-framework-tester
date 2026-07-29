# -*- coding: utf-8 -*-
"""Metric correctness on hand-computable cases."""
import numpy as np
import pandas as pd
import pytest

from backtest_lab import metrics as M


def _series(vals, start="2020-01-01"):
    return pd.Series(vals, index=pd.bdate_range(start, periods=len(vals)))


def test_max_drawdown_hand_case():
    # +10% then -50%: peak 1.1, trough 0.55 -> drawdown -50%
    r = _series([0.10, -0.50])
    assert M.max_drawdown(r) == pytest.approx(-0.50)


def test_monotonic_up_has_zero_drawdown():
    r = _series([0.01] * 100)
    assert M.max_drawdown(r) == 0.0
    assert M.cagr(r) > 0


def test_cagr_doubles_in_a_year():
    # constant daily return that exactly doubles over 252 days
    daily = 2.0 ** (1 / 252) - 1
    r = _series([daily] * 252)
    assert M.cagr(r) == pytest.approx(1.0, rel=1e-9)


def test_sharpe_zero_vol_is_undefined():
    import math
    assert math.isnan(M.sharpe(_series([0.0] * 50)))


def test_sharpe_sign_follows_mean():
    rng = np.random.default_rng(7)
    # drift 5x the noise-per-sqrt(n) so the sign is unambiguous for any seed
    up = _series(rng.normal(0.005, 0.01, 500))
    down = _series(rng.normal(-0.005, 0.01, 500))
    assert M.sharpe(up) > 0 > M.sharpe(down)


def test_worst_month_and_calmar():
    r = _series([0.001] * 40 + [-0.02] * 10 + [0.002] * 60)
    assert M.worst_month(r) < 0
    assert M.calmar(r) == pytest.approx(M.cagr(r) / abs(M.max_drawdown(r)))


def test_table_renders_all_variants_and_spans():
    r = _series([0.001] * 300)
    out = M.table({"one": r, "two": r},
                  spans={"FULL": (None, None), "H2": ("2020-08-01", "2021-12-31")})
    assert "one" in out and "two" in out and "H2" in out

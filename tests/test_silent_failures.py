# -*- coding: utf-8 -*-
"""Regression tests for three silent-failure bugs found in the 2026-07 self-audit.

Each test would have FAILED before the fix — they lock in that the framework's core promise
(errors never pass silently; verdicts are never fabricated) actually holds.
"""
import math

import numpy as np
import pandas as pd
import pytest

from backtest_lab import metrics as M
from backtest_lab.audit import audit_no_lookahead
from backtest_lab.engine import run
from backtest_lab.significance import block_bootstrap_delta

START = "2016-01-01"


# ---- Bug 1: a non-finite weight used to become a fake flat 0%-return curve --------------------

def test_nan_weight_raises_not_silent(prices):
    with pytest.raises(ValueError, match="non-finite"):
        run(prices, lambda v: {"AAA": float("nan")}, start=START)


def test_inf_weight_raises(prices):
    with pytest.raises(ValueError, match="non-finite"):
        run(prices, lambda v: {"AAA": float("inf")}, start=START)


# ---- Bug 2: bootstrap used to fabricate a confident verdict on NaN (zero-drawdown) metric -----

def test_bootstrap_reports_undefined_not_fake_verdict():
    idx = pd.bdate_range("2016-01-01", periods=300)
    a = pd.Series(np.full(300, 0.0003), index=idx)              # never draws down -> calmar NaN
    b = pd.Series(np.random.default_rng(2).normal(0.0003, 0.01, 300), index=idx)
    res = block_bootstrap_delta(a, b, metric=M.calmar, n_boot=200, seed=1)
    assert "UNDEFINED" in res["verdict"]
    assert not math.isfinite(res["p_delta_gt_0"])               # not a fabricated 0.0
    assert res["excludes_zero"] is False
    assert res["n_undefined"] > 0


def test_bootstrap_still_works_on_well_defined_metric():
    idx = pd.bdate_range("2016-01-01", periods=400)
    a = pd.Series(np.random.default_rng(3).normal(0.0008, 0.01, 400), index=idx)
    b = pd.Series(np.random.default_rng(4).normal(0.0001, 0.01, 400), index=idx)
    res = block_bootstrap_delta(a, b, metric=M.sharpe, n_boot=300, seed=1)
    assert math.isfinite(res["p_delta_gt_0"]) and res["n_undefined"] == 0


# ---- Bug 3: look-ahead audit used to "pass" vacuously when the strategy never traded ----------

def test_audit_inconclusive_when_strategy_never_decides(prices):
    result = audit_no_lookahead(prices, lambda v: {}, start=START, n_dates=4, seed=1)
    assert result["passed"] is False
    assert "INCONCLUSIVE" in result["verdict"]
    assert result["n_nonempty_checked"] == 0


def test_audit_reports_nonempty_count_on_real_strategy(prices):
    def honest(view):
        px = view.prices
        if len(px) < 130:
            return {}
        mom = px.iloc[-1] / px.iloc[-127] - 1.0
        return {mom.drop("CASH").idxmax(): 1.0}

    result = audit_no_lookahead(prices, honest, start=START, n_dates=4, seed=3)
    assert result["passed"] and result["n_nonempty_checked"] >= 1

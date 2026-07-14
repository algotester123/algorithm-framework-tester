# -*- coding: utf-8 -*-
"""The three guardrails: matched-exposure controls, bootstrap significance, look-ahead audit.

These tests are the heart of the framework — each one proves a guardrail catches the exact
failure it was built for.
"""
import numpy as np
import pandas as pd
import pytest

from backtest_lab import metrics as M
from backtest_lab.audit import audit_no_lookahead
from backtest_lab.controls import matched_exposure_control, scaled
from backtest_lab.engine import run
from backtest_lab.significance import block_bootstrap_delta, leave_out, leave_out_check

START = "2016-01-01"


# ---------- matched-exposure controls -------------------------------------------------------

def test_control_matches_average_exposure(prices):
    base = lambda v: {"AAA": 0.5, "BBB": 0.5}
    filtered = lambda v: {"AAA": 0.35, "BBB": 0.35}     # a "filter" that just de-grosses 30%
    b = run(prices, base, start=START, cash="CASH")
    f = run(prices, filtered, start=START, cash="CASH")
    ctrl, k = matched_exposure_control(prices, base, f, b, start=START, cash="CASH")
    assert k == pytest.approx(0.7, abs=1e-9)
    assert float(ctrl.gross.mean()) == pytest.approx(float(f.gross.mean()), rel=1e-9)


def test_pure_degrossing_filter_cannot_beat_its_twin(prices):
    """A filter with no timing information must NOT beat its matched twin (they're identical)."""
    base = lambda v: {"AAA": 0.6, "BBB": 0.4}
    f = run(prices, scaled(base, 0.5), start=START, cash="CASH")
    b = run(prices, base, start=START, cash="CASH")
    ctrl, k = matched_exposure_control(prices, base, f, b, start=START, cash="CASH")
    assert float((f.returns - ctrl.returns).abs().max()) < 1e-12


def test_scaled_rejects_leverage():
    with pytest.raises(ValueError):
        scaled(lambda v: {}, 1.5)


# ---------- bootstrap significance -----------------------------------------------------------

def test_identical_series_delta_spans_zero(prices):
    r = run(prices, lambda v: {"AAA": 1.0}, start=START).returns
    res = block_bootstrap_delta(r, r.copy(), metric=M.sharpe, n_boot=200, seed=1)
    assert res["point_delta"] == pytest.approx(0.0, abs=1e-12)
    assert not res["excludes_zero"]


def test_real_shift_is_detected(prices):
    """Add a genuine +4bp/day edge: the bootstrap must call it real."""
    r = run(prices, lambda v: {"AAA": 1.0}, start=START).returns
    better = r + 0.0004
    res = block_bootstrap_delta(better, r, metric=M.sharpe, n_boot=300, seed=2)
    assert res["excludes_zero"] and res["p_delta_gt_0"] > 0.95


def test_bootstrap_is_deterministic_under_seed(prices):
    r = run(prices, lambda v: {"AAA": 1.0}, start=START).returns
    a = block_bootstrap_delta(r + 0.0002, r, n_boot=100, seed=7)
    b = block_bootstrap_delta(r + 0.0002, r, n_boot=100, seed=7)
    assert a["boot_mean"] == b["boot_mean"] and a["ci"] == b["ci"]


def test_leave_out_removes_the_window(prices):
    r = run(prices, lambda v: {"AAA": 1.0}, start=START).returns
    cut = leave_out(r, "2018-01-01", "2018-12-31")
    assert not ((cut.index >= "2018-01-01") & (cut.index <= "2018-12-31")).any()
    assert len(cut) < len(r)


def test_single_window_edge_is_exposed(prices):
    """An 'edge' that exists only inside one window must fail the leave-out check."""
    r = run(prices, lambda v: {"AAA": 1.0}, start=START).returns
    fake = r.copy()
    win = (fake.index >= "2019-01-01") & (fake.index <= "2019-06-30")
    fake[win] = fake[win] + 0.004          # big edge, but ONLY in that window
    chk = leave_out_check(fake, r, "2019-01-01", "2019-06-30", metric=M.sharpe)
    assert chk["delta_with_window"] > 0
    assert not chk["survives"]


# ---------- look-ahead audit ------------------------------------------------------------------

def test_honest_strategy_passes_audit(prices):
    def honest(view):
        px = view.prices
        if len(px) < 130:
            return {}
        mom = px.iloc[-1] / px.iloc[-127] - 1.0
        best = mom.drop("CASH").idxmax()
        return {best: 1.0}

    result = audit_no_lookahead(prices, honest, start=START, n_dates=4, seed=3)
    assert result["passed"], result


def test_cheating_strategy_is_caught(prices):
    """A strategy that peeks at the NEXT day's prices must be flagged."""
    def cheater(view):
        full = view._prices                      # deliberately breaking the API
        future = full[full.index >= view.date]
        if len(future) < 2:
            return {}
        tomorrow_ret = future.iloc[1] / future.iloc[0] - 1.0
        best = tomorrow_ret.drop("CASH").idxmax()
        return {best: 1.0}

    result = audit_no_lookahead(prices, cheater, start=START, n_dates=4, seed=3)
    assert not result["passed"]
    assert "LOOK-AHEAD DETECTED" in result["verdict"]

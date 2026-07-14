# -*- coding: utf-8 -*-
"""Engine correctness: cost accounting, weight constraints, cash handling, look-ahead safety."""
import numpy as np
import pandas as pd
import pytest

from backtest_lab.engine import DataView, rebalance_dates, run


START = "2016-01-01"


def test_single_asset_buy_and_hold_matches_asset_return(prices):
    """100% AAA forever: after the initial entry cost, the strategy IS the asset."""
    res = run(prices, lambda v: {"AAA": 1.0}, start=START, cost_per_side=0.002)
    asset = prices["AAA"].pct_change().fillna(0.0)
    asset = asset[asset.index >= pd.Timestamp(START)]
    strat_cum = float((1 + res.returns).prod())
    asset_cum = float((1 + asset).prod())
    # one-time entry: 1.0 turnover * 20 bps
    assert strat_cum == pytest.approx(asset_cum * (1 - 0.002), rel=1e-4)
    # after entry day, zero turnover
    assert float(res.turnover.iloc[1:].sum()) == pytest.approx(0.0, abs=1e-12)


def test_costs_scale_with_turnover(prices):
    """Alternating 100% AAA / 100% BBB: each switch is 2.0 turnover; costs must compound."""
    flip = {"n": 0}

    def strategy(view):
        flip["n"] += 1
        return {"AAA": 1.0} if flip["n"] % 2 else {"BBB": 1.0}

    flip["n"] = 0
    free = run(prices, strategy, start=START, cost_per_side=0.0)
    flip["n"] = 0
    paid = run(prices, strategy, start=START, cost_per_side=0.002)
    total_turnover = float(paid.turnover.sum())
    n_rebal = len(rebalance_dates(prices.index, START))
    assert total_turnover == pytest.approx(1.0 + 2.0 * (n_rebal - 1), rel=1e-9)
    drag = np.log((1 + free.returns).prod()) - np.log((1 + paid.returns).prod())
    assert drag == pytest.approx(total_turnover * 0.002, rel=0.05)


def test_residual_goes_to_cash_and_earns_cash_return(prices):
    res = run(prices, lambda v: {"AAA": 0.4}, start=START, cost_per_side=0.0, cash="CASH")
    assert float(res.weights["CASH"].iloc[-1]) == pytest.approx(0.6, abs=1e-12)
    # weights (risk + cash) always sum to 1
    assert res.weights.sum(axis=1).round(12).eq(1.0).all()
    # gross excludes cash
    assert float(res.gross.iloc[-1]) == pytest.approx(0.4, abs=1e-12)


def test_engine_rejects_leverage_and_shorts(prices):
    with pytest.raises(ValueError, match="> 1"):
        run(prices, lambda v: {"AAA": 0.8, "BBB": 0.5}, start=START)
    with pytest.raises(ValueError, match="negative"):
        run(prices, lambda v: {"AAA": -0.2}, start=START)
    with pytest.raises(ValueError, match="unknown symbols"):
        run(prices, lambda v: {"ZZZ": 0.5}, start=START)


def test_dataview_hides_present_and_future(prices):
    d = prices.index[500]
    view = DataView(prices, d)
    assert view.prices.index.max() < d
    assert len(view.prices) == 500


def test_first_rebalance_dates_are_month_firsts(prices):
    dates = rebalance_dates(prices.index, START)
    assert all(dates[i].month != dates[i + 1].month or dates[i].year != dates[i + 1].year
               for i in range(len(dates) - 1))
    assert dates[0] >= pd.Timestamp(START)

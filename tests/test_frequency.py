# -*- coding: utf-8 -*-
"""Rebalance-frequency support: weekly / monthly / quarterly / annual."""
import pandas as pd
import pytest

from backtest_lab.engine import FREQUENCIES, rebalance_dates, run

START = "2016-01-01"


def test_default_is_monthly_unchanged(prices):
    """Backwards compatibility: the default must equal the old monthly behaviour."""
    assert rebalance_dates(prices.index, START) == rebalance_dates(prices.index, START, "monthly")


def test_frequency_ordering(prices):
    """More frequent rebalancing must produce strictly more rebalance dates."""
    counts = {f: len(rebalance_dates(prices.index, START, f)) for f in FREQUENCIES}
    assert counts["weekly"] > counts["monthly"] > counts["quarterly"] > counts["annual"] >= 1


def test_quarterly_dates_are_quarter_starts(prices):
    dates = rebalance_dates(prices.index, START, "quarterly")
    # each rebalance opens a distinct quarter
    quarters = {(d.year, (d.month - 1) // 3) for d in dates}
    assert len(quarters) == len(dates)


def test_unknown_frequency_raises(prices):
    with pytest.raises(ValueError, match="frequency must be one of"):
        rebalance_dates(prices.index, START, "hourly")
    with pytest.raises(ValueError, match="frequency must be one of"):
        run(prices, lambda v: {"AAA": 1.0}, start=START, frequency="fortnightly")


def test_run_honours_frequency_via_turnover(prices):
    """A strategy that flips holdings each rebalance pays more turnover when run weekly."""
    flip = {"n": 0}

    def strategy(view):
        flip["n"] += 1
        return {"AAA": 1.0} if flip["n"] % 2 else {"BBB": 1.0}

    flip["n"] = 0
    monthly = run(prices, strategy, start=START, cost_per_side=0.0, frequency="monthly")
    flip["n"] = 0
    weekly = run(prices, strategy, start=START, cost_per_side=0.0, frequency="weekly")
    assert float(weekly.turnover.sum()) > float(monthly.turnover.sum())


def test_costs_scale_with_frequency(prices):
    """Same strategy, higher frequency -> strictly more cost drag (no free lunch)."""
    flip = {"n": 0}

    def strategy(view):
        flip["n"] += 1
        return {"AAA": 1.0} if flip["n"] % 2 else {"BBB": 1.0}

    flip["n"] = 0
    monthly = run(prices, strategy, start=START, cost_per_side=0.002, frequency="monthly")
    flip["n"] = 0
    quarterly = run(prices, strategy, start=START, cost_per_side=0.002, frequency="quarterly")
    assert float((1 + monthly.returns).prod()) < float((1 + quarterly.returns).prod())

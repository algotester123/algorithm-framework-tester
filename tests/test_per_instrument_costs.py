# -*- coding: utf-8 -*-
"""Per-instrument transaction costs.

A single flat rate charges a T-bill sleeve the same spread as an illiquid ETF. That's not just
imprecise — the matched-exposure control compares books with different instrument mixes, so a
flat rate biases the comparison the guardrail exists to make fair.
"""
import pytest

from backtest_lab.engine import run

START = "2016-01-01"


def _half_and_half(view):
    return {"AAA": 0.5, "BBB": 0.5}


def test_scalar_behaviour_unchanged(prices):
    """Backwards compatibility: a scalar must give exactly the old numbers."""
    a = run(prices, _half_and_half, start=START, cost_per_side=0.002)
    b = run(prices, _half_and_half, start=START, cost_per_side={"default": 0.002})
    assert float((1 + a.returns).prod()) == pytest.approx(float((1 + b.returns).prod()), rel=1e-12)


def test_cheaper_instrument_costs_less(prices):
    """A book whose traded legs are cheap must out-return the same book charged the flat rate."""
    flat = run(prices, _half_and_half, start=START, cost_per_side=0.002)
    cheap = run(prices, _half_and_half, start=START,
                cost_per_side={"AAA": 0.0001, "BBB": 0.0001, "default": 0.002})
    assert float((1 + cheap.returns).prod()) > float((1 + flat.returns).prod())


def test_per_symbol_rates_are_applied_independently(prices):
    """Only the expensive leg should be penalised; the cheap leg's rate must not leak."""
    only_aaa_expensive = run(prices, _half_and_half, start=START,
                             cost_per_side={"AAA": 0.01, "BBB": 0.0, "default": 0.0})
    only_bbb_expensive = run(prices, _half_and_half, start=START,
                             cost_per_side={"AAA": 0.0, "BBB": 0.01, "default": 0.0})
    # equal weights and equal turnover on both legs -> symmetric cost drag
    assert float((1 + only_aaa_expensive.returns).prod()) == pytest.approx(
        float((1 + only_bbb_expensive.returns).prod()), rel=1e-9)


def test_zero_cost_dict_matches_zero_scalar(prices):
    a = run(prices, _half_and_half, start=START, cost_per_side=0.0)
    b = run(prices, _half_and_half, start=START, cost_per_side={"default": 0.0})
    assert float((1 + a.returns).prod()) == pytest.approx(float((1 + b.returns).prod()), rel=1e-12)


def test_missing_default_raises_rather_than_charging_zero(prices):
    """Fail loudly: a silently free trade is the exact class of bug this framework exists to catch."""
    with pytest.raises(KeyError, match="no 'default' key"):
        run(prices, _half_and_half, start=START, cost_per_side={"AAA": 0.002})


def test_cash_sleeve_can_be_cheaper_than_risk_legs(prices):
    """The motivating case: parking in a T-bill proxy shouldn't cost an equity-ETF spread."""
    expensive_cash = run(prices, lambda v: {"AAA": 0.4}, start=START, cash="CASH",
                         cost_per_side={"AAA": 0.002, "CASH": 0.002})
    cheap_cash = run(prices, lambda v: {"AAA": 0.4}, start=START, cash="CASH",
                     cost_per_side={"AAA": 0.002, "CASH": 0.00005})
    assert float((1 + cheap_cash.returns).prod()) > float((1 + expensive_cash.returns).prod())

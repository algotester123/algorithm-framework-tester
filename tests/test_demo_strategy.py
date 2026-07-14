# -*- coding: utf-8 -*-
"""Demo-strategy behavior on synthetic data (no network)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from backtest_lab.audit import audit_no_lookahead
from backtest_lab.engine import DataView, run
from strategies.demo import absolute_momentum_floor, demo_momentum, veto_52wk_high


@pytest.fixture(scope="module")
def demo_prices(prices):
    """Rename synthetic columns so the demo strategy finds part of its universe."""
    return prices.rename(columns={"AAA": "SPY", "BBB": "EFA", "CCC": "TLT", "CASH": "SHY"})


def test_returns_empty_during_warmup(demo_prices):
    strat = demo_momentum()
    early = DataView(demo_prices, demo_prices.index[50])
    assert strat(early) == {}


def test_weights_are_valid_and_unlevered(demo_prices):
    res = run(demo_prices, demo_momentum(), start="2016-01-01", cash="SHY")
    assert (res.weights >= -1e-12).all().all()
    assert (res.weights.sum(axis=1) <= 1.0 + 1e-9).all()


def test_partial_selection_scales_gross(demo_prices):
    """With top_n=2 and equal weight, a single eligible pick means gross of exactly 1/2."""
    res = run(demo_prices, demo_momentum(top_n=2), start="2016-01-01", cash="SHY")
    gross_vals = set(res.gross.round(9).unique())
    assert gross_vals <= {0.0, 0.5, 1.0}


def test_demo_passes_lookahead_audit(demo_prices):
    result = audit_no_lookahead(demo_prices, demo_momentum(), start="2016-01-01",
                                n_dates=4, seed=11)
    assert result["passed"], result


def test_candidate_filters_only_remove_names(demo_prices):
    d = demo_prices.index[900]
    view = DataView(demo_prices, d)
    base_sel = list((demo_momentum()(view) or {}).keys())
    for filt in (veto_52wk_high(), absolute_momentum_floor()):
        filtered_sel = list((demo_momentum(candidate_filter=filt)(view) or {}).keys())
        assert set(filtered_sel) <= set(base_sel)

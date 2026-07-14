#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 1 — backtest the demo strategy and produce every artifact in the README.

Run from the repo root:  python examples/run_demo.py
First run downloads ~20 years of ETF prices and caches them to data/prices.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest_lab import metrics as M
from backtest_lab.audit import audit_no_lookahead
from backtest_lab.data import load_prices
from backtest_lab.engine import run
from backtest_lab.report import drawdown_chart, equity_chart, write_artifact
from strategies.demo import CASH, UNIVERSE, demo_momentum

SPANS = {"FULL": ("2007-01-01", "2026-12-31"),
         "IS": ("2007-01-01", "2016-12-31"),
         "OOS": ("2017-01-01", "2026-12-31")}

def main():
    prices = load_prices(UNIVERSE)
    strategy = demo_momentum()

    # guardrail #1 before anything else: prove the strategy cannot see the future
    aud = audit_no_lookahead(prices, strategy, n_dates=5, seed=0)
    print(f"look-ahead audit: {aud['verdict']} (dates: {', '.join(aud['checked'])})")
    if not aud["passed"]:
        raise SystemExit("aborting: strategy failed the look-ahead audit")

    result = run(prices, strategy, start="2007-01-01", cost_per_side=0.0020, cash=CASH)
    spy = prices["SPY"].pct_change().fillna(0.0)
    spy = spy[spy.index >= result.returns.index[0]]

    txt = M.table({"demo strategy": result.returns, "SPY (buy&hold)": spy}, spans=SPANS)
    print(txt)
    write_artifact(txt, "results/demo_headline.txt",
                   header=("DEMO STRATEGY (generic textbook momentum) vs SPY, net 20 bps/side\n"
                           "(reproducible: python examples/run_demo.py)"))

    equity_chart({"Demo strategy": result.returns, "S&P 500 (SPY)": spy},
                 "assets/equity_curve.png",
                 "Growth of $1 — demo strategy vs the S&P 500",
                 "2007-2026 - monthly rebalance - net of transaction costs")
    drawdown_chart({"S&P 500 (SPY)": spy, "Demo strategy": result.returns},
                   "assets/drawdown.png",
                   "Drawdown — what the demo's trend filter is for")
    print("saved results/demo_headline.txt, assets/equity_curve.png, assets/drawdown.png")


if __name__ == "__main__":
    main()

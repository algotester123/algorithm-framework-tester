#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 3 — the multiple-testing correction (Deflated Sharpe Ratio) in action.

The other guardrails judge one idea in isolation. This one asks the question none of them do:
"given how many variants I tried, is this Sharpe still special?" It shows a Sharpe that looks
significant on its own (PSR ~ 1.0) evaporating once you account for a realistic search size.

Run from the repo root:  python examples/deflation_demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest_lab import deflated_sharpe as ds
from backtest_lab.data import load_prices
from backtest_lab.engine import run
from backtest_lab.report import write_artifact
from strategies.demo import CASH, UNIVERSE, demo_momentum


def main():
    out = []
    say = lambda s="": (print(s), out.append(s))
    r = run(load_prices(UNIVERSE), demo_momentum(), start="2007-01-01",
            cost_per_side=0.0020, cash=CASH).returns

    say("DEFLATED SHARPE RATIO -- does the demo strategy's Sharpe survive multiple testing?")
    say("=" * 74)
    say(f"Probabilistic Sharpe PSR(0) -- is the raw Sharpe reliably positive?  {ds.probabilistic_sharpe_ratio(r, 0.0):.4f}")
    say(f"Min track-record length for 95% confidence: {ds.min_track_record_length(r, 0.0):.0f} obs "
        f"(actual: {len(r)} obs)")
    say("")
    say(f"{'trials searched':>16} {'deflated bar SR0':>18} {'DSR':>8}  verdict")
    say("-" * 74)
    for n in (1, 10, 100, 2016):
        d = ds.deflated_sharpe_ratio(r, n_trials=n)
        say(f"{n:>16} {d['sr0']:>18.4f} {d['dsr']:>8.3f}  "
            f"{'survives' if d['significant'] else 'NOT distinguishable from luck'}")
    say("")
    say("Reading: on 1 trial the Sharpe looks real, but once you admit to searching ~2,016")
    say("variants (as the research behind this project did), the same Sharpe no longer clears")
    say("the bar of 'best of N coin-flips'. That is the multiple-testing correction the other")
    say("guardrails cannot see -- and the reason this framework rejects almost everything.")
    write_artifact("\n".join(out), "results/deflation_demo.txt",
                   header="DEFLATED SHARPE RATIO demo (reproducible: python examples/deflation_demo.py)")
    print("\nsaved results/deflation_demo.txt")


if __name__ == "__main__":
    main()

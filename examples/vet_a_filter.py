#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example 2 — the full vetting pipeline: can a candidate "safety filter" actually earn its keep?

This is the framework's reason to exist. The candidate is a natural idea: "don't buy an asset
trading within 2% of its 52-week high" (it feels safer — surely buying near the top is risky?).
The pipeline gives it every chance, then renders a verdict:

    backtest -> look-ahead audit -> matched-exposure control -> block bootstrap -> leave-one-crisis-out

Run from the repo root:  python examples/vet_a_filter.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest_lab import metrics as M
from backtest_lab.audit import audit_no_lookahead
from backtest_lab.controls import matched_exposure_control
from backtest_lab.data import load_prices
from backtest_lab.engine import run
from backtest_lab.report import write_artifact
from backtest_lab.significance import block_bootstrap_delta, leave_out_check
from strategies.demo import CASH, UNIVERSE, demo_momentum, veto_52wk_high

GFC = ("2007-10-09", "2009-03-09")
SPANS = {"FULL": ("2007-01-01", "2026-12-31"),
         "IS": ("2007-01-01", "2016-12-31"),
         "OOS": ("2017-01-01", "2026-12-31")}
KW = dict(start="2007-01-01", cost_per_side=0.0020, cash=CASH)

def main():
    out = []
    say = lambda s="": (print(s), out.append(s))
    prices = load_prices(UNIVERSE)
    base_strategy = demo_momentum()
    cand_strategy = demo_momentum(candidate_filter=veto_52wk_high(0.98))

    say("CANDIDATE: veto any pick trading within 2% of its 52-week high")
    say("=" * 70)

    aud = audit_no_lookahead(prices, cand_strategy, n_dates=5, seed=0)
    say(f"[1] look-ahead audit ......... {aud['verdict']}")
    if not aud["passed"]:
        raise SystemExit("aborting: candidate failed the look-ahead audit")

    base = run(prices, base_strategy, **KW)
    cand = run(prices, cand_strategy, **KW)
    say("[2] backtest vs base:")
    say(M.table({"base": base.returns, "candidate": cand.returns}, spans=SPANS))

    ctrl, k = matched_exposure_control(prices, base_strategy, cand, base, **KW)
    say(f"[3] matched-exposure control built (k={k:.3f} -- the candidate's average exposure,")
    say("    held constantly with zero timing skill). The candidate must beat THIS, not base.")
    say(M.table({"candidate": cand.returns, "matched twin": ctrl.returns}, spans=SPANS))

    say("[4] block bootstrap of the Calmar delta (candidate - twin), per half:")
    verdicts = []
    for name, (a, b) in [("IS", SPANS["IS"]), ("OOS", SPANS["OOS"])]:
        boot = block_bootstrap_delta(M.span(cand.returns, a, b), M.span(ctrl.returns, a, b),
                                     metric=M.calmar, seed=0)
        say(f"    {name}: point {boot['point_delta']:+.3f}  "
            f"{boot['ci_levels'][0]:.0f}-{boot['ci_levels'][1]:.0f}% CI "
            f"[{boot['ci'][0]:+.3f}, {boot['ci'][1]:+.3f}]  "
            f"P(>0) {boot['p_delta_gt_0']*100:.0f}%  -> {boot['verdict']}")
        verdicts.append(boot["excludes_zero"] and boot["point_delta"] > 0)

    lgo = leave_out_check(M.span(cand.returns, *SPANS["IS"]), M.span(ctrl.returns, *SPANS["IS"]),
                          *GFC, metric=M.calmar)
    say(f"[5] leave-GFC-out (IS): with {lgo['delta_with_window']:+.3f} / "
        f"without {lgo['delta_without_window']:+.3f} -> {lgo['verdict']}")

    passed = all(verdicts) and lgo["survives"]
    say("")
    say(f"VERDICT: {'ACCEPTED -- survives every guardrail' if passed else 'REJECTED'}")
    if not passed:
        say("The 'safer' filter did not survive contact with its own evidence. This is the")
        say("normal outcome -- most ideas die here, which is exactly what the pipeline is for.")
    write_artifact("\n".join(out), "results/vet_52wk_veto.txt",
                   header="FULL VETTING PIPELINE -- 52-week-high veto candidate on the demo strategy\n"
                          "(reproducible: python examples/vet_a_filter.py)")
    print("\nsaved results/vet_52wk_veto.txt")


if __name__ == "__main__":
    main()

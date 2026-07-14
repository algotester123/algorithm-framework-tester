#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mutation test — the answer to "who tests the tests?"

A test suite is only as good as the bugs it can catch. This script deliberately plants four
realistic bugs (mutants) into backtest_lab/engine.py, one at a time, and re-runs the full
suite. Every mutant MUST make the suite fail; a mutant that survives means the tests have a
blind spot. The engine file is restored after every run (try/finally), and a final clean run
proves the restoration.

Run from the repo root:  python mutation_test.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "backtest_lab", "engine.py")

# (name, original snippet, mutated snippet, the lie the mutant tells)
MUTANTS = [
    ("cost-sign-flip",
     "- turnover * cost_per_side",
     "+ turnover * cost_per_side",
     "trading costs ADD to returns (classic sign bug: costs silently inflate performance)"),
    ("free-first-trade",
     "weights.shift(1).fillna(0.0)",
     "weights.shift(1)",
     "the initial entry is free (NaN row silently drops the first day's turnover)"),
    ("one-day-lookahead",
     "self._prices.index < self.date",
     "self._prices.index <= self.date",
     "strategies can see the decision day's own price (subtle look-ahead bias)"),
    ("leverage-guard-off",
     "if total > 1.0 + 1e-9:",
     "if total > 2.0 + 1e-9:",
     "portfolios can quietly run 2x leverage in an 'unlevered' engine"),
]


def run_suite() -> bool:
    """True if the test suite passes."""
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-x", "--no-header"],
                       cwd=HERE, capture_output=True, text=True, timeout=600)
    return r.returncode == 0


def main() -> int:
    with open(ENGINE, encoding="utf-8") as f:
        pristine = f.read()

    for _, old, _, _ in MUTANTS:
        if old not in pristine:
            print(f"FATAL: expected engine snippet not found: {old!r}")
            return 2

    print("mutation test: 4 planted bugs, each must be caught by the suite\n")
    caught = 0
    try:
        for name, old, new, lie in MUTANTS:
            with open(ENGINE, "w", encoding="utf-8") as f:
                f.write(pristine.replace(old, new))
            killed = not run_suite()
            caught += killed
            print(f"  [{'KILLED' if killed else 'SURVIVED'}] {name}: {lie}")
    finally:
        with open(ENGINE, "w", encoding="utf-8") as f:
            f.write(pristine)

    clean = run_suite()
    print(f"\nengine restored; clean suite {'PASSES' if clean else 'FAILS (restore problem!)'}")
    print(f"result: {caught}/{len(MUTANTS)} mutants killed")
    if caught == len(MUTANTS) and clean:
        print("VERDICT: the tests catch every planted bug.")
        return 0
    print("VERDICT: FAILURE — a mutant survived (test blind spot) or restore failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

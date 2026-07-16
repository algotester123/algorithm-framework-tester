# -*- coding: utf-8 -*-
"""backtest_lab — a small framework for testing trading strategies honestly.

The pipeline every idea goes through:

    1. engine.run(...)                 backtest, look-ahead-safe by construction (DataView)
    2. audit.audit_no_lookahead(...)   prove the strategy can't see the future
    3. controls.matched_exposure_...   compare vs a de-grossed twin, not just vs base
    4. significance.block_bootstrap..  demand the edge survives resampling
    5. significance.leave_out_check    demand the edge isn't one historical episode
    6. deflated_sharpe.deflated_...    correct for how many ideas were tried (multiple testing)

Most ideas do not survive. That is the point.
"""
from . import (audit, controls, data, deflated_sharpe, engine, metrics,  # noqa: F401
               report, significance)

__version__ = "1.1.0"

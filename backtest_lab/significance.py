# -*- coding: utf-8 -*-
"""Statistical significance tools — the guardrail that kills lucky point estimates.

A backtest comparison produces exactly one number ("A's Calmar beat B's by 0.07"). That number
is a single draw from a noisy process; on ~20 years of data the honest question is whether the
difference survives resampling. The tools here answer it:

* ``block_bootstrap_delta`` — paired circular block bootstrap of a metric difference between two
  strategies, preserving both cross-strategy pairing (identical resampled dates for A and B) and
  autocorrelation (contiguous blocks), which drawdown-based metrics require.
* ``leave_out`` — recompute with one window (e.g. the 2008 crisis) masked, to expose results that
  are really a single historical episode wearing a full-sample costume.

(In this project's research the bootstrap killed the last surviving "improvement": its in-sample
edge vanished when 2008 was masked, and its out-of-sample edge reversed under resampling.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M


def block_bootstrap_delta(a: pd.Series, b: pd.Series, metric=M.calmar,
                          block_len: int = 63, n_boot: int = 2000,
                          seed: int = 0, ci: tuple[float, float] = (10.0, 90.0)) -> dict:
    """Paired circular block bootstrap of ``metric(a) - metric(b)``.

    ``a`` and ``b`` must be aligned daily return series of equal length (same dates).
    Returns a dict with the point delta, bootstrap mean, CI bounds, P(delta > 0), and a
    plain-english verdict: the delta only "holds up" if the CI excludes zero.
    """
    if len(a) != len(b):
        raise ValueError("series must be aligned and of equal length")
    rng = np.random.default_rng(seed)
    av, bv = a.to_numpy(), b.to_numpy()
    n = len(av)
    n_blocks = int(np.ceil(n / block_len))
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        pos = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        sa = pd.Series(av[pos])
        sb = pd.Series(bv[pos])
        deltas[i] = metric(sa) - metric(sb)
    lo, hi = np.percentile(deltas, ci)
    point = metric(a) - metric(b)
    return {
        "point_delta": float(point),
        "boot_mean": float(deltas.mean()),
        "ci": (float(lo), float(hi)),
        "ci_levels": ci,
        "p_delta_gt_0": float((deltas > 0).mean()),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "verdict": ("real POSITIVE delta (holds up under resampling)" if lo > 0
                    else "real NEGATIVE delta (confirmed harmful)" if hi < 0
                    else "indistinguishable from noise (CI spans zero)"),
    }


def leave_out(returns: pd.Series, start: str, end: str) -> pd.Series:
    """Return the series with the window [start, end] removed (e.g. mask a single crisis)."""
    m = (returns.index < pd.Timestamp(start)) | (returns.index > pd.Timestamp(end))
    return returns[m]


def leave_out_check(a: pd.Series, b: pd.Series, start: str, end: str,
                    metric=M.calmar) -> dict:
    """Does ``a``'s edge over ``b`` survive with one window masked?

    A real mechanism should not live or die on a single historical episode.
    """
    with_win = metric(a) - metric(b)
    without = metric(leave_out(a, start, end)) - metric(leave_out(b, start, end))
    return {
        "delta_with_window": float(with_win),
        "delta_without_window": float(without),
        "window": (start, end),
        "survives": bool(without > 0),
        "verdict": ("edge survives without the window" if without > 0
                    else "edge is driven by that single window (vanishes without it)"),
    }

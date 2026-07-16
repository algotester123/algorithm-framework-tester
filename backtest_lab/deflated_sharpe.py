# -*- coding: utf-8 -*-
"""Guardrail 4 — the multiple-testing correction the other guardrails miss.

The look-ahead audit, matched-exposure control, and bootstrap all judge *one* idea in isolation.
But the honest question about a good-looking backtest is usually: "how many things did I try
before I found this one?" A Sharpe that clears a bootstrap on trial #20 of a search is not the
same evidence as one found on the first try — selection inflates the best result.

This module implements the standard fix (Bailey & Lopez de Prado):

* ``probabilistic_sharpe_ratio`` (PSR) — probability the TRUE Sharpe exceeds a benchmark, given
  the observed Sharpe, track length, and the returns' skew/kurtosis (fat tails and negative skew
  make a high Sharpe less trustworthy).
* ``deflated_sharpe_ratio`` (DSR) — PSR against a benchmark set to the *expected maximum* Sharpe
  a skill-less search of ``n_trials`` would have produced by luck alone. DSR < 0.95 means the
  result is not distinguishable from the best of N coin-flips.
* ``min_track_record_length`` (MinTRL) — how many observations you'd need for the observed Sharpe
  to be significant at a chosen confidence, given the higher moments.

All Sharpes here are PER-PERIOD (non-annualized), moment-based, stdlib-only (uses
``statistics.NormalDist`` for the normal CDF/inverse CDF — no numpy/scipy needed).

References
----------
Bailey & Lopez de Prado, "The Sharpe Ratio Efficient Frontier", J. of Risk 15(2), 2012.
Bailey & Lopez de Prado, "The Deflated Sharpe Ratio", J. of Portfolio Management 40(5), 2014.
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
"""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()          # standard normal
_EULER = 0.5772156649015329  # Euler-Mascheroni constant (gamma)


def _moments(returns):
    """(per-period Sharpe, T, skew gamma3, kurtosis gamma4 non-excess). Moment-based estimators."""
    r = [float(x) for x in returns]
    T = len(r)
    if T < 2:
        raise ValueError("need at least 2 return observations")
    mean = sum(r) / T
    var = sum((x - mean) ** 2 for x in r) / (T - 1)   # sample variance
    sd = math.sqrt(var)
    if sd == 0:
        raise ValueError("returns have zero variance — Sharpe undefined")
    sr = mean / sd
    z = [(x - mean) / sd for x in r]
    skew = sum(v ** 3 for v in z) / T
    kurt = sum(v ** 4 for v in z) / T                 # non-excess (normal == 3)
    return sr, T, skew, kurt


def probabilistic_sharpe_ratio(returns, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > ``sr_benchmark``) given observed Sharpe, length, and moments.

    ``sr_benchmark`` is a PER-PERIOD Sharpe (0.0 = "is the Sharpe reliably positive?").
    Returns a probability in [0, 1]; > 0.95 is the usual "significant" bar.
    """
    sr, T, skew, kurt = _moments(returns)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    z = (sr - sr_benchmark) * math.sqrt(T - 1) / denom
    return _N.cdf(z)


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum per-period Sharpe from ``n_trials`` independent skill-less strategies,
    whose per-period Sharpe estimates have variance ``sr_variance`` (Bailey-Lopez de Prado)."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    sd = math.sqrt(max(0.0, sr_variance))
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sd * ((1.0 - _EULER) * a + _EULER * b)


def deflated_sharpe_ratio(returns, n_trials: int, trial_sharpes=None) -> dict:
    """Deflated Sharpe Ratio: PSR against the expected max Sharpe of ``n_trials`` lucky searches.

    ``n_trials`` — how many candidate strategies/parameter sets were tried against this data
    (count them honestly: every variant, not just the winner).
    ``trial_sharpes`` — optional list of the per-period Sharpes of all trials; their variance is
    the correct deflation input. If omitted, the variance of the Sharpe *estimator* is used as a
    fallback (documented approximation, slightly less conservative).

    Returns dict: dsr (probability), sr0 (the deflated benchmark), n_trials, and a verdict —
    DSR < 0.95 means "not distinguishable from the best of N coin-flips".
    """
    sr, T, skew, kurt = _moments(returns)
    if trial_sharpes is not None and len(trial_sharpes) >= 2:
        m = sum(trial_sharpes) / len(trial_sharpes)
        sr_var = sum((s - m) ** 2 for s in trial_sharpes) / (len(trial_sharpes) - 1)
    else:
        # fallback: variance of THIS strategy's Sharpe estimator (PSR denominator / (T-1))
        sr_var = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr) / (T - 1)
    sr0 = expected_max_sharpe(n_trials, sr_var)
    dsr = probabilistic_sharpe_ratio(returns, sr_benchmark=sr0)
    return {
        "dsr": dsr,
        "sr0": sr0,
        "observed_sharpe": sr,
        "n_trials": n_trials,
        "significant": bool(dsr > 0.95),
        "verdict": ("survives multiple-testing deflation (DSR > 0.95)" if dsr > 0.95
                    else f"NOT distinguishable from the luckiest of {n_trials} trials (DSR {dsr:.2f})"),
    }


def min_track_record_length(returns, sr_benchmark: float = 0.0, prob: float = 0.95) -> float:
    """Minimum number of observations for the observed Sharpe to beat ``sr_benchmark`` at
    confidence ``prob``, given the higher moments. If this exceeds len(returns), the track record
    is too short to trust the Sharpe."""
    sr, T, skew, kurt = _moments(returns)
    if sr <= sr_benchmark:
        return float("inf")
    z = _N.inv_cdf(prob)
    return 1.0 + (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr) * (z / (sr - sr_benchmark)) ** 2

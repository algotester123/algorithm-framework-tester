# -*- coding: utf-8 -*-
"""Tests for the multiple-testing correction (PSR / DSR / MinTRL)."""
import math

import numpy as np
import pandas as pd
import pytest

from backtest_lab import deflated_sharpe as ds


def _returns(mu, sigma, n, seed):
    return pd.Series(np.random.default_rng(seed).normal(mu, sigma, n))


def test_psr_high_for_strong_track_record():
    # strong, long, well-behaved track record -> PSR(0) near 1
    r = _returns(0.001, 0.01, 2000, 1)
    assert ds.probabilistic_sharpe_ratio(r, 0.0) > 0.99


def test_psr_near_half_for_zero_realized_sharpe():
    # demean so the REALIZED Sharpe is ~0 -> PSR(0) ~ 0.5 (can't tell the Sharpe is positive)
    r = _returns(0.0, 0.01, 500, 2)
    r = r - r.mean()
    assert 0.45 < ds.probabilistic_sharpe_ratio(r, 0.0) < 0.55


def test_psr_monotonic_in_benchmark():
    r = _returns(0.001, 0.01, 1000, 3)
    assert ds.probabilistic_sharpe_ratio(r, 0.0) > ds.probabilistic_sharpe_ratio(r, 0.05)


def test_expected_max_sharpe_rises_with_trials():
    # more trials -> higher expected luckiest Sharpe
    assert ds.expected_max_sharpe(1, 0.01) == 0.0
    assert ds.expected_max_sharpe(100, 0.01) > ds.expected_max_sharpe(10, 0.01) > 0


def test_dsr_penalizes_many_trials():
    """A Sharpe significant on 1 trial can become insignificant after many trials."""
    r = _returns(0.0006, 0.01, 750, 4)          # modest, real-ish edge
    one = ds.deflated_sharpe_ratio(r, n_trials=1)
    many = ds.deflated_sharpe_ratio(r, n_trials=1000)
    assert many["sr0"] > one["sr0"]              # benchmark deflated upward
    assert many["dsr"] < one["dsr"]              # harder to clear
    assert set(one) >= {"dsr", "sr0", "significant", "verdict", "n_trials"}


def test_dsr_uses_trial_variance_when_given():
    r = _returns(0.0008, 0.01, 1000, 5)
    wide = ds.deflated_sharpe_ratio(r, 20, trial_sharpes=[0.0, 0.1, -0.1, 0.05, -0.05])
    assert 0.0 <= wide["dsr"] <= 1.0 and wide["n_trials"] == 20


def test_min_trl_infinite_when_sharpe_below_benchmark():
    r = _returns(-0.0005, 0.01, 500, 6)
    assert ds.min_track_record_length(r, 0.0) == float("inf")


def test_min_trl_finite_and_positive_for_real_edge():
    r = _returns(0.001, 0.01, 2000, 7)
    n = ds.min_track_record_length(r, 0.0, prob=0.95)
    assert math.isfinite(n) and n > 1


def test_zero_variance_raises():
    with pytest.raises(ValueError):
        ds.probabilistic_sharpe_ratio(pd.Series([0.0] * 50))

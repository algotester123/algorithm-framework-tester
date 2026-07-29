# -*- coding: utf-8 -*-
"""Benchmark-relative metrics: information ratio, tracking error, beta, up/down capture."""
import math

import numpy as np
import pandas as pd
import pytest

from backtest_lab import metrics as M


@pytest.fixture
def bench():
    idx = pd.bdate_range("2020-01-01", periods=600)
    return pd.Series(np.random.default_rng(7).normal(0.0004, 0.01, 600), index=idx)


def test_beta_of_scaled_benchmark_is_the_scale(bench):
    assert M.beta(2.0 * bench, bench) == pytest.approx(2.0, rel=1e-9)
    assert M.beta(0.5 * bench, bench) == pytest.approx(0.5, rel=1e-9)


def test_tracking_error_against_self_is_zero(bench):
    assert M.tracking_error(bench, bench) == pytest.approx(0.0, abs=1e-12)


def test_information_ratio_undefined_against_self(bench):
    """No active bet -> the ratio is undefined, not zero and not infinite."""
    assert math.isnan(M.information_ratio(bench, bench))


def test_information_ratio_positive_for_genuine_outperformance(bench):
    """A real active bet: positive mean active return WITH genuine tracking error.

    Note a constant daily offset is NOT the right fixture here — it has exactly zero tracking
    error, so the IR is undefined rather than large (see the dedicated test below).
    """
    noise = pd.Series(np.random.default_rng(11).normal(0.0, 0.002, len(bench)), index=bench.index)
    better = bench + 0.0005 + noise
    assert M.information_ratio(better, bench) > 1.0


def test_information_ratio_negative_for_underperformance(bench):
    noise = pd.Series(np.random.default_rng(12).normal(0.0, 0.002, len(bench)), index=bench.index)
    worse = bench - 0.0005 + noise
    assert M.information_ratio(worse, bench) < 0


def test_constant_outperformance_has_undefined_ir(bench):
    """Beating the benchmark by the identical amount daily is a zero-tracking-error edge case.

    Reporting a huge IR here would be the same class of bug as dividing by a float-residue
    volatility: the ratio is undefined, so it must be NaN rather than an impressive number.
    """
    assert math.isnan(M.information_ratio(bench + 0.0005, bench))


def test_down_capture_below_one_for_a_defensive_strategy(bench):
    """Half the benchmark's exposure should capture about half its downside."""
    defensive = 0.5 * bench
    assert M.down_capture(defensive, bench) == pytest.approx(0.5, rel=1e-9)
    assert M.up_capture(defensive, bench) == pytest.approx(0.5, rel=1e-9)


def test_misaligned_series_raise_rather_than_silently_filling(bench):
    other = pd.Series([0.001] * 10, index=pd.bdate_range("2050-01-01", periods=10))
    with pytest.raises(ValueError, match="share no dates"):
        M.tracking_error(bench, other)


def test_partial_overlap_uses_intersection(bench):
    half = bench.iloc[:300]
    assert math.isfinite(M.tracking_error(bench, half))


def test_summarize_without_benchmark_is_unchanged(bench):
    keys = set(M.summarize(bench))
    assert "information_ratio" not in keys and "beta" not in keys


def test_summarize_with_benchmark_appends_relative_metrics(bench):
    extra = set(M.summarize(bench, bench)) - set(M.summarize(bench))
    assert extra == {"active_return", "tracking_error", "information_ratio",
                     "beta", "up_capture", "down_capture"}

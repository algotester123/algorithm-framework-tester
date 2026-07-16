# -*- coding: utf-8 -*-
"""Coverage for report.py (charts/artifacts) and data.py (cached loader) — both were untested."""
import os

import numpy as np
import pandas as pd

from backtest_lab import report as R
from backtest_lab.data import load_prices


def _series(seed):
    idx = pd.bdate_range("2016-01-01", periods=300)
    return pd.Series(np.random.default_rng(seed).normal(0.0005, 0.01, 300), index=idx)


def test_equity_chart_writes_png(tmp_path):
    p = tmp_path / "eq.png"
    R.equity_chart({"a": _series(1), "b": _series(2)}, str(p), "title", "subtitle")
    assert p.exists() and p.stat().st_size > 0


def test_drawdown_chart_writes_png(tmp_path):
    p = tmp_path / "dd.png"
    R.drawdown_chart({"a": _series(3)}, str(p), "title")
    assert p.exists() and p.stat().st_size > 0


def test_write_artifact_utf8(tmp_path):
    p = tmp_path / "out.txt"
    R.write_artifact("body line", str(p), header="HEADER")
    text = p.read_text(encoding="utf-8")
    assert "HEADER" in text and "body line" in text


def test_load_prices_uses_cache(tmp_path):
    """Cache-hit path must NOT hit the network: pre-write a cache and confirm it's read."""
    cache = tmp_path / "prices.csv"
    idx = pd.bdate_range("2016-01-01", periods=10)
    df = pd.DataFrame({"SPY": np.arange(10.0), "BIL": np.arange(10.0)}, index=idx)
    df.to_csv(cache)
    out = load_prices(["SPY", "BIL"], cache_path=str(cache))   # yfinance NOT imported on this path
    assert list(out.columns) == ["SPY", "BIL"] and len(out) == 10

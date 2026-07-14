# -*- coding: utf-8 -*-
"""Shared fixtures: fully synthetic price data — tests never touch the network."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def prices():
    """~8 years of synthetic daily prices: three risk assets with different drift/vol plus
    a near-flat CASH asset. Deterministic (seeded)."""
    rng = np.random.default_rng(42)
    n = 2000
    idx = pd.bdate_range("2015-01-01", periods=n)
    specs = {"AAA": (0.10, 0.18), "BBB": (0.06, 0.25), "CCC": (0.03, 0.12)}
    data = {}
    for sym, (mu, sig) in specs.items():
        daily = rng.normal(mu / 252, sig / np.sqrt(252), size=n)
        data[sym] = 100 * np.cumprod(1 + daily)
    data["CASH"] = 100 * np.cumprod(1 + np.full(n, 0.02 / 252))
    return pd.DataFrame(data, index=idx)

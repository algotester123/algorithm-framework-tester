# -*- coding: utf-8 -*-
"""Charts and text artifacts. Every number shown in a README should trace to a file made here."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import pandas as pd

NAVY, GRAY, ACCENT, TEXT = "#12355b", "#b0b6bd", "#c0392b", "#2b2b2b"
_PALETTE = [NAVY, GRAY, ACCENT, "#6b8e23", "#8e6bb0", "#b8860b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c9c9c9",
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#eaeaea",
    "grid.linewidth": 0.8, "figure.dpi": 160, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})


def equity_chart(named_returns: dict[str, pd.Series], path: str, title: str,
                 subtitle: str = "", log_ticks: list[float] | None = None) -> None:
    """Growth-of-$1 comparison on a log scale with human-readable dollar ticks.

    (Log-scale minor ticks default to scientific notation like '6 x 10^0' — always pin them.)
    """
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for (name, r), color in zip(named_returns.items(), _PALETTE):
        ax.plot(r.index, (1.0 + r).cumprod(), lw=2.0, label=name, color=color)
    ax.set_yscale("log")
    ticks = log_ticks or [0.5, 1, 2, 3, 4, 6, 8]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"${v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_title(title, fontsize=14, weight="bold", color=TEXT, pad=28)
    if subtitle:
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, fontsize=10, color="#666")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend(frameon=False, loc="upper left")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def drawdown_chart(named_returns: dict[str, pd.Series], path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for (name, r), color in zip(named_returns.items(), _PALETTE):
        cum = (1.0 + r).cumprod()
        dd = (cum / cum.cummax() - 1.0) * 100
        ax.fill_between(r.index, dd, 0, alpha=0.75, label=f"{name}  (worst {dd.min():.0f}%)",
                        color=color)
    ax.set_title(title, fontsize=13, weight="bold", color=TEXT)
    ax.set_ylabel("Drawdown (%)")
    ax.legend(frameon=False, loc="lower left")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_artifact(text: str, path: str, header: str = "") -> None:
    """Persist a text artifact (UTF-8, so it renders the same everywhere)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if header:
            f.write(header.rstrip() + "\n\n")
        f.write(text.rstrip() + "\n")

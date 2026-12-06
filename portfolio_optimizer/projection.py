"""Where a portfolio could be in a few years: a Monte Carlo projection.

Each simulated path grows month by month with the mix's expected return and
volatility (log-normal, rebalanced back to the same weights), with an
optional fixed monthly top-up. The spread of paths shows a likely range;
the share of paths that end above a goal is the chance of reaching it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Projection:
    bands: pd.DataFrame  # index = month (0..months), columns p10 / p50 / p90
    final: np.ndarray  # value of every path at the end
    contributed: float  # starting value plus all top-ups

    def chance_of(self, goal: float) -> float:
        return float((self.final >= goal).mean())


def project(value: float, expected_return: float, volatility: float, years: int, monthly: float = 0.0,
            inflation: float = 0.0, n_paths: int = 4000, seed: int = 0) -> Projection:
    """Simulate ``n_paths`` monthly paths for ``years`` years.

    ``expected_return`` is the annual arithmetic expected return (as the optimiser reports it), so the
    mean path grows at ``exp(expected_return * t)`` before top-ups. With ``inflation`` > 0 every value is
    shown in today's money. The same seed gives the same shocks, so two mixes are compared on equal luck.
    """
    months = int(round(years * 12))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, months))
    sigma = volatility / np.sqrt(12)
    growth = np.exp((expected_return - volatility ** 2 / 2) / 12 + sigma * z)
    deflate = (1 + inflation) ** (-np.arange(months + 1) / 12)

    paths = np.empty((n_paths, months + 1))
    paths[:, 0] = value
    for m in range(months):
        paths[:, m + 1] = paths[:, m] * growth[:, m] + monthly
    paths *= deflate
    bands = pd.DataFrame(np.percentile(paths, [10, 50, 90], axis=0).T, columns=["p10", "p50", "p90"])
    contributed = value + monthly * float(deflate[1:].sum())
    return Projection(bands, paths[:, -1], contributed)
